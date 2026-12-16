"""Agent orchestrator tying NL interpretation, deterministic planning, schema validation, and logging."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

from agent.llm_client import LLMClientError, interpret_request
from agent.session import SessionManager, SessionState
from geometry.models import Constraints, Preference, Scene
from tools.planner import MAX_ATTEMPTS, plan_routes
from tools.scene_loader import SceneLoadError, load_scene, parse_scene_dict
from tools.schema_validator import validate_result_schema

MAX_TOOL_RETRIES: int = 3
T = TypeVar("T")


class ToolExecutionError(RuntimeError):
    """Raised when a deterministic tool fails after exhausting all allowed retries."""


def execute_tool_with_retries(
    tool_name: str,
    fn: Callable[[], T],
    max_retries: int = MAX_TOOL_RETRIES,
    logger: Optional[logging.Logger] = None,
) -> Tuple[T, int]:
    """Execute a tool call with at most MAX_TOOL_RETRIES (3) retries on failure."""
    capped_retries = max(0, min(MAX_TOOL_RETRIES, max_retries))
    last_exc: Optional[Exception] = None
    for retry_idx in range(capped_retries + 1):
        try:
            return fn(), retry_idx
        except Exception as exc:  # noqa: BLE001 - intentional tool-boundary catch for retry policy
            last_exc = exc
            if logger is not None:
                logger.warning(
                    "tool=%s failed (retry %d/%d): %s",
                    tool_name,
                    retry_idx,
                    capped_retries,
                    exc,
                )
    raise ToolExecutionError(
        f"Tool '{tool_name}' failed after {capped_retries} retry attempt(s): {last_exc}"
    ) from last_exc


def _build_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vavetek.nav_agent")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(log_dir / "navigation_agent.log", encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


def _build_explanation(result: Dict[str, Any], preference: Preference) -> str:
    status = result["status"]
    routes = result["routes"]
    rejected = result.get("rejected_routes", [])
    shortfall = result.get("shortfall")

    if status == "ok" and routes:
        top = routes[0]
        metric_note = (
            f"highest minimum clearance ({top['min_clearance_m']} m, length {top['length_m']} m)"
            if preference == "clearance"
            else f"shortest length ({top['length_m']} m, minimum clearance {top['min_clearance_m']} m)"
        )
        rej_note = (
            f" Rejected {len(rejected)} invalid candidate(s) (e.g. {rejected[0]['id']} failed {', '.join(rejected[0]['failed_checks'])})."
            if rejected
            else ""
        )
        return (
            f"{top['id']} is recommended out of {len(routes)} distinct valid routes "
            f"for {metric_note}.{rej_note}"
        )

    if status == "partial" and routes:
        top = routes[0]
        reason = shortfall["reason"] if shortfall else ""
        return (
            f"Found {len(routes)} distinct valid route(s); {top['id']} is recommended "
            f"({top['length_m']} m, minimum clearance {top['min_clearance_m']} m). {reason}"
        ).strip()

    if status in ("infeasible", "not_found") and shortfall:
        return f"No valid route found ({shortfall['code']}): {shortfall['reason']}"

    if status == "error" and "error" in result:
        return str(result["error"]["message"])

    return "Route planning completed."


class NavigationAgent:
    """Orchestrates deterministic 3D planning, validation, session state, and logging."""

    def __init__(
        self,
        log_dir: str | Path = "logs",
        session_file: Optional[str | Path] = None,
        datasets_dir: str | Path = "datasets",
        force_deterministic: bool = False,
        strict_llm: bool = False,
        max_tool_retries: int = MAX_TOOL_RETRIES,
        llm_post_fn: Optional[
            Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]
        ] = None,
        plan_fn: Optional[Callable[..., Any]] = None,
        schema_validator_fn: Optional[Callable[[dict], Any]] = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.datasets_dir = Path(datasets_dir)
        self.logger = _build_logger(self.log_dir)
        self.session_manager = SessionManager(session_file)
        self.force_deterministic = force_deterministic
        self.strict_llm = strict_llm
        self.max_tool_retries = max(0, min(MAX_TOOL_RETRIES, max_tool_retries))
        self.llm_post_fn = llm_post_fn
        self.plan_fn = plan_fn
        self.schema_validator_fn = schema_validator_fn

    def _load_dataset_by_case_id(self, case_id: str) -> Scene:
        candidate = self.datasets_dir / f"case_{case_id.lower()}.json"
        return load_scene(candidate)

    def run_request(
        self,
        request_text: str,
        default_scene_path: str | Path = "datasets/case_a.json",
        output_path: Optional[str | Path] = None,
        reset_session: bool = False,
    ) -> Dict[str, Any]:
        """Run a natural-language request, resuming session state if present."""
        existing = None if reset_session else self.session_manager.load_existing()
        if existing is not None:
            return self.run_scene(
                scene=existing.to_scene(),
                request_text=request_text,
                output_path=output_path,
                reset_session=False,
            )
        return self.run_scene_file(
            scene_path=default_scene_path,
            request_text=request_text,
            output_path=output_path,
            reset_session=reset_session,
        )

    def run_scene_file(
        self,
        scene_path: str | Path,
        request_text: str,
        output_path: Optional[str | Path] = None,
        reset_session: bool = False,
    ) -> Dict[str, Any]:
        """Load a scene JSON file, run the agent, and optionally write result JSON."""
        try:
            scene = load_scene(scene_path)
        except SceneLoadError as exc:
            err_result = self._build_error_result(
                scene_id=Path(scene_path).stem or "unknown",
                request_text=request_text,
                code="MALFORMED_INPUT",
                message=str(exc),
            )
            self._write_output(err_result, output_path)
            return err_result

        return self.run_scene(
            scene=scene,
            request_text=request_text,
            output_path=output_path,
            reset_session=reset_session,
        )

    def run_raw_payload(
        self,
        raw_scene: Any,
        request_text: str,
        output_path: Optional[str | Path] = None,
        reset_session: bool = False,
    ) -> Dict[str, Any]:
        """Validate a raw dictionary payload and run the agent."""
        try:
            scene = parse_scene_dict(raw_scene)
        except SceneLoadError as exc:
            scene_id = (
                str(raw_scene.get("id"))
                if isinstance(raw_scene, dict)
                and isinstance(raw_scene.get("id"), str)
                and raw_scene.get("id")
                else "unknown"
            )
            err_result = self._build_error_result(
                scene_id=scene_id,
                request_text=request_text,
                code="MALFORMED_INPUT",
                message=str(exc),
            )
            self._write_output(err_result, output_path)
            return err_result

        return self.run_scene(
            scene=scene,
            request_text=request_text,
            output_path=output_path,
            reset_session=reset_session,
        )

    def run_scene(
        self,
        scene: Scene,
        request_text: str,
        output_path: Optional[str | Path] = None,
        reset_session: bool = False,
    ) -> Dict[str, Any]:
        """Run request interpretation, partial constraint merging, planning, and validation."""
        state: SessionState = self.session_manager.initialize(scene, reset=reset_session)
        active_scene = state.to_scene()

        try:
            if self.llm_post_fn is not None:
                intent, fallback_note = interpret_request(
                    request_text,
                    active_scene,
                    force_deterministic=self.force_deterministic,
                    strict_llm=self.strict_llm,
                    post_fn=self.llm_post_fn,
                )
            else:
                intent, fallback_note = interpret_request(
                    request_text,
                    active_scene,
                    force_deterministic=self.force_deterministic,
                    strict_llm=self.strict_llm,
                )
        except LLMClientError as exc:
            err_result = self._build_error_result(
                scene_id=state.scene_id,
                request_text=request_text,
                code="LLM_FAILURE",
                message=str(exc),
            )
            self._write_output(err_result, output_path)
            return err_result

        # Apply full scene switch ONLY if requested and not just swapping obstacles
        if intent.scene_id is not None and intent.obstacles_from_scene is None:
            if intent.scene_id != state.scene_id or reset_session:
                try:
                    switched = self._load_dataset_by_case_id(intent.scene_id)
                    state = SessionState.from_scene(switched)
                    state.history = self.session_manager.state.history if self.session_manager.state else []
                    self.session_manager.state = state
                except SceneLoadError as exc:
                    err_result = self._build_error_result(
                        scene_id=state.scene_id,
                        request_text=request_text,
                        code="MALFORMED_INPUT",
                        message=str(exc),
                    )
                    self._write_output(err_result, output_path)
                    return err_result

        # Apply obstacle-only swap while preserving all other session constraints
        if intent.obstacles_from_scene is not None:
            try:
                obs_scene = self._load_dataset_by_case_id(intent.obstacles_from_scene)
                state.obstacles = obs_scene.obstacles
            except SceneLoadError as exc:
                err_result = self._build_error_result(
                    scene_id=state.scene_id,
                    request_text=request_text,
                    code="MALFORMED_INPUT",
                    message=str(exc),
                )
                self._write_output(err_result, output_path)
                return err_result

        # Merge ONLY explicitly mentioned overrides into session state
        if intent.preference is not None:
            state.preference = intent.preference
        if intent.start is not None:
            state.start = intent.start
        if intent.goal is not None:
            state.goal = intent.goal
        if intent.max_altitude is not None:
            state.max_altitude = intent.max_altitude
        if intent.max_distance is not None and intent.max_distance > 0:
            state.max_distance = intent.max_distance
        if intent.clearance is not None and intent.clearance >= 0:
            state.clearance = intent.clearance

        effective_scene = state.to_scene()
        constraints: Constraints = state.to_constraints()
        preference: Preference = state.preference
        requested_routes = intent.requested_routes if intent.requested_routes is not None else 3

        self.logger.info(
            "scene=%s obstacles=%s provider=%s pref=%s max_alt=%s max_dist=%s clearance=%s request=%r",
            effective_scene.id,
            list(constraints.obstacle_ids),
            intent.provider_used,
            preference,
            constraints.max_altitude,
            constraints.max_distance,
            constraints.clearance,
            request_text,
        )

        try:
            planner = self.plan_fn if self.plan_fn is not None else plan_routes
            outcome, plan_retries = execute_tool_with_retries(
                "plan_routes",
                lambda: planner(
                    scene=effective_scene,
                    constraints=constraints,
                    preference=preference,
                    requested_count=requested_routes,
                ),
                max_retries=self.max_tool_retries,
                logger=self.logger,
            )
        except ToolExecutionError as exc:
            err_result = self._build_error_result(
                scene_id=effective_scene.id,
                request_text=request_text,
                code="TOOL_FAILURE",
                message=str(exc),
            )
            self._write_output(err_result, output_path)
            return err_result

        trace = [
            {
                "step": 0,
                "tool": f"interpret_request ({intent.provider_used})",
                "summary": (
                    f"Extracted overrides -> obstacles={list(constraints.obstacle_ids)}, "
                    f"preference={preference}, max_altitude={constraints.max_altitude}, "
                    f"max_distance={constraints.max_distance}, clearance={constraints.clearance}."
                    + (f" Note: {fallback_note}" if fallback_note else "")
                ),
            }
        ]
        if plan_retries > 0:
            trace.append(
                {
                    "step": len(trace),
                    "tool": "plan_routes_retry",
                    "summary": f"plan_routes recovered after {plan_retries} retry attempt(s).",
                }
            )
        base_step = len(trace)
        for idx, entry in enumerate(outcome.trace):
            trace.append({**entry, "step": base_step + idx})

        result: Dict[str, Any] = {
            "schema_version": "1.0",
            "scene_id": effective_scene.id,
            "request": request_text,
            "status": outcome.status,
            "preference": preference,
            "constraints_applied": constraints.to_dict(),
            "routes": outcome.routes,
            "recommended_route_id": outcome.routes[0]["id"] if outcome.routes else None,
            "attempts": outcome.attempts,
            "max_attempts": MAX_ATTEMPTS,
            "explanation": "",
        }
        if outcome.rejected_routes:
            result["rejected_routes"] = outcome.rejected_routes
        if outcome.shortfall is not None:
            result["shortfall"] = outcome.shortfall

        result["explanation"] = _build_explanation(result, preference)

        try:
            validator = (
                self.schema_validator_fn
                if self.schema_validator_fn is not None
                else validate_result_schema
            )
            schema_res, val_retries = execute_tool_with_retries(
                "validate_result_schema",
                lambda: validator(result),
                max_retries=self.max_tool_retries,
                logger=self.logger,
            )
        except ToolExecutionError as exc:
            err_result = self._build_error_result(
                scene_id=effective_scene.id,
                request_text=request_text,
                code="TOOL_FAILURE",
                message=str(exc),
            )
            self._write_output(err_result, output_path)
            return err_result

        retry_note = f" (recovered after {val_retries} retry)" if val_retries > 0 else ""
        trace.append(
            {
                "step": len(trace),
                "tool": "validate_result_schema",
                "summary": (
                    f"Output validated against schema/result.schema.json.{retry_note}"
                    if schema_res.valid
                    else f"Schema validation errors: {'; '.join(schema_res.errors)}"
                ),
            }
        )
        result["trace"] = trace

        self.session_manager.record_turn(
            request_text,
            result["status"],
            result["recommended_route_id"],
            constraints=constraints,
        )
        self.logger.info(
            "scene=%s status=%s routes=%d attempts=%d schema_valid=%s",
            effective_scene.id,
            result["status"],
            len(result["routes"]),
            result["attempts"],
            schema_res.valid,
        )
        self._write_output(result, output_path)
        return result

    def _build_error_result(
        self,
        scene_id: str,
        request_text: str,
        code: str,
        message: str,
    ) -> Dict[str, Any]:
        self.logger.error("scene=%s error=%s message=%s", scene_id, code, message)
        return {
            "schema_version": "1.0",
            "scene_id": scene_id,
            "request": request_text,
            "status": "error",
            "preference": None,
            "constraints_applied": None,
            "routes": [],
            "recommended_route_id": None,
            "attempts": 0,
            "max_attempts": MAX_ATTEMPTS,
            "error": {"code": code, "message": message},
            "explanation": message,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    def _write_output(
        self, result: Dict[str, Any], output_path: Optional[str | Path]
    ) -> None:
        if output_path is None:
            return
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
