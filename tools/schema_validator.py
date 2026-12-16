"""Schema validator for navigation agent results against schema/result.schema.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "result.schema.json"


@dataclass(frozen=True)
class SchemaValidationResult:
    """Result of validating an output payload against result.schema.json."""

    valid: bool
    errors: Tuple[str, ...]


def _is_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float))


def _is_point(val: Any) -> bool:
    return isinstance(val, list) and len(val) == 3 and all(_is_num(x) for x in val)


def _builtin_validate_result(data: Any) -> List[str]:
    """Deterministic Draft 2020-12 structural & conditional validator fallback."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["Root must be a JSON object."]

    required_top = [
        "schema_version",
        "scene_id",
        "request",
        "status",
        "preference",
        "constraints_applied",
        "routes",
        "recommended_route_id",
        "attempts",
        "max_attempts",
        "explanation",
    ]
    for key in required_top:
        if key not in data:
            errors.append(f"Missing required field '{key}'.")

    if data.get("schema_version") != "1.0":
        errors.append("schema_version must equal '1.0'.")
    if not isinstance(data.get("scene_id"), str) or not data.get("scene_id"):
        errors.append("scene_id must be a non-empty string.")
    if not isinstance(data.get("request"), str):
        errors.append("request must be a string.")

    status = data.get("status")
    if status not in ("ok", "partial", "infeasible", "not_found", "error"):
        errors.append(f"Invalid status '{status}'.")

    pref = data.get("preference")
    if status == "error":
        if pref not in ("shortest", "clearance", None):
            errors.append("preference must be 'shortest', 'clearance', or null.")
    else:
        if pref not in ("shortest", "clearance"):
            errors.append("preference must be 'shortest' or 'clearance' when status != 'error'.")

    constraints = data.get("constraints_applied")
    if status != "error" and not isinstance(constraints, dict):
        errors.append("constraints_applied must be an object when status != 'error'.")
    if isinstance(constraints, dict):
        for ckey in ("start", "goal", "max_altitude", "max_distance", "clearance", "obstacle_ids"):
            if ckey not in constraints:
                errors.append(f"constraints_applied missing '{ckey}'.")
        if not _is_point(constraints.get("start")):
            errors.append("constraints_applied.start must be a 3-number list.")
        if not _is_point(constraints.get("goal")):
            errors.append("constraints_applied.goal must be a 3-number list.")
        if not _is_num(constraints.get("max_altitude")):
            errors.append("constraints_applied.max_altitude must be a number.")
        if not _is_num(constraints.get("max_distance")) or constraints["max_distance"] <= 0:
            errors.append("constraints_applied.max_distance must be > 0.")
        if not _is_num(constraints.get("clearance")) or constraints["clearance"] < 0:
            errors.append("constraints_applied.clearance must be >= 0.")
        obs_ids = constraints.get("obstacle_ids")
        if not isinstance(obs_ids, list) or not all(isinstance(x, str) for x in obs_ids):
            errors.append("constraints_applied.obstacle_ids must be a list of strings.")

    routes = data.get("routes")
    if not isinstance(routes, list) or len(routes) > 3:
        errors.append("routes must be a list with at most 3 items.")
        routes = []

    prev_rank = 0
    for idx, route in enumerate(routes):
        if not isinstance(route, dict):
            errors.append(f"routes[{idx}] must be an object.")
            continue
        for rkey in ("id", "rank", "waypoints", "length_m", "min_clearance_m", "validation"):
            if rkey not in route:
                errors.append(f"routes[{idx}] missing '{rkey}'.")
        if not isinstance(route.get("id"), str) or not route.get("id"):
            errors.append(f"routes[{idx}].id must be a non-empty string.")
        rank = route.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or not (1 <= rank <= 3):
            errors.append(f"routes[{idx}].rank must be an integer in [1, 3].")
        elif rank <= prev_rank:
            errors.append(f"routes[{idx}].rank must be strictly increasing.")
        else:
            prev_rank = rank
        if not _is_num(route.get("length_m")) or route["length_m"] < 0:
            errors.append(f"routes[{idx}].length_m must be a number >= 0.")
        if not _is_num(route.get("min_clearance_m")) or route["min_clearance_m"] < 0:
            errors.append(f"routes[{idx}].min_clearance_m must be a number >= 0.")
        wps = route.get("waypoints")
        if not isinstance(wps, list) or not (2 <= len(wps) <= 30) or not all(_is_point(p) for p in wps):
            errors.append(f"routes[{idx}].waypoints must have 2..30 3D points.")
        val = route.get("validation")
        if not isinstance(val, dict) or val.get("status") != "valid":
            errors.append(f"routes[{idx}].validation.status must be 'valid'.")
        else:
            chks = val.get("checks")
            if not isinstance(chks, dict) or any(
                chks.get(k) is not True
                for k in ("obstacle_clearance", "bounds", "altitude", "distance")
            ):
                errors.append(f"routes[{idx}].validation.checks must all be true.")

    if "rejected_routes" in data:
        rej = data.get("rejected_routes")
        if not isinstance(rej, list):
            errors.append("rejected_routes must be an array.")
        else:
            for idx, item in enumerate(rej):
                if not isinstance(item, dict):
                    errors.append(f"rejected_routes[{idx}] must be an object.")
                    continue
                if "id" in item and not isinstance(item["id"], str):
                    errors.append(f"rejected_routes[{idx}].id must be a string.")
                wps = item.get("waypoints")
                if (
                    not isinstance(wps, list)
                    or not (2 <= len(wps) <= 30)
                    or not all(_is_point(p) for p in wps)
                ):
                    errors.append(f"rejected_routes[{idx}].waypoints must have 2..30 3D points.")
                fc = item.get("failed_checks")
                if (
                    not isinstance(fc, list)
                    or len(fc) < 1
                    or any(
                        c not in ("obstacle_clearance", "bounds", "altitude", "distance")
                        for c in fc
                    )
                ):
                    errors.append(f"rejected_routes[{idx}].failed_checks must contain valid check names.")

    if "shortfall" in data:
        sf = data.get("shortfall")
        if not isinstance(sf, dict):
            errors.append("shortfall must be an object.")
        else:
            if sf.get("kind") not in ("proven", "budget_exhausted"):
                errors.append("shortfall.kind must be 'proven' or 'budget_exhausted'.")
            if sf.get("code") not in (
                "WALL_SEPARATES_START_GOAL",
                "START_OR_GOAL_INVALID",
                "DISTANCE_LIMIT",
                "FEWER_DISTINCT_ROUTES_EXIST",
                "SEARCH_BUDGET_EXHAUSTED",
                "OTHER",
            ):
                errors.append("shortfall.code is invalid.")
            reason = sf.get("reason")
            if not isinstance(reason, str) or len(reason) < 10:
                errors.append("shortfall.reason must be a string of length >= 10.")

    if "error" in data:
        err = data.get("error")
        if not isinstance(err, dict):
            errors.append("error must be an object.")
        else:
            if err.get("code") not in ("MALFORMED_INPUT", "TOOL_FAILURE", "LLM_FAILURE", "OTHER"):
                errors.append("error.code is invalid.")
            msg = err.get("message")
            if not isinstance(msg, str) or len(msg) < 1:
                errors.append("error.message must be a non-empty string.")

    rec_id = data.get("recommended_route_id")
    attempts = data.get("attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not (0 <= attempts <= 12):
        errors.append("attempts must be an integer in [0, 12].")
    if data.get("max_attempts") != 12:
        errors.append("max_attempts must equal 12.")
    if not isinstance(data.get("explanation"), str) or not data.get("explanation"):
        errors.append("explanation must be a non-empty string.")

    # Conditional status rules
    if status == "ok":
        if len(routes) != 3 or not isinstance(rec_id, str):
            errors.append("status 'ok' requires exactly 3 routes and string recommended_route_id.")
        elif routes and rec_id != routes[0].get("id"):
            errors.append("recommended_route_id must equal routes[0].id.")
    elif status == "partial":
        if not (1 <= len(routes) <= 2) or not isinstance(rec_id, str) or "shortfall" not in data:
            errors.append("status 'partial' requires 1..2 routes, recommended_route_id, and shortfall.")
        elif routes and rec_id != routes[0].get("id"):
            errors.append("recommended_route_id must equal routes[0].id.")
    elif status == "infeasible":
        sf = data.get("shortfall")
        if len(routes) != 0 or rec_id is not None or not isinstance(sf, dict) or sf.get("kind") != "proven":
            errors.append("status 'infeasible' requires 0 routes, null recommended_route_id, and proven shortfall.")
    elif status == "not_found":
        sf = data.get("shortfall")
        if (
            len(routes) != 0
            or rec_id is not None
            or not isinstance(sf, dict)
            or sf.get("kind") != "budget_exhausted"
        ):
            errors.append("status 'not_found' requires 0 routes, null recommended_route_id, and budget_exhausted shortfall.")
    elif status == "error":
        err = data.get("error")
        if len(routes) != 0 or rec_id is not None or not isinstance(err, dict):
            errors.append("status 'error' requires 0 routes, null recommended_route_id, and error object.")

    return errors


def validate_result_schema(
    result: dict, schema_path: Path = DEFAULT_SCHEMA_PATH
) -> SchemaValidationResult:
    """Validate result payload against schema/result.schema.json."""
    try:
        import jsonschema  # type: ignore[import-not-found]

        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)
        errs = sorted(validator.iter_errors(result), key=lambda e: list(e.path))
        if errs:
            return SchemaValidationResult(
                valid=False,
                errors=tuple(
                    f"{'/'.join(str(p) for p in e.path) or '/'}: {e.message}"
                    for e in errs
                ),
            )
        return SchemaValidationResult(valid=True, errors=())
    except ImportError:
        builtin_errors = _builtin_validate_result(result)
        return SchemaValidationResult(
            valid=len(builtin_errors) == 0,
            errors=tuple(builtin_errors),
        )
