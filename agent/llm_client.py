"""OpenAI-compatible Gemini / Ollama LLM client and offline deterministic parser.

The LLM is strictly scoped to natural-language request understanding and structured
constraint extraction. All 3D geometry, collision checks, route metrics, validation,
and ranking are computed deterministically by geometry/ and tools/.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from geometry.models import Point3D, Preference, Scene

DEFAULT_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_OPENAI_MODEL = "gemini-3-flash-preview"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails or returns a malformed response."""


@dataclass(frozen=True)
class ParsedIntent:
    """Structured parameter overrides extracted from a user request.

    Fields left as None mean "do not modify the existing session constraint".
    """

    scene_id: Optional[str] = None
    obstacles_from_scene: Optional[str] = None
    preference: Optional[Preference] = None
    requested_routes: Optional[int] = None
    max_altitude: Optional[float] = None
    max_distance: Optional[float] = None
    clearance: Optional[float] = None
    start: Optional[Point3D] = None
    goal: Optional[Point3D] = None
    provider_used: str = "deterministic"


def _load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        load_dotenv(dotenv_path=env_path)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _parse_tuple(text: str) -> Optional[Point3D]:
    match = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if not match:
        return None
    coords = (float(match.group(1)), float(match.group(2)), float(match.group(3)))
    if not all(math.isfinite(c) for c in coords):
        return None
    return coords


def _extract_case_ref(text: str) -> Optional[str]:
    match = re.search(r"\bcase\s*([abc])\b", text, re.I)
    if match:
        return match.group(1).upper()
    return None


def parse_request_deterministically(request_text: str, scene: Scene) -> ParsedIntent:
    """Deterministic offline NL parser extracting only explicitly mentioned overrides."""
    del scene  # Unchanged constraints come from SessionState, not scene defaults
    q = request_text.lower()

    # Detect whether request asks to swap only obstacles or load a full case scene
    scene_id: Optional[str] = None
    obstacles_from_scene: Optional[str] = None
    obs_case_match = re.search(
        r"\b(?:use|switch\s+to|apply|load)?\s*case\s*([abc])\s+obstacles?\b", q
    )
    if obs_case_match:
        obstacles_from_scene = obs_case_match.group(1).upper()
    else:
        case_ref = _extract_case_ref(request_text)
        if case_ref:
            scene_id = case_ref

    preference: Optional[Preference] = None
    if re.search(
        r"\b(clearance|safest|safety|margin|widest|furthest|avoid\s+closely)\b", q
    ) and not re.search(r"\b(recommend\s+the\s+shortest|prefer\s+shortest)\b", q):
        preference = "clearance"
    elif re.search(r"\b(shortest|fastest|minimum\s+length|quickest)\b", q):
        preference = "shortest"

    requested_routes: Optional[int] = None
    if re.search(r"\b(one|1|single)\s+routes?\b", q):
        requested_routes = 1
    elif re.search(r"\b(two|2)\s+routes?\b", q):
        requested_routes = 2
    elif re.search(r"\b(three|3)\s+routes?\b", q):
        requested_routes = 3

    max_altitude: Optional[float] = None
    alt_m = re.search(
        r"(?:max(?:imum)?[\s_-]*altitude|limit\s+altitude(?:\s+to)?|altitude\s*(?:limit|cap|to|=|of|:)?|max\s*z)\s*(?:to|=|of|:)?\s*(-?\d+(?:\.\d+)?)",
        q,
    )
    if alt_m:
        val = float(alt_m.group(1))
        if math.isfinite(val):
            max_altitude = val

    max_distance: Optional[float] = None
    dist_m = re.search(
        r"(?:max(?:imum)?[\s_-]*distance|limit\s+distance(?:\s+to)?|distance\s*(?:limit|cap|budget)?)\s*(?:to|=|of|:)?\s*(-?\d+(?:\.\d+)?)",
        q,
    )
    if dist_m:
        val = float(dist_m.group(1))
        if math.isfinite(val) and val > 0.0:
            max_distance = val

    clearance: Optional[float] = None
    clr_m = re.search(
        r"(?:min(?:imum)?[\s_-]*clearance|set\s+clearance(?:\s+to)?|clearance\s*(?:to|=|of|:)|safety\s*margin|buffer)\s*(?:to|=|of|:)?\s*(-?\d+(?:\.\d+)?)",
        q,
    )
    if clr_m:
        val = float(clr_m.group(1))
        if math.isfinite(val) and val >= 0.0:
            clearance = val

    start: Optional[Point3D] = None
    start_m = re.search(r"start\s*(?:to|=|at|:)?\s*(\[[^\]]+\])", request_text, re.I)
    if start_m:
        start = _parse_tuple(start_m.group(1))

    goal: Optional[Point3D] = None
    goal_m = re.search(r"goal\s*(?:to|=|at|:)?\s*(\[[^\]]+\])", request_text, re.I)
    if goal_m:
        goal = _parse_tuple(goal_m.group(1))

    return ParsedIntent(
        scene_id=scene_id,
        obstacles_from_scene=obstacles_from_scene,
        preference=preference,
        requested_routes=requested_routes,
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        start=start,
        goal=goal,
        provider_used="deterministic",
    )


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_text = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise LLMClientError(f"HTTP {exc.code} from LLM endpoint: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise LLMClientError(f"Network error contacting LLM endpoint: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMClientError("Timed out waiting for LLM endpoint.") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"LLM endpoint returned invalid HTTP JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMClientError("LLM endpoint response root must be a JSON object.")
    return parsed


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _coerce_point(val: Any) -> Optional[Point3D]:
    if (
        isinstance(val, list)
        and len(val) == 3
        and all(
            not isinstance(x, bool)
            and isinstance(x, (int, float))
            and math.isfinite(float(x))
            for x in val
        )
    ):
        return (float(val[0]), float(val[1]), float(val[2]))
    return None


def _coerce_case_id(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    cleaned = val.strip().upper()
    if cleaned.startswith("CASE "):
        cleaned = cleaned.replace("CASE ", "", 1).strip()
    if cleaned in ("A", "B", "C"):
        return cleaned
    return None


def validate_and_parse_llm_payload(raw: Any, provider_used: str) -> ParsedIntent:
    """Strictly validate and sanitize structured constraint JSON returned by an LLM."""
    if not isinstance(raw, dict):
        raise LLMClientError("LLM JSON payload must be an object.")

    pref_raw = raw.get("preference")
    preference: Optional[Preference] = None
    if pref_raw is not None:
        if pref_raw not in ("shortest", "clearance"):
            raise LLMClientError(f"Invalid preference '{pref_raw}' from LLM.")
        preference = pref_raw

    req_routes_raw = raw.get("requested_routes")
    requested_routes: Optional[int] = None
    if req_routes_raw is not None:
        if isinstance(req_routes_raw, bool) or not isinstance(req_routes_raw, int):
            raise LLMClientError("LLM field 'requested_routes' must be an integer.")
        requested_routes = max(1, min(3, req_routes_raw))

    def opt_float(
        key: str, *, min_exclusive: Optional[float] = None, min_inclusive: Optional[float] = None
    ) -> Optional[float]:
        val = raw.get(key)
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise LLMClientError(f"LLM field '{key}' must be numeric.")
        fval = float(val)
        if not math.isfinite(fval):
            raise LLMClientError(f"LLM field '{key}' must be finite.")
        if min_exclusive is not None and fval <= min_exclusive:
            raise LLMClientError(f"LLM field '{key}' must be > {min_exclusive}.")
        if min_inclusive is not None and fval < min_inclusive:
            raise LLMClientError(f"LLM field '{key}' must be >= {min_inclusive}.")
        return fval

    start_raw = raw.get("start")
    start = None
    if start_raw is not None:
        start = _coerce_point(start_raw)
        if start is None:
            raise LLMClientError("LLM field 'start' must be a 3-number list.")

    goal_raw = raw.get("goal")
    goal = None
    if goal_raw is not None:
        goal = _coerce_point(goal_raw)
        if goal is None:
            raise LLMClientError("LLM field 'goal' must be a 3-number list.")

    return ParsedIntent(
        scene_id=_coerce_case_id(raw.get("scene_id")),
        obstacles_from_scene=_coerce_case_id(raw.get("obstacles_from_scene")),
        preference=preference,
        requested_routes=requested_routes,
        max_altitude=opt_float("max_altitude"),
        max_distance=opt_float("max_distance", min_exclusive=0.0),
        clearance=opt_float("clearance", min_inclusive=0.0),
        start=start,
        goal=goal,
        provider_used=provider_used,
    )


EXTRACTION_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "extract_navigation_constraints",
        "description": (
            "Extract ONLY the navigation constraints or scene/obstacle selections explicitly "
            "requested in the user's message. Leave unchanged fields null or omitted."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "scene_id": {
                    "type": ["string", "null"],
                    "enum": ["A", "B", "C", None],
                    "description": "Set only if the user asks to switch/load a full Case scene (e.g. 'for Case A').",
                },
                "obstacles_from_scene": {
                    "type": ["string", "null"],
                    "enum": ["A", "B", "C", None],
                    "description": "Set only if the user asks to use obstacles from another Case (e.g. 'Use Case B obstacles') while keeping existing constraints.",
                },
                "preference": {
                    "type": ["string", "null"],
                    "enum": ["shortest", "clearance", None],
                },
                "requested_routes": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "maximum": 3,
                },
                "max_altitude": {"type": ["number", "null"]},
                "max_distance": {"type": ["number", "null"]},
                "clearance": {"type": ["number", "null"]},
                "start": {
                    "type": ["array", "null"],
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "goal": {
                    "type": ["array", "null"],
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "additionalProperties": False,
        },
    },
}


def _extract_json_from_chat_completion(resp: Dict[str, Any]) -> Dict[str, Any]:
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMClientError("LLM response missing non-empty 'choices' array.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise LLMClientError("LLM response missing 'message' object.")

    # Handle OpenAI tool_calls if returned by the model
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        fn = tool_calls[0].get("function") if isinstance(tool_calls[0], dict) else None
        args_str = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(args_str, str) and args_str.strip():
            try:
                parsed = json.loads(_strip_markdown_fences(args_str))
            except json.JSONDecodeError as exc:
                raise LLMClientError(f"Malformed JSON in tool_calls arguments: {exc}") from exc
            if isinstance(parsed, dict):
                return parsed

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMClientError("LLM response contained empty message content.")
    try:
        parsed = json.loads(_strip_markdown_fences(content))
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Malformed JSON in LLM message content: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMClientError("Parsed LLM JSON content must be an object.")
    return parsed


def _call_openai_compatible(
    request_text: str,
    scene: Scene,
    provider: str,
    post_fn: Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]] = _http_post_json,
) -> ParsedIntent:
    if provider == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
        model = os.environ.get("OLLAMA_MODEL", "").strip()
        if not model:
            raise LLMClientError("OLLAMA_MODEL is not configured.")
        headers = {"Content-Type": "application/json"}
        timeout = 4.0
    else:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise LLMClientError("OPENAI_API_KEY is not configured.")
        base_url = (
            os.environ.get("OPENAI_BASE_URL", "").strip()
            or DEFAULT_GEMINI_OPENAI_BASE_URL
        ).rstrip("/")
        model = (
            os.environ.get("OPENAI_MODEL", "").strip()
            or DEFAULT_GEMINI_OPENAI_MODEL
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        timeout = 15.0

    system_prompt = (
        "You are a structured constraint extractor for a deterministic 3D drone navigation agent. "
        "Your ONLY job is to interpret the user's natural-language request into JSON overrides. "
        "NEVER compute geometry, coordinates, route lengths, clearances, or rankings. "
        "CRITICAL RULE: Only output fields that the user explicitly asks to set or change in THIS request. "
        "Leave all unchanged constraints omitted or null so existing session constraints are preserved.\n"
        "- If the user asks to load/plan a full scene (e.g. 'for Case A'), set scene_id ('A'|'B'|'C').\n"
        "- If the user asks to swap only obstacles (e.g. 'Use Case B obstacles'), set obstacles_from_scene ('A'|'B'|'C') and leave scene_id null.\n"
        "- For preference ('shortest' or 'clearance'), set preference only if explicitly indicated.\n"
        "- Return ONLY a valid JSON object."
    )
    user_prompt = (
        f"Current active session state:\n"
        f"- scene_id: {scene.id}\n"
        f"- obstacles: {[o.id for o in scene.obstacles]}\n"
        f"- preference: {scene.preference}\n"
        f"- max_altitude: {scene.max_altitude}\n"
        f"- max_distance: {scene.max_distance}\n"
        f"- clearance: {scene.clearance}\n"
        f"- start: {list(scene.start)}\n"
        f"- goal: {list(scene.goal)}\n\n"
        f"User request: {request_text}"
    )

    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    resp = post_fn(f"{base_url}/chat/completions", payload, headers, timeout)
    extracted = _extract_json_from_chat_completion(resp)
    return validate_and_parse_llm_payload(extracted, provider_used=provider)


def interpret_request(
    request_text: str,
    scene: Scene,
    force_deterministic: bool = False,
    strict_llm: bool = False,
    post_fn: Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]] = _http_post_json,
) -> Tuple[ParsedIntent, Optional[str]]:
    """Interpret user request via OpenAI-compatible Gemini API, optional Ollama, or deterministic fallback."""
    _load_dotenv_if_present()
    if force_deterministic:
        return parse_request_deterministically(request_text, scene), None

    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    ollama_model = os.environ.get("OLLAMA_MODEL", "").strip()

    chosen_provider: Optional[str] = None
    if provider in ("openai", "gemini"):
        if openai_key:
            chosen_provider = "openai"
    elif provider == "ollama":
        if ollama_model:
            chosen_provider = "ollama"
    elif provider == "deterministic":
        chosen_provider = None
    else:
        # Auto selection: prefer OpenAI-compatible Gemini API when OPENAI_API_KEY is set,
        # otherwise use Ollama only if OLLAMA_MODEL is explicitly configured.
        if openai_key:
            chosen_provider = "openai"
        elif ollama_model:
            chosen_provider = "ollama"

    if chosen_provider is None:
        return parse_request_deterministically(request_text, scene), None

    try:
        return _call_openai_compatible(
            request_text, scene, chosen_provider, post_fn=post_fn
        ), None
    except LLMClientError as exc:
        if strict_llm:
            raise
        fallback = parse_request_deterministically(request_text, scene)
        return (
            fallback,
            f"LLM provider '{chosen_provider}' unavailable or returned invalid output ({exc}); used offline deterministic parser.",
        )
