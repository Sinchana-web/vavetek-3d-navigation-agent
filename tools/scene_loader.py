"""Scene JSON loader and strict input validation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from geometry.models import Bounds3D, ObstacleBox, Point3D, Preference, Scene


class SceneLoadError(ValueError):
    """Raised when a scene JSON file or payload is malformed."""


def _parse_point(raw: Any, field_name: str) -> Point3D:
    if not isinstance(raw, list) or len(raw) != 3:
        raise SceneLoadError(f"Field '{field_name}' must be a 3-element numeric list.")
    coords: list[float] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SceneLoadError(
                f"Field '{field_name}[{idx}]' must be a number, got {type(val).__name__}."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise SceneLoadError(f"Field '{field_name}[{idx}]' must be finite.")
        coords.append(fval)
    return (coords[0], coords[1], coords[2])


def _parse_number(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SceneLoadError(f"Field '{field_name}' must be a number.")
    fval = float(raw)
    if not math.isfinite(fval):
        raise SceneLoadError(f"Field '{field_name}' must be finite.")
    return fval


def parse_scene_dict(data: Any) -> Scene:
    """Parse and validate a raw dictionary into an immutable Scene object."""
    if not isinstance(data, dict):
        raise SceneLoadError("Scene payload must be a JSON object.")

    scene_id = data.get("id")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise SceneLoadError("Field 'id' must be a non-empty string.")

    bounds_raw = data.get("bounds")
    if not isinstance(bounds_raw, dict):
        raise SceneLoadError("Field 'bounds' must be an object with 'min' and 'max'.")
    b_min = _parse_point(bounds_raw.get("min"), "bounds.min")
    b_max = _parse_point(bounds_raw.get("max"), "bounds.max")
    for axis in range(3):
        if b_min[axis] >= b_max[axis]:
            raise SceneLoadError(
                f"bounds.min[{axis}] ({b_min[axis]}) must be strictly less than bounds.max[{axis}] ({b_max[axis]})."
            )

    start = _parse_point(data.get("start"), "start")
    goal = _parse_point(data.get("goal"), "goal")
    max_altitude = _parse_number(data.get("max_altitude"), "max_altitude")
    max_distance = _parse_number(data.get("max_distance"), "max_distance")
    if max_distance <= 0.0:
        raise SceneLoadError("Field 'max_distance' must be > 0.")
    clearance = _parse_number(data.get("clearance"), "clearance")
    if clearance < 0.0:
        raise SceneLoadError("Field 'clearance' must be >= 0.")

    obstacles_raw = data.get("obstacles")
    if not isinstance(obstacles_raw, list):
        raise SceneLoadError("Field 'obstacles' must be a list.")

    obstacles: list[ObstacleBox] = []
    for idx, obs_raw in enumerate(obstacles_raw):
        if not isinstance(obs_raw, dict):
            raise SceneLoadError(f"Obstacle at index {idx} must be an object.")
        obs_id = obs_raw.get("id")
        if not isinstance(obs_id, str) or not obs_id.strip():
            raise SceneLoadError(f"Obstacle[{idx}].id must be a non-empty string.")
        o_min = _parse_point(obs_raw.get("min"), f"obstacles[{idx}].min")
        o_max = _parse_point(obs_raw.get("max"), f"obstacles[{idx}].max")
        for axis in range(3):
            if o_min[axis] > o_max[axis]:
                raise SceneLoadError(
                    f"Obstacle '{obs_id}' min[{axis}] cannot exceed max[{axis}]."
                )
        obstacles.append(ObstacleBox(id=obs_id, min_pt=o_min, max_pt=o_max))

    pref_raw = data.get("preference", "shortest")
    if pref_raw not in ("shortest", "clearance"):
        raise SceneLoadError("Field 'preference' must be 'shortest' or 'clearance'.")
    preference: Preference = pref_raw

    return Scene(
        id=scene_id,
        bounds=Bounds3D(min_pt=b_min, max_pt=b_max),
        start=start,
        goal=goal,
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=tuple(obstacles),
        preference=preference,
    )


def load_scene(path: str | Path) -> Scene:
    """Load and validate a Scene from a JSON file path."""
    scene_path = Path(path)
    if not scene_path.exists():
        raise SceneLoadError(f"Scene file not found: {scene_path}")
    try:
        raw = json.loads(scene_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SceneLoadError(f"Invalid JSON in {scene_path}: {exc}") from exc
    return parse_scene_dict(raw)
