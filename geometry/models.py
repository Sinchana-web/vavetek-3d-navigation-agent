"""Data models and type definitions for 3D bounded navigation scenes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

Point3D = Tuple[float, float, float]
Preference = Literal["shortest", "clearance"]
CheckName = Literal["obstacle_clearance", "bounds", "altitude", "distance"]


@dataclass(frozen=True)
class Bounds3D:
    """Axis-aligned 3D scene bounds."""

    min_pt: Point3D
    max_pt: Point3D


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned bounding box obstacle."""

    id: str
    min_pt: Point3D
    max_pt: Point3D


@dataclass(frozen=True)
class Scene:
    """Loaded 3D navigation scene definition."""

    id: str
    bounds: Bounds3D
    start: Point3D
    goal: Point3D
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: Tuple[ObstacleBox, ...]
    preference: Preference = "shortest"


@dataclass(frozen=True)
class Constraints:
    """Effective planning constraints applied for a request."""

    start: Point3D
    goal: Point3D
    max_altitude: float
    max_distance: float
    clearance: float
    obstacle_ids: Tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "start": [self.start[0], self.start[1], self.start[2]],
            "goal": [self.goal[0], self.goal[1], self.goal[2]],
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacle_ids": list(self.obstacle_ids),
        }


@dataclass(frozen=True)
class RouteValidationResult:
    """Deterministic validation metrics and check results for a candidate route."""

    valid: bool
    length_m: float
    min_clearance_m: float
    checks: dict[str, bool]
    failed_checks: Tuple[CheckName, ...]
    reason: str = ""
