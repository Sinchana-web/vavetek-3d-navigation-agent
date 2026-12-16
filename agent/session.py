"""Multi-turn persistent session management for interactive navigation requests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from geometry.models import Bounds3D, Constraints, ObstacleBox, Point3D, Preference, Scene


def _serialize_obstacle(obs: ObstacleBox) -> Dict[str, Any]:
    return {
        "id": obs.id,
        "min": [obs.min_pt[0], obs.min_pt[1], obs.min_pt[2]],
        "max": [obs.max_pt[0], obs.max_pt[1], obs.max_pt[2]],
    }


def _deserialize_obstacle(raw: Dict[str, Any]) -> ObstacleBox:
    mn = raw["min"]
    mx = raw["max"]
    return ObstacleBox(
        id=str(raw["id"]),
        min_pt=(float(mn[0]), float(mn[1]), float(mn[2])),
        max_pt=(float(mx[0]), float(mx[1]), float(mx[2])),
    )


@dataclass
class SessionState:
    """Tracks full active scene constraints, obstacles, and turn history across requests."""

    scene_id: str
    bounds: Bounds3D
    obstacles: Tuple[ObstacleBox, ...]
    preference: Preference
    start: Point3D
    goal: Point3D
    max_altitude: float
    max_distance: float
    clearance: float
    history: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_scene(cls, scene: Scene) -> "SessionState":
        return cls(
            scene_id=scene.id,
            bounds=scene.bounds,
            obstacles=scene.obstacles,
            preference=scene.preference,
            start=scene.start,
            goal=scene.goal,
            max_altitude=scene.max_altitude,
            max_distance=scene.max_distance,
            clearance=scene.clearance,
        )

    def to_scene(self) -> Scene:
        return Scene(
            id=self.scene_id,
            bounds=self.bounds,
            start=self.start,
            goal=self.goal,
            max_altitude=self.max_altitude,
            max_distance=self.max_distance,
            clearance=self.clearance,
            obstacles=self.obstacles,
            preference=self.preference,
        )

    def to_constraints(self) -> Constraints:
        return Constraints(
            start=self.start,
            goal=self.goal,
            max_altitude=self.max_altitude,
            max_distance=self.max_distance,
            clearance=self.clearance,
            obstacle_ids=tuple(o.id for o in self.obstacles),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "bounds": {
                "min": [self.bounds.min_pt[0], self.bounds.min_pt[1], self.bounds.min_pt[2]],
                "max": [self.bounds.max_pt[0], self.bounds.max_pt[1], self.bounds.max_pt[2]],
            },
            "obstacles": [_serialize_obstacle(o) for o in self.obstacles],
            "preference": self.preference,
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionState":
        b_raw = data["bounds"]
        bounds = Bounds3D(
            min_pt=(float(b_raw["min"][0]), float(b_raw["min"][1]), float(b_raw["min"][2])),
            max_pt=(float(b_raw["max"][0]), float(b_raw["max"][1]), float(b_raw["max"][2])),
        )
        obstacles = tuple(_deserialize_obstacle(o) for o in data.get("obstacles", []))
        pref_raw = data.get("preference", "shortest")
        preference: Preference = pref_raw if pref_raw in ("shortest", "clearance") else "shortest"
        return cls(
            scene_id=str(data["scene_id"]),
            bounds=bounds,
            obstacles=obstacles,
            preference=preference,
            start=(float(data["start"][0]), float(data["start"][1]), float(data["start"][2])),
            goal=(float(data["goal"][0]), float(data["goal"][1]), float(data["goal"][2])),
            max_altitude=float(data["max_altitude"]),
            max_distance=float(data["max_distance"]),
            clearance=float(data["clearance"]),
            history=list(data.get("history", [])),
        )


class SessionManager:
    """Loads, updates, and persists navigation session state across turns."""

    def __init__(self, session_file: Optional[str | Path] = None) -> None:
        self.session_file = Path(session_file) if session_file else None
        self.state: Optional[SessionState] = None

    def load_existing(self) -> Optional[SessionState]:
        """Return in-memory or persisted session state if present and valid."""
        if self.state is not None:
            return self.state
        if self.session_file is not None and self.session_file.exists():
            try:
                loaded = SessionState.from_dict(
                    json.loads(self.session_file.read_text(encoding="utf-8"))
                )
                self.state = loaded
                return self.state
            except (OSError, ValueError, KeyError, TypeError):
                return None
        return None

    def initialize(self, scene: Scene, reset: bool = False) -> SessionState:
        """Initialize a session or resume an existing persisted session."""
        if not reset:
            existing = self.load_existing()
            if existing is not None:
                return existing
        self.state = SessionState.from_scene(scene)
        return self.state

    def save(self) -> None:
        if self.state is None or self.session_file is None:
            return
        self.session_file.parent.mkdir(parents=True, exist_ok=True)
        self.session_file.write_text(
            json.dumps(self.state.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    def record_turn(
        self,
        request_text: str,
        status: str,
        recommended_id: Optional[str],
        constraints: Optional[Constraints] = None,
    ) -> None:
        if self.state is None:
            return
        entry: Dict[str, Any] = {
            "request": request_text,
            "status": status,
            "recommended_route_id": recommended_id,
        }
        if constraints is not None:
            entry["constraints_applied"] = constraints.to_dict()
        self.state.history.append(entry)
        self.save()
