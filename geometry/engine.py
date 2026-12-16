"""Deterministic 3D geometry computations and route validation."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from geometry.models import (
    Bounds3D,
    CheckName,
    Constraints,
    ObstacleBox,
    Point3D,
    RouteValidationResult,
    Scene,
)

TOLERANCE: float = 1e-6
EPS_DIV: float = 1e-12
MAX_WAYPOINTS: int = 30


def round3(value: float) -> float:
    """Round a metric cleanly to 3 decimal places."""
    return round(value, 3)


def euclidean_distance(a: Point3D, b: Point3D) -> float:
    """Compute exact 3D Euclidean distance between two points."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def route_length(waypoints: Sequence[Point3D]) -> float:
    """Compute total polyline length across consecutive 3D waypoints."""
    if len(waypoints) < 2:
        return 0.0
    total = 0.0
    for i in range(len(waypoints) - 1):
        total += euclidean_distance(waypoints[i], waypoints[i + 1])
    return total


def point_in_bounds(
    point: Point3D, bounds: Bounds3D, tol: float = TOLERANCE
) -> bool:
    """Check whether a 3D point lies within scene bounds (inclusive within tol)."""
    for i in range(3):
        if point[i] < bounds.min_pt[i] - tol or point[i] > bounds.max_pt[i] + tol:
            return False
    return True


def segment_in_bounds(
    a: Point3D, b: Point3D, bounds: Bounds3D, tol: float = TOLERANCE
) -> bool:
    """Check whether an entire straight line segment lies inside convex AABB bounds."""
    return point_in_bounds(a, bounds, tol) and point_in_bounds(b, bounds, tol)


def point_within_altitude(
    point: Point3D,
    bounds: Bounds3D,
    max_altitude: float,
    tol: float = TOLERANCE,
) -> bool:
    """Check whether a 3D point satisfies floor and maximum altitude limits."""
    return (
        point[2] >= bounds.min_pt[2] - tol
        and point[2] <= max_altitude + tol
    )


def segment_within_altitude(
    a: Point3D,
    b: Point3D,
    bounds: Bounds3D,
    max_altitude: float,
    tol: float = TOLERANCE,
) -> bool:
    """Check whether an entire straight segment satisfies altitude limits."""
    return point_within_altitude(a, bounds, max_altitude, tol) and point_within_altitude(
        b, bounds, max_altitude, tol
    )


def point_to_box_distance(point: Point3D, box: ObstacleBox) -> float:
    """Compute exact minimum Euclidean distance from a 3D point to an AABB."""
    sq = 0.0
    for i in range(3):
        if point[i] < box.min_pt[i]:
            d = box.min_pt[i] - point[i]
            sq += d * d
        elif point[i] > box.max_pt[i]:
            d = point[i] - box.max_pt[i]
            sq += d * d
    return math.sqrt(sq)


def segment_to_box_distance(a: Point3D, b: Point3D, box: ObstacleBox) -> float:
    """Compute exact minimum Euclidean distance between a 3D segment [a, b] and an AABB.

    Splits parameter t in [0, 1] at every plane crossing where P_i(t) enters or exits
    [box.min_pt[i], box.max_pt[i]]. On each sub-interval the squared distance is a
    pure convex quadratic a*t^2 + b*t + c whose exact minimum is evaluated analytically.
    """
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ts = [0.0, 1.0]

    for i in range(3):
        if abs(d[i]) > EPS_DIV:
            t_min = (box.min_pt[i] - a[i]) / d[i]
            t_max = (box.max_pt[i] - a[i]) / d[i]
            if 0.0 < t_min < 1.0:
                ts.append(t_min)
            if 0.0 < t_max < 1.0:
                ts.append(t_max)

    ts.sort()
    min_sq = float("inf")

    for k in range(len(ts) - 1):
        t0 = ts[k]
        t1 = ts[k + 1]
        if t1 - t0 < 1e-12:
            p = (a[0] + t0 * d[0], a[1] + t0 * d[1], a[2] + t0 * d[2])
            dist = point_to_box_distance(p, box)
            min_sq = min(min_sq, dist * dist)
            continue

        t_mid = 0.5 * (t0 + t1)
        qa = 0.0
        qb = 0.0
        qc = 0.0

        for i in range(3):
            mid_val = a[i] + t_mid * d[i]
            if mid_val < box.min_pt[i]:
                coef_a = -d[i]
                coef_b = box.min_pt[i] - a[i]
                qa += coef_a * coef_a
                qb += 2.0 * coef_a * coef_b
                qc += coef_b * coef_b
            elif mid_val > box.max_pt[i]:
                coef_a = d[i]
                coef_b = a[i] - box.max_pt[i]
                qa += coef_a * coef_a
                qb += 2.0 * coef_a * coef_b
                qc += coef_b * coef_b

        def eval_quad(t_val: float, qa_: float = qa, qb_: float = qb, qc_: float = qc) -> float:
            return max(0.0, qa_ * t_val * t_val + qb_ * t_val + qc_)

        min_sq = min(min_sq, eval_quad(t0), eval_quad(t1))

        if qa > 1e-14:
            t_star = -qb / (2.0 * qa)
            if t0 < t_star < t1:
                min_sq = min(min_sq, eval_quad(t_star))

    return math.sqrt(max(0.0, min_sq))


def min_route_obstacle_clearance(
    waypoints: Sequence[Point3D],
    obstacles: Sequence[ObstacleBox],
    bounds: Bounds3D,
) -> float:
    """Compute exact minimum clearance across all segments to all obstacles.

    If the scene contains no obstacles, returns minimum distance from waypoints
    to the bounding box walls.
    """
    if len(waypoints) < 2:
        return 0.0

    if not obstacles:
        min_wall = float("inf")
        for p in waypoints:
            for i in range(3):
                min_wall = min(
                    min_wall,
                    max(0.0, p[i] - bounds.min_pt[i]),
                    max(0.0, bounds.max_pt[i] - p[i]),
                )
        return 0.0 if min_wall == float("inf") else min_wall

    min_clearance = float("inf")
    for s in range(len(waypoints) - 1):
        a = waypoints[s]
        b = waypoints[s + 1]
        for obs in obstacles:
            dist = segment_to_box_distance(a, b, obs)
            if dist < min_clearance:
                min_clearance = dist
    return 0.0 if min_clearance == float("inf") else min_clearance


def is_segment_obstacle_clear(
    a: Point3D,
    b: Point3D,
    obstacles: Sequence[ObstacleBox],
    required_clearance: float,
    tol: float = TOLERANCE,
) -> bool:
    """Return True if segment [a, b] stays >= required_clearance - tol from all boxes."""
    for obs in obstacles:
        if segment_to_box_distance(a, b, obs) < required_clearance - tol:
            return False
    return True


def validate_point(
    point: Point3D,
    scene: Scene,
    constraints: Constraints,
    tol: float = TOLERANCE,
) -> Tuple[bool, Tuple[CheckName, ...]]:
    """Validate a single 3D point against bounds, altitude, and obstacle clearance."""
    failed: list[CheckName] = []
    if not point_in_bounds(point, scene.bounds, tol):
        failed.append("bounds")
    if not point_within_altitude(point, scene.bounds, constraints.max_altitude, tol):
        failed.append("altitude")
    for obs in scene.obstacles:
        if point_to_box_distance(point, obs) < constraints.clearance - tol:
            failed.append("obstacle_clearance")
            break
    return len(failed) == 0, tuple(failed)


def _points_close(a: Point3D, b: Point3D, tol: float = TOLERANCE) -> bool:
    return euclidean_distance(a, b) <= tol


def validate_route(
    waypoints: Sequence[Point3D],
    scene: Scene,
    constraints: Constraints,
    tol: float = TOLERANCE,
) -> RouteValidationResult:
    """Validate a complete route (all segments and endpoints) deterministically."""
    if len(waypoints) < 2 or len(waypoints) > MAX_WAYPOINTS:
        return RouteValidationResult(
            valid=False,
            length_m=round3(route_length(waypoints)),
            min_clearance_m=round3(
                min_route_obstacle_clearance(waypoints, scene.obstacles, scene.bounds)
            ),
            checks={
                "obstacle_clearance": False,
                "bounds": False,
                "altitude": False,
                "distance": False,
            },
            failed_checks=("bounds",),
            reason=f"Waypoint count must be between 2 and {MAX_WAYPOINTS}; got {len(waypoints)}.",
        )

    endpoints_match = _points_close(waypoints[0], constraints.start, tol) and _points_close(
        waypoints[-1], constraints.goal, tol
    )

    bounds_ok = endpoints_match and all(
        segment_in_bounds(waypoints[i], waypoints[i + 1], scene.bounds, tol)
        for i in range(len(waypoints) - 1)
    )
    altitude_ok = all(
        segment_within_altitude(
            waypoints[i], waypoints[i + 1], scene.bounds, constraints.max_altitude, tol
        )
        for i in range(len(waypoints) - 1)
    )

    raw_length = route_length(waypoints)
    length_m = round3(raw_length)
    distance_ok = raw_length <= constraints.max_distance + tol

    raw_clearance = min_route_obstacle_clearance(
        waypoints, scene.obstacles, scene.bounds
    )
    min_clearance_m = round3(raw_clearance)
    clearance_ok = (
        len(scene.obstacles) == 0 or raw_clearance >= constraints.clearance - tol
    )

    failed: list[CheckName] = []
    if not clearance_ok:
        failed.append("obstacle_clearance")
    if not bounds_ok:
        failed.append("bounds")
    if not altitude_ok:
        failed.append("altitude")
    if not distance_ok:
        failed.append("distance")

    return RouteValidationResult(
        valid=len(failed) == 0,
        length_m=length_m,
        min_clearance_m=min_clearance_m,
        checks={
            "obstacle_clearance": clearance_ok,
            "bounds": bounds_ok,
            "altitude": altitude_ok,
            "distance": distance_ok,
        },
        failed_checks=tuple(failed),
    )


def point_to_segment_distance(point: Point3D, a: Point3D, b: Point3D) -> float:
    """Compute exact minimum Euclidean distance from a 3D point to segment [a, b]."""
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
    if ab_sq <= EPS_DIV:
        return euclidean_distance(point, a)
    ap = (point[0] - a[0], point[1] - a[1], point[2] - a[2])
    t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_sq
    t = max(0.0, min(1.0, t))
    proj: Point3D = (a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2])
    return euclidean_distance(point, proj)


def point_to_polyline_distance(point: Point3D, waypoints: Sequence[Point3D]) -> float:
    """Compute exact minimum Euclidean distance from a 3D point to a polyline."""
    if not waypoints:
        return 0.0
    if len(waypoints) == 1:
        return euclidean_distance(point, waypoints[0])
    min_d = float("inf")
    for i in range(len(waypoints) - 1):
        d = point_to_segment_distance(point, waypoints[i], waypoints[i + 1])
        if d < min_d:
            min_d = d
    return min_d


def sample_polyline_by_step(
    waypoints: Sequence[Point3D], step_m: float = 0.02
) -> Tuple[Point3D, ...]:
    """Sample a 3D polyline uniformly every step_m metres (including all endpoints)."""
    if not waypoints:
        return ()
    if len(waypoints) == 1 or step_m <= 0.0:
        return (waypoints[0],)

    samples: list[Point3D] = [waypoints[0]]
    for i in range(len(waypoints) - 1):
        a = waypoints[i]
        b = waypoints[i + 1]
        seg_len = euclidean_distance(a, b)
        if seg_len <= EPS_DIV:
            continue
        steps = max(1, int(math.ceil(seg_len / step_m)))
        for k in range(1, steps + 1):
            t = k / steps
            samples.append(
                (
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                )
            )
    return tuple(samples)


def bidirectional_route_separation(
    route_a: Sequence[Point3D],
    route_b: Sequence[Point3D],
    step_m: float = 0.02,
) -> Tuple[float, float]:
    """Return (max_dist_A_to_B, max_dist_B_to_A) sampling both routes every step_m."""
    samples_a = sample_polyline_by_step(route_a, step_m=step_m)
    samples_b = sample_polyline_by_step(route_b, step_m=step_m)

    max_a_to_b = max(
        (point_to_polyline_distance(pa, route_b) for pa in samples_a),
        default=0.0,
    )
    max_b_to_a = max(
        (point_to_polyline_distance(pb, route_a) for pb in samples_b),
        default=0.0,
    )
    return max_a_to_b, max_b_to_a


def are_routes_distinct(
    route_a: Sequence[Point3D],
    route_b: Sequence[Point3D],
    step_m: float = 0.02,
    min_separation_m: float = 1.5,
    tol: float = TOLERANCE,
) -> bool:
    """Exact route-distinctness test: >= 1.5m separation in BOTH directions at 0.02m sampling."""
    d_ab, d_ba = bidirectional_route_separation(route_a, route_b, step_m=step_m)
    return d_ab >= min_separation_m - tol and d_ba >= min_separation_m - tol


def sample_polyline(waypoints: Sequence[Point3D], fraction: float) -> Point3D:
    """Sample a 3D polyline at normalized arc-length fraction in [0, 1]."""
    if not waypoints:
        return (0.0, 0.0, 0.0)
    if len(waypoints) == 1 or fraction <= 0.0:
        return waypoints[0]
    if fraction >= 1.0:
        return waypoints[-1]

    total = route_length(waypoints)
    if total <= EPS_DIV:
        return waypoints[0]
    target = fraction * total
    acc = 0.0

    for i in range(len(waypoints) - 1):
        a = waypoints[i]
        b = waypoints[i + 1]
        seg_len = euclidean_distance(a, b)
        if acc + seg_len >= target:
            t = (target - acc) / seg_len if seg_len > EPS_DIV else 0.0
            return (
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            )
        acc += seg_len

    return waypoints[-1]


def rank_route_candidates(
    candidates: Sequence[dict],
    preference: str,
    primary_tol_m: float = 0.001,
) -> list[dict]:
    """Rank route candidates deterministically with 0.001m primary tie tolerance.

    Tie-break order when primary metrics are within primary_tol_m:
    1. Primary metric (length_m asc for 'shortest'; min_clearance_m desc for 'clearance')
    2. Secondary metric (min_clearance_m desc for 'shortest'; length_m asc for 'clearance')
    3. Fewer waypoints
    4. Lexicographic waypoint order
    """
    if not candidates:
        return []

    def primary_val(item: dict) -> float:
        return float(item["min_clearance_m"]) if preference == "clearance" else float(item["length_m"])

    def secondary_key(item: dict) -> tuple:
        sec = -float(item["length_m"]) if preference == "clearance" else float(item["min_clearance_m"])
        wps = tuple(tuple(float(c) for c in p) for p in item["waypoints"])
        # For clearance preference, smaller length is better; for shortest, larger clearance is better.
        sec_sort = float(item["length_m"]) if preference == "clearance" else -float(item["min_clearance_m"])
        del sec
        return (sec_sort, len(wps), wps)

    # First sort strictly by primary metric to form transitive 0.001m tie buckets
    if preference == "clearance":
        ordered = sorted(candidates, key=lambda c: -primary_val(c))
    else:
        ordered = sorted(candidates, key=lambda c: primary_val(c))

    buckets: list[list[dict]] = []
    current_bucket: list[dict] = [ordered[0]]
    anchor = primary_val(ordered[0])

    for item in ordered[1:]:
        val = primary_val(item)
        if abs(val - anchor) <= primary_tol_m + 1e-12:
            current_bucket.append(item)
        else:
            buckets.append(current_bucket)
            current_bucket = [item]
            anchor = val
    buckets.append(current_bucket)

    ranked: list[dict] = []
    for bucket in buckets:
        bucket.sort(key=secondary_key)
        ranked.extend(bucket)
    return ranked

