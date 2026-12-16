"""Deterministic clearance-aware 3D A* planner and route ranker."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from geometry.engine import (
    MAX_WAYPOINTS,
    TOLERANCE,
    are_routes_distinct,
    euclidean_distance,
    is_segment_obstacle_clear,
    min_route_obstacle_clearance,
    point_in_bounds,
    point_to_box_distance,
    point_within_altitude,
    rank_route_candidates,
    round3,
    sample_polyline,
    validate_point,
    validate_route,
)
from geometry.models import (
    Constraints,
    Point3D,
    Preference,
    Scene,
)

MAX_ATTEMPTS: int = 12


@dataclass(frozen=True)
class AdaptiveGrid:
    """Adaptive 3D coordinate graph capturing bounds, clearance shells, and gaps."""

    xs: Tuple[float, ...]
    ys: Tuple[float, ...]
    zs: Tuple[float, ...]
    nx: int
    ny: int
    nz: int
    valid_nodes: Tuple[bool, ...]
    points: Tuple[Point3D, ...]


@dataclass(frozen=True)
class PlanOutcome:
    """Complete deterministic planning output before schema packaging."""

    status: str
    routes: List[dict]
    rejected_routes: List[dict]
    attempts: int
    shortfall: Optional[dict]
    trace: List[dict]


def _unique_sorted_coords(
    values: Sequence[float], min_val: float, max_val: float
) -> Tuple[float, ...]:
    cleaned = [
        min(max_val, max(min_val, round(v, 4)))
        for v in values
        if min_val - 1e-7 <= v <= max_val + 1e-7
    ]
    cleaned.sort()
    out: List[float] = []
    for val in cleaned:
        if not out or abs(val - out[-1]) > 0.04:
            out.append(val)
    if not out or abs(out[0] - min_val) > 1e-5:
        out.insert(0, min_val)
    if abs(out[-1] - max_val) > 1e-5:
        out.append(max_val)
    return tuple(out)


def _build_adaptive_grid(scene: Scene, constraints: Constraints) -> AdaptiveGrid:
    min_z = scene.bounds.min_pt[2]
    max_z = min(scene.bounds.max_pt[2], constraints.max_altitude)

    def axis_coords(axis: int, min_b: float, max_b: float) -> Tuple[float, ...]:
        vals: List[float] = [
            min_b,
            max_b,
            constraints.start[axis],
            constraints.goal[axis],
        ]
        span = max_b - min_b
        steps = max(6, min(18, round(span / 0.6)))
        for i in range(steps + 1):
            vals.append(min_b + (span * i) / steps)

        clr = constraints.clearance
        for obs in scene.obstacles:
            vals.extend(
                [
                    obs.min_pt[axis] - clr,
                    obs.max_pt[axis] + clr,
                    obs.min_pt[axis] - clr - 0.35,
                    obs.max_pt[axis] + clr + 0.35,
                    0.5 * (obs.min_pt[axis] + obs.max_pt[axis]),
                ]
            )

        for i in range(len(scene.obstacles)):
            for j in range(i + 1, len(scene.obstacles)):
                a = scene.obstacles[i]
                b = scene.obstacles[j]
                vals.append(0.5 * (a.max_pt[axis] + b.min_pt[axis]))
                vals.append(0.5 * (b.max_pt[axis] + a.min_pt[axis]))

        return _unique_sorted_coords(vals, min_b, max_b)

    xs = axis_coords(0, scene.bounds.min_pt[0], scene.bounds.max_pt[0])
    ys = axis_coords(1, scene.bounds.min_pt[1], scene.bounds.max_pt[1])
    zs = axis_coords(2, min_z, max_z)

    nx, ny, nz = len(xs), len(ys), len(zs)
    valid_nodes: List[bool] = []
    points: List[Point3D] = []

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                pt: Point3D = (xs[ix], ys[iy], zs[iz])
                points.append(pt)
                ok, _ = validate_point(pt, scene, constraints)
                valid_nodes.append(ok)

    return AdaptiveGrid(
        xs=xs,
        ys=ys,
        zs=zs,
        nx=nx,
        ny=ny,
        nz=nz,
        valid_nodes=tuple(valid_nodes),
        points=tuple(points),
    )


def _nearest_index(arr: Tuple[float, ...], value: float) -> int:
    best_i = 0
    best_d = float("inf")
    for idx, candidate in enumerate(arr):
        diff = abs(candidate - value)
        if diff < best_d:
            best_d = diff
            best_i = idx
    return best_i


_NEIGHBOR_DIRS: Tuple[Tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
)


def _run_astar(
    grid: AdaptiveGrid,
    scene: Scene,
    constraints: Constraints,
    preference: Preference,
    blocked_points: Sequence[Tuple[Point3D, float]] = (),
    soft_penalties: Sequence[Tuple[Point3D, float, float]] = (),
    clearance_weight: float = 0.65,
) -> Optional[List[Point3D]]:
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    total = nx * ny * nz

    sx = _nearest_index(grid.xs, constraints.start[0])
    sy = _nearest_index(grid.ys, constraints.start[1])
    sz = _nearest_index(grid.zs, constraints.start[2])
    gx = _nearest_index(grid.xs, constraints.goal[0])
    gy = _nearest_index(grid.ys, constraints.goal[1])
    gz = _nearest_index(grid.zs, constraints.goal[2])

    start_idx = (sx * ny + sy) * nz + sz
    goal_idx = (gx * ny + gy) * nz + gz

    if not grid.valid_nodes[start_idx] or not grid.valid_nodes[goal_idx]:
        return None

    def is_blocked(idx: int) -> bool:
        if not grid.valid_nodes[idx]:
            return True
        if idx == start_idx or idx == goal_idx:
            return False
        pt = grid.points[idx]
        for bp, rad in blocked_points:
            if euclidean_distance(pt, bp) < rad:
                return True
        return False

    g_score = [float("inf")] * total
    parent = [-1] * total
    closed = [False] * total

    g_score[start_idx] = 0.0
    heap: List[Tuple[float, int]] = [
        (euclidean_distance(grid.points[start_idx], grid.points[goal_idx]), start_idx)
    ]

    while heap:
        _, u = heapq.heappop(heap)
        if u == goal_idx:
            break
        if closed[u]:
            continue
        closed[u] = True

        ix = u // (ny * nz)
        rem = u - ix * ny * nz
        iy = rem // nz
        iz = rem - iy * nz
        pu = grid.points[u]

        for dx, dy, dz in _NEIGHBOR_DIRS:
            nix, niy, niz = ix + dx, iy + dy, iz + dz
            if not (0 <= nix < nx and 0 <= niy < ny and 0 <= niz < nz):
                continue
            v = (nix * ny + niy) * nz + niz
            if closed[v] or is_blocked(v):
                continue

            pv = grid.points[v]
            if not is_segment_obstacle_clear(
                pu, pv, scene.obstacles, constraints.clearance, TOLERANCE
            ):
                continue

            step_cost = euclidean_distance(pu, pv)
            if preference == "clearance" and scene.obstacles:
                min_obs = min(
                    point_to_box_distance(pv, obs) for obs in scene.obstacles
                )
                excess = max(0.0, min_obs - constraints.clearance)
                step_cost *= 1.0 / (1.0 + clearance_weight * min(excess, 3.0))

            for sp, rad, weight in soft_penalties:
                d_sp = euclidean_distance(pv, sp)
                if d_sp < rad:
                    step_cost += weight * (1.0 - d_sp / rad)

            tentative = g_score[u] + step_cost
            if tentative < g_score[v]:
                g_score[v] = tentative
                parent[v] = u
                h = euclidean_distance(pv, grid.points[goal_idx]) * 0.99
                heapq.heappush(heap, (tentative + h, v))

    if parent[goal_idx] == -1 and start_idx != goal_idx:
        return None

    raw_path: List[Point3D] = []
    cur = goal_idx
    while cur != -1:
        raw_path.append(grid.points[cur])
        cur = parent[cur]
    raw_path.reverse()
    raw_path[0] = constraints.start
    raw_path[-1] = constraints.goal
    return raw_path


def _shortcut_waypoints(
    raw: List[Point3D],
    scene: Scene,
    constraints: Constraints,
    preference: Preference,
) -> List[Point3D]:
    if len(raw) <= 2:
        return list(raw)

    orig_clearance = min_route_obstacle_clearance(
        raw, scene.obstacles, scene.bounds
    )
    out: List[Point3D] = [raw[0]]
    i = 0
    while i < len(raw) - 1:
        best_j = i + 1
        for j in range(len(raw) - 1, i + 1, -1):
            if (
                point_in_bounds(raw[i], scene.bounds, TOLERANCE)
                and point_in_bounds(raw[j], scene.bounds, TOLERANCE)
                and point_within_altitude(
                    raw[i], scene.bounds, constraints.max_altitude, TOLERANCE
                )
                and point_within_altitude(
                    raw[j], scene.bounds, constraints.max_altitude, TOLERANCE
                )
                and is_segment_obstacle_clear(
                    raw[i], raw[j], scene.obstacles, constraints.clearance, TOLERANCE
                )
            ):
                if preference == "clearance" and scene.obstacles:
                    seg_clr = min_route_obstacle_clearance(
                        [raw[i], raw[j]], scene.obstacles, scene.bounds
                    )
                    if seg_clr + 0.05 < orig_clearance:
                        continue
                best_j = j
                break
        out.append(raw[best_j])
        i = best_j

    while len(out) > MAX_WAYPOINTS:
        removed = False
        for k in range(1, len(out) - 1):
            if is_segment_obstacle_clear(
                out[k - 1], out[k + 1], scene.obstacles, constraints.clearance, TOLERANCE
            ):
                out.pop(k)
                removed = True
                break
        if not removed:
            break

    rounded: List[Point3D] = [
        pt if idx in (0, len(out) - 1) else (round3(pt[0]), round3(pt[1]), round3(pt[2]))
        for idx, pt in enumerate(out)
    ]
    chk = validate_route(rounded, scene, constraints, TOLERANCE)
    if (
        chk.checks["bounds"]
        and chk.checks["altitude"]
        and chk.checks["obstacle_clearance"]
    ):
        return rounded
    return out


def _collect_corridor_blocks(
    routes: Sequence[Sequence[Point3D]], radius: float
) -> List[Tuple[Point3D, float]]:
    blocks: List[Tuple[Point3D, float]] = []
    for route in routes:
        for frac in (0.2, 0.35, 0.5, 0.65, 0.8):
            blocks.append((sample_polyline(route, frac), radius))
    return blocks


def _to_json_waypoints(waypoints: Sequence[Point3D]) -> List[List[float]]:
    return [[p[0], p[1], p[2]] for p in waypoints]


def _find_separating_wall_ids(scene: Scene, constraints: Constraints) -> List[str]:
    """Return obstacle IDs that provably span an entire navigable cross-section."""
    max_z = min(scene.bounds.max_pt[2], constraints.max_altitude)
    clr = constraints.clearance
    blocking: List[str] = []
    for obs in scene.obstacles:
        spans_x = (
            obs.min_pt[0] - clr <= scene.bounds.min_pt[0] + TOLERANCE
            and obs.max_pt[0] + clr >= scene.bounds.max_pt[0] - TOLERANCE
        )
        spans_y = (
            obs.min_pt[1] - clr <= scene.bounds.min_pt[1] + TOLERANCE
            and obs.max_pt[1] + clr >= scene.bounds.max_pt[1] - TOLERANCE
        )
        spans_z = (
            obs.min_pt[2] - clr <= scene.bounds.min_pt[2] + TOLERANCE
            and obs.max_pt[2] + clr >= max_z - TOLERANCE
        )
        sep_x = (
            spans_y
            and spans_z
            and (
                (constraints.start[0] < obs.min_pt[0] and constraints.goal[0] > obs.max_pt[0])
                or (constraints.goal[0] < obs.min_pt[0] and constraints.start[0] > obs.max_pt[0])
            )
        )
        sep_y = (
            spans_x
            and spans_z
            and (
                (constraints.start[1] < obs.min_pt[1] and constraints.goal[1] > obs.max_pt[1])
                or (constraints.goal[1] < obs.min_pt[1] and constraints.start[1] > obs.max_pt[1])
            )
        )
        sep_z = (
            spans_x
            and spans_y
            and (
                (constraints.start[2] < obs.min_pt[2] and constraints.goal[2] > obs.max_pt[2])
                or (constraints.goal[2] < obs.min_pt[2] and constraints.start[2] > obs.max_pt[2])
            )
        )
        if sep_x or sep_y or sep_z:
            blocking.append(obs.id)
    return blocking


def _minimize_two_segment_on_interval(
    start: Point3D,
    goal: Point3D,
    fixed_axis: int,
    fixed_val: float,
    bound_axis: int,
    bound_val: float,
    free_axis: int,
    free_min: float,
    free_max: float,
) -> float:
    """Minimize dist(start, p) + dist(p, goal) for p on plane with one coordinate clamped."""
    if free_max < free_min - TOLERANCE:
        return float("inf")
    lo = free_min
    hi = max(free_min, free_max)

    def eval_at(t: float) -> float:
        coords = [0.0, 0.0, 0.0]
        coords[fixed_axis] = fixed_val
        coords[bound_axis] = bound_val
        coords[free_axis] = t
        pt: Point3D = (coords[0], coords[1], coords[2])
        return euclidean_distance(start, pt) + euclidean_distance(pt, goal)

    # Golden-section search on convex 1D objective
    phi = (5.0 ** 0.5 - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = eval_at(c), eval_at(d)
    for _ in range(48):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = eval_at(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = eval_at(d)
    return min(fc, fd, eval_at(0.5 * (lo + hi)))


def _obstacle_slab_distance_lower_bound(
    scene: Scene, constraints: Constraints
) -> float:
    """Compute a mathematically proven lower bound on path length around blocking obstacles."""
    max_z = min(scene.bounds.max_pt[2], constraints.max_altitude)
    nav_min = (scene.bounds.min_pt[0], scene.bounds.min_pt[1], scene.bounds.min_pt[2])
    nav_max = (scene.bounds.max_pt[0], scene.bounds.max_pt[1], max_z)
    clr = constraints.clearance
    best_lb = euclidean_distance(constraints.start, constraints.goal)

    for obs in scene.obstacles:
        for ax in (0, 1, 2):
            s_a, g_a = constraints.start[ax], constraints.goal[ax]
            if not (
                (s_a < obs.min_pt[ax] - clr + TOLERANCE and g_a > obs.max_pt[ax] + clr - TOLERANCE)
                or (g_a < obs.min_pt[ax] - clr + TOLERANCE and s_a > obs.max_pt[ax] + clr - TOLERANCE)
            ):
                continue
            mid_val = 0.5 * (obs.min_pt[ax] + obs.max_pt[ax])
            if not (nav_min[ax] - TOLERANCE <= mid_val <= nav_max[ax] + TOLERANCE):
                continue

            other_axes = [i for i in (0, 1, 2) if i != ax]
            u_ax, v_ax = other_axes[0], other_axes[1]

            plane_best = float("inf")
            for b_ax, f_ax in ((u_ax, v_ax), (v_ax, u_ax)):
                low_b = obs.min_pt[b_ax] - clr
                if low_b >= nav_min[b_ax] - TOLERANCE:
                    plane_best = min(
                        plane_best,
                        _minimize_two_segment_on_interval(
                            constraints.start,
                            constraints.goal,
                            ax,
                            mid_val,
                            b_ax,
                            min(low_b, nav_max[b_ax]),
                            f_ax,
                            nav_min[f_ax],
                            nav_max[f_ax],
                        ),
                    )
                high_b = obs.max_pt[b_ax] + clr
                if high_b <= nav_max[b_ax] + TOLERANCE:
                    plane_best = min(
                        plane_best,
                        _minimize_two_segment_on_interval(
                            constraints.start,
                            constraints.goal,
                            ax,
                            mid_val,
                            b_ax,
                            max(high_b, nav_min[b_ax]),
                            f_ax,
                            nav_min[f_ax],
                            nav_max[f_ax],
                        ),
                    )
            if plane_best < float("inf") and plane_best > best_lb:
                best_lb = plane_best
    return best_lb


def _prove_fewer_distinct_routes(
    scene: Scene,
    constraints: Constraints,
    accepted: Sequence[Dict[str, object]],
) -> Optional[str]:
    """Return a proven geometric justification if no additional >=1.5m-distinct route can exist."""
    if not accepted:
        return None

    max_z = min(scene.bounds.max_pt[2], constraints.max_altitude)
    nav_diag = euclidean_distance(
        scene.bounds.min_pt,
        (scene.bounds.max_pt[0], scene.bounds.max_pt[1], max_z),
    )
    if nav_diag < 1.5 - TOLERANCE:
        return (
            f"The navigable 3D bounding box has maximum diameter {round3(nav_diag)} m (< 1.5 m), "
            "proving at most 1 distinct route with >= 1.5 m separation can exist."
        )

    if len(accepted) == 1 and len(accepted[0]["waypoints"]) == 2:  # type: ignore[arg-type]
        straight_d = euclidean_distance(constraints.start, constraints.goal)
        sep_limit = 1.5 - TOLERANCE
        if (constraints.max_distance ** 2) < (straight_d ** 2) + 4.0 * (sep_limit ** 2):
            semi_minor = ((0.5 * constraints.max_distance) ** 2 - (0.5 * straight_d) ** 2) ** 0.5
            return (
                f"Every continuous curve of length <= max_distance ({constraints.max_distance} m) "
                f"between start and goal lies within {round3(semi_minor)} m (< 1.5 m) of the valid "
                "direct line, proving only 1 distinct route exists."
            )

    return None


def plan_routes(
    scene: Scene,
    constraints: Constraints,
    preference: Preference,
    requested_count: int = 3,
    max_attempts: int = MAX_ATTEMPTS,
) -> PlanOutcome:
    """Plan and validate up to 3 distinct 3D routes deterministically.

    One planning attempt = one route-generator call + validation of its candidate.
    """
    budget = max(1, min(MAX_ATTEMPTS, max_attempts))
    target_count = max(1, min(3, requested_count))
    trace: List[dict] = []
    rejected: List[dict] = []
    attempts = 0

    # 1. Validate start and goal (proven infeasibility if invalid)
    start_ok, start_fail = validate_point(constraints.start, scene, constraints)
    goal_ok, goal_fail = validate_point(constraints.goal, scene, constraints)
    trace.append(
        {
            "step": 1,
            "tool": "validate_start_goal",
            "summary": (
                "Start and goal points satisfy bounds, altitude, and obstacle clearance."
                if start_ok and goal_ok
                else f"Invalid endpoint(s): start={start_fail or 'ok'}, goal={goal_fail or 'ok'}"
            ),
        }
    )

    if not start_ok or not goal_ok:
        failed_all = sorted(set(start_fail) | set(goal_fail))
        return PlanOutcome(
            status="infeasible",
            routes=[],
            rejected_routes=[],
            attempts=0,
            shortfall={
                "kind": "proven",
                "code": "START_OR_GOAL_INVALID",
                "reason": f"Start or goal violates constraints ({', '.join(failed_all)}).",
            },
            trace=trace,
        )

    # Proven distance lower bound check before search
    straight_dist = euclidean_distance(constraints.start, constraints.goal)
    if straight_dist > constraints.max_distance + TOLERANCE:
        return PlanOutcome(
            status="infeasible",
            routes=[],
            rejected_routes=[],
            attempts=0,
            shortfall={
                "kind": "proven",
                "code": "DISTANCE_LIMIT",
                "reason": (
                    f"Straight-line lower bound distance is {round3(straight_dist)} m, "
                    f"which exceeds max_distance ({constraints.max_distance} m)."
                ),
            },
            trace=trace,
        )

    proven_wall = _find_separating_wall_ids(scene, constraints)
    if proven_wall:
        trace.append(
            {
                "step": len(trace) + 1,
                "tool": "prove_infeasibility",
                "summary": (
                    f"Proven infeasible: obstacle(s) {', '.join(proven_wall)} span the full "
                    "navigable cross-section between start and goal."
                ),
            }
        )
        return PlanOutcome(
            status="infeasible",
            routes=[],
            rejected_routes=[],
            attempts=0,
            shortfall={
                "kind": "proven",
                "code": "WALL_SEPARATES_START_GOAL",
                "reason": (
                    f"Obstacle {', '.join(proven_wall)} spans the bounded navigable "
                    "cross-section and completely separates start from goal."
                ),
            },
            trace=trace,
        )

    slab_lb = _obstacle_slab_distance_lower_bound(scene, constraints)
    if slab_lb > constraints.max_distance + TOLERANCE:
        return PlanOutcome(
            status="infeasible",
            routes=[],
            rejected_routes=[],
            attempts=0,
            shortfall={
                "kind": "proven",
                "code": "DISTANCE_LIMIT",
                "reason": (
                    f"Proven detour distance lower bound around obstacles is {round3(slab_lb)} m, "
                    f"which exceeds max_distance ({constraints.max_distance} m)."
                ),
            },
            trace=trace,
        )

    # 2. Construct adaptive 3D visibility grid
    grid = _build_adaptive_grid(scene, constraints)
    trace.append(
        {
            "step": len(trace) + 1,
            "tool": "build_3d_visibility_grid",
            "summary": (
                f"Constructed {grid.nx}x{grid.ny}x{grid.nz} ({len(grid.points)} nodes) "
                f"adaptive 3D graph within z <= {min(scene.bounds.max_pt[2], constraints.max_altitude)} m."
            ),
        }
    )

    accepted: List[Dict[str, object]] = []
    seen_keys: set[tuple[Point3D, ...]] = set()

    def record_candidate(
        label: str, raw_wps: Optional[List[Point3D]]
    ) -> Tuple[bool, Optional[object]]:
        """Validate one generator result and return (accepted_flag, raw_or_report)."""
        if raw_wps is None:
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "plan_and_validate_route",
                    "summary": f"Attempt {attempts} ({label}): Generator returned no path.",
                }
            )
            return False, None

        smoothed = (
            raw_wps
            if len(raw_wps) == 2
            else _shortcut_waypoints(raw_wps, scene, constraints, preference)
        )
        report = validate_route(smoothed, scene, constraints, TOLERANCE)
        if not report.valid:
            if len(smoothed) <= MAX_WAYPOINTS:
                rejected.append(
                    {
                        "id": f"X{len(rejected) + 1}",
                        "waypoints": _to_json_waypoints(smoothed),
                        "failed_checks": list(report.failed_checks),
                    }
                )
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "plan_and_validate_route",
                    "summary": (
                        f"Attempt {attempts} ({label}): Rejected "
                        f"({', '.join(report.failed_checks)}, length={report.length_m} m, "
                        f"waypoints={len(smoothed)})."
                    ),
                }
            )
            return False, report

        key = tuple(smoothed)
        if key in seen_keys:
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "plan_and_validate_route",
                    "summary": f"Attempt {attempts} ({label}): Duplicate route geometry; skipped.",
                }
            )
            return False, report
        seen_keys.add(key)

        is_distinct = all(
            are_routes_distinct(
                existing["waypoints"], smoothed, step_m=0.02, min_separation_m=1.5  # type: ignore[arg-type]
            )
            for existing in accepted
        )
        if not is_distinct:
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "plan_and_validate_route",
                    "summary": (
                        f"Attempt {attempts} ({label}): Valid route ({report.length_m} m) is "
                        "< 1.5m separated from an existing route; skipped."
                    ),
                }
            )
            return False, report

        accepted.append(
            {
                "waypoints": smoothed,
                "length_m": report.length_m,
                "min_clearance_m": report.min_clearance_m,
            }
        )
        trace.append(
            {
                "step": len(trace) + 1,
                "tool": "plan_and_validate_route",
                "summary": (
                    f"Attempt {attempts} ({label}): Accepted distinct valid route "
                    f"({report.length_m} m, min_clearance={report.min_clearance_m} m)."
                ),
            }
        )
        return True, report

    # 3. Attempt 1: direct straight-line generator + validation
    attempts += 1
    direct_ok, _ = record_candidate("direct_line", [constraints.start, constraints.goal])
    del direct_ok

    # Check immediate proven single-route geometry before spending search budget unnecessarily
    proven_single_reason = (
        _prove_fewer_distinct_routes(scene, constraints, accepted)
        if len(accepted) < target_count
        else None
    )

    # 4. Attempt 2: primary shortest obstacle-free search + validation (if budget allows)
    proven_wall = _find_separating_wall_ids(scene, constraints)
    if proven_single_reason is None and attempts < budget and len(accepted) < target_count:
        attempts += 1
        shortest_raw = _run_astar(grid, scene, constraints, preference="shortest")
        if shortest_raw is None:
            if proven_wall:
                trace.append(
                    {
                        "step": len(trace) + 1,
                        "tool": "prove_infeasibility",
                        "summary": (
                            f"Proven infeasible: obstacle(s) {', '.join(proven_wall)} span the full "
                            "navigable cross-section between start and goal."
                        ),
                    }
                )
                return PlanOutcome(
                    status="infeasible",
                    routes=[],
                    rejected_routes=rejected,
                    attempts=attempts,
                    shortfall={
                        "kind": "proven",
                        "code": "WALL_SEPARATES_START_GOAL",
                        "reason": (
                            f"Obstacle {', '.join(proven_wall)} spans the bounded navigable "
                            "cross-section and completely separates start from goal."
                        ),
                    },
                    trace=trace,
                )
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "plan_and_validate_route",
                    "summary": f"Attempt {attempts} (shortest_astar): No path found on grid (no single-wall proof).",
                }
            )
        else:
            record_candidate("shortest_astar", shortest_raw)

    # 5. Subsequent attempts (up to budget=12): explore alternative distinct corridors
    mid_x = 0.5 * (constraints.start[0] + constraints.goal[0])
    mid_y = 0.5 * (constraints.start[1] + constraints.goal[1])
    mid_z = 0.5 * (constraints.start[2] + constraints.goal[2])

    probe_configs: List[Tuple[str, Preference, float, Optional[Point3D]]] = [
        ("corridor_block_1_6", preference, 1.65, None),
        ("corridor_block_2_1", preference, 2.1, None),
        ("probe_plus_z", "shortest", 1.65, (mid_x, mid_y, scene.bounds.min_pt[2])),
        ("probe_minus_y", "shortest", 1.65, (mid_x, scene.bounds.max_pt[1], mid_z)),
        ("probe_plus_y", "shortest", 1.65, (mid_x, scene.bounds.min_pt[1], mid_z)),
        ("clearance_variant", "clearance", 1.65, None),
        ("corridor_block_2_8", "shortest", 2.8, None),
        ("corridor_block_3_4", "clearance", 3.4, None),
        ("corridor_block_4_0", "shortest", 4.0, None),
        ("corridor_block_1_55", "shortest", 1.55, None),
    ]

    if proven_single_reason is None:
        for label, probe_pref, block_radius, bias_pt in probe_configs:
            if len(accepted) >= target_count or attempts >= budget:
                break

            attempts += 1
            blocks = _collect_corridor_blocks(
                [c["waypoints"] for c in accepted],  # type: ignore[misc]
                block_radius,
            )
            soft_penalties = [(bias_pt, 5.5, 8.0)] if bias_pt is not None else []
            raw = _run_astar(
                grid,
                scene,
                constraints,
                preference=probe_pref,
                blocked_points=blocks,
                soft_penalties=soft_penalties,
            )
            record_candidate(label, raw)

    # 6. Deterministic ranking with 0.001m tolerance and full tie-breakers
    ranked_candidates = rank_route_candidates(
        accepted, preference=preference, primary_tol_m=0.001
    )

    routes: List[dict] = []
    for idx, cand in enumerate(ranked_candidates[:target_count]):
        routes.append(
            {
                "id": f"R{idx + 1}",
                "rank": idx + 1,
                "waypoints": _to_json_waypoints(cand["waypoints"]),  # type: ignore[arg-type]
                "length_m": cand["length_m"],
                "min_clearance_m": cand["min_clearance_m"],
                "validation": {
                    "status": "valid",
                    "checks": {
                        "obstacle_clearance": True,
                        "bounds": True,
                        "altitude": True,
                        "distance": True,
                    },
                },
            }
        )

    trace.append(
        {
            "step": len(trace) + 1,
            "tool": "rank_routes",
            "summary": (
                f'Ranked {len(routes)} distinct valid route(s) by preference="{preference}"'
                + (
                    f" (top: {routes[0]['id']} at {routes[0]['length_m']} m, clearance {routes[0]['min_clearance_m']} m)."
                    if routes
                    else "."
                )
            ),
        }
    )

    if not routes:
        return PlanOutcome(
            status="not_found",
            routes=[],
            rejected_routes=rejected,
            attempts=attempts,
            shortfall={
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": (
                    f"Exhausted {attempts} planning attempts without finding a valid route "
                    "(infeasibility was not mathematically proven)."
                ),
            },
            trace=trace,
        )

    if len(routes) < target_count:
        if proven_single_reason is not None:
            return PlanOutcome(
                status="partial",
                routes=routes,
                rejected_routes=rejected,
                attempts=attempts,
                shortfall={
                    "kind": "proven",
                    "code": "FEWER_DISTINCT_ROUTES_EXIST",
                    "reason": proven_single_reason,
                },
                trace=trace,
            )
        return PlanOutcome(
            status="partial",
            routes=routes,
            rejected_routes=rejected,
            attempts=attempts,
            shortfall={
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": (
                    f"Found {len(routes)} distinct valid route(s) after exhausting "
                    f"all {attempts} planning attempt(s) in the search budget."
                ),
            },
            trace=trace,
        )

    return PlanOutcome(
        status="ok",
        routes=routes,
        rejected_routes=rejected,
        attempts=attempts,
        shortfall=None,
        trace=trace,
    )
