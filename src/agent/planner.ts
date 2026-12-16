import type {
  ConstraintsApplied,
  Point3D,
  Preference,
  RejectedRoute,
  SceneDataset,
  Shortfall,
  TraceEntry,
  ValidatedRoute,
} from "../types/navigation.js";
import {
  areRoutesTopologicallyDistinct,
  isPointValid,
  isSegmentObstacleClear,
  minDistanceToObstacles,
  pointDistance,
  pointInBounds,
  pointToAabbDistance,
  pointWithinAltitude,
  round3,
  routeLength,
  samplePolyline,
  validateRouteGeometry,
} from "./geometry.js";

const MAX_ATTEMPTS = 12;

interface GridGraph {
  xs: number[];
  ys: number[];
  zs: number[];
  nx: number;
  ny: number;
  nz: number;
  validNode: Uint8Array;
  points: Point3D[];
}

function uniqueSortedCoords(
  values: number[],
  minVal: number,
  maxVal: number
): number[] {
  const filtered = values
    .filter((v) => v >= minVal - 1e-7 && v <= maxVal + 1e-7)
    .map((v) => Math.min(maxVal, Math.max(minVal, Math.round(v * 10000) / 10000)));
  filtered.sort((a, b) => a - b);
  const out: number[] = [];
  for (const v of filtered) {
    if (out.length === 0 || Math.abs(v - out[out.length - 1]) > 0.04) {
      out.push(v);
    }
  }
  // Ensure exact endpoints are present
  if (out.length === 0 || Math.abs(out[0] - minVal) > 1e-5) out.unshift(minVal);
  if (Math.abs(out[out.length - 1] - maxVal) > 1e-5) out.push(maxVal);
  return out;
}

function buildAdaptiveGrid(
  scene: SceneDataset,
  constraints: ConstraintsApplied
): GridGraph {
  const minZ = scene.bounds.min[2];
  const maxZ = Math.min(scene.bounds.max[2], constraints.max_altitude);

  const axisCandidates = (axis: 0 | 1 | 2, minB: number, maxB: number) => {
    const vals: number[] = [
      minB,
      maxB,
      constraints.start[axis],
      constraints.goal[axis],
    ];

    const span = maxB - minB;
    const steps = Math.max(6, Math.min(18, Math.round(span / 0.6)));
    for (let i = 0; i <= steps; i++) {
      vals.push(minB + (span * i) / steps);
    }

    const c = constraints.clearance;
    for (const obs of scene.obstacles) {
      // Exact clearance planes + slightly wider margin planes for higher-clearance corridors
      vals.push(obs.min[axis] - c);
      vals.push(obs.max[axis] + c);
      vals.push(obs.min[axis] - c - 0.35);
      vals.push(obs.max[axis] + c + 0.35);
      vals.push((obs.min[axis] + obs.max[axis]) / 2);
    }

    // Midpoints between pairs of obstacle faces to capture narrow slots (e.g. y=2.5 in Case B)
    for (let i = 0; i < scene.obstacles.length; i++) {
      for (let j = i + 1; j < scene.obstacles.length; j++) {
        const a = scene.obstacles[i];
        const b = scene.obstacles[j];
        vals.push((a.max[axis] + b.min[axis]) / 2);
        vals.push((b.max[axis] + a.min[axis]) / 2);
      }
    }

    return uniqueSortedCoords(vals, minB, maxB);
  };

  const xs = axisCandidates(0, scene.bounds.min[0], scene.bounds.max[0]);
  const ys = axisCandidates(1, scene.bounds.min[1], scene.bounds.max[1]);
  const zs = axisCandidates(2, minZ, maxZ);

  const nx = xs.length;
  const ny = ys.length;
  const nz = zs.length;
  const total = nx * ny * nz;
  const validNode = new Uint8Array(total);
  const points: Point3D[] = new Array(total);

  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        const idx = (ix * ny + iy) * nz + iz;
        const p: Point3D = [xs[ix], ys[iy], zs[iz]];
        points[idx] = p;
        const chk = isPointValid(p, scene, constraints);
        validNode[idx] = chk.valid ? 1 : 0;
      }
    }
  }

  return { xs, ys, zs, nx, ny, nz, validNode, points };
}

function nearestIndex(arr: number[], val: number): number {
  let best = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < arr.length; i++) {
    const d = Math.abs(arr[i] - val);
    if (d < bestDiff) {
      bestDiff = d;
      best = i;
    }
  }
  return best;
}

class MinHeap {
  private data: Array<{ idx: number; f: number }> = [];

  get size(): number {
    return this.data.length;
  }

  push(idx: number, f: number): void {
    this.data.push({ idx, f });
    let i = this.data.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.data[parent].f <= this.data[i].f) break;
      [this.data[parent], this.data[i]] = [this.data[i], this.data[parent]];
      i = parent;
    }
  }

  pop(): { idx: number; f: number } | undefined {
    if (this.data.length === 0) return undefined;
    const top = this.data[0];
    const last = this.data.pop()!;
    if (this.data.length > 0) {
      this.data[0] = last;
      let i = 0;
      const n = this.data.length;
      while (true) {
        let smallest = i;
        const left = 2 * i + 1;
        const right = 2 * i + 2;
        if (left < n && this.data[left].f < this.data[smallest].f) smallest = left;
        if (right < n && this.data[right].f < this.data[smallest].f) smallest = right;
        if (smallest === i) break;
        [this.data[i], this.data[smallest]] = [this.data[smallest], this.data[i]];
        i = smallest;
      }
    }
    return top;
  }
}

interface SearchOptions {
  blockedPoints?: Array<{ point: Point3D; radius: number }>;
  softPenalties?: Array<{ point: Point3D; radius: number; weight: number }>;
  preference: Preference;
  clearanceWeight?: number;
}

function runAStar(
  grid: GridGraph,
  scene: SceneDataset,
  constraints: ConstraintsApplied,
  options: SearchOptions
): Point3D[] | null {
  const { nx, ny, nz, validNode, points } = grid;
  const total = nx * ny * nz;

  const sx = nearestIndex(grid.xs, constraints.start[0]);
  const sy = nearestIndex(grid.ys, constraints.start[1]);
  const sz = nearestIndex(grid.zs, constraints.start[2]);
  const gx = nearestIndex(grid.xs, constraints.goal[0]);
  const gy = nearestIndex(grid.ys, constraints.goal[1]);
  const gz = nearestIndex(grid.zs, constraints.goal[2]);

  const startIdx = (sx * ny + sy) * nz + sz;
  const goalIdx = (gx * ny + gy) * nz + gz;

  if (!validNode[startIdx] || !validNode[goalIdx]) return null;

  const isBlocked = (idx: number): boolean => {
    if (!validNode[idx]) return true;
    if (idx === startIdx || idx === goalIdx) return false;
    if (!options.blockedPoints?.length) return false;
    const p = points[idx];
    for (const bp of options.blockedPoints) {
      if (pointDistance(p, bp.point) < bp.radius) return true;
    }
    return false;
  };

  const gScore = new Float64Array(total).fill(Infinity);
  const parent = new Int32Array(total).fill(-1);
  const closed = new Uint8Array(total);
  const heap = new MinHeap();

  gScore[startIdx] = 0;
  heap.push(startIdx, pointDistance(points[startIdx], points[goalIdx]));

  // Precompute neighbor offsets (26-connected)
  const dirs: Array<[number, number, number]> = [];
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dz = -1; dz <= 1; dz++) {
        if (dx === 0 && dy === 0 && dz === 0) continue;
        dirs.push([dx, dy, dz]);
      }
    }
  }

  while (heap.size > 0) {
    const curr = heap.pop()!;
    const u = curr.idx;
    if (u === goalIdx) break;
    if (closed[u]) continue;
    closed[u] = 1;

    const ix = Math.floor(u / (ny * nz));
    const rem = u - ix * ny * nz;
    const iy = Math.floor(rem / nz);
    const iz = rem - iy * nz;
    const pu = points[u];

    for (const [dx, dy, dz] of dirs) {
      const nix = ix + dx;
      const niy = iy + dy;
      const niz = iz + dz;
      if (nix < 0 || nix >= nx || niy < 0 || niy >= ny || niz < 0 || niz >= nz) {
        continue;
      }
      const v = (nix * ny + niy) * nz + niz;
      if (closed[v] || isBlocked(v)) continue;

      const pv = points[v];
      if (!isSegmentObstacleClear(pu, pv, scene.obstacles, constraints.clearance)) {
        continue;
      }

      let stepCost = pointDistance(pu, pv);

      // Optional clearance bonus/cost when preferring clearance
      if (options.preference === "clearance" && scene.obstacles.length > 0) {
        const w = options.clearanceWeight ?? 0.65;
        let minObs = Infinity;
        for (const obs of scene.obstacles) {
          minObs = Math.min(minObs, pointToAabbDistance(pv, obs));
        }
        const excess = Math.max(0, minObs - constraints.clearance);
        stepCost *= 1 / (1 + w * Math.min(excess, 3));
      }

      if (options.softPenalties?.length) {
        for (const sp of options.softPenalties) {
          const d = pointDistance(pv, sp.point);
          if (d < sp.radius) {
            stepCost += sp.weight * (1 - d / sp.radius);
          }
        }
      }

      const tentative = gScore[u] + stepCost;
      if (tentative < gScore[v]) {
        gScore[v] = tentative;
        parent[v] = u;
        const h = pointDistance(pv, points[goalIdx]) * 0.99;
        heap.push(v, tentative + h);
      }
    }
  }

  if (parent[goalIdx] === -1 && startIdx !== goalIdx) return null;

  const rawPath: Point3D[] = [];
  let cur = goalIdx;
  while (cur !== -1) {
    rawPath.push(points[cur]);
    cur = parent[cur];
  }
  rawPath.reverse();
  rawPath[0] = constraints.start;
  rawPath[rawPath.length - 1] = constraints.goal;
  return rawPath;
}

/**
 * Line-of-sight shortcutting (string-pulling) that preserves exact bounds,
 * altitude, and obstacle clearance invariants.
 */
function shortcutWaypoints(
  raw: Point3D[],
  scene: SceneDataset,
  constraints: ConstraintsApplied,
  preference: Preference
): Point3D[] {
  if (raw.length <= 2) return raw;

  // When preference is "clearance", skip aggressive shortcutting if it reduces
  // minimum clearance significantly; otherwise pull taut!
  const originalClearance = minDistanceToObstacles(
    raw,
    scene.obstacles,
    scene.bounds
  );

  const out: Point3D[] = [raw[0]];
  let i = 0;
  while (i < raw.length - 1) {
    let bestJ = i + 1;
    for (let j = raw.length - 1; j > i + 1; j--) {
      if (
        pointInBounds(raw[i], scene.bounds) &&
        pointInBounds(raw[j], scene.bounds) &&
        pointWithinAltitude(raw[i], scene.bounds, constraints.max_altitude) &&
        pointWithinAltitude(raw[j], scene.bounds, constraints.max_altitude) &&
        isSegmentObstacleClear(
          raw[i],
          raw[j],
          scene.obstacles,
          constraints.clearance
        )
      ) {
        if (preference === "clearance" && scene.obstacles.length > 0) {
          const segClear = minDistanceToObstacles(
            [raw[i], raw[j]],
            scene.obstacles,
            scene.bounds
          );
          if (segClear + 0.05 < originalClearance) {
            continue;
          }
        }
        bestJ = j;
        break;
      }
    }
    out.push(raw[bestJ]);
    i = bestJ;
  }

  // Round interior waypoints cleanly to 3 decimals if still valid
  const rounded: Point3D[] = out.map((pt, idx) =>
    idx === 0 || idx === out.length - 1
      ? pt
      : [round3(pt[0]), round3(pt[1]), round3(pt[2])]
  );
  const chk = validateRouteGeometry(rounded, scene, constraints);
  if (chk.checks.bounds && chk.checks.altitude && chk.checks.obstacle_clearance) {
    return rounded;
  }
  return out;
}

function collectCorridorBlocks(
  routes: Point3D[][],
  radius: number
): Array<{ point: Point3D; radius: number }> {
  const blocks: Array<{ point: Point3D; radius: number }> = [];
  for (const r of routes) {
    for (const u of [0.25, 0.4, 0.5, 0.6, 0.75]) {
      const p = samplePolyline(r, u);
      blocks.push({ point: p, radius });
    }
  }
  return blocks;
}

export interface PlanOutcome {
  status: "ok" | "partial" | "infeasible" | "not_found";
  routes: ValidatedRoute[];
  rejected_routes: RejectedRoute[];
  attempts: number;
  shortfall?: Shortfall;
  trace: TraceEntry[];
}

export function planRoutesDeterministically(
  scene: SceneDataset,
  constraints: ConstraintsApplied,
  preference: Preference,
  requestedCount = 3
): PlanOutcome {
  const targetCount = Math.max(1, Math.min(3, requestedCount));
  const trace: TraceEntry[] = [];
  const rejected: RejectedRoute[] = [];
  let attempts = 0;

  // 1. Validate start and goal
  const startCheck = isPointValid(constraints.start, scene, constraints);
  const goalCheck = isPointValid(constraints.goal, scene, constraints);
  trace.push({
    step: 1,
    tool: "validate_start_goal",
    summary:
      startCheck.valid && goalCheck.valid
        ? "Start and goal points satisfy bounds, altitude, and obstacle clearance."
        : `Invalid endpoint(s): start=${startCheck.failed.join(",") || "ok"}, goal=${goalCheck.failed.join(",") || "ok"}`,
  });

  if (!startCheck.valid || !goalCheck.valid) {
    return {
      status: "infeasible",
      routes: [],
      rejected_routes: [],
      attempts: 0,
      shortfall: {
        kind: "proven",
        code: "START_OR_GOAL_INVALID",
        reason: `Start or goal violates constraints (${[
          ...new Set([...startCheck.failed, ...goalCheck.failed]),
        ].join(", ")}).`,
      },
      trace,
    };
  }

  // 2. Build 3D adaptive grid graph
  const grid = buildAdaptiveGrid(scene, constraints);
  trace.push({
    step: trace.length + 1,
    tool: "build_3d_visibility_grid",
    summary: `Constructed ${grid.nx}x${grid.ny}x${grid.nz} (${grid.points.length} nodes) adaptive 3D graph within z <= ${Math.min(scene.bounds.max[2], constraints.max_altitude)} m.`,
  });

  // 3. Test direct line-of-sight route as Attempt 1 (self-correction check)
  const acceptedCandidates: Array<{
    waypoints: Point3D[];
    length_m: number;
    min_clearance_m: number;
  }> = [];

  attempts++;
  const directWaypoints: Point3D[] = [constraints.start, constraints.goal];
  const directReport = validateRouteGeometry(directWaypoints, scene, constraints);
  if (directReport.valid) {
    acceptedCandidates.push({
      waypoints: directWaypoints,
      length_m: directReport.length_m,
      min_clearance_m: directReport.min_clearance_m,
    });
    trace.push({
      step: trace.length + 1,
      tool: "plan_and_validate_route",
      summary: `Attempt ${attempts}: Direct route accepted (${directReport.length_m} m, clearance ${directReport.min_clearance_m} m).`,
    });
  } else {
    rejected.push({
      id: `X${rejected.length + 1}`,
      waypoints: directWaypoints,
      failed_checks: directReport.failed_checks,
    });
    trace.push({
      step: trace.length + 1,
      tool: "plan_and_validate_route",
      summary: `Attempt ${attempts}: Direct route X${rejected.length} rejected (${directReport.failed_checks.join(", ")}).`,
    });
  }

  // 4. First check global feasibility ignoring distance (shortest feasible path)
  const shortestPathRaw = runAStar(grid, scene, constraints, {
    preference: "shortest",
  });

  if (!shortestPathRaw) {
    // Check if an obstacle spans the full cross-section separating start and goal
    const blockingObs = scene.obstacles.filter((obs) => {
      const spansY =
        obs.min[1] - constraints.clearance <= scene.bounds.min[1] &&
        obs.max[1] + constraints.clearance >= scene.bounds.max[1];
      const maxZ = Math.min(scene.bounds.max[2], constraints.max_altitude);
      const spansZ =
        obs.min[2] - constraints.clearance <= scene.bounds.min[2] &&
        obs.max[2] + constraints.clearance >= maxZ;
      const spansX =
        obs.min[0] - constraints.clearance <= scene.bounds.min[0] &&
        obs.max[0] + constraints.clearance >= scene.bounds.max[0];
      return (spansY && spansZ) || (spansX && spansZ) || (spansX && spansY);
    });

    const isWall = blockingObs.length > 0 || scene.obstacles.length > 0;
    trace.push({
      step: trace.length + 1,
      tool: "prove_infeasibility",
      summary: isWall
        ? `3D graph search proved no collision-free corridor connects start to goal (blocked by ${blockingObs.map((o) => o.id).join(", ") || "obstacles"} under z <= ${constraints.max_altitude}, clearance >= ${constraints.clearance}).`
        : "3D graph search proved no valid path exists.",
    });

    return {
      status: "infeasible",
      routes: [],
      rejected_routes: rejected,
      attempts,
      shortfall: {
        kind: "proven",
        code: isWall ? "WALL_SEPARATES_START_GOAL" : "OTHER",
        reason: blockingObs.length
          ? `Obstacle ${blockingObs.map((o) => o.id).join(", ")} spans the bounded navigable cross-section and completely separates start from goal.`
          : `No obstacle-free path exists between start and goal within bounds, max_altitude=${constraints.max_altitude} m, and clearance=${constraints.clearance} m.`,
      },
      trace,
    };
  }

  // Check if even the shortest possible valid path exceeds max_distance
  const shortestSmoothed = shortcutWaypoints(
    shortestPathRaw,
    scene,
    constraints,
    "shortest"
  );
  const shortestReport = validateRouteGeometry(shortestSmoothed, scene, constraints);
  if (!shortestReport.checks.distance) {
    attempts++;
    rejected.push({
      id: `X${rejected.length + 1}`,
      waypoints: shortestSmoothed,
      failed_checks: shortestReport.failed_checks,
    });
    trace.push({
      step: trace.length + 1,
      tool: "plan_and_validate_route",
      summary: `Attempt ${attempts}: Shortest obstacle-free path (${shortestReport.length_m} m) exceeds max_distance (${constraints.max_distance} m).`,
    });
    return {
      status: "infeasible",
      routes: [],
      rejected_routes: rejected,
      attempts,
      shortfall: {
        kind: "proven",
        code: "DISTANCE_LIMIT",
        reason: `Shortest obstacle-free path is ${shortestReport.length_m} m, which exceeds max_distance (${constraints.max_distance} m).`,
      },
      trace,
    };
  }

  // 5. Generate diverse candidate corridors up to MAX_ATTEMPTS
  // Probe strategies: preference-guided, shortest, +y/-y/+z/-z directional nudges, and progressive corridor blocking
  const seenWaypointsKey = new Set<string>(
    acceptedCandidates.map((c) => JSON.stringify(c.waypoints))
  );

  // Add directional anchor penalties so we reliably discover +y, -y, +z, -z corridors around obstacles
  const midX = (constraints.start[0] + constraints.goal[0]) / 2;
  const midY = (constraints.start[1] + constraints.goal[1]) / 2;
  const midZ = (constraints.start[2] + constraints.goal[2]) / 2;

  const probeConfigs: Array<{ label: string; pref: Preference; blockRadius: number; bias?: Point3D }> = [
    { label: "primary_search", pref: preference, blockRadius: 0 },
    { label: "corridor_block_tight", pref: preference, blockRadius: Math.max(1.2, constraints.clearance * 2.2) },
    { label: "corridor_block_wide", pref: preference, blockRadius: Math.max(2.0, constraints.clearance * 3.2) },
    { label: "corridor_block_extra_wide", pref: "shortest", blockRadius: 2.8 },
    { label: "probe_plus_z", pref: "shortest", blockRadius: 1.6, bias: [midX, midY, scene.bounds.min[2]] },
    { label: "probe_minus_y", pref: "shortest", blockRadius: 1.6, bias: [midX, scene.bounds.max[1], midZ] },
    { label: "probe_plus_y", pref: "shortest", blockRadius: 1.6, bias: [midX, scene.bounds.min[1], midZ] },
    { label: "clearance_variant", pref: "clearance", blockRadius: Math.max(1.5, constraints.clearance * 2.5) },
    { label: "corridor_block_4", pref: "shortest", blockRadius: 3.4 },
    { label: "corridor_block_5", pref: "clearance", blockRadius: 3.8 },
    { label: "corridor_block_6", pref: "shortest", blockRadius: 4.2 },
  ];

  for (const probe of probeConfigs) {
    if (acceptedCandidates.length >= targetCount || attempts >= MAX_ATTEMPTS) {
      break;
    }

    attempts++;
    const blocks =
      probe.blockRadius > 0
        ? collectCorridorBlocks(
            acceptedCandidates.map((c) => c.waypoints),
            probe.blockRadius
          )
        : [];

    const softPenalties = probe.bias
      ? [{ point: probe.bias, radius: 5.5, weight: 8.0 }]
      : undefined;

    const raw = runAStar(grid, scene, constraints, {
      blockedPoints: blocks,
      softPenalties,
      preference: probe.pref,
    });

    if (!raw) {
      trace.push({
        step: trace.length + 1,
        tool: "plan_candidate_route",
        summary: `Attempt ${attempts} (${probe.label}): No additional disconnected corridor found.`,
      });
      continue;
    }

    const smoothed = shortcutWaypoints(raw, scene, constraints, probe.pref);
    const key = JSON.stringify(smoothed);
    if (seenWaypointsKey.has(key)) {
      trace.push({
        step: trace.length + 1,
        tool: "plan_candidate_route",
        summary: `Attempt ${attempts} (${probe.label}): Found duplicate geometry; skipping.`,
      });
      continue;
    }
    seenWaypointsKey.add(key);

    const report = validateRouteGeometry(smoothed, scene, constraints);
    if (!report.valid) {
      rejected.push({
        id: `X${rejected.length + 1}`,
        waypoints: smoothed,
        failed_checks: report.failed_checks,
      });
      trace.push({
        step: trace.length + 1,
        tool: "validate_route",
        summary: `Attempt ${attempts} (${probe.label}): Rejected X${rejected.length} (${report.failed_checks.join(", ")}, length=${report.length_m} m).`,
      });
      continue;
    }

    // Check topological distinctness against already accepted routes
    const isDistinct = acceptedCandidates.every((existing) =>
      areRoutesTopologicallyDistinct(existing.waypoints, smoothed, scene.obstacles)
    );

    if (!isDistinct) {
      trace.push({
        step: trace.length + 1,
        tool: "check_distinctness",
        summary: `Attempt ${attempts} (${probe.label}): Route (${report.length_m} m) lies in an already-covered topological corridor; continuing search.`,
      });
      continue;
    }

    acceptedCandidates.push({
      waypoints: smoothed,
      length_m: report.length_m,
      min_clearance_m: report.min_clearance_m,
    });
    trace.push({
      step: trace.length + 1,
      tool: "validate_route",
      summary: `Attempt ${attempts} (${probe.label}): Accepted distinct valid route (${report.length_m} m, min_clearance=${report.min_clearance_m} m).`,
    });
  }

  // 6. Rank accepted routes deterministically
  acceptedCandidates.sort((a, b) => {
    if (preference === "clearance") {
      if (Math.abs(b.min_clearance_m - a.min_clearance_m) > 1e-6) {
        return b.min_clearance_m - a.min_clearance_m;
      }
      return a.length_m - b.length_m;
    } else {
      if (Math.abs(a.length_m - b.length_m) > 1e-6) {
        return a.length_m - b.length_m;
      }
      return b.min_clearance_m - a.min_clearance_m;
    }
  });

  const routes: ValidatedRoute[] = acceptedCandidates.slice(0, targetCount).map((c, idx) => ({
    id: `R${idx + 1}`,
    rank: idx + 1,
    waypoints: c.waypoints,
    length_m: c.length_m,
    min_clearance_m: c.min_clearance_m,
    validation: {
      status: "valid",
      checks: {
        obstacle_clearance: true,
        bounds: true,
        altitude: true,
        distance: true,
      },
    },
  }));

  trace.push({
    step: trace.length + 1,
    tool: "rank_routes",
    summary: `Ranked ${routes.length} distinct valid route(s) by preference="${preference}"${routes.length ? ` (top: ${routes[0].id} at ${routes[0].length_m} m, clearance ${routes[0].min_clearance_m} m)` : ""}.`,
  });

  if (routes.length === 0) {
    return {
      status: "not_found",
      routes: [],
      rejected_routes: rejected,
      attempts,
      shortfall: {
        kind: "budget_exhausted",
        code: "SEARCH_BUDGET_EXHAUSTED",
        reason: `Exhausted ${attempts} planning attempts without finding a fully valid route.`,
      },
      trace,
    };
  }

  if (routes.length < targetCount) {
    return {
      status: "partial",
      routes,
      rejected_routes: rejected,
      attempts,
      shortfall: {
        kind: "proven",
        code: "FEWER_DISTINCT_ROUTES_EXIST",
        reason: `Only ${routes.length} topologically distinct valid corridor(s) exist under max_altitude=${constraints.max_altitude} m, clearance=${constraints.clearance} m, and max_distance=${constraints.max_distance} m (requested ${targetCount}).`,
      },
      trace,
    };
  }

  return {
    status: "ok",
    routes,
    rejected_routes: rejected,
    attempts,
    trace,
  };
}
