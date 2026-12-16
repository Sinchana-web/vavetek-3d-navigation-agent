import type {
  CheckName,
  ConstraintsApplied,
  ObstacleBox,
  Point3D,
  SceneDataset,
} from "../types/navigation.js";

const EPS = 1e-9;

export function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

export function pointDistance(a: Point3D, b: Point3D): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const dz = b[2] - a[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function routeLength(waypoints: Point3D[]): number {
  let total = 0;
  for (let i = 0; i < waypoints.length - 1; i++) {
    total += pointDistance(waypoints[i], waypoints[i + 1]);
  }
  return total;
}

export function pointToAabbDistance(p: Point3D, box: ObstacleBox): number {
  let sq = 0;
  for (let i = 0; i < 3; i++) {
    if (p[i] < box.min[i]) {
      const d = box.min[i] - p[i];
      sq += d * d;
    } else if (p[i] > box.max[i]) {
      const d = p[i] - box.max[i];
      sq += d * d;
    }
  }
  return Math.sqrt(sq);
}

/**
 * Computes exact minimum Euclidean distance between a 3D line segment [a, b]
 * and an axis-aligned bounding box [box.min, box.max].
 * Partitions t in [0, 1] at all plane crossings where P_i(t) enters/exits [min_i, max_i],
 * then minimizes the convex quadratic distance on each piece analytically.
 */
export function segmentToAabbDistance(
  a: Point3D,
  b: Point3D,
  box: ObstacleBox
): number {
  const d: Point3D = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const ts = [0, 1];

  for (let i = 0; i < 3; i++) {
    if (Math.abs(d[i]) > EPS) {
      const tMin = (box.min[i] - a[i]) / d[i];
      const tMax = (box.max[i] - a[i]) / d[i];
      if (tMin > 0 && tMin < 1) ts.push(tMin);
      if (tMax > 0 && tMax < 1) ts.push(tMax);
    }
  }

  ts.sort((u, v) => u - v);

  let minSq = Infinity;

  for (let k = 0; k < ts.length - 1; k++) {
    const t0 = ts[k];
    const t1 = ts[k + 1];
    if (t1 - t0 < 1e-12) {
      const p: Point3D = [
        a[0] + t0 * d[0],
        a[1] + t0 * d[1],
        a[2] + t0 * d[2],
      ];
      const dist = pointToAabbDistance(p, box);
      minSq = Math.min(minSq, dist * dist);
      continue;
    }

    const tMid = 0.5 * (t0 + t1);
    // Build quadratic coefficients for sum_i (A_i * t + B_i)^2
    let qa = 0;
    let qb = 0;
    let qc = 0;

    for (let i = 0; i < 3; i++) {
      const midVal = a[i] + tMid * d[i];
      if (midVal < box.min[i]) {
        // (box.min[i] - (a[i] + d[i]*t))^2 = (-d[i]*t + (box.min[i] - a[i]))^2
        const A = -d[i];
        const B = box.min[i] - a[i];
        qa += A * A;
        qb += 2 * A * B;
        qc += B * B;
      } else if (midVal > box.max[i]) {
        // (a[i] + d[i]*t - box.max[i])^2
        const A = d[i];
        const B = a[i] - box.max[i];
        qa += A * A;
        qb += 2 * A * B;
        qc += B * B;
      }
    }

    const evalQuad = (t: number) => Math.max(0, qa * t * t + qb * t + qc);
    minSq = Math.min(minSq, evalQuad(t0), evalQuad(t1));

    if (qa > 1e-14) {
      const tStar = -qb / (2 * qa);
      if (tStar > t0 && tStar < t1) {
        minSq = Math.min(minSq, evalQuad(tStar));
      }
    }
  }

  return Math.sqrt(Math.max(0, minSq));
}

export function pointInBounds(
  p: Point3D,
  bounds: SceneDataset["bounds"]
): boolean {
  for (let i = 0; i < 3; i++) {
    if (p[i] < bounds.min[i] - EPS || p[i] > bounds.max[i] + EPS) {
      return false;
    }
  }
  return true;
}

export function pointWithinAltitude(
  p: Point3D,
  bounds: SceneDataset["bounds"],
  maxAltitude: number
): boolean {
  return p[2] >= bounds.min[2] - EPS && p[2] <= maxAltitude + EPS;
}

export function minDistanceToObstacles(
  waypoints: Point3D[],
  obstacles: ObstacleBox[],
  bounds: SceneDataset["bounds"]
): number {
  if (obstacles.length === 0) {
    // If scene has no obstacles, report minimum clearance to scene walls
    let minWall = Infinity;
    for (const p of waypoints) {
      for (let i = 0; i < 3; i++) {
        minWall = Math.min(
          minWall,
          Math.max(0, p[i] - bounds.min[i]),
          Math.max(0, bounds.max[i] - p[i])
        );
      }
    }
    return minWall === Infinity ? 0 : minWall;
  }

  let minClearance = Infinity;
  for (let s = 0; s < waypoints.length - 1; s++) {
    const a = waypoints[s];
    const b = waypoints[s + 1];
    for (const obs of obstacles) {
      const d = segmentToAabbDistance(a, b, obs);
      if (d < minClearance) {
        minClearance = d;
      }
    }
  }
  return minClearance;
}

export function isSegmentObstacleClear(
  a: Point3D,
  b: Point3D,
  obstacles: ObstacleBox[],
  requiredClearance: number
): boolean {
  for (const obs of obstacles) {
    if (segmentToAabbDistance(a, b, obs) < requiredClearance - 1e-6) {
      return false;
    }
  }
  return true;
}

export function isPointValid(
  p: Point3D,
  scene: SceneDataset,
  constraints: ConstraintsApplied
): { valid: boolean; failed: CheckName[] } {
  const failed: CheckName[] = [];
  if (!pointInBounds(p, scene.bounds)) {
    failed.push("bounds");
  }
  if (!pointWithinAltitude(p, scene.bounds, constraints.max_altitude)) {
    failed.push("altitude");
  }
  for (const obs of scene.obstacles) {
    if (pointToAabbDistance(p, obs) < constraints.clearance - 1e-6) {
      failed.push("obstacle_clearance");
      break;
    }
  }
  return { valid: failed.length === 0, failed };
}

export interface RouteValidationReport {
  valid: boolean;
  length_m: number;
  min_clearance_m: number;
  checks: {
    obstacle_clearance: boolean;
    bounds: boolean;
    altitude: boolean;
    distance: boolean;
  };
  failed_checks: CheckName[];
}

export function validateRouteGeometry(
  waypoints: Point3D[],
  scene: SceneDataset,
  constraints: ConstraintsApplied
): RouteValidationReport {
  const boundsOk = waypoints.every((p) => pointInBounds(p, scene.bounds));
  const altitudeOk = waypoints.every((p) =>
    pointWithinAltitude(p, scene.bounds, constraints.max_altitude)
  );
  const rawLength = routeLength(waypoints);
  const length_m = round3(rawLength);
  const distanceOk = rawLength <= constraints.max_distance + 1e-6;

  const rawClearance = minDistanceToObstacles(
    waypoints,
    scene.obstacles,
    scene.bounds
  );
  const min_clearance_m = round3(rawClearance);
  const clearanceOk =
    scene.obstacles.length === 0 ||
    rawClearance >= constraints.clearance - 1e-6;

  const failed_checks: CheckName[] = [];
  if (!clearanceOk) failed_checks.push("obstacle_clearance");
  if (!boundsOk) failed_checks.push("bounds");
  if (!altitudeOk) failed_checks.push("altitude");
  if (!distanceOk) failed_checks.push("distance");

  return {
    valid: failed_checks.length === 0,
    length_m,
    min_clearance_m,
    checks: {
      obstacle_clearance: clearanceOk,
      bounds: boundsOk,
      altitude: altitudeOk,
      distance: distanceOk,
    },
    failed_checks,
  };
}

/**
 * Samples a polyline at normalized arc-length fraction u in [0, 1].
 */
export function samplePolyline(waypoints: Point3D[], u: number): Point3D {
  if (waypoints.length === 0) return [0, 0, 0];
  if (waypoints.length === 1 || u <= 0) return waypoints[0];
  if (u >= 1) return waypoints[waypoints.length - 1];

  const total = routeLength(waypoints);
  if (total <= EPS) return waypoints[0];
  const target = u * total;
  let acc = 0;

  for (let i = 0; i < waypoints.length - 1; i++) {
    const a = waypoints[i];
    const b = waypoints[i + 1];
    const segLen = pointDistance(a, b);
    if (acc + segLen >= target) {
      const t = segLen > EPS ? (target - acc) / segLen : 0;
      return [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
      ];
    }
    acc += segLen;
  }
  return waypoints[waypoints.length - 1];
}

/**
 * Determines whether two routes are topologically distinct (i.e. separated by at least
 * one obstacle or boundary barrier so one cannot deform directly into the other in free space).
 */
export function areRoutesTopologicallyDistinct(
  routeA: Point3D[],
  routeB: Point3D[],
  obstacles: ObstacleBox[]
): boolean {
  if (obstacles.length === 0) {
    // In completely empty space, measure spatial separation
    const midA = samplePolyline(routeA, 0.5);
    const midB = samplePolyline(routeB, 0.5);
    return pointDistance(midA, midB) > 2.0;
  }

  // Check if any straight bridge between matched arc-length points passes cleanly through
  // the interior of at least one obstacle (shrink slightly by 1e-4 to avoid grazing false positives).
  const samples = 13;
  for (let k = 1; k < samples; k++) {
    const u = k / samples;
    const pA = samplePolyline(routeA, u);
    const pB = samplePolyline(routeB, u);
    for (const obs of obstacles) {
      const shrunk: ObstacleBox = {
        id: obs.id,
        min: [obs.min[0] + 0.02, obs.min[1] + 0.02, obs.min[2] + 0.02],
        max: [obs.max[0] - 0.02, obs.max[1] - 0.02, obs.max[2] - 0.02],
      };
      // Only test if box still has positive volume
      if (
        shrunk.min[0] < shrunk.max[0] &&
        shrunk.min[1] < shrunk.max[1] &&
        shrunk.min[2] < shrunk.max[2]
      ) {
        if (segmentToAabbDistance(pA, pB, shrunk) < 1e-5) {
          return true;
        }
      } else if (segmentToAabbDistance(pA, pB, obs) < 1e-5) {
        return true;
      }
    }
  }
  return false;
}
