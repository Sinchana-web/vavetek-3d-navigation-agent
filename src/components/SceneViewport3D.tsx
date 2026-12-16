import React, { useEffect, useMemo, useRef, useState } from "react";
import { Play, Pause, RotateCcw, Eye } from "lucide-react";
import type {
  ConstraintsApplied,
  ObstacleBox,
  Point3D,
  RejectedRoute,
  SceneDataset,
  ValidatedRoute,
} from "../types/navigation";

interface SceneViewport3DProps {
  scene: SceneDataset;
  constraints?: ConstraintsApplied | null;
  routes: ValidatedRoute[];
  rejectedRoutes?: RejectedRoute[];
  selectedRouteId: string | null;
  onSelectRoute: (id: string) => void;
}

interface Vec2 {
  x: number;
  y: number;
  depth: number;
}

const ROUTE_COLORS = ["#10b981", "#38bdf8", "#f59e0b"];

function sampleAtProgress(waypoints: Point3D[], tTotal: number): Point3D {
  if (waypoints.length === 0) return [0, 0, 0];
  if (waypoints.length === 1) return waypoints[0];
  const segLens: number[] = [];
  let total = 0;
  for (let i = 0; i < waypoints.length - 1; i++) {
    const dx = waypoints[i + 1][0] - waypoints[i][0];
    const dy = waypoints[i + 1][1] - waypoints[i][1];
    const dz = waypoints[i + 1][2] - waypoints[i][2];
    const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    segLens.push(len);
    total += len;
  }
  if (total === 0) return waypoints[0];
  let target = (tTotal % 1) * total;
  for (let i = 0; i < segLens.length; i++) {
    if (target <= segLens[i] || i === segLens.length - 1) {
      const f = segLens[i] > 0 ? target / segLens[i] : 0;
      return [
        waypoints[i][0] + f * (waypoints[i + 1][0] - waypoints[i][0]),
        waypoints[i][1] + f * (waypoints[i + 1][1] - waypoints[i][1]),
        waypoints[i][2] + f * (waypoints[i + 1][2] - waypoints[i][2]),
      ];
    }
    target -= segLens[i];
  }
  return waypoints[waypoints.length - 1];
}

export const SceneViewport3D: React.FC<SceneViewport3DProps> = ({
  scene,
  constraints,
  routes,
  rejectedRoutes = [],
  selectedRouteId,
  onSelectRoute,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState<number>(-0.72);
  const [pitch, setPitch] = useState<number>(0.48);
  const [zoom, setZoom] = useState<number>(1.0);
  const [showClearanceShell, setShowClearanceShell] = useState<boolean>(true);
  const [showRejected, setShowRejected] = useState<boolean>(true);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [droneProgress, setDroneProgress] = useState<number>(0);

  const draggingRef = useRef<{
    active: boolean;
    lastX: number;
    lastY: number;
  }>({ active: false, lastX: 0, lastY: 0 });

  const activeRoute = useMemo(() => {
    if (routes.length === 0) return null;
    return routes.find((r) => r.id === selectedRouteId) ?? routes[0];
  }, [routes, selectedRouteId]);

  useEffect(() => {
    if (!isPlaying || !activeRoute) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setDroneProgress((p) => (p + dt * 0.24) % 1);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, activeRoute]);

  const effectiveMaxAlt = constraints?.max_altitude ?? scene.max_altitude;
  const effectiveClearance = constraints?.clearance ?? scene.clearance;
  const effectiveStart = constraints?.start ?? scene.start;
  const effectiveGoal = constraints?.goal ?? scene.goal;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    // Background radial gradient
    const bg = ctx.createRadialGradient(
      width * 0.5,
      height * 0.45,
      20,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.75
    );
    bg.addColorStop(0, "#0f172a");
    bg.addColorStop(1, "#020617");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);

    const bMin = scene.bounds.min;
    const bMax = scene.bounds.max;
    const cx = (bMin[0] + bMax[0]) / 2;
    const cy = (bMin[1] + bMax[1]) / 2;
    const cz = (bMin[2] + bMax[2]) / 2;
    const maxSpan = Math.max(
      bMax[0] - bMin[0],
      bMax[1] - bMin[1],
      bMax[2] - bMin[2],
      1
    );

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);
    const scale = (Math.min(width, height) * 0.62 * zoom) / maxSpan;
    const camDist = maxSpan * 2.6;

    const project = (pt: Point3D): Vec2 => {
      // Shift to center; map world (x, y, z-up) -> camera (x, y, z)
      const dx = pt[0] - cx;
      const dy = pt[1] - cy;
      const dz = pt[2] - cz;

      // Rotate around Z (yaw)
      const rx = dx * cosY - dy * sinY;
      const ry = dx * sinY + dy * cosY;
      const rz = dz;

      // Tilt by pitch (z-up -> screen-up)
      const camY = ry * cosP - rz * sinP;
      const camZ = ry * sinP + rz * cosP;

      const persp = camDist / Math.max(0.5, camDist + camY);
      return {
        x: width / 2 + rx * scale * persp,
        y: height / 2 - camZ * scale * persp,
        depth: camY,
      };
    };

    const drawLine = (
      a: Point3D,
      b: Point3D,
      color: string,
      lineWidth = 1,
      dash: number[] = []
    ) => {
      const pa = project(a);
      const pb = project(b);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
      ctx.restore();
    };

    // 1. Floor grid at z = bMin[2]
    const zFloor = bMin[2];
    const stepX = Math.max(1, Math.round((bMax[0] - bMin[0]) / 10));
    const stepY = Math.max(1, Math.round((bMax[1] - bMin[1]) / 10));
    for (let x = bMin[0]; x <= bMax[0] + 1e-6; x += stepX) {
      drawLine([x, bMin[1], zFloor], [x, bMax[1], zFloor], "rgba(148,163,184,0.12)", 1);
    }
    for (let y = bMin[1]; y <= bMax[1] + 1e-6; y += stepY) {
      drawLine([bMin[0], y, zFloor], [bMax[0], y, zFloor], "rgba(148,163,184,0.12)", 1);
    }

    // 2. Scene bounding box wireframe
    const corners: Point3D[] = [
      [bMin[0], bMin[1], bMin[2]],
      [bMax[0], bMin[1], bMin[2]],
      [bMax[0], bMax[1], bMin[2]],
      [bMin[0], bMax[1], bMin[2]],
      [bMin[0], bMin[1], bMax[2]],
      [bMax[0], bMin[1], bMax[2]],
      [bMax[0], bMax[1], bMax[2]],
      [bMin[0], bMax[1], bMax[2]],
    ];
    const edges: Array<[number, number]> = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    for (const [i, j] of edges) {
      drawLine(corners[i], corners[j], "rgba(148, 163, 184, 0.3)", 1);
    }

    // Axis labels near origin
    const originP = project([bMin[0], bMin[1], bMin[2]]);
    const xTip = project([bMin[0] + maxSpan * 0.18, bMin[1], bMin[2]]);
    const yTip = project([bMin[0], bMin[1] + maxSpan * 0.18, bMin[2]]);
    const zTip = project([bMin[0], bMin[1], bMin[2] + maxSpan * 0.18]);
    ctx.font = "11px ui-monospace, monospace";
    drawLine([bMin[0], bMin[1], bMin[2]], [bMin[0] + maxSpan * 0.15, bMin[1], bMin[2]], "#f87171", 2);
    ctx.fillStyle = "#f87171";
    ctx.fillText("X", xTip.x, xTip.y);
    drawLine([bMin[0], bMin[1], bMin[2]], [bMin[0], bMin[1] + maxSpan * 0.15, bMin[2]], "#4ade80", 2);
    ctx.fillStyle = "#4ade80";
    ctx.fillText("Y", yTip.x, yTip.y);
    drawLine([bMin[0], bMin[1], bMin[2]], [bMin[0], bMin[1], bMin[2] + maxSpan * 0.15], "#60a5fa", 2);
    ctx.fillStyle = "#60a5fa";
    ctx.fillText("Z", zTip.x, zTip.y);
    void originP;

    // 3. Max Altitude Ceiling Plane (if lower than bounds.max.z)
    if (effectiveMaxAlt < bMax[2] - 1e-6) {
      const zCap = Math.max(bMin[2], effectiveMaxAlt);
      const p0 = project([bMin[0], bMin[1], zCap]);
      const p1 = project([bMax[0], bMin[1], zCap]);
      const p2 = project([bMax[0], bMax[1], zCap]);
      const p3 = project([bMin[0], bMax[1], zCap]);
      ctx.save();
      ctx.fillStyle = "rgba(251, 146, 60, 0.08)";
      ctx.strokeStyle = "rgba(251, 146, 60, 0.65)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.lineTo(p3.x, p3.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fb923c";
      ctx.font = "10px ui-monospace, monospace";
      ctx.fillText(`max_alt=${effectiveMaxAlt}m`, p0.x + 6, p0.y - 6);
      ctx.restore();
    }

    // 4. Obstacles (solid shaded faces + clearance wireframe shell)
    const drawBox = (
      box: ObstacleBox,
      fillColor: string,
      strokeColor: string,
      isWireOnly = false,
      label?: string
    ) => {
      const mn = box.min;
      const mx = box.max;
      const pts: Point3D[] = [
        [mn[0], mn[1], mn[2]], // 0
        [mx[0], mn[1], mn[2]], // 1
        [mx[0], mx[1], mn[2]], // 2
        [mn[0], mx[1], mn[2]], // 3
        [mn[0], mn[1], mx[2]], // 4
        [mx[0], mn[1], mx[2]], // 5
        [mx[0], mx[1], mx[2]], // 6
        [mn[0], mx[1], mx[2]], // 7
      ];
      const proj = pts.map(project);

      if (isWireOnly) {
        ctx.save();
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        for (const [i, j] of edges) {
          ctx.beginPath();
          ctx.moveTo(proj[i].x, proj[i].y);
          ctx.lineTo(proj[j].x, proj[j].y);
          ctx.stroke();
        }
        ctx.restore();
        return;
      }

      const faces: Array<{ idx: number[]; shade: string }> = [
        { idx: [0, 1, 2, 3], shade: fillColor }, // bottom
        { idx: [4, 5, 6, 7], shade: fillColor }, // top
        { idx: [0, 1, 5, 4], shade: fillColor }, // -y
        { idx: [2, 3, 7, 6], shade: fillColor }, // +y
        { idx: [1, 2, 6, 5], shade: fillColor }, // +x
        { idx: [3, 0, 4, 7], shade: fillColor }, // -x
      ];

      // Sort faces back-to-front by average depth
      faces.sort((fa, fb) => {
        const da = fa.idx.reduce((s, k) => s + proj[k].depth, 0) / 4;
        const db = fb.idx.reduce((s, k) => s + proj[k].depth, 0) / 4;
        return db - da;
      });

      for (const f of faces) {
        ctx.save();
        ctx.fillStyle = f.shade;
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(proj[f.idx[0]].x, proj[f.idx[0]].y);
        for (let k = 1; k < 4; k++) {
          ctx.lineTo(proj[f.idx[k]].x, proj[f.idx[k]].y);
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      if (label) {
        const centerP = project([
          (mn[0] + mx[0]) / 2,
          (mn[1] + mx[1]) / 2,
          mx[2] + 0.25,
        ]);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 11px ui-monospace, monospace";
        ctx.fillText(label, centerP.x - 10, centerP.y);
      }
    };

    // Sort obstacles back-to-front
    const sortedObstacles = [...scene.obstacles].sort((a, b) => {
      const ca = project([
        (a.min[0] + a.max[0]) / 2,
        (a.min[1] + a.max[1]) / 2,
        (a.min[2] + a.max[2]) / 2,
      ]);
      const cb = project([
        (b.min[0] + b.max[0]) / 2,
        (b.min[1] + b.max[1]) / 2,
        (b.min[2] + b.max[2]) / 2,
      ]);
      return cb.depth - ca.depth;
    });

    for (const obs of sortedObstacles) {
      if (showClearanceShell && effectiveClearance > 0) {
        drawBox(
          {
            id: `${obs.id}_clr`,
            min: [
              obs.min[0] - effectiveClearance,
              obs.min[1] - effectiveClearance,
              obs.min[2] - effectiveClearance,
            ],
            max: [
              obs.max[0] + effectiveClearance,
              obs.max[1] + effectiveClearance,
              obs.max[2] + effectiveClearance,
            ],
          },
          "transparent",
          "rgba(244, 63, 94, 0.35)",
          true
        );
      }
      drawBox(
        obs,
        "rgba(225, 29, 72, 0.28)",
        "rgba(251, 113, 133, 0.85)",
        false,
        obs.id
      );
    }

    // 5. Rejected routes (dashed rose)
    if (showRejected) {
      for (const rj of rejectedRoutes) {
        for (let i = 0; i < rj.waypoints.length - 1; i++) {
          drawLine(
            rj.waypoints[i],
            rj.waypoints[i + 1],
            "rgba(244, 63, 94, 0.65)",
            1.75,
            [6, 5]
          );
        }
        if (rj.waypoints.length >= 2) {
          const mid = sampleAtProgress(rj.waypoints, 0.5);
          const mp = project(mid);
          ctx.fillStyle = "#fda4af";
          ctx.font = "10px ui-monospace, monospace";
          ctx.fillText(rj.id ?? "X", mp.x + 4, mp.y - 4);
        }
      }
    }

    // 6. Valid routes (R1, R2, R3)
    routes.forEach((route, idx) => {
      const color = ROUTE_COLORS[idx % ROUTE_COLORS.length];
      const isSelected = activeRoute?.id === route.id;
      const lw = isSelected ? 3.5 : 1.8;

      for (let i = 0; i < route.waypoints.length - 1; i++) {
        drawLine(
          route.waypoints[i],
          route.waypoints[i + 1],
          isSelected ? color : `${color}99`,
          lw
        );
      }

      // Draw waypoint dots
      route.waypoints.forEach((wp, wIdx) => {
        if (wIdx === 0 || wIdx === route.waypoints.length - 1) return;
        const p = project(wp);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, isSelected ? 4 : 2.5, 0, Math.PI * 2);
        ctx.fill();
      });

      const labelPos = project(sampleAtProgress(route.waypoints, 0.5));
      ctx.fillStyle = color;
      ctx.font = isSelected ? "bold 11px ui-monospace, monospace" : "10px ui-monospace, monospace";
      ctx.fillText(route.id, labelPos.x + 6, labelPos.y - 6);
    });

    // 7. Start & Goal markers + drop lines to floor
    const drawMarker = (pt: Point3D, color: string, label: string) => {
      drawLine([pt[0], pt[1], zFloor], pt, `${color}66`, 1, [3, 3]);
      const p = project(pt);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#020617";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.fillText(label, p.x + 9, p.y + 4);
    };

    drawMarker(effectiveStart, "#22c55e", "START");
    drawMarker(effectiveGoal, "#a855f7", "GOAL");

    // 8. Animated drone along active route
    if (activeRoute) {
      const pos = sampleAtProgress(activeRoute.waypoints, droneProgress);
      const dp = project(pos);
      ctx.save();
      ctx.fillStyle = "#ffffff";
      ctx.shadowColor = "#38bdf8";
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(dp.x, dp.y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }, [
    scene,
    effectiveMaxAlt,
    effectiveClearance,
    effectiveStart,
    effectiveGoal,
    routes,
    rejectedRoutes,
    activeRoute,
    yaw,
    pitch,
    zoom,
    showClearanceShell,
    showRejected,
    droneProgress,
  ]);

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    draggingRef.current = { active: true, lastX: e.clientX, lastY: e.clientY };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!draggingRef.current.active) return;
    const dx = e.clientX - draggingRef.current.lastX;
    const dy = e.clientY - draggingRef.current.lastY;
    draggingRef.current.lastX = e.clientX;
    draggingRef.current.lastY = e.clientY;
    setYaw((y) => y + dx * 0.01);
    setPitch((p) => Math.max(-1.45, Math.min(1.45, p + dy * 0.01)));
  };

  const handleMouseUp = () => {
    draggingRef.current.active = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    setZoom((z) => Math.max(0.5, Math.min(2.5, z - e.deltaY * 0.001)));
  };

  return (
    <div className="relative flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/70 px-3 py-2 text-xs">
        <div className="flex items-center gap-1.5">
          <Eye className="h-3.5 w-3.5 text-sky-400" />
          <span className="font-medium text-slate-300">Camera:</span>
          <button
            type="button"
            onClick={() => {
              setYaw(-0.72);
              setPitch(0.48);
              setZoom(1.0);
            }}
            className="rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
          >
            3D Iso
          </button>
          <button
            type="button"
            onClick={() => {
              setYaw(0);
              setPitch(1.45);
              setZoom(1.0);
            }}
            className="rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
          >
            Top (XY)
          </button>
          <button
            type="button"
            onClick={() => {
              setYaw(0);
              setPitch(0);
              setZoom(1.0);
            }}
            className="rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
          >
            Side (XZ)
          </button>
          <button
            type="button"
            onClick={() => {
              setYaw(-Math.PI / 2);
              setPitch(0);
              setZoom(1.0);
            }}
            className="rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
          >
            Front (YZ)
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex cursor-pointer items-center gap-1.5 text-slate-300">
            <input
              type="checkbox"
              checked={showClearanceShell}
              onChange={(e) => setShowClearanceShell(e.target.checked)}
              className="accent-rose-500"
            />
            Clearance shell
          </label>
          <label className="flex cursor-pointer items-center gap-1.5 text-slate-300">
            <input
              type="checkbox"
              checked={showRejected}
              onChange={(e) => setShowRejected(e.target.checked)}
              className="accent-rose-500"
            />
            Rejected ({rejectedRoutes.length})
          </label>
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            disabled={!activeRoute}
            className="inline-flex items-center gap-1 rounded bg-sky-600/20 px-2 py-1 font-medium text-sky-300 hover:bg-sky-600/30 disabled:opacity-40"
          >
            {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
            {isPlaying ? "Pause Drone" : "Fly Drone"}
          </button>
          <button
            type="button"
            onClick={() => {
              setYaw(-0.72);
              setPitch(0.48);
              setZoom(1.0);
            }}
            className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-slate-300 hover:bg-slate-700"
            title="Reset camera"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
        </div>
      </div>

      {/* Canvas */}
      <canvas
        ref={canvasRef}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onWheel={handleWheel}
        className="h-[390px] w-full cursor-grab active:cursor-grabbing"
      />

      {/* Route quick-select pills overlay */}
      {routes.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-400">Active Route:</span>
            {routes.map((r, idx) => {
              const selected = activeRoute?.id === r.id;
              const dotColor = ROUTE_COLORS[idx % ROUTE_COLORS.length];
              return (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => onSelectRoute(r.id)}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono transition ${
                    selected
                      ? "border-slate-500 bg-slate-800 text-white"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: dotColor }}
                  />
                  {r.id} ({r.length_m}m / clr {r.min_clearance_m}m)
                </button>
              );
            })}
          </div>
          <span className="text-slate-500">Drag to orbit · Scroll to zoom</span>
        </div>
      )}
    </div>
  );
};
