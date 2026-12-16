import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Play,
  Copy,
  Download,
  Terminal,
  Box,
  Compass,
  ShieldCheck,
  FileCode2,
} from "lucide-react";
import { SceneViewport3D } from "./components/SceneViewport3D";
import type {
  NavigationResult,
  SceneDataset,
} from "./types/navigation";

interface LoadedSceneEntry {
  filename: string;
  data: SceneDataset;
}

const PRESET_PROMPTS = [
  "Find three routes and recommend the shortest.",
  "Prioritize maximum obstacle clearance over shortest distance.",
  "Raise max altitude to 7 and find 3 routes.",
  "Set clearance to 0.8 and recommend the shortest route.",
  "Set max distance to 11.5 and find routes.",
];

export default function App() {
  const [datasets, setDatasets] = useState<LoadedSceneEntry[]>([]);
  const [sampleResultA, setSampleResultA] = useState<NavigationResult | null>(null);
  const [selectedFilename, setSelectedFilename] = useState<string>("case_a.json");
  const [sceneText, setSceneText] = useState<string>("");
  const [sceneParseError, setSceneParseError] = useState<string | null>(null);
  const [requestText, setRequestText] = useState<string>(
    "Find three routes and recommend the shortest."
  );
  const [mode, setMode] = useState<"auto" | "deterministic" | "gemini">("auto");
  const [geminiConfigured, setGeminiConfigured] = useState<boolean>(false);

  const [result, setResult] = useState<NavigationResult | null>(null);
  const [selectedRouteId, setSelectedRouteId] = useState<string | null>(null);
  const [isPlanning, setIsPlanning] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<"routes" | "trace" | "json" | "sample">("routes");
  const [copied, setCopied] = useState<boolean>(false);

  const parsedScene: SceneDataset | null = useMemo(() => {
    try {
      const obj = JSON.parse(sceneText) as SceneDataset;
      if (obj && obj.bounds && obj.start && obj.goal && Array.isArray(obj.obstacles)) {
        return obj;
      }
      return null;
    } catch {
      return null;
    }
  }, [sceneText]);

  const runPlan = useCallback(
    async (sceneObj: unknown, req: string, runMode: "auto" | "deterministic" | "gemini") => {
      setIsPlanning(true);
      try {
        const res = await fetch("/api/plan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scene: sceneObj, request: req, mode: runMode }),
        });
        const data = (await res.json()) as NavigationResult;
        setResult(data);
        setSelectedRouteId(data.recommended_route_id ?? data.routes[0]?.id ?? null);
      } catch (err) {
        console.error("Failed to run navigation agent:", err);
      } finally {
        setIsPlanning(false);
      }
    },
    []
  );

  useEffect(() => {
    let cancelled = false;
    fetch("/api/datasets")
      .then((r) => r.json())
      .then(
        (payload: {
          scenes: LoadedSceneEntry[];
          sampleResultCaseA: NavigationResult;
          geminiConfigured: boolean;
        }) => {
          if (cancelled) return;
          setDatasets(payload.scenes || []);
          setSampleResultA(payload.sampleResultCaseA ?? null);
          setGeminiConfigured(Boolean(payload.geminiConfigured));
          const initial =
            payload.scenes?.find((s) => s.filename === "case_a.json") ?? payload.scenes?.[0];
          if (initial) {
            setSelectedFilename(initial.filename);
            setSceneText(JSON.stringify(initial.data, null, 2));
            void runPlan(
              initial.data,
              "Find three routes and recommend the shortest.",
              "auto"
            );
          }
        }
      )
      .catch((err) => console.error("Failed to load datasets:", err));
    return () => {
      cancelled = true;
    };
  }, [runPlan]);

  const handleSelectDataset = (entry: LoadedSceneEntry) => {
    setSelectedFilename(entry.filename);
    setSceneText(JSON.stringify(entry.data, null, 2));
    setSceneParseError(null);
    void runPlan(entry.data, requestText, mode);
  };

  const handleRunAgent = () => {
    try {
      const obj = JSON.parse(sceneText);
      setSceneParseError(null);
      void runPlan(obj, requestText, mode);
    } catch (err) {
      setSceneParseError(err instanceof Error ? err.message : "Invalid JSON");
      void runPlan(sceneText, requestText, mode);
    }
  };

  const strictSchemaJson = useMemo(() => {
    if (!result) return "";
    const { schema_valid: _sv, interpreter_mode: _im, ...rest } = result;
    return JSON.stringify(rest, null, 2);
  }, [result]);

  const handleCopyJson = () => {
    if (!strictSchemaJson) return;
    navigator.clipboard.writeText(strictSchemaJson);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const handleDownloadJson = () => {
    if (!strictSchemaJson || !result) return;
    const blob = new Blob([strictSchemaJson], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `result_${result.scene_id.toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const statusStyle = (status?: string) => {
    switch (status) {
      case "ok":
        return "border-emerald-500/40 bg-emerald-500/10 text-emerald-300";
      case "partial":
        return "border-amber-500/40 bg-amber-500/10 text-amber-300";
      case "infeasible":
      case "not_found":
        return "border-rose-500/40 bg-rose-500/10 text-rose-300";
      default:
        return "border-red-500/40 bg-red-500/10 text-red-300";
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400 ring-1 ring-sky-500/30">
              <Compass className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">
                VAVETEK 3D Navigation Agent
              </h1>
              <p className="text-xs text-slate-400">
                Bounded 3D route planning, exact AABB geometry validation & schema-verified ranking
              </p>
            </div>
          </div>

          {/* Dataset Selector */}
          <div className="flex flex-wrap items-center gap-2">
            {datasets.map((entry) => {
              const active = selectedFilename === entry.filename;
              return (
                <button
                  key={entry.filename}
                  type="button"
                  onClick={() => handleSelectDataset(entry)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "border-sky-500 bg-sky-500/15 text-sky-300"
                      : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600 hover:text-white"
                  }`}
                >
                  Scene {entry.data.id} ({entry.filename})
                </button>
              );
            })}
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-5 px-4 py-5 lg:grid-cols-12">
        {/* Left Sidebar: Prompt + Scene Editor */}
        <section className="flex flex-col gap-4 lg:col-span-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-2 flex items-center justify-between">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Navigation Request
              </label>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as "auto" | "deterministic" | "gemini")}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200"
              >
                <option value="auto">
                  Auto ({geminiConfigured ? "Gemini + Tools" : "Deterministic Parser"})
                </option>
                <option value="deterministic">Deterministic Parser</option>
                {geminiConfigured && <option value="gemini">Gemini 4 Hydrogen + Tools</option>}
              </select>
            </div>

            <textarea
              rows={3}
              value={requestText}
              onChange={(e) => setRequestText(e.target.value)}
              placeholder="e.g., Find three routes and recommend the shortest."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />

            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {PRESET_PROMPTS.map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => {
                    setRequestText(p);
                    if (parsedScene) void runPlan(parsedScene, p, mode);
                  }}
                  className="rounded border border-slate-800 bg-slate-950 px-2 py-1 text-left text-[11px] text-slate-400 transition hover:border-slate-700 hover:text-slate-200"
                >
                  {p}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleRunAgent}
              disabled={isPlanning}
              className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-sky-500 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {isPlanning ? "Planning & Validating..." : "Plan & Validate Routes"}
            </button>
          </div>

          {/* Constraints Summary + Live Scene JSON */}
          <div className="flex flex-1 flex-col rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Box className="h-3.5 w-3.5 text-sky-400" />
                Scene JSON ({selectedFilename})
              </span>
              {parsedScene && (
                <span className="font-mono text-[11px] text-slate-400">
                  {parsedScene.obstacles.length} obstacle(s)
                </span>
              )}
            </div>

            <textarea
              value={sceneText}
              onChange={(e) => {
                setSceneText(e.target.value);
                setSceneParseError(null);
              }}
              spellCheck={false}
              rows={13}
              className="w-full flex-1 rounded-lg border border-slate-700 bg-slate-950 p-2.5 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
            />
            {sceneParseError && (
              <p className="mt-1.5 text-xs text-rose-400">JSON Error: {sceneParseError}</p>
            )}
          </div>
        </section>

        {/* Main Right Area: 3D Viewport + Analysis */}
        <section className="flex flex-col gap-4 lg:col-span-8">
          {parsedScene && (
            <SceneViewport3D
              scene={parsedScene}
              constraints={result?.constraints_applied}
              routes={result?.routes ?? []}
              rejectedRoutes={result?.rejected_routes ?? []}
              selectedRouteId={selectedRouteId}
              onSelectRoute={setSelectedRouteId}
            />
          )}

          {/* Status & Explanation Card */}
          {result && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-semibold uppercase ${statusStyle(
                      result.status
                    )}`}
                  >
                    {result.status === "ok" && <CheckCircle2 className="h-3.5 w-3.5" />}
                    {result.status === "partial" && <AlertTriangle className="h-3.5 w-3.5" />}
                    {(result.status === "infeasible" ||
                      result.status === "not_found" ||
                      result.status === "error") && <XCircle className="h-3.5 w-3.5" />}
                    status: {result.status}
                  </span>

                  {result.schema_valid && (
                    <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-xs text-emerald-300">
                      <ShieldCheck className="h-3.5 w-3.5" />
                      result.schema.json valid
                    </span>
                  )}

                  <span className="rounded-md bg-slate-800 px-2 py-1 font-mono text-xs text-slate-300">
                    attempts: {result.attempts}/{result.max_attempts}
                  </span>

                  {result.preference && (
                    <span className="rounded-md bg-slate-800 px-2 py-1 font-mono text-xs text-sky-300">
                      pref: {result.preference}
                    </span>
                  )}
                </div>

                {result.constraints_applied && (
                  <div className="flex flex-wrap gap-2 font-mono text-[11px] text-slate-400">
                    <span>max_alt={result.constraints_applied.max_altitude}m</span>
                    <span>·</span>
                    <span>max_dist={result.constraints_applied.max_distance}m</span>
                    <span>·</span>
                    <span>clr={result.constraints_applied.clearance}m</span>
                  </div>
                )}
              </div>

              <p className="mt-3 text-sm leading-relaxed text-slate-200">{result.explanation}</p>

              {result.shortfall && (
                <div className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                  <span className="font-mono font-semibold">
                    [{result.shortfall.kind} · {result.shortfall.code}]
                  </span>{" "}
                  {result.shortfall.reason}
                </div>
              )}

              {result.error && (
                <div className="mt-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  <span className="font-mono font-semibold">[{result.error.code}]</span>{" "}
                  {result.error.message}
                </div>
              )}
            </div>
          )}

          {/* Detailed Inspection Tabs */}
          {result && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60">
              <div className="flex flex-wrap items-center justify-between border-b border-slate-800 px-3 pt-2">
                <div className="flex gap-1">
                  <button
                    type="button"
                    onClick={() => setActiveTab("routes")}
                    className={`border-b-2 px-3 py-2 text-xs font-medium transition ${
                      activeTab === "routes"
                        ? "border-sky-400 text-sky-300"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Routes ({result.routes.length}) & Rejected ({result.rejected_routes?.length ?? 0})
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("trace")}
                    className={`inline-flex items-center gap-1 border-b-2 px-3 py-2 text-xs font-medium transition ${
                      activeTab === "trace"
                        ? "border-sky-400 text-sky-300"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Terminal className="h-3.5 w-3.5" />
                    Tool Trace ({result.trace?.length ?? 0})
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("json")}
                    className={`inline-flex items-center gap-1 border-b-2 px-3 py-2 text-xs font-medium transition ${
                      activeTab === "json"
                        ? "border-sky-400 text-sky-300"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <FileCode2 className="h-3.5 w-3.5" />
                    Result JSON
                  </button>
                  {sampleResultA && (
                    <button
                      type="button"
                      onClick={() => setActiveTab("sample")}
                      className={`border-b-2 px-3 py-2 text-xs font-medium transition ${
                        activeTab === "sample"
                          ? "border-sky-400 text-sky-300"
                          : "border-transparent text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Reference Sample A
                    </button>
                  )}
                </div>

                {activeTab === "json" && (
                  <div className="flex items-center gap-2 pb-1.5">
                    <button
                      type="button"
                      onClick={handleCopyJson}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-xs text-slate-200 hover:bg-slate-700"
                    >
                      <Copy className="h-3 w-3" />
                      {copied ? "Copied!" : "Copy"}
                    </button>
                    <button
                      type="button"
                      onClick={handleDownloadJson}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-xs text-slate-200 hover:bg-slate-700"
                    >
                      <Download className="h-3 w-3" />
                      Download
                    </button>
                  </div>
                )}
              </div>

              <div className="p-4">
                {activeTab === "routes" && (
                  <div className="space-y-4">
                    {result.routes.length === 0 ? (
                      <p className="text-xs text-slate-400">
                        No valid routes satisfy all constraints for this scene.
                      </p>
                    ) : (
                      <div className="space-y-2.5">
                        {result.routes.map((r) => {
                          const isRec = r.id === result.recommended_route_id;
                          const isSelected = r.id === selectedRouteId;
                          return (
                            <div
                              key={r.id}
                              onClick={() => setSelectedRouteId(r.id)}
                              className={`cursor-pointer rounded-lg border p-3 transition ${
                                isSelected
                                  ? "border-sky-500/60 bg-slate-800/70"
                                  : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                              }`}
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex items-center gap-2">
                                  <span className="font-mono text-sm font-bold text-white">
                                    #{r.rank} · {r.id}
                                  </span>
                                  {isRec && (
                                    <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                                      RECOMMENDED
                                    </span>
                                  )}
                                </div>
                                <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
                                  <span className="text-sky-300">length: {r.length_m} m</span>
                                  <span className="text-emerald-300">
                                    min_clearance: {r.min_clearance_m} m
                                  </span>
                                </div>
                              </div>

                              <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
                                {(
                                  [
                                    ["obstacle_clearance", r.validation.checks.obstacle_clearance],
                                    ["bounds", r.validation.checks.bounds],
                                    ["altitude", r.validation.checks.altitude],
                                    ["distance", r.validation.checks.distance],
                                  ] as const
                                ).map(([label, ok]) => (
                                  <span
                                    key={label}
                                    className={`rounded px-1.5 py-0.5 font-mono ${
                                      ok
                                        ? "bg-emerald-500/10 text-emerald-300"
                                        : "bg-rose-500/10 text-rose-300"
                                    }`}
                                  >
                                    {ok ? "✓" : "✗"} {label}
                                  </span>
                                ))}
                              </div>

                              <div className="mt-2 font-mono text-[11px] text-slate-400">
                                waypoints: {JSON.stringify(r.waypoints)}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {result.rejected_routes && result.rejected_routes.length > 0 && (
                      <div>
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-rose-400">
                          Rejected Candidate Routes (Self-Correction Log)
                        </h3>
                        <div className="space-y-2">
                          {result.rejected_routes.map((rj, i) => (
                            <div
                              key={`${rj.id ?? "X"}-${i}`}
                              className="rounded-lg border border-rose-500/25 bg-rose-950/20 p-2.5 text-xs"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="font-mono font-semibold text-rose-300">
                                  {rj.id ?? `Rejected #${i + 1}`}
                                </span>
                                <span className="font-mono text-rose-400">
                                  failed: {rj.failed_checks.join(", ")}
                                </span>
                              </div>
                              <div className="mt-1 font-mono text-[11px] text-slate-400">
                                waypoints: {JSON.stringify(rj.waypoints)}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {activeTab === "trace" && (
                  <div className="space-y-2">
                    {(result.trace ?? []).map((entry, idx) => (
                      <div
                        key={`${entry.step}-${idx}`}
                        className="flex items-start gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-xs"
                      >
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                          #{entry.step}
                        </span>
                        <div>
                          <div className="font-mono font-semibold text-sky-300">
                            {entry.tool}
                          </div>
                          <div className="mt-0.5 text-slate-300">{entry.summary}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {activeTab === "json" && (
                  <pre className="max-h-96 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-200">
                    {strictSchemaJson}
                  </pre>
                )}

                {activeTab === "sample" && sampleResultA && (
                  <div className="space-y-2">
                    <p className="text-xs text-slate-400">
                      Illustrative reference output from{" "}
                      <code className="text-slate-200">examples/sample_result_case_a.json</code>:
                    </p>
                    <pre className="max-h-96 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-300">
                      {JSON.stringify(sampleResultA, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
