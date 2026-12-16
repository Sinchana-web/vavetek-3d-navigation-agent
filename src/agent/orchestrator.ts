import { GoogleGenAI, Type } from "@google/genai";
import type {
  ConstraintsApplied,
  NavigationResult,
  ParsedRequestIntent,
  Point3D,
  Preference,
  SceneDataset,
  TraceEntry,
} from "../types/navigation.js";
import { planRoutesDeterministically } from "./planner.js";
import { validateResultAgainstSchema } from "./schemaValidator.js";

function parsePointTuple(text: string): Point3D | undefined {
  const m = text.match(
    /\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/
  );
  if (!m) return undefined;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

/**
 * Deterministic natural-language request parser used when no LLM provider
 * is configured, or when deterministic mode is selected.
 */
export function parseRequestDeterministically(
  requestText: string,
  scene: SceneDataset
): ParsedRequestIntent {
  const q = requestText.toLowerCase();
  const intent: ParsedRequestIntent = {};

  // Preference detection
  if (
    /\b(clearance|safest|safety|margin|widest|furthest|avoid\s+closely)\b/.test(q) &&
    !/\b(recommend\s+the\s+shortest|prefer\s+shortest)\b/.test(q)
  ) {
    intent.preference = "clearance";
  } else if (/\b(shortest|fastest|minimum\s+length|min\s+distance\s+route|quickest)\b/.test(q)) {
    intent.preference = "shortest";
  }

  // Route count
  if (/\b(one|1|single)\s+routes?\b/.test(q)) intent.requested_routes = 1;
  else if (/\b(two|2)\s+routes?\b/.test(q)) intent.requested_routes = 2;
  else if (/\b(three|3)\s+routes?\b/.test(q)) intent.requested_routes = 3;

  // Numeric constraint overrides
  const altMatch = q.match(
    /(?:max(?:imum)?[\s_-]*altitude|altitude\s*(?:limit|cap)?|max\s*z)\s*(?:to|=|of|:)?\s*(-?\d+(?:\.\d+)?)/
  );
  if (altMatch) intent.max_altitude = Number(altMatch[1]);

  const distMatch = q.match(
    /(?:max(?:imum)?[\s_-]*distance|distance\s*(?:limit|cap|budget)?)\s*(?:to|=|of|:)?\s*(-?\d+(?:\.\d+)?)/
  );
  if (distMatch) intent.max_distance = Number(distMatch[1]);

  const clrMatch = q.match(
    /(?:min(?:imum)?[\s_-]*clearance|clearance|safety\s*margin|buffer)\s*(?:to|=|of|:)?\s*(-?\d+(?:\.\d+)?)/
  );
  if (clrMatch) intent.clearance = Number(clrMatch[1]);

  // Start / goal overrides
  const startMatch = requestText.match(/start\s*(?:to|=|at|:)?\s*(\[[^\]]+\])/i);
  if (startMatch) {
    const pt = parsePointTuple(startMatch[1]);
    if (pt) intent.start = pt;
  }
  const goalMatch = requestText.match(/goal\s*(?:to|=|at|:)?\s*(\[[^\]]+\])/i);
  if (goalMatch) {
    const pt = parsePointTuple(goalMatch[1]);
    if (pt) intent.goal = pt;
  }

  if (intent.preference === undefined) {
    intent.preference = scene.preference;
  }

  return intent;
}

async function parseRequestWithGemini(
  requestText: string,
  scene: SceneDataset
): Promise<ParsedRequestIntent> {
  const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });

  const response = await ai.models.generateContent({
    model: "gemini-4-hydrogen",
    contents: [
      {
        role: "user",
        parts: [
          {
            text: `Extract routing constraints and preferences from this drone navigation request.
Scene defaults:
- preference: ${scene.preference}
- max_altitude: ${scene.max_altitude}
- max_distance: ${scene.max_distance}
- clearance: ${scene.clearance}
- start: ${JSON.stringify(scene.start)}
- goal: ${JSON.stringify(scene.goal)}

User request: "${requestText}"

Only include override fields that the user explicitly asked to change or specify.`,
          },
        ],
      },
    ],
    config: {
      systemInstruction:
        "You interpret natural-language 3D drone route requests into structured parameter overrides. Do not invent route coordinates or lengths.",
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          preference: { type: Type.STRING, enum: ["shortest", "clearance"] },
          requested_routes: { type: Type.INTEGER },
          max_altitude: { type: Type.NUMBER },
          max_distance: { type: Type.NUMBER },
          clearance: { type: Type.NUMBER },
          start: { type: Type.ARRAY, items: { type: Type.NUMBER } },
          goal: { type: Type.ARRAY, items: { type: Type.NUMBER } },
          notes: { type: Type.STRING },
        },
      },
    },
  });

  const parsed = JSON.parse((response.text ?? "{}").trim()) as ParsedRequestIntent;
  return parsed;
}

async function parseRequestWithOpenAICompatible(
  requestText: string,
  scene: SceneDataset,
  provider: "openai" | "ollama"
): Promise<ParsedRequestIntent> {
  const baseUrl =
    provider === "ollama"
      ? (process.env.OLLAMA_BASE_URL || "http://localhost:11434/v1").replace(/\/+$/, "")
      : (process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, "");
  const model =
    provider === "ollama"
      ? process.env.OLLAMA_MODEL || "llama3.1"
      : process.env.OPENAI_MODEL || "gpt-4o-mini";

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (provider === "openai" && process.env.OPENAI_API_KEY) {
    headers["Authorization"] = `Bearer ${process.env.OPENAI_API_KEY}`;
  }

  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model,
      response_format: { type: "json_object" },
      messages: [
        {
          role: "system",
          content:
            "Extract JSON overrides from the 3D drone navigation request: { preference?: 'shortest'|'clearance', requested_routes?: number, max_altitude?: number, max_distance?: number, clearance?: number, start?: [x,y,z], goal?: [x,y,z] }. Only include changed/requested fields.",
        },
        {
          role: "user",
          content: `Defaults: ${JSON.stringify({
            preference: scene.preference,
            max_altitude: scene.max_altitude,
            max_distance: scene.max_distance,
            clearance: scene.clearance,
            start: scene.start,
            goal: scene.goal,
          })}\nRequest: ${requestText}`,
        },
      ],
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`${provider} API error (${res.status}): ${errText}`);
  }
  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  const content = data.choices?.[0]?.message?.content ?? "{}";
  return JSON.parse(content) as ParsedRequestIntent;
}

export function validateSceneInput(raw: unknown): {
  valid: boolean;
  scene?: SceneDataset;
  message?: string;
} {
  if (!raw || typeof raw !== "object") {
    return { valid: false, message: "Scene payload must be a JSON object." };
  }
  const s = raw as Record<string, unknown>;
  const isPt = (v: unknown): v is Point3D =>
    Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === "number" && Number.isFinite(n));

  if (typeof s.id !== "string" || !s.id.trim()) {
    return { valid: false, message: "Scene 'id' must be a non-empty string." };
  }
  const bounds = s.bounds as Record<string, unknown> | undefined;
  if (!bounds || !isPt(bounds.min) || !isPt(bounds.max)) {
    return { valid: false, message: "Scene 'bounds' must contain 3D points 'min' and 'max'." };
  }
  for (let i = 0; i < 3; i++) {
    if (bounds.min[i] >= bounds.max[i]) {
      return { valid: false, message: `Scene bounds.min[${i}] must be less than bounds.max[${i}].` };
    }
  }
  if (!isPt(s.start) || !isPt(s.goal)) {
    return { valid: false, message: "Scene 'start' and 'goal' must be 3D coordinate arrays." };
  }
  if (typeof s.max_altitude !== "number" || !Number.isFinite(s.max_altitude)) {
    return { valid: false, message: "Scene 'max_altitude' must be a finite number." };
  }
  if (typeof s.max_distance !== "number" || !Number.isFinite(s.max_distance) || s.max_distance <= 0) {
    return { valid: false, message: "Scene 'max_distance' must be a positive number." };
  }
  if (typeof s.clearance !== "number" || !Number.isFinite(s.clearance) || s.clearance < 0) {
    return { valid: false, message: "Scene 'clearance' must be a non-negative number." };
  }
  if (!Array.isArray(s.obstacles)) {
    return { valid: false, message: "Scene 'obstacles' must be an array." };
  }
  for (const obs of s.obstacles) {
    if (
      !obs ||
      typeof obs !== "object" ||
      typeof (obs as Record<string, unknown>).id !== "string" ||
      !isPt((obs as Record<string, unknown>).min) ||
      !isPt((obs as Record<string, unknown>).max)
    ) {
      return {
        valid: false,
        message: "Each obstacle must have string 'id' and 3D 'min'/'max' arrays.",
      };
    }
  }
  const pref = s.preference === "clearance" ? "clearance" : "shortest";

  return {
    valid: true,
    scene: {
      id: s.id,
      bounds: { min: bounds.min, max: bounds.max },
      start: s.start,
      goal: s.goal,
      max_altitude: s.max_altitude,
      max_distance: s.max_distance,
      clearance: s.clearance,
      obstacles: s.obstacles as SceneDataset["obstacles"],
      preference: pref,
    },
  };
}

function buildGroundedExplanation(
  result: Omit<NavigationResult, "explanation">,
  preference: Preference
): string {
  if (result.status === "ok" && result.routes.length > 0) {
    const top = result.routes[0];
    const metricNote =
      preference === "clearance"
        ? `highest minimum clearance (${top.min_clearance_m} m, length ${top.length_m} m)`
        : `shortest length (${top.length_m} m, minimum clearance ${top.min_clearance_m} m)`;
    const rejectedNote =
      result.rejected_routes && result.rejected_routes.length > 0
        ? ` Rejected ${result.rejected_routes.length} invalid candidate(s) (e.g. ${result.rejected_routes[0].id} failed ${result.rejected_routes[0].failed_checks.join(", ")}).`
        : "";
    return `${top.id} is recommended out of ${result.routes.length} distinct valid routes for ${metricNote}.${rejectedNote}`;
  }
  if (result.status === "partial" && result.routes.length > 0) {
    const top = result.routes[0];
    return `Found ${result.routes.length} valid distinct route(s); ${top.id} is recommended (${top.length_m} m, minimum clearance ${top.min_clearance_m} m). ${result.shortfall?.reason ?? ""}`.trim();
  }
  if (result.status === "infeasible" || result.status === "not_found") {
    return `No valid route found (${result.shortfall?.code ?? result.status}): ${result.shortfall?.reason ?? "constraints cannot be satisfied."}`;
  }
  return result.error?.message ?? "Planning failed.";
}

export async function runNavigationAgent(params: {
  sceneInput: unknown;
  request: string;
  mode?: "auto" | "deterministic" | "gemini";
}): Promise<NavigationResult> {
  const reqText = (params.request || "Find three routes and recommend the shortest.").trim();
  const validation = validateSceneInput(params.sceneInput);

  if (!validation.valid || !validation.scene) {
    const errResult: NavigationResult = {
      schema_version: "1.0",
      scene_id:
        params.sceneInput &&
        typeof params.sceneInput === "object" &&
        typeof (params.sceneInput as Record<string, unknown>).id === "string"
          ? ((params.sceneInput as Record<string, unknown>).id as string) || "unknown"
          : "unknown",
      request: reqText,
      status: "error",
      preference: null,
      constraints_applied: null,
      routes: [],
      recommended_route_id: null,
      attempts: 0,
      max_attempts: 12,
      error: {
        code: "MALFORMED_INPUT",
        message: validation.message ?? "Malformed scene JSON.",
      },
      explanation: validation.message ?? "Malformed scene JSON.",
    };
    const schemaChk = validateResultAgainstSchema(errResult);
    return { ...errResult, schema_valid: schemaChk.valid, interpreter_mode: "deterministic" };
  }

  const scene = validation.scene;
  const requestedMode = params.mode ?? "auto";

  let intent: ParsedRequestIntent;
  let interpreterMode: "gemini" | "openai" | "ollama" | "deterministic" = "deterministic";
  const preTrace: TraceEntry[] = [];

  try {
    const hasGemini = Boolean(process.env.GEMINI_API_KEY);
    const providerEnv = (process.env.LLM_PROVIDER || "").toLowerCase();

    if (requestedMode === "gemini") {
      if (!hasGemini) {
        throw new Error("GEMINI_API_KEY is not configured on the server.");
      }
      intent = await parseRequestWithGemini(reqText, scene);
      interpreterMode = "gemini";
    } else if (requestedMode === "auto") {
      if (hasGemini && providerEnv !== "openai" && providerEnv !== "ollama") {
        intent = await parseRequestWithGemini(reqText, scene);
        interpreterMode = "gemini";
      } else if (providerEnv === "openai" && process.env.OPENAI_API_KEY) {
        intent = await parseRequestWithOpenAICompatible(reqText, scene, "openai");
        interpreterMode = "openai";
      } else if (providerEnv === "ollama" && process.env.OLLAMA_BASE_URL) {
        try {
          intent = await Promise.race([
            parseRequestWithOpenAICompatible(reqText, scene, "ollama"),
            new Promise<never>((_, reject) =>
              setTimeout(() => reject(new Error("Ollama endpoint timed out")), 1500)
            ),
          ]);
          interpreterMode = "ollama";
        } catch {
          intent = parseRequestDeterministically(reqText, scene);
          interpreterMode = "deterministic";
          preTrace.push({
            step: 0,
            tool: "interpret_request_fallback",
            summary:
              "Configured Ollama endpoint is not reachable in this container; fell back to deterministic request interpreter.",
          });
        }
      } else if (hasGemini) {
        intent = await parseRequestWithGemini(reqText, scene);
        interpreterMode = "gemini";
      } else {
        intent = parseRequestDeterministically(reqText, scene);
        interpreterMode = "deterministic";
      }
    } else {
      intent = parseRequestDeterministically(reqText, scene);
      interpreterMode = "deterministic";
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const errResult: NavigationResult = {
      schema_version: "1.0",
      scene_id: scene.id,
      request: reqText,
      status: "error",
      preference: null,
      constraints_applied: null,
      routes: [],
      recommended_route_id: null,
      attempts: 0,
      max_attempts: 12,
      error: {
        code: "LLM_FAILURE",
        message,
      },
      explanation: `LLM request interpretation failed: ${message}`,
    };
    const schemaChk = validateResultAgainstSchema(errResult);
    return { ...errResult, schema_valid: schemaChk.valid, interpreter_mode: requestedMode === "gemini" ? "gemini" : "deterministic" };
  }

  const preference: Preference =
    intent.preference === "clearance" || intent.preference === "shortest"
      ? intent.preference
      : scene.preference;

  const isPoint3D = (p: unknown): p is Point3D =>
    Array.isArray(p) && p.length === 3 && p.every((n) => typeof n === "number" && Number.isFinite(n));

  const constraints_applied: ConstraintsApplied = {
    start: isPoint3D(intent.start) ? intent.start : scene.start,
    goal: isPoint3D(intent.goal) ? intent.goal : scene.goal,
    max_altitude:
      typeof intent.max_altitude === "number" && Number.isFinite(intent.max_altitude)
        ? intent.max_altitude
        : scene.max_altitude,
    max_distance:
      typeof intent.max_distance === "number" &&
      Number.isFinite(intent.max_distance) &&
      intent.max_distance > 0
        ? intent.max_distance
        : scene.max_distance,
    clearance:
      typeof intent.clearance === "number" &&
      Number.isFinite(intent.clearance) &&
      intent.clearance >= 0
        ? intent.clearance
        : scene.clearance,
    obstacle_ids: scene.obstacles.map((o) => o.id),
  };

  preTrace.push({
    step: 0,
    tool: `interpret_request (${interpreterMode})`,
    summary: `Parsed preference="${preference}", max_altitude=${constraints_applied.max_altitude}, max_distance=${constraints_applied.max_distance}, clearance=${constraints_applied.clearance}.`,
  });

  const plan = planRoutesDeterministically(
    scene,
    constraints_applied,
    preference,
    intent.requested_routes ?? 3
  );

  const combinedTrace: TraceEntry[] = [
    ...preTrace,
    ...plan.trace,
  ].map((t, idx) => ({ ...t, step: idx }));

  const baseResult: Omit<NavigationResult, "explanation"> = {
    schema_version: "1.0",
    scene_id: scene.id,
    request: reqText,
    status: plan.status,
    preference,
    constraints_applied,
    routes: plan.routes,
    recommended_route_id: plan.routes.length > 0 ? plan.routes[0].id : null,
    ...(plan.rejected_routes.length > 0 ? { rejected_routes: plan.rejected_routes } : {}),
    attempts: plan.attempts,
    max_attempts: 12,
    ...(plan.shortfall ? { shortfall: plan.shortfall } : {}),
  };

  const explanation = buildGroundedExplanation(baseResult, preference);

  const schemaCheck = validateResultAgainstSchema({
    ...baseResult,
    explanation,
  });

  combinedTrace.push({
    step: combinedTrace.length,
    tool: "validate_result_schema",
    summary: schemaCheck.valid
      ? "Output validated cleanly against schema/result.schema.json (Draft 2020-12)."
      : `Schema validation warnings: ${schemaCheck.errors.join("; ")}`,
  });

  return {
    ...baseResult,
    explanation,
    trace: combinedTrace,
    schema_valid: schemaCheck.valid,
    interpreter_mode: interpreterMode,
  };
}
