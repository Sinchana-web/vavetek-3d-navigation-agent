import "dotenv/config";
import fs from "node:fs";
import path from "node:path";
import express from "express";
import { runNavigationAgent } from "./src/agent/orchestrator.js";
import { getResultSchema, validateResultAgainstSchema } from "./src/agent/schemaValidator.js";

const app = express();
app.use(express.json({ limit: "2mb" }));

const rootDir = process.cwd();

function readJsonFile(relPath: string): unknown {
  const full = path.resolve(rootDir, relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8"));
}

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    llmProvider: process.env.LLM_PROVIDER || (process.env.GEMINI_API_KEY ? "gemini" : "deterministic"),
  });
});

app.get("/api/datasets", (_req, res) => {
  try {
    const datasetsDir = path.resolve(rootDir, "datasets");
    const files = fs
      .readdirSync(datasetsDir)
      .filter((f) => f.endsWith(".json"))
      .sort();

    const scenes = files.map((file) => ({
      filename: file,
      data: readJsonFile(path.join("datasets", file)),
    }));

    const sampleResultCaseA = readJsonFile("examples/sample_result_case_a.json");
    const schema = getResultSchema();

    res.json({
      scenes,
      sampleResultCaseA,
      schema,
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    });
  } catch (err) {
    res.status(500).json({
      error: err instanceof Error ? err.message : "Failed to load datasets",
    });
  }
});

app.post("/api/plan", async (req, res) => {
  try {
    const { scene, request, mode } = req.body ?? {};
    const result = await runNavigationAgent({
      sceneInput: scene,
      request: typeof request === "string" ? request : "Find three routes and recommend the shortest.",
      mode: mode === "gemini" || mode === "deterministic" ? mode : "auto",
    });
    res.json(result);
  } catch (err) {
    res.status(500).json({
      schema_version: "1.0",
      scene_id: "unknown",
      request: "",
      status: "error",
      preference: null,
      constraints_applied: null,
      routes: [],
      recommended_route_id: null,
      attempts: 0,
      max_attempts: 12,
      error: {
        code: "TOOL_FAILURE",
        message: err instanceof Error ? err.message : "Unexpected server error",
      },
      explanation: err instanceof Error ? err.message : "Unexpected server error",
    });
  }
});

app.post("/api/validate-result", (req, res) => {
  const check = validateResultAgainstSchema(req.body);
  res.json(check);
});

async function startServer() {
  const port = 3000;

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(rootDir, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(port, "0.0.0.0", () => {
    console.log(`VAVETEK 3D Navigation Agent listening on http://0.0.0.0:${port}`);
  });
}

startServer();
