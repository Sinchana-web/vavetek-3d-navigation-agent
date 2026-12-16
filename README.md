# VAVETEK 3D Navigation AI Agent

A modular Python AI agent and deterministic 3D geometry/planning engine for generating, validating, and ranking collision-free 3D drone navigation routes in bounded environments.

> **Core Principle:** Natural-language understanding and multi-turn orchestration are handled by an AI agent (Gemini via OpenAI-compatible API, optional Ollama, or an offline deterministic parser), while **all** 3D geometry, collision checking, bounds/altitude validation, distance metrics, route distinctness, and ranking are computed **100% deterministically in Python**—never guessed by an LLM.

---

## Table of Contents

1. [Project Overview & Objectives](#project-overview--objectives)
2. [Features & Technologies](#features--technologies)
3. [Architecture Diagram](#architecture-diagram)
4. [Folder Structure](#folder-structure)
5. [Geometry & Route-Planning Engine](#geometry--route-planning-engine)
6. [AI Agent & Gemini Integration](#ai-agent--gemini-integration)
7. [Environment Variable Setup](#environment-variable-setup)
8. [Installation Instructions (Windows)](#installation-instructions-windows)
9. [CLI Commands](#cli-commands)
10. [Multi-Turn Session Usage Examples](#multi-turn-session-usage-examples)
11. [Test Instructions](#test-instructions)
12. [Sample Results](#sample-results)
13. [Assumptions & Limitations](#assumptions--limitations)

---

## Project Overview & Objectives

Autonomous UAV navigation in cluttered 3D airspace requires strict mathematical guarantees: routes must stay inside flight bounds, remain below altitude ceilings, respect distance budgets, and maintain exact obstacle clearance across **every continuous line segment**—not merely at discrete waypoints.

This project fulfills those objectives by separating responsibilities cleanly:

- **Deterministic Geometry & Validation (`geometry/`)**: Exact 3D point-to-AABB and segment-to-AABB distances, `1e-6` m numerical tolerance (exact boundary touching is valid), continuous bounds/altitude/distance checks, `30`-waypoint caps, `0.02` m sampling for `1.5` m bidirectional distinctness, and deterministic tie-breaking.
- **Clearance-Aware 3D Planner (`tools/planner.py`)**: Adaptive visibility-grid 3D A\* search with corridor-blocking diversification, up to `12` bounded planning attempts (one generator call + validation per attempt), and mathematically justified infeasibility vs. search-exhaustion reporting.
- **Natural-Language Agent & Session Manager (`agent/`)**: Interprets user requests into structured constraint overrides via the OpenAI-compatible Gemini endpoint (or offline deterministic parser), merges only explicitly modified constraints across turns, enforces at most `3` retries on failed tool calls, and validates every output against `schema/result.schema.json`.

---

## Features & Technologies

- **Python 3.11+ Standard Library Compatible**: Core geometry, planner, CLI, HTTP client, built-in Draft 2020-12 schema validator fallback, and `unittest` test suite run without mandatory third-party packages.
- **Optional Python Tooling (`requirements.txt`)**: `jsonschema`, `python-dotenv`, `openai`, and `pytest`.
- **Gemini AI Integration**: Connects to Google's OpenAI-compatible Gemini endpoint (`https://generativelanguage.googleapis.com/v1beta/openai`) using environment variables, with optional local Ollama support and safe deterministic fallback.
- **Persistent Multi-Turn Sessions**: Stores active scene state, obstacles, constraints, and conversation history in a session JSON file so follow-up turns modify only explicitly mentioned constraints.
- **Strict JSON Schema Compliance**: Every result (including `ok`, `partial`, `infeasible`, `not_found`, and `error`) is validated against `schema/result.schema.json`.
- **Companion Web Visualizer (`src/`, `server.ts`)**: Optional React + Three.js + Express 3D viewer on port 3000 (the Python CLI in `run.py` is standalone and primary).

---

## Architecture Diagram

```mermaid
flowchart TD
    U[User Request / CLI Input] --> CLI[run.py CLI / Session Runner]
    CLI --> ORCH[agent/orchestrator.py: NavigationAgent]
    ORCH --> SESS[agent/session.py: SessionManager]
    ORCH --> LLM[agent/llm_client.py]

    LLM -->|OPENAI_API_KEY set| GEM[OpenAI-Compatible Gemini API]
    LLM -->|OLLAMA_MODEL set| OLL[Local Ollama Endpoint]
    LLM -->|Offline / Fallback| DET[Deterministic NL Parser]

    ORCH -->|Merged Constraints + Max 3 Tool Retries| PLAN[tools/planner.py: plan_routes]
    PLAN -->|1 Attempt = Generate + Validate| ASTAR[Adaptive 3D Visibility A*]
    ASTAR --> GEOM[geometry/engine.py]
    PLAN --> GEOM

    GEOM -->|Segment-to-AABB, 0.02m/1.5m Distinctness, 0.001m Tie-Break| PLAN
    PLAN -->|PlanOutcome up to 12 Attempts| ORCH
    ORCH --> VAL[tools/schema_validator.py]
    VAL -->|schema/result.schema.json| OUT[results/*.json & logs/navigation_agent.log]
```

---

## Folder Structure

```text
.
├── .env.example                 # Environment variable template (never commit .env)
├── .gitignore                   # Excludes .env, caches, logs, results, session.json
├── README.md                    # Complete project documentation
├── requirements.txt             # Optional Python dependencies (jsonschema, python-dotenv, openai, pytest)
├── run.py                       # Main Python CLI entry point
├── agent/
│   ├── __init__.py
│   ├── llm_client.py            # OpenAI-compatible Gemini API, optional Ollama, deterministic fallback
│   ├── orchestrator.py          # NavigationAgent, retry enforcement (max 3), logging, trace builder
│   └── session.py               # Persistent multi-turn SessionState & SessionManager
├── geometry/
│   ├── __init__.py
│   ├── engine.py                # 3D geometry, segment-to-box clearance, distinctness, ranking
│   └── models.py                # Dataclasses: Bounds3D, ObstacleBox, Scene, Constraints, RouteValidationResult
├── tools/
│   ├── __init__.py
│   ├── planner.py               # Clearance-aware 3D A* planner, max 12 attempts, infeasibility proofs
│   ├── scene_loader.py          # Scene JSON parser and input validation (MALFORMED_INPUT handling)
│   └── schema_validator.py      # jsonschema Draft 2020-12 + built-in structural validator fallback
├── tests/
│   ├── __init__.py
│   ├── test_geometry.py         # Geometry, 1e-6m tolerance, 30-wp limit, 0.02m/1.5m distinctness, tie-breaks
│   └── test_planner_and_agent.py# Planner, 12-attempt cap, 3-retry cap, proofs vs budget, multi-turn & Gemini mocks
├── datasets/
│   ├── case_a.json              # Single central box obstacle (O1)
│   ├── case_b.json              # Dual obstacles (O1 + O2) with max_altitude=4.0
│   └── case_c.json              # Full cross-section blocking wall obstacle
├── examples/
│   └── sample_result_case_a.json# Illustrative reference output for Case A
├── schema/
│   └── result.schema.json       # Output JSON Schema (Draft 2020-12)
├── results/                     # Generated JSON outputs (gitignored)
├── logs/                        # Execution log files (gitignored)
└── src/ & server.ts             # Optional companion TypeScript web UI preview on port 3000
```

---

## Geometry & Route-Planning Engine

### Deterministic Geometry Rules (`geometry/engine.py`)

- **Tolerance (`TOLERANCE = 1e-6` m)**: Exact clearance-boundary touching (distance `== clearance` or `>= clearance - 1e-6`) is valid.
- **Complete Segment Validation**: Every consecutive pair of waypoints `[p_i, p_{i+1}]` is checked continuously—not just endpoints—for:
  - Axis-aligned 3D bounds containment (`segment_in_bounds`)
  - Altitude ceiling (`segment_within_altitude`: `z <= max_altitude + 1e-6`)
  - Exact 3D segment-to-AABB minimum distance (`segment_to_box_distance`)
  - Total route Euclidean distance (`<= max_distance + 1e-6`)
  - Waypoint count (`2 <= len(waypoints) <= 30`)
- **Route Distinctness (`0.02m` / `1.5m` Bidirectional)**:
  - `sample_polyline_by_step(waypoints, step_m=0.02)` samples every segment at intervals `<= 0.02` m.
  - Two routes `A` and `B` are distinct (`are_routes_distinct`) only if **both** directional Hausdorff maxima `max_{a in A} d(a, B) >= 1.5 - 1e-6` and `max_{b in B} d(b, A) >= 1.5 - 1e-6`.
- **Ranking & Exact Tie-Breaking (`rank_route_candidates`)**:
  - Primary metric: ascending `length_m` (`shortest`) or descending `min_clearance_m` (`clearance`), bucketed with a **`0.001` m tolerance**.
  - Tie-breakers in exact order:
    1. Secondary metric (`min_clearance_m` descending for `shortest`; `length_m` ascending for `clearance`)
    2. Fewer waypoints (`len(waypoints)` ascending)
    3. Lexicographic waypoint coordinate order

### Route Planning & Proof Distinction (`tools/planner.py`)

- **Attempt Accounting**: `max_attempts` is strictly capped at **`12`**. One planning attempt equals **one** candidate generation call (`direct_line`, `shortest_astar`, or corridor-blocked/biased A\*) followed immediately by `validate_route`.
- **Proven Infeasibility vs. Search Exhaustion**:
  - `status = "infeasible"` (`shortfall.kind = "proven"`) is emitted **only** with a mathematical proof:
    - `START_OR_GOAL_INVALID`: Start or goal violates bounds, altitude, or obstacle clearance.
    - `WALL_SEPARATES_START_GOAL`: An obstacle expanded by `clearance` spans the entire navigable cross-section between start and goal.
    - `DISTANCE_LIMIT`: Straight-line distance or exact continuous obstacle-slab detour lower bound exceeds `max_distance`.
  - `status = "partial"` emits `FEWER_DISTINCT_ROUTES_EXIST` (`kind = "proven"`) only when continuous geometry proves no additional `>= 1.5` m distinct route exists (e.g., bounding box diameter `< 1.5` m or length-ellipsoid semi-minor axis `< 1.5` m); otherwise it reports `SEARCH_BUDGET_EXHAUSTED` (`kind = "budget_exhausted"`).
  - `status = "not_found"` always uses `kind = "budget_exhausted"` when search stops without finding a valid route and without a mathematical infeasibility proof.

---

## AI Agent & Gemini Integration

- **OpenAI-Compatible Gemini API (`agent/llm_client.py`)**:
  - Reads `OPENAI_API_KEY`, `OPENAI_BASE_URL` (defaults to `https://generativelanguage.googleapis.com/v1beta/openai`), and `OPENAI_MODEL` (defaults to `gemini-3-flash-preview`) from environment variables or a local `.env` file.
  - Sends a zero-temperature structured extraction prompt to `<OPENAI_BASE_URL>/chat/completions`.
  - Strictly validates parsed JSON overrides (`validate_and_parse_llm_payload`) before merging into `SessionState`.
- **Optional Ollama Support**: Configured when `OLLAMA_MODEL` is set (e.g., `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434/v1`).
- **Tool Retries & Error Handling (`agent/orchestrator.py`)**:
  - Deterministic tool calls (`plan_routes`, `validate_result_schema`) are wrapped by `execute_tool_with_retries` enforcing at most **`3` retries**, returning `status = "error"` (`TOOL_FAILURE`) if all retries fail.
  - API errors or malformed LLM payloads safely fall back to `parse_request_deterministically` by default (or emit `status = "error"`, `LLM_FAILURE` when `strict_llm=True`).
  - API keys are never hardcoded, logged, or serialized into output JSON.

---

## Environment Variable Setup

Copy `.env.example` to `.env` (already excluded by `.gitignore`) and supply your credentials securely:

```ini
# Provider selection: auto (blank), openai, ollama, or deterministic
LLM_PROVIDER=openai

# Gemini via OpenAI-compatible endpoint
OPENAI_API_KEY=your_gemini_api_key_here
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
OPENAI_MODEL=gemini-3-flash-preview

# Optional local Ollama (leave blank when using Gemini or offline mode)
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=
```

> **Security Note:** Never commit `.env` or paste your API key into source files, CLI output logs, or Git history. For temporary shell sessions, export `OPENAI_API_KEY` in memory instead of writing it to tracked files.

---

## Installation Instructions (Windows)

### PowerShell (Windows 10/11, Python 3.11+)

```powershell
# 1. Clone the repository
git clone https://github.com/Sinchana-web/vavetek-3d-navigation-agent.git
cd vavetek-3d-navigation-agent

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install optional Python packages (jsonschema, python-dotenv, openai, pytest)
pip install -r requirements.txt

# 4. Configure environment variables (optional for offline --deterministic runs)
Copy-Item .env.example .env
# Edit .env in Notepad to add your OPENAI_API_KEY if using live Gemini
```

On Windows PowerShell without `.env`, you can also set the Gemini key for the current terminal session only:

```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "<your-gemini-api-key>"
$env:OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:OPENAI_MODEL = "gemini-3-flash-preview"
```

---

## CLI Commands

Run a single scene (uses Gemini automatically if `OPENAI_API_KEY` is configured, or add `--deterministic` for offline parsing):

```bash
python3 run.py --scene datasets/case_a.json --request "Find three routes for Case A and recommend the shortest." --output results/result_A.json
```

Force offline deterministic mode (no API key required):

```bash
python3 run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --output results/result_A.json --deterministic
```

Run all scenes in `datasets/` and validate all outputs against `schema/result.schema.json`:

```bash
python3 run.py --all --deterministic
```

Run Case C wall infeasibility check:

```bash
python3 run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --output results/result_C.json --deterministic
```

> On Windows, replace `python3` with `python` if `python3` is not aliased.

---

## Multi-Turn Session Usage Examples

The CLI preserves all unchanged constraints across turns in a persistent session JSON file (`--session`).

### Option 1: Scripted Multi-Turn CLI Calls (Case A -> Case B 4m -> Case B Clearance)

```bash
# Turn 1: Start fresh session on Case A (shortest routes)
python3 run.py \
  --scene datasets/case_a.json \
  --request "Find three routes for Case A and recommend the shortest." \
  --session session.json --reset-session \
  --output results/result_A.json --deterministic

# Turn 2: Swap only to Case B obstacles and limit altitude to 4m (keeps start, goal, clearance=0.5, max_distance=30, preference=shortest)
python3 run.py \
  --request "Use Case B obstacles and limit altitude to 4 metres." \
  --session session.json \
  --output results/result_B.json --deterministic

# Turn 3: Keep Case B obstacles and 4m altitude, change preference to greatest clearance
python3 run.py \
  --request "Now find the route with the greatest clearance among feasible routes." \
  --session session.json \
  --output results/result_B_clearance.json --deterministic
```

### Option 2: Interactive REPL Mode

```bash
python3 run.py --scene datasets/case_a.json --interactive --reset-session
```

```text
Request> Find three routes for Case A and recommend the shortest.
Request> Use Case B obstacles and limit altitude to 4 metres.
Request> Now find the route with the greatest clearance among feasible routes.
Request> exit
```

---

## Test Instructions

Run the complete automated test suite using Python's built-in `unittest` runner (23 unit & integration tests, offline and deterministic):

```bash
python3 -m unittest discover -s tests -v
```

Or run with `pytest` (if installed from `requirements.txt`):

```bash
pytest -v
```

Validate any generated result file explicitly against `schema/result.schema.json`:

```bash
python3 -c "import json; from tools.schema_validator import validate_result_schema; res = json.load(open('results/result_A.json')); print(validate_result_schema(res))"
```

---

## Sample Results

Verified deterministic outputs generated from the final CLI runs (`schema_valid = True` for all four):

| Output File | Scenario | Status | Preference | Routes | Recommended Route Metrics | Attempts |
|---|---|---|---|---|---|---|
| `results/result_A.json` | Case A (Turn 1) | `ok` | `shortest` | 3 | `R1`: `10.063 m`, clearance `0.5 m` (rejected `X1` direct line through `O1`) | `4/12` |
| `results/result_B.json` | Case B obstacles + `max_altitude=4.0` (Turn 2) | `ok` | `shortest` | 3 | `R1`: `10.063 m`, clearance `0.5 m` (`R1` y=2.5 gap, `R2` y=7.5, `R3` y≈8.235 / z=0 corridor, all `>= 1.5 m` apart) | `4/12` |
| `results/result_B_clearance.json` | Case B session + greatest clearance (Turn 3) | `ok` | `clearance` | 3 | `R1`: clearance `1.235 m`, length `12.438 m` | `4/12` |
| `results/result_C.json` | Case C wall obstacle | `infeasible` | `shortest` | 0 | `null` (`shortfall`: `proven` / `WALL_SEPARATES_START_GOAL`) | `0/12` |

---

## Assumptions & Limitations

- **Grid Discretization**: The 3D visibility grid uses adaptive coordinates derived from obstacle bounds, clearance shells (`clearance` and `clearance + 0.35` m), inter-obstacle midpoints, and uniform subdivisions. While every candidate route is checked continuously in exact 3D space (`validate_route`), extremely narrow sub-grid passages may exhaust the `12`-attempt search budget rather than finding a path (`status = "not_found"`, `budget_exhausted`).
- **Proven Infeasibility Scope**: `WALL_SEPARATES_START_GOAL` proves single-obstacle full cross-section barriers, `DISTANCE_LIMIT` proves straight-line and single-slab continuous lower bounds, and `FEWER_DISTINCT_ROUTES_EXIST` proves bounding-box diameter `< 1.5` m and ellipsoid semi-minor `< 1.5` m bounds. Multi-obstacle staggered walls intentionally report `not_found` (`SEARCH_BUDGET_EXHAUSTED`) rather than claiming unverified infeasibility.
- **Live & Offline Test Coverage**: All automated unit tests verify the OpenAI-compatible Gemini HTTP payload structure, auth headers, and malformed JSON handling offline via mocked `post_fn` handlers so tests run without external keys. Live end-to-end verification against Google's Gemini endpoint (`gemini-3-flash-preview`, HTTP 200, no fallback) was additionally verified and recorded in `results/live_gemini_test.json`.
