export type Point3D = [number, number, number];

export interface ObstacleBox {
  id: string;
  min: Point3D;
  max: Point3D;
}

export type Preference = "shortest" | "clearance";

export interface SceneDataset {
  id: string;
  bounds: {
    min: Point3D;
    max: Point3D;
  };
  start: Point3D;
  goal: Point3D;
  max_altitude: number;
  max_distance: number;
  clearance: number;
  obstacles: ObstacleBox[];
  preference: Preference;
}

export type CheckName = "obstacle_clearance" | "bounds" | "altitude" | "distance";

export interface RouteValidation {
  status: "valid";
  checks: {
    obstacle_clearance: true;
    bounds: true;
    altitude: true;
    distance: true;
  };
}

export interface ValidatedRoute {
  id: string;
  rank: number;
  waypoints: Point3D[];
  length_m: number;
  min_clearance_m: number;
  validation: RouteValidation;
}

export interface RejectedRoute {
  id?: string;
  waypoints: Point3D[];
  failed_checks: CheckName[];
}

export interface ConstraintsApplied {
  start: Point3D;
  goal: Point3D;
  max_altitude: number;
  max_distance: number;
  clearance: number;
  obstacle_ids: string[];
}

export type ResultStatus = "ok" | "partial" | "infeasible" | "not_found" | "error";

export type ShortfallCode =
  | "WALL_SEPARATES_START_GOAL"
  | "START_OR_GOAL_INVALID"
  | "DISTANCE_LIMIT"
  | "FEWER_DISTINCT_ROUTES_EXIST"
  | "SEARCH_BUDGET_EXHAUSTED"
  | "OTHER";

export interface Shortfall {
  kind: "proven" | "budget_exhausted";
  code: ShortfallCode;
  reason: string;
}

export interface AgentError {
  code: "MALFORMED_INPUT" | "TOOL_FAILURE" | "LLM_FAILURE" | "OTHER";
  message: string;
}

export interface TraceEntry {
  step: number;
  tool: string;
  summary: string;
  details?: Record<string, unknown>;
}

export interface NavigationResult {
  schema_version: "1.0";
  scene_id: string;
  request: string;
  status: ResultStatus;
  preference: Preference | null;
  constraints_applied: ConstraintsApplied | null;
  routes: ValidatedRoute[];
  recommended_route_id: string | null;
  rejected_routes?: RejectedRoute[];
  attempts: number;
  max_attempts: 12;
  shortfall?: Shortfall;
  error?: AgentError;
  explanation: string;
  trace?: TraceEntry[];
  schema_valid?: boolean;
  interpreter_mode?: "gemini" | "openai" | "ollama" | "deterministic";
}

export interface ParsedRequestIntent {
  preference?: Preference;
  requested_routes?: number;
  max_altitude?: number;
  max_distance?: number;
  clearance?: number;
  start?: Point3D;
  goal?: Point3D;
  notes?: string;
}
