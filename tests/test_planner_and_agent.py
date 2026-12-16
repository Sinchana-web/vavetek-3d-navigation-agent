"""Integration tests for deterministic 3D planning, agent orchestration, and schema compliance."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.llm_client import (
    LLMClientError,
    interpret_request,
    validate_and_parse_llm_payload,
)
from agent.orchestrator import MAX_TOOL_RETRIES, NavigationAgent
from geometry.engine import are_routes_distinct, validate_route
from geometry.models import Bounds3D, Constraints, ObstacleBox, Scene
from tools.planner import MAX_ATTEMPTS, plan_routes
from tools.scene_loader import SceneLoadError, load_scene
from tools.schema_validator import validate_result_schema


class TestPlannerAndAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.agent = NavigationAgent(
            log_dir=Path(self.tmpdir.name) / "logs",
            force_deterministic=True,
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_case_a_finds_three_distinct_valid_routes(self) -> None:
        res = self.agent.run_scene_file(
            "datasets/case_a.json",
            "Find three routes and recommend the shortest.",
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["routes"]), 3)
        self.assertEqual(res["recommended_route_id"], "R1")
        self.assertLessEqual(res["attempts"], 12)
        self.assertGreaterEqual(len(res.get("rejected_routes", [])), 1)
        self.assertTrue(validate_result_schema(res).valid)

        # Verify rejected X1 direct route is logged with obstacle_clearance and never in routes
        x1 = res["rejected_routes"][0]
        self.assertEqual(x1["id"], "X1")
        self.assertEqual(x1["waypoints"], [[1.0, 5.0, 2.0], [9.0, 5.0, 2.0]])
        self.assertIn("obstacle_clearance", x1["failed_checks"])
        rejected_wps = {tuple(tuple(p) for p in rj["waypoints"]) for rj in res["rejected_routes"]}

        scene = load_scene("datasets/case_a.json")
        constraints = Constraints(
            start=tuple(res["constraints_applied"]["start"]),
            goal=tuple(res["constraints_applied"]["goal"]),
            max_altitude=res["constraints_applied"]["max_altitude"],
            max_distance=res["constraints_applied"]["max_distance"],
            clearance=res["constraints_applied"]["clearance"],
            obstacle_ids=tuple(res["constraints_applied"]["obstacle_ids"]),
        )
        for i, route in enumerate(res["routes"]):
            self.assertLessEqual(len(route["waypoints"]), 30)
            wps_i = [tuple(p) for p in route["waypoints"]]
            self.assertNotIn(tuple(wps_i), rejected_wps)
            rep = validate_route(wps_i, scene, constraints)
            self.assertTrue(rep.valid)
            self.assertGreaterEqual(rep.min_clearance_m, 0.5)
            for j in range(i + 1, len(res["routes"])):
                wps_j = [tuple(p) for p in res["routes"][j]["waypoints"]]
                self.assertTrue(
                    are_routes_distinct(wps_i, wps_j, step_m=0.02, min_separation_m=1.5)
                )

    def test_case_b_three_distinct_routes_and_altitude_override(self) -> None:
        res_default = self.agent.run_scene_file(
            "datasets/case_b.json",
            "Find three routes and recommend the shortest.",
        )
        self.assertEqual(res_default["status"], "ok")
        self.assertEqual(len(res_default["routes"]), 3)
        self.assertTrue(validate_result_schema(res_default).valid)

        scene_b = load_scene("datasets/case_b.json")
        constraints_b = Constraints(
            start=tuple(res_default["constraints_applied"]["start"]),
            goal=tuple(res_default["constraints_applied"]["goal"]),
            max_altitude=res_default["constraints_applied"]["max_altitude"],
            max_distance=res_default["constraints_applied"]["max_distance"],
            clearance=res_default["constraints_applied"]["clearance"],
            obstacle_ids=tuple(res_default["constraints_applied"]["obstacle_ids"]),
        )
        for i in range(len(res_default["routes"])):
            wps_i = [tuple(p) for p in res_default["routes"][i]["waypoints"]]
            self.assertTrue(validate_route(wps_i, scene_b, constraints_b).valid)
            for j in range(i + 1, len(res_default["routes"])):
                wps_j = [tuple(p) for p in res_default["routes"][j]["waypoints"]]
                self.assertTrue(
                    are_routes_distinct(wps_i, wps_j, step_m=0.02, min_separation_m=1.5)
                )

        # Raising max_altitude to 7 via NL request unlocks the over-O1 corridor too
        res_override = self.agent.run_scene_file(
            "datasets/case_b.json",
            "Raise max altitude to 7 and find 3 routes.",
            reset_session=True,
        )
        self.assertEqual(res_override["status"], "ok")
        self.assertEqual(len(res_override["routes"]), 3)
        self.assertEqual(res_override["constraints_applied"]["max_altitude"], 7.0)
        self.assertTrue(validate_result_schema(res_override).valid)

    def test_case_c_infeasible_wall(self) -> None:
        res = self.agent.run_scene_file(
            "datasets/case_c.json",
            "Find three routes and recommend the shortest.",
        )
        self.assertEqual(res["status"], "infeasible")
        self.assertEqual(res["routes"], [])
        self.assertIsNone(res["recommended_route_id"])
        self.assertEqual(res["shortfall"]["kind"], "proven")
        self.assertEqual(res["shortfall"]["code"], "WALL_SEPARATES_START_GOAL")
        self.assertTrue(validate_result_schema(res).valid)

    def test_distance_limit_infeasible(self) -> None:
        res = self.agent.run_scene_file(
            "datasets/case_a.json",
            "Set max distance to 9.0 and find routes.",
        )
        self.assertEqual(res["status"], "infeasible")
        self.assertEqual(res["shortfall"]["code"], "DISTANCE_LIMIT")
        self.assertTrue(validate_result_schema(res).valid)

    def test_clearance_preference_ranking(self) -> None:
        res = self.agent.run_scene_file(
            "datasets/case_a.json",
            "Prioritize maximum obstacle clearance over shortest distance.",
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["preference"], "clearance")
        c0 = res["routes"][0]["min_clearance_m"]
        c1 = res["routes"][1]["min_clearance_m"]
        self.assertGreaterEqual(c0, c1)
        self.assertTrue(validate_result_schema(res).valid)

    def test_malformed_input_returns_schema_valid_error(self) -> None:
        res = self.agent.run_raw_payload(
            {"id": "bad", "bounds": {"min": [10, 0, 0], "max": [0, 10, 10]}},
            "Find routes.",
        )
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error"]["code"], "MALFORMED_INPUT")
        self.assertTrue(validate_result_schema(res).valid)

        with self.assertRaises(SceneLoadError):
            load_scene("datasets/nonexistent.json")

    def test_three_turn_conversation_preserves_unchanged_constraints(self) -> None:
        session_path = Path(self.tmpdir.name) / "session.json"

        # Turn 1: fresh agent instance
        agent_t1 = NavigationAgent(
            log_dir=Path(self.tmpdir.name) / "logs",
            session_file=session_path,
            force_deterministic=True,
        )
        r1 = agent_t1.run_request(
            "Find three routes for Case A and recommend the shortest.",
            reset_session=True,
        )
        self.assertEqual(r1["status"], "ok")
        self.assertEqual(len(r1["routes"]), 3)
        self.assertEqual(r1["preference"], "shortest")
        self.assertEqual(r1["constraints_applied"]["obstacle_ids"], ["O1"])
        self.assertEqual(r1["constraints_applied"]["max_altitude"], 9.0)
        self.assertEqual(r1["constraints_applied"]["max_distance"], 30.0)
        self.assertEqual(r1["constraints_applied"]["clearance"], 0.5)
        self.assertTrue(validate_result_schema(r1).valid)

        # Turn 2: new agent instance loading persisted session.json
        agent_t2 = NavigationAgent(
            log_dir=Path(self.tmpdir.name) / "logs",
            session_file=session_path,
            force_deterministic=True,
        )
        r2 = agent_t2.run_request(
            "Use Case B obstacles and limit altitude to 4 metres.",
            reset_session=False,
        )
        self.assertEqual(r2["status"], "ok")
        self.assertEqual(len(r2["routes"]), 3)
        self.assertEqual(r2["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
        self.assertEqual(r2["constraints_applied"]["max_altitude"], 4.0)
        # Unchanged constraints from Turn 1 preserved:
        self.assertEqual(r2["constraints_applied"]["start"], [1.0, 5.0, 2.0])
        self.assertEqual(r2["constraints_applied"]["goal"], [9.0, 5.0, 2.0])
        self.assertEqual(r2["constraints_applied"]["max_distance"], 30.0)
        self.assertEqual(r2["constraints_applied"]["clearance"], 0.5)
        self.assertEqual(r2["preference"], "shortest")
        self.assertTrue(validate_result_schema(r2).valid)

        # Turn 3: another new agent instance loading persisted session.json
        agent_t3 = NavigationAgent(
            log_dir=Path(self.tmpdir.name) / "logs",
            session_file=session_path,
            force_deterministic=True,
        )
        r3 = agent_t3.run_request(
            "Now find the route with the greatest clearance among feasible routes.",
            reset_session=False,
        )
        self.assertEqual(r3["status"], "ok")
        self.assertEqual(r3["preference"], "clearance")
        # Unchanged constraints from Turn 2 preserved:
        self.assertEqual(r3["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
        self.assertEqual(r3["constraints_applied"]["max_altitude"], 4.0)
        self.assertEqual(r3["constraints_applied"]["start"], [1.0, 5.0, 2.0])
        self.assertEqual(r3["constraints_applied"]["goal"], [9.0, 5.0, 2.0])
        self.assertEqual(r3["constraints_applied"]["max_distance"], 30.0)
        self.assertEqual(r3["constraints_applied"]["clearance"], 0.5)
        self.assertGreaterEqual(
            r3["routes"][0]["min_clearance_m"],
            r3["routes"][-1]["min_clearance_m"],
        )
        self.assertTrue(validate_result_schema(r3).valid)

    def test_openai_compatible_gemini_transport_and_error_handling(self) -> None:
        scene = load_scene("datasets/case_a.json")
        captured: dict = {}

        def fake_gemini_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
            captured["url"] = url
            captured["payload"] = payload
            captured["headers"] = headers
            return {
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"obstacles_from_scene": "B", "max_altitude": 4}\n```'
                        }
                    }
                ]
            }

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai",
                "OPENAI_API_KEY": "test-secret-key",
                "OPENAI_BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
                "OPENAI_MODEL": "gemini-3-flash-preview",
            },
            clear=False,
        ):
            intent, note = interpret_request(
                "Use Case B obstacles and limit altitude to 4 metres.",
                scene,
                post_fn=fake_gemini_post,
            )

        self.assertIsNone(note)
        self.assertEqual(intent.provider_used, "openai")
        self.assertEqual(intent.obstacles_from_scene, "B")
        self.assertEqual(intent.max_altitude, 4.0)
        self.assertIsNone(intent.preference)
        self.assertEqual(
            captured["url"],
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        self.assertEqual(captured["payload"]["model"], "gemini-3-flash-preview")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-secret-key")

        # Malformed LLM JSON safely falls back when strict_llm=False
        def bad_json_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
            return {"choices": [{"message": {"content": "not valid json"}}]}

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai",
                "OPENAI_API_KEY": "test-secret-key",
                "OPENAI_BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
                "OPENAI_MODEL": "gemini-3-flash-preview",
            },
            clear=False,
        ):
            fb_intent, fb_note = interpret_request(
                "Raise max altitude to 7.",
                scene,
                strict_llm=False,
                post_fn=bad_json_post,
            )
            self.assertEqual(fb_intent.provider_used, "deterministic")
            self.assertEqual(fb_intent.max_altitude, 7.0)
            self.assertIsNotNone(fb_note)

            # And strict_llm=True yields schema-valid LLM_FAILURE via NavigationAgent
            strict_agent = NavigationAgent(
                log_dir=Path(self.tmpdir.name) / "logs",
                strict_llm=True,
                llm_post_fn=bad_json_post,
            )
            err_res = strict_agent.run_scene(scene, "Raise max altitude to 7.")
            self.assertEqual(err_res["status"], "error")
            self.assertEqual(err_res["error"]["code"], "LLM_FAILURE")
            self.assertTrue(validate_result_schema(err_res).valid)

    def test_optional_ollama_and_payload_validation(self) -> None:
        scene = load_scene("datasets/case_a.json")
        captured: dict = {}

        def fake_ollama_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
            captured["url"] = url
            captured["model"] = payload["model"]
            return {"choices": [{"message": {"content": json.dumps({"preference": "clearance"})}}]}

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_BASE_URL": "http://localhost:11434/v1",
                "OLLAMA_MODEL": "llama3.1",
            },
            clear=False,
        ):
            intent, note = interpret_request(
                "Greatest clearance please",
                scene,
                post_fn=fake_ollama_post,
            )
        self.assertIsNone(note)
        self.assertEqual(intent.provider_used, "ollama")
        self.assertEqual(intent.preference, "clearance")
        self.assertEqual(captured["model"], "llama3.1")

        # Invalid numeric field from LLM raises LLMClientError
        with self.assertRaises(LLMClientError):
            validate_and_parse_llm_payload({"max_distance": -5}, "openai")

    def test_max_12_attempts_and_one_attempt_per_generator_validation(self) -> None:
        scene = Scene(
            id="staggered_wall",
            bounds=Bounds3D((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)),
            start=(1.0, 5.0, 2.0),
            goal=(9.0, 5.0, 2.0),
            max_altitude=10.0,
            max_distance=30.0,
            clearance=0.5,
            obstacles=(
                ObstacleBox("O_LOW", (4.0, 0.0, 0.0), (6.0, 10.0, 5.5)),
                ObstacleBox("O_HIGH", (4.2, 0.0, 5.0), (6.2, 10.0, 10.0)),
            ),
            preference="shortest",
        )
        constraints = Constraints(
            start=scene.start,
            goal=scene.goal,
            max_altitude=scene.max_altitude,
            max_distance=scene.max_distance,
            clearance=scene.clearance,
            obstacle_ids=("O_LOW", "O_HIGH"),
        )
        # Passing max_attempts=50 must still be strictly capped at MAX_ATTEMPTS (12)
        outcome = plan_routes(scene, constraints, "shortest", requested_count=3, max_attempts=50)
        self.assertEqual(MAX_ATTEMPTS, 12)
        self.assertEqual(outcome.attempts, 12)
        attempt_steps = [t for t in outcome.trace if t["tool"] == "plan_and_validate_route"]
        self.assertEqual(len(attempt_steps), outcome.attempts)
        # Because two staggered walls form the barrier (neither alone spans full z),
        # planner must NOT falsely report proven infeasibility — it reports not_found (budget_exhausted)!
        self.assertEqual(outcome.status, "not_found")
        self.assertIsNotNone(outcome.shortfall)
        self.assertEqual(outcome.shortfall["kind"], "budget_exhausted")
        self.assertEqual(outcome.shortfall["code"], "SEARCH_BUDGET_EXHAUSTED")

    def test_max_3_tool_call_retries_and_tool_failure_error(self) -> None:
        self.assertEqual(MAX_TOOL_RETRIES, 3)
        scene = load_scene("datasets/case_a.json")

        # 1. Fails 3 times, succeeds on 4th invocation (3rd retry) -> recovers!
        calls_flaky = {"count": 0}

        def flaky_plan(**kwargs):
            calls_flaky["count"] += 1
            if calls_flaky["count"] <= 3:
                raise RuntimeError("transient planner error")
            return plan_routes(**kwargs)

        agent_ok = NavigationAgent(
            log_dir=Path(self.tmpdir.name) / "logs",
            force_deterministic=True,
            max_tool_retries=10,  # verify clamping to max 3 retries
            plan_fn=flaky_plan,
        )
        res_ok = agent_ok.run_scene(scene, "Find 3 routes.")
        self.assertEqual(calls_flaky["count"], 4)
        self.assertEqual(res_ok["status"], "ok")
        self.assertTrue(validate_result_schema(res_ok).valid)

        # 2. Fails persistently -> stops after 1 initial + 3 retries = 4 calls, emits TOOL_FAILURE
        calls_always_fail = {"count": 0}

        def broken_plan(**kwargs):
            calls_always_fail["count"] += 1
            raise RuntimeError("persistent planner crash")

        agent_err = NavigationAgent(
            log_dir=Path(self.tmpdir.name) / "logs",
            force_deterministic=True,
            max_tool_retries=10,
            plan_fn=broken_plan,
        )
        res_err = agent_err.run_scene(scene, "Find 3 routes.")
        self.assertEqual(calls_always_fail["count"], 4)
        self.assertEqual(res_err["status"], "error")
        self.assertEqual(res_err["error"]["code"], "TOOL_FAILURE")
        self.assertIsNone(res_err["recommended_route_id"])
        self.assertEqual(res_err["routes"], [])
        self.assertTrue(validate_result_schema(res_err).valid)

    def test_all_statuses_and_proven_vs_budget_exhausted_distinction(self) -> None:
        # 1. Proven START_OR_GOAL_INVALID
        scene_bad_pt = Scene(
            id="bad_endpoint",
            bounds=Bounds3D((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)),
            start=(5.0, 5.0, 2.0),  # inside O1
            goal=(9.0, 5.0, 2.0),
            max_altitude=9.0,
            max_distance=30.0,
            clearance=0.5,
            obstacles=(ObstacleBox("O1", (4.0, 3.0, 0.0), (6.0, 7.0, 5.0)),),
            preference="shortest",
        )
        r_bad_pt = self.agent.run_scene(scene_bad_pt, "Find routes.", reset_session=True)
        self.assertEqual(r_bad_pt["status"], "infeasible")
        self.assertEqual(r_bad_pt["shortfall"]["kind"], "proven")
        self.assertEqual(r_bad_pt["shortfall"]["code"], "START_OR_GOAL_INVALID")
        self.assertTrue(validate_result_schema(r_bad_pt).valid)

        # 2. Unprovable tight distance (Case A with max_distance=9.9: slab LB is 9.434 <= 9.9,
        # yet shortest valid grid detour is 10.063 > 9.9) -> MUST be not_found (budget_exhausted), NOT infeasible!
        r_tight_unproven = self.agent.run_scene_file(
            "datasets/case_a.json",
            "Set max distance to 9.9 and find routes.",
            reset_session=True,
        )
        self.assertEqual(r_tight_unproven["status"], "not_found")
        self.assertEqual(r_tight_unproven["shortfall"]["kind"], "budget_exhausted")
        self.assertEqual(r_tight_unproven["shortfall"]["code"], "SEARCH_BUDGET_EXHAUSTED")
        self.assertTrue(validate_result_schema(r_tight_unproven).valid)

        # 3. Proven partial (empty corridor with straight_dist=8.0, max_distance=8.4 -> semi-minor 1.28m < 1.5m)
        scene_ellipsoid = Scene(
            id="ellipsoid_single",
            bounds=Bounds3D((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)),
            start=(1.0, 5.0, 2.0),
            goal=(9.0, 5.0, 2.0),
            max_altitude=9.0,
            max_distance=8.4,
            clearance=0.5,
            obstacles=(),
            preference="shortest",
        )
        r_partial_proven = self.agent.run_scene(scene_ellipsoid, "Find 3 routes.", reset_session=True)
        self.assertEqual(r_partial_proven["status"], "partial")
        self.assertEqual(len(r_partial_proven["routes"]), 1)
        self.assertEqual(r_partial_proven["shortfall"]["kind"], "proven")
        self.assertEqual(r_partial_proven["shortfall"]["code"], "FEWER_DISTINCT_ROUTES_EXIST")
        self.assertTrue(validate_result_schema(r_partial_proven).valid)

        # 4. Budget-exhausted partial (planner capped at max_attempts=2 on Case B -> 2 routes found, budget exhausted)
        scene_b = load_scene("datasets/case_b.json")
        constraints_b = Constraints(
            start=scene_b.start,
            goal=scene_b.goal,
            max_altitude=scene_b.max_altitude,
            max_distance=scene_b.max_distance,
            clearance=scene_b.clearance,
            obstacle_ids=tuple(o.id for o in scene_b.obstacles),
        )
        out_partial_budget = plan_routes(scene_b, constraints_b, "shortest", requested_count=3, max_attempts=2)
        self.assertEqual(out_partial_budget.status, "partial")
        self.assertEqual(out_partial_budget.attempts, 2)
        self.assertEqual(len(out_partial_budget.routes), 1)
        self.assertEqual(out_partial_budget.shortfall["kind"], "budget_exhausted")
        self.assertEqual(out_partial_budget.shortfall["code"], "SEARCH_BUDGET_EXHAUSTED")

    def test_schema_validator_rejects_non_compliant_results(self) -> None:
        base = self.agent.run_scene_file("datasets/case_a.json", "Find 3 routes.")
        self.assertTrue(validate_result_schema(base).valid)

        # Missing shortfall on partial
        bad_partial = dict(base, status="partial", routes=base["routes"][:2])
        self.assertFalse(validate_result_schema(bad_partial).valid)

        # Wrong shortfall.kind on not_found (must be budget_exhausted, not proven)
        bad_nf = dict(
            base,
            status="not_found",
            routes=[],
            recommended_route_id=None,
            shortfall={"kind": "proven", "code": "SEARCH_BUDGET_EXHAUSTED", "reason": "No path found in search."},
        )
        self.assertFalse(validate_result_schema(bad_nf).valid)

        # >30 waypoints violates schema
        bad_wps = dict(base)
        bad_wps["routes"] = [dict(base["routes"][0], waypoints=[[1, 5, 2]] * 31)] + base["routes"][1:]
        self.assertFalse(validate_result_schema(bad_wps).valid)

        # recommended_route_id mismatch
        bad_rec = dict(base, recommended_route_id="R2")
        self.assertFalse(validate_result_schema(bad_rec).valid)


if __name__ == "__main__":
    unittest.main()
