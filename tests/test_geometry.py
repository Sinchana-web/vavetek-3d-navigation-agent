"""Unit tests for the deterministic 3D geometry engine."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from geometry.engine import (
    TOLERANCE,
    euclidean_distance,
    min_route_obstacle_clearance,
    point_in_bounds,
    point_to_box_distance,
    route_length,
    segment_in_bounds,
    segment_to_box_distance,
    segment_within_altitude,
    validate_route,
)
from geometry.models import Bounds3D, Constraints, ObstacleBox
from tools.scene_loader import load_scene


class TestGeometryEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = Bounds3D(min_pt=(0.0, 0.0, 0.0), max_pt=(10.0, 10.0, 10.0))
        self.box = ObstacleBox(
            id="O1", min_pt=(4.0, 3.0, 0.0), max_pt=(6.0, 7.0, 5.0)
        )

    def test_euclidean_distance_and_route_length(self) -> None:
        self.assertAlmostEqual(
            euclidean_distance((1.0, 2.0, 3.0), (4.0, 6.0, 3.0)), 5.0, places=9
        )
        wps = [(0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (3.0, 4.0, 12.0)]
        self.assertAlmostEqual(route_length(wps), 17.0, places=9)

    def test_point_and_segment_bounds_and_altitude(self) -> None:
        self.assertTrue(point_in_bounds((0.0, 10.0, 5.0), self.bounds))
        self.assertFalse(point_in_bounds((-0.01, 5.0, 5.0), self.bounds))
        self.assertTrue(
            segment_in_bounds((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), self.bounds)
        )
        self.assertFalse(
            segment_in_bounds((1.0, 5.0, 2.0), (10.1, 5.0, 2.0), self.bounds)
        )
        self.assertTrue(
            segment_within_altitude((1.0, 5.0, 2.0), (9.0, 5.0, 4.0), self.bounds, 4.0)
        )
        self.assertFalse(
            segment_within_altitude((1.0, 5.0, 2.0), (9.0, 5.0, 4.01), self.bounds, 4.0)
        )

    def test_point_and_segment_to_box_distance(self) -> None:
        # Point inside box
        self.assertAlmostEqual(point_to_box_distance((5.0, 5.0, 2.0), self.box), 0.0)
        # Point outside diagonal corner (3, 2, 6) -> dx=1, dy=1, dz=1
        self.assertAlmostEqual(
            point_to_box_distance((3.0, 2.0, 6.0), self.box),
            math.sqrt(3.0),
            places=9,
        )
        # Segment piercing the box
        self.assertAlmostEqual(
            segment_to_box_distance((1.0, 5.0, 2.0), (9.0, 5.0, 2.0), self.box),
            0.0,
            places=9,
        )
        # Segment grazing outside face y=7.5 (clearance 0.5)
        self.assertAlmostEqual(
            segment_to_box_distance((3.5, 7.5, 2.0), (6.5, 7.5, 2.0), self.box),
            0.5,
            places=9,
        )
        # Diagonal segment closest to box corner (4, 7) at midpoint:
        # Segment from (3, 7) to (4, 8) passes closest to (4, 7) at distance 1/sqrt(2)
        self.assertAlmostEqual(
            segment_to_box_distance((3.0, 7.0, 2.0), (4.0, 8.0, 2.0), self.box),
            math.sqrt(0.5),
            places=9,
        )

    def test_exact_clearance_boundary_touching_is_valid(self) -> None:
        scene = load_scene("datasets/case_a.json")
        constraints = Constraints(
            start=scene.start,
            goal=scene.goal,
            max_altitude=scene.max_altitude,
            max_distance=scene.max_distance,
            clearance=0.5,
            obstacle_ids=("O1",),
        )
        # Exact 0.5m clearance along y=7.5 (O1.max.y=7.0)
        wps_exact = [(1.0, 5.0, 2.0), (3.5, 7.5, 2.0), (6.5, 7.5, 2.0), (9.0, 5.0, 2.0)]
        res_exact = validate_route(wps_exact, scene, constraints, tol=TOLERANCE)
        self.assertTrue(res_exact.valid)
        self.assertAlmostEqual(res_exact.min_clearance_m, 0.5, places=3)

        # Within 1e-6 tolerance (0.5 - 5e-7)
        wps_tol = [
            (1.0, 5.0, 2.0),
            (3.5, 7.5 - 5e-7, 2.0),
            (6.5, 7.5 - 5e-7, 2.0),
            (9.0, 5.0, 2.0),
        ]
        res_tol = validate_route(wps_tol, scene, constraints, tol=TOLERANCE)
        self.assertTrue(res_tol.valid)

        # Violating clearance beyond 1e-6 (0.499m)
        wps_bad = [(1.0, 5.0, 2.0), (3.5, 7.499, 2.0), (6.5, 7.499, 2.0), (9.0, 5.0, 2.0)]
        res_bad = validate_route(wps_bad, scene, constraints, tol=TOLERANCE)
        self.assertFalse(res_bad.valid)
        self.assertIn("obstacle_clearance", res_bad.failed_checks)

    def test_segment_violation_caught_even_if_waypoints_are_clear(self) -> None:
        # Waypoints (3, 5, 2) and (7, 5, 2) are both 1.0m away from O1=[4..6, 3..7, 0..5],
        # yet the straight segment between them passes directly through O1!
        scene = load_scene("datasets/case_a.json")
        constraints = Constraints(
            start=(1.0, 5.0, 2.0),
            goal=(9.0, 5.0, 2.0),
            max_altitude=9.0,
            max_distance=30.0,
            clearance=0.5,
            obstacle_ids=("O1",),
        )
        wps = [(1.0, 5.0, 2.0), (3.0, 5.0, 2.0), (7.0, 5.0, 2.0), (9.0, 5.0, 2.0)]
        res = validate_route(wps, scene, constraints)
        self.assertFalse(res.valid)
        self.assertEqual(res.min_clearance_m, 0.0)
        self.assertIn("obstacle_clearance", res.failed_checks)

    def test_matches_sample_result_case_a_metrics(self) -> None:
        scene = load_scene("datasets/case_a.json")
        sample = json.loads(
            Path("examples/sample_result_case_a.json").read_text(encoding="utf-8")
        )
        ca = sample["constraints_applied"]
        constraints = Constraints(
            start=tuple(ca["start"]),
            goal=tuple(ca["goal"]),
            max_altitude=float(ca["max_altitude"]),
            max_distance=float(ca["max_distance"]),
            clearance=float(ca["clearance"]),
            obstacle_ids=tuple(ca["obstacle_ids"]),
        )
        for route in sample["routes"]:
            wps = [tuple(p) for p in route["waypoints"]]
            rep = validate_route(wps, scene, constraints)
            self.assertTrue(rep.valid)
            self.assertAlmostEqual(rep.length_m, route["length_m"], places=3)
            self.assertAlmostEqual(rep.min_clearance_m, route["min_clearance_m"], places=3)

        # Verify rejected route X1 fails obstacle_clearance
        x1 = sample["rejected_routes"][0]
        x1_rep = validate_route([tuple(p) for p in x1["waypoints"]], scene, constraints)
        self.assertFalse(x1_rep.valid)
        self.assertEqual(list(x1_rep.failed_checks), x1["failed_checks"])

    def test_empty_obstacles_clearance(self) -> None:
        clr = min_route_obstacle_clearance(
            [(1.0, 5.0, 2.0), (9.0, 5.0, 2.0)], (), self.bounds
        )
        self.assertAlmostEqual(clr, 1.0, places=9)

    def test_thirty_waypoint_limit_and_distance_altitude_checks(self) -> None:
        from geometry.models import Scene

        scene = Scene(
            id="open_corridor",
            bounds=self.bounds,
            start=(1.0, 5.0, 2.0),
            goal=(9.0, 5.0, 2.0),
            max_altitude=4.0,
            max_distance=10.0,
            clearance=0.5,
            obstacles=(),
            preference="shortest",
        )
        constraints = Constraints(
            start=(1.0, 5.0, 2.0),
            goal=(9.0, 5.0, 2.0),
            max_altitude=4.0,
            max_distance=10.0,
            clearance=0.5,
            obstacle_ids=(),
        )
        # Exactly 30 waypoints along straight line -> valid
        wps_30 = [(1.0 + (8.0 * i) / 29.0, 5.0, 2.0) for i in range(30)]
        self.assertEqual(len(wps_30), 30)
        res_30 = validate_route(wps_30, scene, constraints)
        self.assertTrue(res_30.valid)

        # 31 waypoints -> invalid
        wps_31 = [(1.0 + (8.0 * i) / 30.0, 5.0, 2.0) for i in range(31)]
        self.assertEqual(len(wps_31), 31)
        res_31 = validate_route(wps_31, scene, constraints)
        self.assertFalse(res_31.valid)

        # Altitude violation at intermediate point
        res_alt = validate_route(
            [(1.0, 5.0, 2.0), (5.0, 5.0, 4.01), (9.0, 5.0, 2.0)],
            scene,
            constraints,
        )
        self.assertFalse(res_alt.valid)
        self.assertIn("altitude", res_alt.failed_checks)

        # Distance violation
        res_dist = validate_route(
            [(1.0, 5.0, 2.0), (5.0, 9.0, 2.0), (9.0, 5.0, 2.0)],
            scene,
            constraints,
        )
        self.assertFalse(res_dist.valid)
        self.assertIn("distance", res_dist.failed_checks)

    def test_exact_bidirectional_route_distinctness_0_02m_and_1_5m(self) -> None:
        from geometry.engine import (
            are_routes_distinct,
            bidirectional_route_separation,
            sample_polyline_by_step,
        )

        # Sampling step <= 0.02m on a 1.0m segment produces >= 51 samples
        samples = sample_polyline_by_step([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], step_m=0.02)
        self.assertGreaterEqual(len(samples), 51)

        route_a = [(1.0, 5.0, 2.0), (5.0, 5.0, 2.0), (9.0, 5.0, 2.0)]
        route_b_exact = [(1.0, 5.0, 2.0), (5.0, 6.5, 2.0), (9.0, 5.0, 2.0)]
        d_ab, d_ba = bidirectional_route_separation(route_a, route_b_exact, step_m=0.02)
        # Midpoint (5, 6.5, 2) is 1.5m from route_a, and (5, 5, 2) on route_a is < 1.5m from tilted segments of route_b!
        # Let's test both parallel corridor separation (exact 1.5m in BOTH directions) and asymmetric!
        route_p1 = [(1.0, 5.0, 2.0), (3.0, 5.0, 2.0), (7.0, 5.0, 2.0), (9.0, 5.0, 2.0)]
        route_p2 = [(1.0, 5.0, 2.0), (3.0, 6.5, 2.0), (7.0, 6.5, 2.0), (9.0, 5.0, 2.0)]
        p_ab, p_ba = bidirectional_route_separation(route_p1, route_p2, step_m=0.02)
        self.assertGreaterEqual(p_ab, 1.5 - 1e-6)
        self.assertGreaterEqual(p_ba, 1.5 - 1e-6)
        self.assertTrue(are_routes_distinct(route_p1, route_p2, step_m=0.02, min_separation_m=1.5))

        # 1.49m separation -> NOT distinct
        route_close = [(1.0, 5.0, 2.0), (3.0, 6.49, 2.0), (7.0, 6.49, 2.0), (9.0, 5.0, 2.0)]
        self.assertFalse(are_routes_distinct(route_p1, route_close, step_m=0.02, min_separation_m=1.5))

        # Asymmetric route: B bulges out 2.0m at one vertex so max(B->A) >= 1.5m,
        # yet A stays within < 1.5m of B everywhere (because midpoint of A is closer to the tilted B segment)!
        # Let A be straight line y=5, B go (1,5)->(5,6.5)->(9,5):
        # Distance from (5,6.5) on B to straight line A is exact 1.5m,
        # whereas (5,5) on A projects orthogonally onto segment (1,5)->(5,6.5) at distance 4*1.5/sqrt(4^2+1.5^2) = 1.403m < 1.5m!
        self.assertGreaterEqual(d_ba, 1.5 - 1e-6)
        self.assertLess(d_ab, 1.45)
        self.assertFalse(are_routes_distinct(route_a, route_b_exact, step_m=0.02, min_separation_m=1.5))

    def test_exact_tie_breaking_rules(self) -> None:
        from geometry.engine import rank_route_candidates

        # 1. Primary tie within 0.001m -> secondary metric breaks tie
        cands_secondary = [
            {
                "waypoints": [(1.0, 5.0, 2.0), (5.0, 7.0, 2.0), (9.0, 5.0, 2.0)],
                "length_m": 10.000,
                "min_clearance_m": 0.6,
            },
            {
                "waypoints": [(1.0, 5.0, 2.0), (5.0, 3.0, 2.0), (9.0, 5.0, 2.0)],
                "length_m": 10.001,
                "min_clearance_m": 1.2,
            },
        ]
        ranked_short = rank_route_candidates(cands_secondary, preference="shortest", primary_tol_m=0.001)
        # Within 0.001m on length_m -> higher clearance wins
        self.assertAlmostEqual(ranked_short[0]["min_clearance_m"], 1.2)

        # Outside 0.001m (0.002m apart) -> strictly shorter wins despite lower clearance
        cands_outside = [
            dict(cands_secondary[0], length_m=10.000),
            dict(cands_secondary[1], length_m=10.002),
        ]
        ranked_strict = rank_route_candidates(cands_outside, preference="shortest", primary_tol_m=0.001)
        self.assertAlmostEqual(ranked_strict[0]["length_m"], 10.000)

        # 2. Primary + secondary tied within tolerance -> fewer waypoints wins
        cands_wps = [
            {
                "waypoints": [(1.0, 5.0, 2.0), (3.0, 2.0, 2.0), (7.0, 2.0, 2.0), (9.0, 5.0, 2.0)],
                "length_m": 10.0,
                "min_clearance_m": 1.0,
            },
            {
                "waypoints": [(1.0, 5.0, 2.0), (5.0, 8.0, 2.0), (9.0, 5.0, 2.0)],
                "length_m": 10.0,
                "min_clearance_m": 1.0,
            },
        ]
        ranked_wps = rank_route_candidates(cands_wps, preference="shortest", primary_tol_m=0.001)
        self.assertEqual(len(ranked_wps[0]["waypoints"]), 3)

        # 3. Primary + secondary + waypoint count tied -> lexicographic order wins
        cands_lex = [
            {
                "waypoints": [(1.0, 5.0, 2.0), (5.0, 7.5, 2.0), (9.0, 5.0, 2.0)],
                "length_m": 10.0,
                "min_clearance_m": 0.5,
            },
            {
                "waypoints": [(1.0, 5.0, 2.0), (5.0, 2.5, 2.0), (9.0, 5.0, 2.0)],
                "length_m": 10.0,
                "min_clearance_m": 0.5,
            },
        ]
        ranked_lex = rank_route_candidates(cands_lex, preference="clearance", primary_tol_m=0.001)
        self.assertEqual(ranked_lex[0]["waypoints"][1][1], 2.5)


if __name__ == "__main__":
    unittest.main()
