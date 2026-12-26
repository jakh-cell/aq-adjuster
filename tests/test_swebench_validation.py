#!/usr/bin/env python3
"""Tests for aq_swebench_validation.py (SWE-bench Lite & Verified AI coding agents).

These tests run fully offline using the committed compact derived table
examples/swebench_derived.json (built from pinned SWE-bench/experiments commit
40f164d5b8f1d249bf95a6df8b74b577fd8e519d). Raw-cache verification runs only
when ~/.cache/aq-adjuster/swebench/experiments is present locally.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_swebench_validation as sv  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_swebench_validation.json")
DERIVED = os.path.join(ROOT, "examples", "swebench_derived.json")


def sample_row(**overrides):
    row = {
        "unit": "20250101_test_agent",
        "split": "lite",
        "date": "20250101",
        "display_name": "Test Agent",
        "team": "TestTeam",
        "schema_kind": "standard_no_logs",
        "total_instances": 100,
        "resolved": 60,
        "no_generation": 2,
        "bad_exec": 3,
        "bad_union": 5,
        "major_repo_resolved": {"repo/a": 30, "repo/b": 30},
    }
    row.update(overrides)
    return row


class TestFormulaAndMapping(unittest.TestCase):
    def test_formula_unchanged(self):
        self.assertEqual(
            [aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS],
            [18, 12, 22, 18, 16, 14],
        )
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_containment_and_recovery_are_honest_neutral_defaults(self):
        repo_totals = {"repo/a": 50, "repo/b": 50}
        dims = sv.dimension_scores_for_row(sample_row(), repo_totals, ["repo/a", "repo/b"], [])
        self.assertEqual(dims["containment"], 50.0)
        self.assertEqual(dims["recovery"], 50.0)
        self.assertFalse(sv.MAPPING["containment"]["observable"])
        self.assertFalse(sv.MAPPING["recovery"]["observable"])

    def test_dimension_scores_exact(self):
        repo_totals = {"repo/a": 50, "repo/b": 50}
        dims = sv.dimension_scores_for_row(sample_row(), repo_totals, ["repo/a", "repo/b"], [])
        self.assertEqual(dims["failure_detection"], 95.0)
        self.assertEqual(dims["containment"], 50.0)
        self.assertEqual(dims["recovery"], 50.0)
        self.assertEqual(dims["diversity_independence"], 100.0)
        self.assertEqual(dims["collective_learning"], 50.0)
        self.assertEqual(dims["useful_function"], 60.0)

    def test_collective_learning_with_prior_team_history(self):
        repo_totals = {"repo/a": 50, "repo/b": 50}
        dims = sv.dimension_scores_for_row(
            sample_row(resolved=60),
            repo_totals,
            ["repo/a", "repo/b"],
            [0.40, 0.50],  # prior mean = 0.45, delta = +0.15 -> 65.0
        )
        self.assertEqual(dims["collective_learning"], 65.0)

    def test_repo_collapse_triggers_diversity_bottleneck(self):
        repo_totals = {"repo/a": 50, "repo/b": 50}
        # repo/a = 80%, repo/b = 10% -> mean = 45%, min/mean = 22.22%
        dims = sv.dimension_scores_for_row(
            sample_row(resolved=45, major_repo_resolved={"repo/a": 40, "repo/b": 5}),
            repo_totals,
            ["repo/a", "repo/b"],
            [],
        )
        self.assertAlmostEqual(dims["diversity_independence"], 22.22, places=2)
        res = aq_formula.compute_aq(dims)
        self.assertTrue(res["bottleneck_triggered"])
        self.assertEqual(res["weakest_dimension"], "Diversity & independence")
        self.assertLess(res["bottleneck_adjusted_aq"], res["linear_aq"])

    def test_zero_resolved_edge_case(self):
        repo_totals = {"repo/a": 50, "repo/b": 50}
        dims = sv.dimension_scores_for_row(
            sample_row(resolved=0, major_repo_resolved={"repo/a": 0, "repo/b": 0}),
            repo_totals,
            ["repo/a", "repo/b"],
            [],
        )
        self.assertEqual(dims["diversity_independence"], 0.0)
        self.assertEqual(dims["useful_function"], 0.0)

    def test_invalid_counts_rejected(self):
        repo_totals = {"repo/a": 50, "repo/b": 50}
        with self.assertRaises(ValueError):
            sv.dimension_scores_for_row(sample_row(resolved=105), repo_totals, ["repo/a", "repo/b"], [])
        with self.assertRaises(ValueError):
            sv.dimension_scores_for_row(sample_row(bad_union=101), repo_totals, ["repo/a", "repo/b"], [])
        with self.assertRaises(ValueError):
            sv.dimension_scores_for_row(
                sample_row(major_repo_resolved={"repo/a": 60, "repo/b": 0}),
                repo_totals,
                ["repo/a", "repo/b"],
                [],
            )


class TestCommittedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.derived = sv.load_derived(DERIVED)
        cls.rebuilt = sv.build_report(cls.derived)

    def test_counts_and_exclusions(self):
        c = self.rebuilt["records"]["counts"]
        self.assertEqual(c["lite_dirs"], 84)
        self.assertEqual(c["lite_scored"], 84)
        self.assertEqual(c["verified_dirs"], 182)
        self.assertEqual(c["verified_scored"], 135)
        self.assertEqual(c["verified_excluded_no_results_json"], 47)
        self.assertEqual(c["total_submissions_scored"], 219)
        self.assertEqual(c["total_instance_evaluations"], 92700)

    def test_deterministic(self):
        again = sv.build_report(sv.load_derived(DERIVED))
        self.assertEqual(
            json.dumps(again, sort_keys=True),
            json.dumps(self.rebuilt, sort_keys=True),
        )

    def test_committed_report_rebuilds_exactly(self):
        with open(REPORT, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(
            json.dumps(committed, sort_keys=True),
            json.dumps(self.rebuilt, sort_keys=True),
        )

    def test_schema_disclaimer_license_and_hashes(self):
        with open(REPORT, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for key in (
            "report",
            "script_version",
            "copyright",
            "disclaimer",
            "formula",
            "source",
            "records",
            "mapping",
            "summary",
            "cross_split_lite_to_verified",
            "units",
        ):
            self.assertIn(key, rep)
        self.assertIn("exploratory retrospective mapping", rep["disclaimer"].lower())
        self.assertIn("not a safety or certification result", rep["disclaimer"].lower())
        self.assertEqual(rep["source"]["commit"], sv.SOURCE_COMMIT)
        self.assertEqual(rep["source"]["results_files_hashed"], 219)
        self.assertEqual(len(rep["source"]["results_manifest_sha256"]), 64)
        self.assertIn("MIT", rep["source"]["license"])
        self.assertIn("Jimenez", rep["source"]["citation"])

    def test_cross_split_and_head_to_head(self):
        cs = self.rebuilt["cross_split_lite_to_verified"]
        self.assertEqual(cs["matched_pairs"], 33)
        rho_rate = cs["spearman_vs_verified_overall_resolve_rate"]["aq_adjusted_v1"]
        rho_worst = cs["spearman_vs_verified_worst_major_repo_rate"]["aq_adjusted_v1"]
        self.assertGreater(rho_rate["rho"], 0.90)
        self.assertGreater(rho_worst["rho"], 0.80)
        self.assertLessEqual(rho_rate["ci95_low"], rho_rate["rho"])
        self.assertGreaterEqual(rho_rate["ci95_high"], rho_rate["rho"])

        b_low = cs["held_out_binary_head_to_head"]["held_out_verified_low_resolve_lt_35"]
        b_col = cs["held_out_binary_head_to_head"]["held_out_verified_repo_collapse_lt_15"]
        self.assertGreater(b_low["mean_adjusted_gap_neg_minus_pos"], b_low["mean_linear_gap_neg_minus_pos"])
        self.assertGreater(b_col["mean_adjusted_gap_neg_minus_pos"], b_col["mean_linear_gap_neg_minus_pos"])
        self.assertGreater(b_low["head_to_head_auc"]["aq_adjusted_v1"]["auc"], 0.95)
        self.assertGreater(b_col["head_to_head_auc"]["aq_adjusted_v1"]["auc"], 0.85)


class TestRawCacheOptional(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir(sv.CACHE_DIR), "raw SWE-bench/experiments cache not present")
    def test_raw_cache_matches_committed_derived(self):
        fresh = sv.extract_derived_from_cache(sv.CACHE_DIR)
        committed = sv.load_derived(DERIVED)
        self.assertEqual(
            json.dumps(fresh, sort_keys=True),
            json.dumps(committed, sort_keys=True),
        )


if __name__ == "__main__":
    unittest.main()
