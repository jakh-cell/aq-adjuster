#!/usr/bin/env python3
"""Tests for aq_droid_validation.py (DROID Franka Panda episode metadata mapping).

These tests run fully offline using the committed compact derived aggregate table
examples/droid_derived.json (built from the pinned SHA-256-verified Hugging Face
metadata Parquet files). Checks against the cached raw Parquet files run only when
they are cached locally and are skipped otherwise.
"""
import copy
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_droid_validation as dv  # noqa: E402
import aq_formula  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_droid_validation.json")
DERIVED = os.path.join(ROOT, "examples", "droid_derived.json")
RAW_SUCC = os.path.join(dv.CACHE_DIR, dv.SUCCESS_FILE)
RAW_FAIL = os.path.join(dv.CACHE_DIR, dv.FAILURE_FILE)


def sample_row(**overrides):
    row = {
        "unit": "TEST_LAB",
        "episodes": 100,
        "successes": 80,
        "failures": 20,
        "fail_overruns_gt_p75": 4,
        "post_fail_transitions": 20,
        "post_fail_recoveries": 14,
        "unique_collectors": 4,
        "unique_days": 10,
        "unique_rigs": 1,
        "effective_collectors": 4.0,
        "effective_days": 10.0,
        "first_half_episodes": 50,
        "first_half_successes": 40,
        "second_half_episodes": 50,
        "second_half_successes": 40,
    }
    row.update(overrides)
    return row


class TestFormulaAndMapping(unittest.TestCase):
    def test_formula_unchanged(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_failure_detection_is_honest_neutral_default(self):
        dims = dv.dimension_scores_for_row(sample_row())
        self.assertEqual(dims["failure_detection"], 50.0)
        self.assertFalse(dv.MAPPING["failure_detection"]["observable"])

    def test_dimension_scores_exact(self):
        dims = dv.dimension_scores_for_row(sample_row())
        self.assertEqual(dims["failure_detection"], 50.0)
        self.assertEqual(dims["containment"], 80.0)
        self.assertEqual(dims["recovery"], 70.0)
        self.assertEqual(dims["diversity_independence"], 100.0)
        self.assertEqual(dims["collective_learning"], 50.0)
        self.assertEqual(dims["useful_function"], 80.0)

    def test_zero_failures_edge_case(self):
        dims = dv.dimension_scores_for_row(
            sample_row(
                successes=100,
                failures=0,
                fail_overruns_gt_p75=0,
                post_fail_transitions=0,
                post_fail_recoveries=0,
                first_half_successes=50,
                second_half_successes=50,
            )
        )
        self.assertEqual(dims["containment"], 100.0)
        self.assertEqual(dims["recovery"], 50.0)
        self.assertEqual(dims["useful_function"], 100.0)

    def test_recovery_bottleneck_triggers_and_caps(self):
        u = dv.score_unit(sample_row(post_fail_transitions=20, post_fail_recoveries=4))
        self.assertEqual(u["dimension_scores"]["Recovery"], 20.0)
        self.assertTrue(u["bottleneck_triggered"])
        self.assertEqual(u["bottleneck_alert"], "Recovery (20.0/100)")
        self.assertLess(u["bottleneck_adjusted_aq"], u["linear_aq"])

    def test_invalid_counts_rejected(self):
        with self.assertRaises(ValueError):
            dv.dimension_scores_for_row(sample_row(successes=90, failures=20))
        with self.assertRaises(ValueError):
            dv.dimension_scores_for_row(sample_row(fail_overruns_gt_p75=25))
        with self.assertRaises(ValueError):
            dv.dimension_scores_for_row(sample_row(post_fail_recoveries=25))

    def test_wilson_and_correlations(self):
        w = dv.wilson_95_ci(14, 30)
        self.assertEqual(w["k"], 14)
        self.assertEqual(w["n"], 30)
        self.assertAlmostEqual(w["rate"], 0.4667, places=4)
        self.assertLess(w["low_95"], w["rate"])
        self.assertGreater(w["high_95"], w["rate"])
        self.assertAlmostEqual(dv.pearson_r([1, 2, 3, 4], [4, 3, 2, 1]), -1.0, places=4)
        self.assertAlmostEqual(dv.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=4)


class TestCommittedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.derived = dv.load_derived(DERIVED)
        cls.rebuilt = dv.build_report(cls.derived)

    def test_counts_and_exclusions(self):
        c = self.rebuilt["records"]["counts"]
        self.assertEqual(c["raw_success_rows"], 53282)
        self.assertEqual(c["raw_failure_rows"], 13747)
        self.assertEqual(c["raw_total_rows"], 67029)
        self.assertEqual(c["excluded_conflicting_uuids"], 36)
        self.assertEqual(c["clean_episodes"], 66957)
        self.assertEqual(c["clean_successes"] + c["clean_failures"], c["clean_episodes"])
        self.assertEqual(c["labs_scored"], 13)
        self.assertEqual(c["lab_months_scored"], 76)
        self.assertEqual(c["lab_months_excluded"], 1)

    def test_deterministic(self):
        again = dv.build_report(dv.load_derived(DERIVED))
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.rebuilt, sort_keys=True))

    def test_committed_report_rebuilds_exactly(self):
        with open(REPORT, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(json.dumps(committed, sort_keys=True), json.dumps(self.rebuilt, sort_keys=True))

    def test_schema_disclaimer_license_and_hashes(self):
        with open(REPORT, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for key in [
            "report",
            "script_version",
            "copyright",
            "disclaimer",
            "source",
            "records",
            "mapping",
            "formula",
            "labs",
            "lab_months",
            "pooled",
            "ground_truth_analysis",
            "hypothesis",
        ]:
            self.assertIn(key, rep)
        self.assertIn("exploratory retrospective mapping of public data", rep["disclaimer"].lower())
        self.assertIn("not a safety or certification result", rep["disclaimer"].lower())
        self.assertIn("CC-BY-4.0", rep["source"]["license"])
        self.assertIn("Khazatsky", rep["source"]["citation"])
        ms = rep["source"]["metadata_sources"]
        self.assertEqual(ms["success"]["sha256"], dv.SUCCESS_SHA256)
        self.assertEqual(ms["success"]["bytes"], dv.SUCCESS_BYTES)
        self.assertEqual(ms["failure"]["sha256"], dv.FAILURE_SHA256)
        self.assertEqual(ms["failure"]["bytes"], dv.FAILURE_BYTES)

        for u in rep["labs"] + rep["lab_months"] + [rep["pooled"]]:
            scores = [u["dimension_scores"][aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS]
            self.assertTrue(all(0.0 <= s <= 100.0 for s in scores))
            check = aq_formula.compute_aq(scores, u["evidence_confidence_pct"])
            self.assertEqual(check["linear_aq"], u["linear_aq"])
            self.assertEqual(check["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"])
            self.assertEqual(min(scores) < 35.0, u["bottleneck_triggered"])
            self.assertLessEqual(u["bottleneck_adjusted_aq"], u["linear_aq"])

    def test_tampered_derived_rejected(self):
        bad = copy.deepcopy(self.derived)
        bad["derived_from"]["files"]["success"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            dv.validate_derived(bad)
        bad2 = copy.deepcopy(self.derived)
        bad2["derived_from"]["files"]["failure"]["revision"] = "deadbeef"
        with self.assertRaises(ValueError):
            dv.validate_derived(bad2)

    def test_cli_offline_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "droid.json")
            rc = dv.main(["--derived", DERIVED, "--out", out])
            self.assertEqual(rc, 0)
            with open(out, "r", encoding="utf-8") as f:
                written = json.load(f)
            self.assertEqual(json.dumps(written, sort_keys=True), json.dumps(self.rebuilt, sort_keys=True))


@unittest.skipUnless(
    os.path.isfile(RAW_SUCC) and os.path.isfile(RAW_FAIL),
    "raw DROID metadata Parquets not cached locally",
)
class TestRawCachedParquets(unittest.TestCase):
    def test_cached_parquet_hashes_and_sizes(self):
        s_sha, s_bytes = dv.sha256_file(RAW_SUCC)
        f_sha, f_bytes = dv.sha256_file(RAW_FAIL)
        self.assertEqual(s_sha, dv.SUCCESS_SHA256)
        self.assertEqual(s_bytes, dv.SUCCESS_BYTES)
        self.assertEqual(f_sha, dv.FAILURE_SHA256)
        self.assertEqual(f_bytes, dv.FAILURE_BYTES)


if __name__ == "__main__":
    unittest.main()
