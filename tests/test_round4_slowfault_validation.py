"""Offline and optional raw-cache tests for Round 4 slow-fault UCR confirmation.

Run with:
    python3 -m unittest tests/test_round4_slowfault_validation.py -v
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_round4_slowfault_validation as mod  # noqa: E402

RAW_ZIP_PATH = os.path.join(mod.CACHE_DIR, mod.DATASET_ZIP_NAME)


class TestRound4SlowfaultValidationOffline(unittest.TestCase):
    def test_preregistration_hash_matches(self):
        path = os.path.join(ROOT, mod.PREREGISTRATION_REL_PATH)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(mod._sha256_file(path), mod.PREREGISTRATION_SHA256)

    def test_v10_constants_untouched(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_derived_table_schema_and_pins(self):
        with open(mod.DEFAULT_DERIVED, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.assertEqual(d["source"]["archive_bytes"], mod.DATASET_ZIP_BYTES)
        self.assertEqual(d["source"]["archive_sha256"], mod.DATASET_ZIP_SHA256)
        self.assertEqual(d["source"]["series_count"], 250)
        self.assertEqual(d["source"]["window_count"], 500)
        self.assertEqual(len(d["series"]), 250)

    def test_report_rebuilds_deterministically_and_matches_committed(self):
        rebuilt1 = mod.build_report(loaded_from=mod.DEFAULT_DERIVED, out_path=None)
        rebuilt2 = mod.build_report(loaded_from=mod.DEFAULT_DERIVED, out_path=None)
        self.assertEqual(rebuilt1, rebuilt2)
        with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(rebuilt1, committed)

    def test_disclaimer_and_verdict_numbers(self):
        with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertIn("exploratory retrospective mapping of public data", rep["disclaimer"].lower())
        self.assertIn("not a safety or certification result", rep["disclaimer"].lower())

        self.assertEqual(rep["verdict"]["outcome"], "CONFIRMED")
        self.assertTrue(rep["verdict"]["criteria"]["detection_improved_over_v1"])
        self.assertTrue(rep["verdict"]["criteria"]["matched_normal_far_le_10pct"])
        self.assertTrue(rep["verdict"]["criteria"]["delta_auc_ci95_low_gt_0"])

        fb = rep["full_benchmark_500_windows"]
        self.assertEqual(fb["aq_v1_0"]["anomaly_detection"]["k"], 3)
        self.assertEqual(fb["aq_v1_0"]["normal_false_alarm"]["k"], 0)
        self.assertEqual(fb["slowfault_drift_adjusted"]["anomaly_detection"]["k"], 13)
        self.assertEqual(fb["slowfault_drift_adjusted"]["normal_false_alarm"]["k"], 1)
        self.assertEqual(fb["paired_auc"]["auc_v1"], 0.5868)
        self.assertEqual(fb["paired_auc"]["auc_cand"], 0.6069)
        self.assertEqual(fb["paired_auc"]["delta_cand_minus_v1"], 0.0201)

    @unittest.skipUnless(os.path.isfile(RAW_ZIP_PATH), "Raw UCR archive not present in CI")
    def test_raw_cache_extraction_matches_committed_derived(self):
        fresh = mod.extract_derived(cache_dir=mod.CACHE_DIR, out_path=None)
        with open(mod.DEFAULT_DERIVED, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(fresh, committed)


if __name__ == "__main__":
    unittest.main()
