"""Offline and optional raw-cache tests for AQ v1.1 CWRU confirmation validation.

Run with:
    python3 -m unittest tests/test_v11_validation.py -v
"""
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_v11_validation as mod  # noqa: E402

RAW_CACHE_DIR = os.path.expanduser("~/.cache/aq-adjuster/v11/CWRU_Bearing_NumPy/Data")


class TestV11ValidationOffline(unittest.TestCase):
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
        self.assertEqual(d["source"]["commit"], mod.DATASET_COMMIT)
        self.assertEqual(d["source"]["file_count"], mod.DATASET_FILE_COUNT)
        self.assertEqual(d["source"]["total_bytes"], mod.DATASET_TOTAL_BYTES)
        self.assertEqual(d["source"]["manifest_sha256"], mod.DATASET_MANIFEST_SHA256)
        self.assertEqual(len(d["files"]), 56)
        self.assertEqual(len(d["units"]), 562)
        self.assertEqual(sum(1 for u in d["units"] if u["label"] == 0), 70)
        self.assertEqual(sum(1 for u in d["units"] if u["label"] == 1), 492)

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
        self.assertIn("NOT YET OFFICIAL", rep["formula_status"])

        self.assertEqual(rep["verdict"]["outcome"], "CONFIRMED")
        self.assertEqual(rep["verdict"]["criteria"]["fa_drop_pp"], 100.0)
        self.assertTrue(rep["verdict"]["criteria"]["wilson_cis_non_overlapping"])
        self.assertTrue(rep["verdict"]["criteria"]["auc_ci95_low_ge_minus_0_02"])

        sc = rep["safeguard_comparison"]
        self.assertEqual(sc["aq_v1_0"]["healthy_false_alarm"]["k"], 70)
        self.assertEqual(sc["v1_1_diversity_setup_exempt"]["healthy_false_alarm"]["k"], 0)
        self.assertEqual(sc["v1_1_diversity_setup_exempt"]["faulty_detection"]["k"], 492)
        self.assertEqual(rep["score_gaps_healthy_minus_faulty"]["v1_1_diversity_setup_exempt"]["gap"], 62.91)
        self.assertEqual(rep["head_to_head"]["roc_auc"]["v1_1_diversity_setup_exempt"]["roc_auc"], 1.0)

    @unittest.skipUnless(os.path.isdir(RAW_CACHE_DIR), "Raw CWRU cache not present in CI")
    def test_raw_cache_extract_matches_committed_derived(self):
        extracted = mod.extract_derived_from_dir(RAW_CACHE_DIR, out_path=None)
        with open(mod.DEFAULT_DERIVED, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(extracted, committed)


if __name__ == "__main__":
    unittest.main()
