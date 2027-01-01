"""Offline and optional raw-cache tests for Round 4 v1.1 Solar PV confirmation.

Run with:
    python3 -m unittest tests/test_round4_v11_validation.py -v
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_round4_v11_validation as mod  # noqa: E402

RAW_AMB_PATH = os.path.join(mod.CACHE_DIR, mod.EXTRACTED_SUBDIR, "dataset_amb.mat")


class TestRound4V11ValidationOffline(unittest.TestCase):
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
        self.assertEqual(d["source"]["archive_bytes"], mod.DATASET_TAR_BYTES)
        self.assertEqual(d["source"]["archive_sha256"], mod.DATASET_TAR_SHA256)
        self.assertEqual(d["source"]["files"]["dataset_amb.mat"]["sha256"], mod.DATASET_AMB_SHA256)
        self.assertEqual(d["source"]["files"]["dataset_elec.mat"]["sha256"], mod.DATASET_ELEC_SHA256)
        self.assertEqual(len(d["units"]), 2117)
        self.assertEqual(sum(1 for u in d["units"] if u["label"] == 0), 1860)
        self.assertEqual(sum(1 for u in d["units"] if u["label"] == 1), 257)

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
        self.assertEqual(rep["verdict"]["criteria"]["fa_drop_pp"], 98.17)
        self.assertTrue(rep["verdict"]["criteria"]["wilson_cis_non_overlapping"])
        self.assertTrue(rep["verdict"]["criteria"]["auc_ci95_low_ge_minus_0_02"])

        sc = rep["safeguard_comparison"]
        self.assertEqual(sc["aq_v1_0"]["healthy_false_alarm"]["k"], 1860)
        self.assertEqual(sc["v1_1_diversity_setup_exempt"]["healthy_false_alarm"]["k"], 34)
        self.assertEqual(sc["v1_1_diversity_setup_exempt"]["faulty_detection"]["k"], 170)
        self.assertEqual(rep["score_gaps_healthy_minus_faulty"]["v1_1_diversity_setup_exempt"]["gap"], 28.88)
        self.assertEqual(rep["head_to_head"]["roc_auc"]["v1_1_diversity_setup_exempt"]["roc_auc"], 0.9069)

    @unittest.skipUnless(os.path.isfile(RAW_AMB_PATH), "Raw PV plant cache not present in CI")
    def test_raw_cache_extraction_matches_committed_derived(self):
        fresh = mod.extract_derived(cache_dir=mod.CACHE_DIR, out_path=None)
        with open(mod.DEFAULT_DERIVED, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(fresh, committed)


if __name__ == "__main__":
    unittest.main()
