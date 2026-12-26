#!/usr/bin/env python3
"""Tests for aq_voraus_validation.py (voraus-AD industrial robot arm validation).

All core tests run fully offline using the committed compact derived table
examples/voraus_derived.json (Python standard library only). The full-parquet
hash check runs only when the 1.12 GB voraus-ad-dataset-100hz.parquet is cached
locally (or AQ_VORAUS_PARQUET points to it) and is skipped otherwise.
"""
import copy
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_voraus_validation as vv  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_voraus_validation.json")
DERIVED = os.path.join(ROOT, "examples", "voraus_derived.json")
REAL_PARQUET = os.environ.get("AQ_VORAUS_PARQUET", os.path.join(vv.CACHE_DIR, vv.DATASET_FILE))


class TestVorausMappingAndFormula(unittest.TestCase):
    def test_formula_unchanged(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_categories_and_groups_complete(self):
        self.assertEqual(set(vv.CATEGORIES.keys()), set(range(13)))
        groups_seen = {grp for (_, _, grp) in vv.CATEGORIES.values()}
        self.assertEqual(groups_seen, set(vv.GROUP_ORDER))
        self.assertEqual(set(vv.MAPPING["dimensions"].keys()), set(aq_formula.DIMENSIONS))
        self.assertFalse(vv.MAPPING["dimensions"]["failure_detection"]["observable"])
        self.assertFalse(vv.MAPPING["dimensions"]["collective_learning"]["observable"])

    def test_score_cycle_nominal_and_faults(self):
        nom = vv.score_cycle_features(0.0, 0.0, 0.0, 0)
        self.assertEqual(nom["linear_aq"], 83.0)
        self.assertEqual(nom["bottleneck_adjusted_aq"], 83.0)
        self.assertFalse(nom["bottleneck_triggered"])
        self.assertEqual(nom["evidence_confidence_pct"], 66.0)

        # Severe containment excursion (> 1.5 half-widths) triggers <35 safeguard
        bad_c = vv.score_cycle_features(3.0, 0.0, 0.0, 1)
        self.assertTrue(bad_c["bottleneck_triggered"])
        self.assertEqual(bad_c["weakest_dimension"], "Containment")
        self.assertLess(bad_c["bottleneck_adjusted_aq"], bad_c["linear_aq"])

        # Persistent end-of-cycle fault triggers Recovery <35
        bad_r = vv.score_cycle_features(0.5, 3.0, 0.0, 0)
        self.assertTrue(bad_r["bottleneck_triggered"])
        self.assertEqual(bad_r["weakest_dimension"], "Recovery")

        # 4 departed axes drops Diversity to 33.33 (<35)
        bad_d = vv.score_cycle_features(0.0, 0.0, 0.0, 4)
        self.assertTrue(bad_d["bottleneck_triggered"])
        self.assertEqual(bad_d["weakest_dimension"], "Diversity & independence")

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            vv.score_cycle_features(-0.1, 0.0, 0.0, 0)
        with self.assertRaises(ValueError):
            vv.score_cycle_features(0.0, 0.0, 0.0, 7)
        with self.assertRaises(ValueError):
            vv.wilson(0, 0)
        with self.assertRaises(ValueError):
            vv.wilson(5, 3)

    def test_wilson_bounds(self):
        w0 = vv.wilson(0, 100)
        self.assertEqual(w0["rate_pct"], 0.0)
        self.assertEqual(w0["ci95_low_pct"], 0.0)
        self.assertGreater(w0["ci95_high_pct"], 0.0)
        w1 = vv.wilson(100, 100)
        self.assertEqual(w1["rate_pct"], 100.0)
        self.assertEqual(w1["ci95_high_pct"], 100.0)
        self.assertLess(w1["ci95_low_pct"], 100.0)


class TestCommittedVorausData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(DERIVED, "r", encoding="utf-8") as f:
            cls.derived = json.load(f)
        cls.rep = vv.build_report(cls.derived, loaded_from="committed derived table (voraus_derived.json)")

    def test_counts_and_split_hygiene(self):
        rec = self.rep["records"]
        self.assertEqual(rec["total_cycles"], 2122)
        self.assertEqual(rec["train_normal_cycles_PRE_A"], 948)
        self.assertEqual(rec["test_cycles_total"], 1174)
        self.assertEqual(rec["test_normal_cycles"], 419)
        self.assertEqual(rec["test_anomalous_cycles"], 755)
        self.assertEqual(rec["anomaly_categories"], 12)
        self.assertEqual(rec["cause_groups"], 3)
        self.assertEqual(rec["machine_signals_in_dataset"], 130)
        self.assertEqual(rec["auxiliary_signals_excluded"], 7)
        # Ensure no training variant PRE_A (72) appears in test_cycles
        self.assertTrue(all(row[2] != vv.TRAIN_VARIANT_ID for row in self.derived["test_cycles"]))

    def test_deterministic(self):
        again = vv.build_report(self.derived, loaded_from="committed derived table (voraus_derived.json)")
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_committed_report_matches_exact_rebuild(self):
        with open(REPORT, "r", encoding="utf-8") as f:
            committed = json.load(f)
        self.assertEqual(json.dumps(committed, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_schema_disclaimer_license_and_hashes(self):
        with open(REPORT, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for key in [
            "report", "disclaimer", "source", "records", "mapping", "formula",
            "by_group", "by_category", "detection_vs_false_alarm", "separation", "hypothesis",
        ]:
            self.assertIn(key, rep)
        self.assertIn("exploratory retrospective mapping of public data", rep["disclaimer"].lower())
        self.assertIn("not a safety or certification result", rep["disclaimer"].lower())
        self.assertEqual(rep["source"]["license"], "CC BY-NC-SA 4.0")
        self.assertIn("Brockmann", rep["source"]["citation"])
        self.assertEqual(rep["source"]["pinned_commit"], vv.REPO_COMMIT)
        pf = rep["source"]["files"]["parquet_100hz"]
        self.assertEqual(pf["sha256"], vv.DATASET_SHA256)
        self.assertEqual(pf["bytes"], vv.DATASET_BYTES)

    def test_aggregate_units_match_aq_formula(self):
        self.assertEqual(len(self.rep["by_group"]), 4)
        self.assertEqual(len(self.rep["by_category"]), 13)
        for u in self.rep["by_group"] + self.rep["by_category"]:
            scores = [u["mean_dimension_scores"][aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS]
            self.assertTrue(all(0 <= s <= 100 for s in scores))
            recomputed = aq_formula.compute_aq(scores, u["evidence_confidence_pct"])
            self.assertEqual(recomputed["linear_aq"], u["aggregate_linear_aq"])
            self.assertEqual(recomputed["bottleneck_adjusted_aq"], u["aggregate_bottleneck_adjusted_aq"])
            self.assertEqual(recomputed["bottleneck_triggered"], u["aggregate_bottleneck_triggered"])
            self.assertLessEqual(u["mean_bottleneck_adjusted_aq"], u["mean_linear_aq"])

    def test_detection_false_alarm_and_separation(self):
        det = self.rep["detection_vs_false_alarm"]["overall_detection_anomalous"]
        fa = self.rep["detection_vs_false_alarm"]["overall_false_alarm_normal"]
        sep = self.rep["separation"]
        self.assertEqual((det["k"], det["n"]), (409, 755))
        self.assertEqual((fa["k"], fa["n"]), (2, 419))
        self.assertLess(fa["rate_pct"], 1.0)
        self.assertGreater(det["rate_pct"], 50.0)
        self.assertGreater(sep["adjusted_gap_normal_minus_anomalous"], sep["linear_gap_normal_minus_anomalous"])
        self.assertGreater(sep["gap_increase_from_safeguard"], 5.0)

    def test_tampered_derived_rejected(self):
        bad = copy.deepcopy(self.derived)
        bad["derived_from"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            vv.validate_derived(bad)

        bad2 = copy.deepcopy(self.derived)
        bad2["test_cycles"][0][2] = vv.TRAIN_VARIANT_ID
        with self.assertRaises(ValueError):
            vv.validate_derived(bad2)

    def test_cli_offline_rebuild(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "voraus_out.json")
            rc = vv.main(["--derived", DERIVED, "--out", out])
            self.assertEqual(rc, 0)
            with open(out, "r", encoding="utf-8") as f:
                rebuilt = json.load(f)
            with open(REPORT, "r", encoding="utf-8") as f:
                committed = json.load(f)
            self.assertEqual(json.dumps(rebuilt, sort_keys=True), json.dumps(committed, sort_keys=True))


class TestRealParquetWhenCached(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(REAL_PARQUET), "raw 1.12 GB voraus-AD parquet not cached locally")
    def test_cached_parquet_hash_and_size(self):
        self.assertEqual(os.path.getsize(REAL_PARQUET), vv.DATASET_BYTES)
        self.assertEqual(vv.sha256_file(REAL_PARQUET), vv.DATASET_SHA256)


if __name__ == "__main__":
    unittest.main()
