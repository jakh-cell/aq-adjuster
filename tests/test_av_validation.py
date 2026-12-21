#!/usr/bin/env python3
"""Tests for aq_av_dataset_validation.py (real public California DMV / DR-AIR data)."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_av_dataset_validation as av  # noqa: E402
import aq_formula  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_av_validation.json")
LOCAL_DR_AIR = os.environ.get("AQ_DR_AIR_DIR", "/workspace/aq-av-data/DR-AIR")


def real_texts():
    try:
        return av.load_files(LOCAL_DR_AIR if os.path.isdir(LOCAL_DR_AIR) else None)
    except Exception as e:  # offline and not cached
        raise unittest.SkipTest("real DR-AIR data unavailable: %s" % e)


class TestMappingFunctions(unittest.TestCase):
    def test_change_score(self):
        self.assertEqual(av.change_score(100, 100), 50.0)
        self.assertEqual(av.change_score(400, 100), 100.0)
        self.assertEqual(av.change_score(25, 100), 0.0)
        self.assertEqual(av.change_score(None, 100), 50.0)

    def test_diversity_score(self):
        self.assertEqual(av.diversity_score({"a": 1}, 1), 100.0)
        self.assertEqual(av.diversity_score({"a": 4}, 4), 0.0)
        self.assertAlmostEqual(av.diversity_score({"a": 1, "b": 1, "c": 1, "d": 1}, 4), 100.0)
        self.assertAlmostEqual(av.diversity_score({"a": 2, "b": 2}, 4), 50.0)
        self.assertLess(av.diversity_score({"a": 3, "b": 1}, 4), 100.0)

    def test_clamp(self):
        self.assertEqual(av.clamp(-3), 0.0)
        self.assertEqual(av.clamp(140), 100.0)


class TestRealDataReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = real_texts()
        cls.rep = av.build_report(cls.texts)

    def test_sha256_pinned(self):
        for k, txt in self.texts.items():
            self.assertEqual(av.sha256_bytes(txt.encode("utf-8")), av.SHA256[k])

    def test_record_counts(self):
        r = self.rep["records"]
        self.assertEqual(r["disengagement_events"], 479)
        self.assertEqual(r["collision_events"], 157)
        self.assertEqual(r["vehicle_mileage_rows"], 512)
        self.assertEqual(r["month_intervals"], 24)
        self.assertEqual(r["manufacturers"], ["Cruise", "PonyAI", "Waymo", "Zoox"])

    def test_deterministic(self):
        again = av.build_report(self.texts)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_committed_report_matches_rebuild(self):
        with open(REPORT) as f:
            committed = json.load(f)
        self.assertEqual(json.dumps(committed, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_schema_and_disclaimer(self):
        rep = self.rep
        for key in ["report", "disclaimer", "source", "records", "cohort_constants", "mapping", "formula",
                    "fleets", "fleet_months", "excluded_fleet_months", "hypothesis"]:
            self.assertIn(key, rep)
        self.assertIn("not an official safety rating", rep["disclaimer"].lower())
        self.assertEqual(rep["source"]["repository"], "https://github.com/yili-hong/DR-AIR")
        for d in aq_formula.DIMENSIONS:
            self.assertIn("formula", rep["mapping"][d])
        self.assertEqual(len(rep["fleets"]), 4)
        self.assertEqual(len(rep["fleet_months"]) + len(rep["excluded_fleet_months"]), 96)
        for u in rep["fleets"] + rep["fleet_months"]:
            for key in ["unit", "raw", "dimension_scores", "linear_aq", "bottleneck_adjusted_aq",
                        "bottleneck_triggered", "evidence_confidence_pct"]:
                self.assertIn(key, u)
            scores = [u["dimension_scores"][aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS]
            self.assertTrue(all(0 <= s <= 100 for s in scores))
            recomputed = aq_formula.compute_aq(scores, u["evidence_confidence_pct"])
            self.assertEqual(recomputed["linear_aq"], u["linear_aq"])
            self.assertEqual(recomputed["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"])
            self.assertEqual(min(scores) < 35, u["bottleneck_triggered"])
            self.assertLessEqual(u["bottleneck_adjusted_aq"], u["linear_aq"])

    def test_events_add_up(self):
        fleets = self.rep["fleets"]
        self.assertEqual(sum(u["raw"]["disengagements"] for u in fleets), 479)
        self.assertEqual(sum(u["raw"]["collisions"] for u in fleets), 157)

    def test_hypothesis_counts(self):
        h = self.rep["hypothesis"]
        f = h["fleets"]
        self.assertEqual(f["bottleneck_triggered"], 2)
        self.assertEqual(f["linear_aq_at_least_70_but_bottleneck_triggered"], 1)
        fm = h["fleet_months"]
        self.assertEqual(fm["units"], 87)
        self.assertEqual(fm["bottleneck_triggered"],
                         sum(1 for u in self.rep["fleet_months"] if u["bottleneck_triggered"]))
        self.assertEqual(fm["linear_aq_at_least_70_but_bottleneck_triggered"],
                         sum(1 for u in self.rep["fleet_months"] if u["bottleneck_triggered"] and u["linear_aq"] >= 70))

    def test_tampered_data_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for k, rel in av.FILES.items():
                p = os.path.join(d, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as f:
                    f.write(self.texts[k] + "\n")
            with open(os.path.join(d, av.FILES["disengagements"]), "a") as f:
                f.write("Waymo,FAKE,2019-01-01,14,T14\n")
            with self.assertRaises(ValueError):
                av.load_files(d, cache_dir=os.path.join(d, "cache"), allow_download=False)


if __name__ == "__main__":
    unittest.main()
