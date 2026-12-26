"""Offline tests for aq_benefit_metrics.py (AQ Adjuster v1.0 benefit metrics)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_benefit_metrics as bm  # noqa: E402

COMMITTED = os.path.join(ROOT, "examples", "benefit_metrics.json")


class BenefitMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(COMMITTED, encoding="utf-8") as f:
            cls.committed_text = f.read()
        cls.committed = json.loads(cls.committed_text)
        cls.built = bm.build_report()

    def test_rebuild_matches_committed_json_exactly(self):
        self.assertEqual(bm.dumps(self.built), self.committed_text)

    def test_cli_rebuilds_committed_json_exactly(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "benefit_metrics.json")
            subprocess.run([sys.executable, os.path.join(ROOT, "aq_benefit_metrics.py"), "--out", out],
                           check=True, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(f.read(), self.committed_text)
        finally:
            shutil.rmtree(tmp)

    def test_deterministic_repeat(self):
        self.assertEqual(bm.dumps(bm.build_report()), bm.dumps(self.built))

    def test_hidden_risk_counts(self):
        rows = {r["group"]: r for r in self.committed["hidden_risk_catches"]}
        self.assertEqual(rows["Self-driving: fleets"]["hidden_risk_catches"], 1)
        self.assertEqual(rows["Self-driving: fleet-months"]["hidden_risk_catches"], 10)
        self.assertEqual(rows["Drones: all scored ALFA flights"]["hidden_risk_catches"], 1)
        self.assertEqual(rows["Multi-agent AI: trace collections"]["hidden_risk_catches"], 2)
        self.assertEqual(rows["Multi-agent AI: distinct traces scored one by one"]["hidden_risk_catches"], 377)
        self.assertEqual(rows["Latin Hypercube synthetic sample (1,000 points, seed 42)"]["hidden_risk_catches"], 21)
        for r in rows.values():
            for u in r.get("caught_units", []):
                self.assertGreaterEqual(u["linear_aq"], 70.0)
                self.assertAlmostEqual(u["drop_points"], round(u["linear_aq"] - u["bottleneck_adjusted_aq"], 2))

    def test_drone_detection_counts(self):
        d = self.committed["detection_vs_false_alarms"]["drones_alfa"]
        self.assertEqual((d["engine_failure_detection"]["count"], d["engine_failure_detection"]["total"]), (22, 23))
        self.assertEqual((d["control_surface_detection"]["count"], d["control_surface_detection"]["total"]), (5, 13))
        self.assertEqual((d["no_fault_false_alarms"]["count"], d["no_fault_false_alarms"]["total"]), (0, 10))

    def test_wilson_known_values(self):
        p, lo, hi = bm.wilson(22, 23)
        self.assertAlmostEqual(p, 22 / 23)
        self.assertAlmostEqual(lo, 0.7901, places=4)
        self.assertAlmostEqual(hi, 0.9923, places=4)
        p, lo, hi = bm.wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=4)
        # more cases never widen the interval at a fixed rate
        widths = [bm.wilson_half_width_points(22 / 23, n) for n in (23, 50, 100, 250, 500, 1000)]
        self.assertEqual(widths, sorted(widths, reverse=True))

    def test_projection_is_labelled(self):
        proj = self.committed["more_tests_projection"]
        self.assertIn("PROJECTION", proj["label"])
        eng = proj["rows"][0]
        self.assertEqual([t["n"] for t in eng["table"]], [23, 50, 100, 250, 500, 1000])
        self.assertEqual(eng["cases_needed"]["half_width_under_10_points"]["total_cases_needed"], 24)
        self.assertEqual(eng["cases_needed"]["half_width_under_5_points"]["total_cases_needed"], 76)

    def test_disclaimer_present(self):
        self.assertIn("Not an official safety rating, certification", self.committed["disclaimer"])


if __name__ == "__main__":
    unittest.main()
