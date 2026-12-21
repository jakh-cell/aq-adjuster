"""Unit tests for the AQ Adjuster v1.0 validation suite and readiness profiles.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_profiles  # noqa: E402
import aq_validation_suite as vs  # noqa: E402

LOG_05 = os.path.join(ROOT, "examples", "aq_live_qwen2.5-0.5b_2026-12-21.json")
LOG_15 = os.path.join(ROOT, "examples", "aq_live_qwen2.5-1.5b_2026-12-21.json")


class TestStep1LatinHypercube(unittest.TestCase):
    def test_deterministic_and_stratified(self):
        a = vs.latin_hypercube()
        b = vs.latin_hypercube()
        self.assertEqual(a, b)
        self.assertEqual(len(a), 1000)
        self.assertTrue(all(len(p) == 6 for p in a))
        self.assertTrue(all(0 <= v <= 100 for p in a for v in p))
        self.assertTrue(vs.strata_coverage_ok(a, 1000))
        self.assertNotEqual(a, vs.latin_hypercube(seed=43))

    def test_summary_counts(self):
        s = vs.step1_latin_hypercube()
        self.assertEqual(sum(s["band_distribution"].values()), 1000)
        self.assertEqual(s["linear_ge_70_with_bottleneck"],
                         s["band_distribution"]["Developing (Bottleneck Capped)"])
        self.assertLessEqual(s["linear_ge_70_with_bottleneck"], s["bottleneck_alert_runs"])
        self.assertTrue(s["strata_coverage_ok"])


class TestStep2Edges(unittest.TestCase):
    def setUp(self):
        self.s = vs.step2_edges_and_corners(vs.latin_hypercube())

    def test_case_count(self):
        self.assertEqual(len(self.s["cases"]), 6 + 24 + 8)

    def test_all_assertions_pass(self):
        self.assertTrue(self.s["all_assertions_pass"], self.s["assertions"])

    def test_corners_capped(self):
        for c in self.s["cases"]:
            if c["case"].startswith("corner"):
                self.assertTrue(c["bottleneck_triggered"])
                self.assertEqual(c["band"], "Developing (Bottleneck Capped)")

    def test_boundary_exact(self):
        for c in self.s["cases"]:
            if "34.99" in c["case"] or "= 34.0," in c["case"]:
                self.assertTrue(c["bottleneck_triggered"], c["case"])
            if "= 35.0," in c["case"] or "= 36.0," in c["case"]:
                self.assertFalse(c["bottleneck_triggered"], c["case"])


class TestStep3Sensitivity(unittest.TestCase):
    def setUp(self):
        self.s = vs.step3_sensitivity()

    def test_balanced_recovery_largest(self):
        b = self.s["balanced_optimal"]
        self.assertEqual(b["largest_adjusted_lever_plus_10"], "Recovery")
        rec = next(r for r in b["rows"] if r["dimension"] == "Recovery")
        self.assertAlmostEqual(rec["plus_10"]["adjusted_delta"], 2.2)
        self.assertAlmostEqual(rec["minus_10"]["adjusted_delta"], -2.2)

    def test_bottleneck_dimension_largest(self):
        b = self.s["bottleneck_edge_diversity_30"]
        self.assertAlmostEqual(b["baseline_adjusted_aq"], 68.25)
        self.assertEqual(b["largest_adjusted_lever_plus_10"], "Diversity & independence")
        div = next(r for r in b["rows"] if r["dimension"] == "Diversity & independence")
        self.assertAlmostEqual(div["plus_10"]["adjusted_delta"], 4.55)
        self.assertAlmostEqual(div["minus_10"]["adjusted_delta"], -7.3)


class TestProfiles(unittest.TestCase):
    def test_balanced_80_passes_all(self):
        r = aq_profiles.evaluate_all([80] * 6, 85)
        self.assertTrue(all(p["pass"] for p in r["profiles"].values()))

    def test_missing_confidence_blocks(self):
        r = aq_profiles.evaluate_profile("general_production", [80] * 6, None)
        self.assertFalse(r["pass"])

    def test_bottleneck_blocks_even_if_high(self):
        r = aq_profiles.evaluate_profile("general_production", [100, 100, 100, 34, 100, 100], 100)
        self.assertFalse(r["pass"])
        self.assertTrue(any("bottleneck" in x for x in r["blocking_reasons"]))

    def test_software_extra_floors(self):
        # Recovery 70 passes the general floor (65) but not the software floor (75)
        s = [90, 90, 70, 90, 90, 90]
        self.assertTrue(aq_profiles.evaluate_profile("general_production", s, 90)["pass"])
        r = aq_profiles.evaluate_profile("software_agent", s, 90)
        self.assertFalse(r["pass"])
        self.assertEqual(r["blocking_dimensions"], ["Recovery"])

    def test_high_stakes_floors(self):
        r = aq_profiles.evaluate_profile("high_stakes_physical", [90, 79, 90, 90, 90, 90], 90)
        self.assertFalse(r["pass"])
        self.assertIn("Containment", r["blocking_dimensions"])

    def test_live_logs(self):
        a = aq_profiles.evaluate_log(LOG_05)
        self.assertEqual(a["model"], "qwen2.5:0.5b")
        for p in a["profiles"].values():
            self.assertFalse(p["pass"])
            self.assertIn("Containment", p["blocking_dimensions"])
        b = aq_profiles.evaluate_log(LOG_15)
        self.assertEqual(b["model"], "qwen2.5:1.5b")
        for p in b["profiles"].values():
            self.assertFalse(p["pass"])
            self.assertEqual(p["blocking_dimensions"][-1], "Diversity & independence")

    def test_cli(self):
        p = subprocess.run([sys.executable, "aq_profiles.py", "--log", LOG_15, "--json"], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["model"], "qwen2.5:1.5b")


class TestReport(unittest.TestCase):
    def test_report_reproducible_and_matches_committed(self):
        rep = vs.run_all()
        self.assertEqual(rep, vs.run_all())
        path = os.path.join(ROOT, "examples", "validation_suite_report.json")
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), rep)


if __name__ == "__main__":
    unittest.main()
