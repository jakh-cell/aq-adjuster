"""Unit tests for AQ Adjuster v1.0 (standard-library unittest; no dependencies).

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
import aq_live_benchmark  # noqa: E402

DIMS = aq_formula.DIMENSIONS


class TestWeights(unittest.TestCase):
    def test_weights(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in DIMS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(sum(aq_formula.WEIGHTS.values()), 100)

    def test_matches_live_benchmark_weights(self):
        self.assertEqual(aq_formula.WEIGHTS, aq_live_benchmark.WEIGHTS)


class TestBaseline(unittest.TestCase):
    def test_baseline_52(self):
        r = aq_formula.compute_aq([52] * 6, 60)
        self.assertEqual(r["linear_aq"], 52.0)
        self.assertEqual(r["bottleneck_adjusted_aq"], 52.0)
        self.assertFalse(r["bottleneck_triggered"])
        self.assertIsNone(r["bottleneck_alert"])
        self.assertEqual(r["band"], "Developing resilience")
        self.assertEqual(r["evidence_confidence_pct"], 60)


class TestBoundary(unittest.TestCase):
    def test_35_does_not_trigger(self):
        r = aq_formula.compute_aq([35.0] * 6)
        self.assertFalse(r["bottleneck_triggered"])
        self.assertEqual(r["bottleneck_adjusted_aq"], r["linear_aq"])

    def test_34_99_triggers(self):
        r = aq_formula.compute_aq([34.99] * 6)
        self.assertTrue(r["bottleneck_triggered"])
        expected = max(0.0, r["linear_aq"] - (35 - 34.99) * 0.55)
        self.assertAlmostEqual(r["bottleneck_adjusted_aq"], round(expected, 2), places=2)

    def test_single_dimension_at_boundary(self):
        self.assertFalse(aq_formula.compute_aq([35, 80, 80, 80, 80, 80])["bottleneck_triggered"])
        self.assertTrue(aq_formula.compute_aq([34.99, 80, 80, 80, 80, 80])["bottleneck_triggered"])


class TestReferenceVector(unittest.TestCase):
    REF = [100, 96, 100, 0, 100, 100]

    def test_reference_vector(self):
        r = aq_formula.compute_aq(self.REF, 80)
        self.assertEqual(r["linear_aq"], 81.52)
        self.assertEqual(r["bottleneck_adjusted_aq"], 62.27)
        self.assertEqual(r["band"], "Developing (Bottleneck Capped)")
        self.assertEqual(r["evidence_confidence_pct"], 80)

    def test_reference_vector_matches_live_benchmark(self):
        a = aq_formula.compute_aq(self.REF, 80)
        b = aq_live_benchmark.compute_aq(dict(zip(aq_live_benchmark.DIMS, self.REF)), 80)
        for k in ("linear_aq", "bottleneck_adjusted_aq", "band", "evidence_confidence_pct"):
            self.assertEqual(a[k], b[k], k)


class TestSafeguards(unittest.TestCase):
    def test_floor_at_zero(self):
        self.assertEqual(aq_formula.compute_aq([0] * 6)["bottleneck_adjusted_aq"], 0.0)

    def test_confidence_not_in_aq(self):
        a = aq_formula.compute_aq([70] * 6, 10)
        b = aq_formula.compute_aq([70] * 6, 95)
        self.assertEqual(a["bottleneck_adjusted_aq"], b["bottleneck_adjusted_aq"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            aq_formula.compute_aq([50] * 5)
        with self.assertRaises(ValueError):
            aq_formula.compute_aq([101, 50, 50, 50, 50, 50])
        with self.assertRaises(ValueError):
            aq_formula.compute_aq({"failure_detection": 50})


class TestCommandLine(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=120)

    def test_formula_cli_reference(self):
        p = self.run_cli("aq_formula.py", "100", "96", "100", "0", "100", "100", "--confidence", "80", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout)
        self.assertEqual((r["linear_aq"], r["bottleneck_adjusted_aq"], r["band"]),
                         (81.52, 62.27, "Developing (Bottleneck Capped)"))

    def test_live_benchmark_self_test(self):
        p = self.run_cli("aq_live_benchmark.py", "--self-test")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("OK", p.stderr + p.stdout)


if __name__ == "__main__":
    unittest.main()
