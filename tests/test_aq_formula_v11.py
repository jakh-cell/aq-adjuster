"""Unit tests for AQ Adjuster v1.1 candidate (aq_formula_v11.py).

Verifies:
  1. v1.0 constants and results are strictly unchanged when diversity_setup_exempt=False.
  2. Anti-gaming audit validation rejects missing/invalid metadata.
  3. Exemption keeps Diversity in Linear AQ while excluding it from the <35 safeguard.
  4. Exact reproduction of NASA C-MAPSS (707 test engines) and DROID (49 binary
     lab-months) false-alarm and ROC AUC numbers from the committed derived tables.
  5. CLI defaults to v1.0 and supports audited --diversity-setup-exempt.

Standard library unittest only. Run with:
    python3 -m unittest tests/test_aq_formula_v11.py -v
"""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_cmapss_validation as cmapss_val  # noqa: E402
import aq_formula  # noqa: E402
import aq_formula_v11 as v11  # noqa: E402
import aq_head_to_head as h2h  # noqa: E402


class TestV10Compatibility(unittest.TestCase):
    def test_v10_constants_unchanged(self):
        self.assertEqual(v11.DIMENSIONS, aq_formula.DIMENSIONS)
        self.assertEqual(v11.WEIGHTS, aq_formula.WEIGHTS)
        self.assertEqual([v11.WEIGHTS[d] for d in v11.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(v11.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(v11.BOTTLENECK_SLOPE, 0.55)
        self.assertEqual(v11.V1_0_VERSION, "1.0.0")
        self.assertIn("candidate", v11.__version__)

    def test_default_matches_v10_identically(self):
        cases = [
            ([52, 52, 52, 52, 52, 52], 60),
            ([100, 96, 100, 0, 100, 100], 80),
            ([35.0, 35.0, 35.0, 35.0, 35.0, 35.0], None),
            ([90, 90, 90, 34.99, 90, 90], 50),
            ([10, 20, 30, 40, 50, 60], 0),
            ([0, 0, 0, 0, 0, 0], 100),
            (
                {
                    "failure_detection": 75,
                    "containment": 80,
                    "recovery": 60,
                    "diversity_independence": 30,
                    "collective_learning": 70,
                    "useful_function": 40,
                },
                30,
            ),
        ]
        shared_keys = (
            "linear_aq",
            "bottleneck_adjusted_aq",
            "bottleneck_triggered",
            "bottleneck_alert",
            "weakest_dimension",
            "band",
            "evidence_confidence_pct",
        )
        for scores, conf in cases:
            r10 = aq_formula.compute_aq(scores, conf)
            r11 = v11.compute_aq(scores, conf)
            for k in shared_keys:
                self.assertEqual(r11[k], r10[k], f"Mismatch on {k} for {scores}")
            self.assertEqual(r11["formula_mode"], "v1.0")
            self.assertFalse(r11["diversity_setup_exempt"])
            self.assertIsNone(r11["diversity_exemption_audit"])


class TestDiversitySetupExemption(unittest.TestCase):
    AUDIT_KWARGS = dict(
        diversity_setup_exempt=True,
        diversity_setup_category="operating_condition_count",
        diversity_setup_reason="Single fixed dynamometer load (1 of 4 test-rig loads)",
        declared_by="Benchmark designer (pre-registered)",
    )

    def test_anti_gaming_requires_audit_metadata(self):
        with self.assertRaises(ValueError):
            v11.compute_aq([90, 90, 90, 0, 90, 90], diversity_setup_exempt=True)
        with self.assertRaises(ValueError):
            v11.compute_aq(
                [90, 90, 90, 0, 90, 90],
                diversity_setup_exempt=True,
                diversity_setup_category="made_up_category",
                diversity_setup_reason="Some long enough reason here",
                declared_by="Designer",
            )
        with self.assertRaises(ValueError):
            v11.compute_aq(
                [90, 90, 90, 0, 90, 90],
                diversity_setup_exempt=True,
                diversity_setup_category="operating_condition_count",
                diversity_setup_reason="too short",
                declared_by="Designer",
            )
        with self.assertRaises(ValueError):
            v11.compute_aq(
                [90, 90, 90, 0, 90, 90],
                diversity_setup_exempt=True,
                diversity_setup_category="operating_condition_count",
                diversity_setup_reason="Single fixed dynamometer load",
                declared_by="   ",
            )

    def test_exemption_removes_diversity_safeguard_but_keeps_linear_weight(self):
        # Diversity is 0, all other 5 are 90.
        # Linear = (90*(18+12+22+16+14) + 0*18) / 100 = 90 * 0.82 = 73.8
        scores = [90, 90, 90, 0, 90, 90]
        r10 = aq_formula.compute_aq(scores)
        r11 = v11.compute_aq(scores, **self.AUDIT_KWARGS)

        self.assertEqual(r10["linear_aq"], 73.8)
        self.assertTrue(r10["bottleneck_triggered"])
        self.assertEqual(r10["bottleneck_adjusted_aq"], round(73.8 - 35.0 * 0.55, 2))

        # Linear AQ is IDENTICAL (Diversity weight 18 still counts!)
        self.assertEqual(r11["linear_aq"], r10["linear_aq"])
        self.assertTrue(r11["diversity_score_in_linear"])
        # Safeguard does NOT trigger because Diversity is exempt and other 5 are >= 35
        self.assertFalse(r11["bottleneck_triggered"])
        self.assertIsNone(r11["bottleneck_alert"])
        self.assertEqual(r11["bottleneck_adjusted_aq"], 73.8)
        self.assertEqual(r11["band"], "Higher resilience")
        self.assertTrue(r11["exempted_diversity_below_threshold"])
        self.assertEqual(r11["weakest_dimension"], "Diversity & independence")
        self.assertEqual(r11["diversity_exemption_audit"]["category"], "operating_condition_count")

    def test_exemption_still_triggers_on_other_dimensions(self):
        # Diversity is 0 (exempt), Containment is 20 (<35, NOT exempt).
        scores = [90, 20, 90, 0, 90, 90]
        r11 = v11.compute_aq(scores, **self.AUDIT_KWARGS)
        expected_lin = aq_formula.linear_aq(scores)
        expected_adj = expected_lin - (35.0 - 20.0) * 0.55
        self.assertTrue(r11["bottleneck_triggered"])
        self.assertEqual(r11["safeguard_min_dimension"], "Containment")
        self.assertEqual(r11["bottleneck_alert"], "Containment (20/100)")
        self.assertEqual(r11["bottleneck_adjusted_aq"], round(expected_adj, 2))


class TestReproduceCmapssAndDroid(unittest.TestCase):
    def test_reproduce_cmapss_exact_numbers(self):
        with open(os.path.join(ROOT, "examples", "cmapss_derived.json"), "r", encoding="utf-8") as f:
            derived = json.load(f)
        units = derived["units"]
        self.assertEqual(len(units), 707)

        v10_scores = []
        v11_scores = []
        labels = []
        healthy_fa_v10 = 0
        healthy_fa_v11 = 0
        healthy_n = 0

        for u in units:
            su = cmapss_val.score_unit(u)
            dims = su["scores"]
            label = u["label"]
            labels.append(label)

            r10 = v11.compute_aq(dims, diversity_setup_exempt=False)
            r11 = v11.compute_aq(
                dims,
                diversity_setup_exempt=True,
                diversity_setup_category="operating_condition_count",
                diversity_setup_reason="C-MAPSS FD001/FD003 fixed sea-level test cell setup",
                declared_by="Benchmark designer (PREREGISTRATION_FRESH.md)",
            )
            v10_scores.append(v11.adjusted_score_v11(dims, diversity_setup_exempt=False))
            v11_scores.append(v11.adjusted_score_v11(dims, diversity_setup_exempt=True))

            if label == 0:
                healthy_n += 1
                if r10["bottleneck_triggered"]:
                    healthy_fa_v10 += 1
                if r11["bottleneck_triggered"]:
                    healthy_fa_v11 += 1

        self.assertEqual(healthy_n, 548)
        self.assertEqual(healthy_fa_v10, 157)
        self.assertEqual(healthy_fa_v11, 3)
        self.assertEqual(round(100.0 * healthy_fa_v10 / healthy_n, 2), 28.65)
        self.assertEqual(round(100.0 * healthy_fa_v11 / healthy_n, 2), 0.55)
        self.assertEqual(round(h2h.roc_auc_lower_riskier(v10_scores, labels), 4), 0.7603)
        self.assertEqual(round(h2h.roc_auc_lower_riskier(v11_scores, labels), 4), 0.8110)

    def test_reproduce_droid_exact_numbers(self):
        units, _meta, _extra, _note = h2h.load_droid(ROOT)
        self.assertEqual(len(units), 49)

        v10_scores = []
        v11_scores = []
        labels = []
        healthy_fa_v10 = 0
        healthy_fa_v11 = 0
        healthy_n = 0

        for u in units:
            dims = u["dims"]
            label = u["label"]
            labels.append(label)

            r10 = v11.compute_aq(dims, diversity_setup_exempt=False)
            r11 = v11.compute_aq(
                dims,
                diversity_setup_exempt=True,
                diversity_setup_category="collector_or_operator_count",
                diversity_setup_reason="DROID lab-month Diversity measures collector count setup",
                declared_by="Benchmark designer (calibration_lodo.json)",
            )
            v10_scores.append(v11.adjusted_score_v11(dims, diversity_setup_exempt=False))
            v11_scores.append(v11.adjusted_score_v11(dims, diversity_setup_exempt=True))

            if label == 0:
                healthy_n += 1
                if r10["bottleneck_triggered"]:
                    healthy_fa_v10 += 1
                if r11["bottleneck_triggered"]:
                    healthy_fa_v11 += 1

        self.assertEqual(healthy_n, 19)
        self.assertEqual(healthy_fa_v10, 9)
        self.assertEqual(healthy_fa_v11, 1)
        self.assertEqual(round(100.0 * healthy_fa_v10 / healthy_n, 2), 47.37)
        self.assertEqual(round(100.0 * healthy_fa_v11 / healthy_n, 2), 5.26)
        self.assertEqual(round(h2h.roc_auc_lower_riskier(v10_scores, labels), 4), 0.7228)
        self.assertEqual(round(h2h.roc_auc_lower_riskier(v11_scores, labels), 4), 0.8474)


class TestCLI(unittest.TestCase):
    def test_cli_default_and_exempt(self):
        script = os.path.join(ROOT, "aq_formula_v11.py")
        p1 = subprocess.run(
            [sys.executable, script, "90", "90", "90", "0", "90", "90", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        d1 = json.loads(p1.stdout)
        self.assertEqual(d1["formula_mode"], "v1.0")
        self.assertTrue(d1["bottleneck_triggered"])

        p2 = subprocess.run(
            [
                sys.executable,
                script,
                "90",
                "90",
                "90",
                "0",
                "90",
                "90",
                "--diversity-setup-exempt",
                "--setup-category",
                "operating_condition_count",
                "--setup-reason",
                "Single fixed motor load on test rig",
                "--declared-by",
                "Benchmark designer",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d2 = json.loads(p2.stdout)
        self.assertEqual(d2["formula_mode"], "v1.1-candidate (diversity_setup_exempt)")
        self.assertFalse(d2["bottleneck_triggered"])
        self.assertEqual(d2["linear_aq"], d1["linear_aq"])


if __name__ == "__main__":
    unittest.main()
