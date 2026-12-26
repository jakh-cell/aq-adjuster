import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import aq_head_to_head as h2h  # noqa: E402


class TestHeadToHeadMath(unittest.TestCase):
    def test_roc_auc_perfect_reversed_and_tied(self):
        # Lower score = riskier (label 1)
        self.assertAlmostEqual(h2h.roc_auc_lower_riskier([10, 20, 80, 90], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(h2h.roc_auc_lower_riskier([80, 90, 10, 20], [1, 1, 0, 0]), 0.0)
        self.assertAlmostEqual(h2h.roc_auc_lower_riskier([50, 50, 50, 50], [1, 1, 0, 0]), 0.5)

    def test_toy_bottleneck_beats_plain_average(self):
        # Healthy units are steady at 76 across all 6 skills.
        # Faulty units look great on 5 skills (95) but have 1 broken skill (10):
        #   Plain average (v1.0) for faulty = 0.95*86 + 0.10*14 = 83.1 (higher than 76 -> AUC = 0.0)
        #   AQ Adjusted for faulty = 83.1 - (35 - 10)*0.55 = 69.35 (lower than 76 -> AUC = 1.0)
        units = [
            {"id": "h1", "label": 0, "dims": [76.0, 76.0, 76.0, 76.0, 76.0, 76.0]},
            {"id": "h2", "label": 0, "dims": [77.0, 77.0, 77.0, 77.0, 77.0, 77.0]},
            {"id": "h3", "label": 0, "dims": [75.0, 75.0, 75.0, 75.0, 75.0, 75.0]},
            {"id": "f1", "label": 1, "dims": [95.0, 95.0, 95.0, 95.0, 95.0, 10.0]},
            {"id": "f2", "label": 1, "dims": [94.0, 94.0, 94.0, 94.0, 94.0, 8.0]},
            {"id": "f3", "label": 1, "dims": [96.0, 96.0, 96.0, 96.0, 96.0, 12.0]},
        ]
        rw = h2h.generate_random_weights(50, seed=42)
        res = h2h.evaluate_binary_dataset("toy", "Toy", "units", units, rw, boot_seed=99)
        self.assertEqual(res["competitors"]["plain_average"]["roc_auc"], 0.0)
        self.assertEqual(res["competitors"]["aq_adjusted"]["roc_auc"], 1.0)
        self.assertEqual(res["competitors"]["lowest_skill"]["roc_auc"], 1.0)
        self.assertEqual(res["paired_aq_adjusted_vs"]["plain_average"]["outcome"], "win")
        self.assertEqual(res["safeguard_binary_flag"]["detection"]["rate_pct"], 100.0)
        self.assertEqual(res["safeguard_binary_flag"]["false_alarm"]["rate_pct"], 0.0)

    def test_fixed_fpr_never_exceeds_target(self):
        scores = [10, 20, 30, 40, 50] + [35, 45, 55, 65, 75, 85, 95, 96, 97, 98, 99, 100, 100, 100, 100, 100, 100, 100, 100, 100]
        labels = [1] * 5 + [0] * 20
        r5 = h2h.detection_at_fixed_fpr(scores, labels, 0.05)
        r1 = h2h.detection_at_fixed_fpr(scores, labels, 0.01)
        self.assertLessEqual(r5["achieved_fpr_pct"], 5.0)
        self.assertLessEqual(r1["achieved_fpr_pct"], 1.0)
        self.assertTrue(r5["sample_size_allows_nonzero_fpr"])
        self.assertFalse(r1["sample_size_allows_nonzero_fpr"])

    def test_cohens_d_and_spearman(self):
        d = h2h.cohens_d_healthy_minus_faulty([10, 12, 14, 80, 82, 84], [1, 1, 1, 0, 0, 0])
        self.assertGreater(d, 10.0)
        self.assertAlmostEqual(h2h.spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0)
        self.assertAlmostEqual(h2h.spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0)

    def test_random_weights_determinism_and_simplex(self):
        w1 = h2h.generate_random_weights(25, seed=12345)
        w2 = h2h.generate_random_weights(25, seed=12345)
        w3 = h2h.generate_random_weights(25, seed=54321)
        self.assertEqual(w1, w2)
        self.assertNotEqual(w1, w3)
        for vec in w1:
            self.assertEqual(len(vec), 6)
            self.assertTrue(all(x > 0 for x in vec))
            self.assertAlmostEqual(sum(vec), 100.0, places=9)


class TestHeadToHeadReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.committed_path = os.path.join(ROOT, "examples", "head_to_head.json")
        with open(cls.committed_path, encoding="utf-8") as f:
            cls.committed = json.load(f)
        cls.rebuilt = h2h.build_report(ROOT)

    def test_rebuild_matches_committed_json(self):
        self.assertEqual(self.rebuilt, self.committed)

    def test_schema_and_dataset_coverage(self):
        self.assertEqual(self.rebuilt["schema_version"], "1.0.0")
        ids = [d["id"] for d in self.rebuilt["datasets"]]
        self.assertEqual(
            ids,
            ["cmu_alfa_uav", "voraus_ad", "nasa_smap_msl", "droid_lab_months", "mad_mast_multiagent"],
        )
        for d in self.rebuilt["datasets"]:
            for cid in h2h.COMPETITOR_IDS:
                self.assertIn(cid, d["competitors"])
                c = d["competitors"][cid]
                self.assertGreaterEqual(c["roc_auc"], 0.0)
                self.assertLessEqual(c["roc_auc"], 1.0)
                self.assertLessEqual(c["roc_auc_ci95_low"], c["roc_auc"])
                self.assertGreaterEqual(c["roc_auc_ci95_high"], c["roc_auc"])
            self.assertEqual(d["random_weights"]["samples"], 1000)
            self.assertIn("detection", d["safeguard_binary_flag"])
            self.assertIn("false_alarm", d["safeguard_binary_flag"])

        by_id = {d["id"]: d for d in self.rebuilt["datasets"]}
        self.assertTrue(by_id["mad_mast_multiagent"]["is_consistency_check"])
        for k in ("cmu_alfa_uav", "voraus_ad", "nasa_smap_msl", "droid_lab_months"):
            self.assertFalse(by_id[k]["is_consistency_check"])

    def test_honest_verdict_facts(self):
        by_id = {d["id"]: d for d in self.rebuilt["datasets"]}
        # AQ beats lowest_skill on all 4 independent datasets
        s = self.rebuilt["summary"]
        self.assertEqual(s["aq_adjusted_vs_lowest_skill_independent"]["wins"], 4)
        self.assertEqual(s["aq_adjusted_vs_lowest_skill_independent"]["losses"], 0)
        # DROID loss vs plain average is recorded honestly
        self.assertEqual(by_id["droid_lab_months"]["paired_aq_adjusted_vs"]["plain_average"]["outcome"], "loss")
        # MAD/MAST consistency check ties at 1.0
        self.assertEqual(by_id["mad_mast_multiagent"]["competitors"]["aq_adjusted"]["roc_auc"], 1.0)
        self.assertEqual(by_id["mad_mast_multiagent"]["competitors"]["plain_average"]["roc_auc"], 1.0)
        # DROID continuous Spearman included for both 76 lab-months and 13 labs
        dc = self.rebuilt["droid_continuous_spearman"]
        self.assertEqual(dc["lab_months_76"]["units"], 76)
        self.assertEqual(dc["labs_13"]["units"], 13)

    def test_cli_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "h2h.json")
            rc = h2h.main(["--out", out_path, "--print-summary"])
            self.assertEqual(rc, 0)
            with open(out_path, encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded, self.committed)


if __name__ == "__main__":
    unittest.main()
