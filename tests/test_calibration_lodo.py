import hashlib
import json
import os
import tempfile
import unittest

import aq_calibration_lodo as cal
import aq_formula

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITTED_PATH = os.path.join(ROOT, "examples", "calibration_lodo.json")
PREREG_PATH = os.path.join(ROOT, "calibration", "PREREGISTRATION.md")


class CalibrationLodoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(COMMITTED_PATH, encoding="utf-8") as f:
            cls.committed = json.load(f)
        cls.rebuilt = cal.build_report(ROOT)

    def test_v1_0_constants_unchanged(self):
        self.assertEqual(
            [aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS],
            [18, 12, 22, 18, 16, 14],
        )
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_preregistration_hash_matches_file(self):
        h = hashlib.sha256()
        with open(PREREG_PATH, "rb") as f:
            h.update(f.read())
        digest = h.hexdigest()
        self.assertEqual(digest, cal.PREREGISTRATION_SHA256)
        self.assertEqual(self.rebuilt["preregistration"]["actual_sha256"], digest)
        self.assertTrue(self.rebuilt["preregistration"]["sha256_matches"])

    def test_offline_rebuild_matches_committed_json(self):
        self.assertEqual(self.rebuilt, self.committed)

    def test_determinism_second_run(self):
        second = cal.build_report(ROOT)
        self.assertEqual(self.rebuilt, second)

    def test_protocol_structure_and_verdict_rule(self):
        self.assertEqual(len(self.rebuilt["folds"]), 4)
        fold_ids = [f["held_out_id"] for f in self.rebuilt["folds"]]
        self.assertEqual(
            fold_ids,
            ["cmu_alfa_uav", "voraus_ad", "nasa_smap_msl", "droid_lab_months"],
        )
        self.assertNotIn("mad_mast_multiagent", fold_ids)
        self.assertEqual(self.rebuilt["protocol"]["candidate_pool_size"], 5254)
        self.assertEqual(self.rebuilt["protocol"]["bootstrap_resamples"], 2000)

        prim = self.rebuilt["summary"]["primary_v1_1_weights_vs_v1_0"]
        expected_verdict = (
            "v1.1 candidate supported"
            if (prim["wins"] >= 3 and prim["mean_delta_auc"] > 0 and prim["mean_delta_auc_ci95_low"] > 0)
            else "not supported; keep v1.0"
        )
        self.assertEqual(prim["verdict"], expected_verdict)
        self.assertEqual(prim["verdict"], "not supported; keep v1.0")
        self.assertEqual(prim["wins"], 1)
        self.assertEqual(prim["losses"], 3)

    def test_droid_diversity_side_experiment_isolated_and_valid(self):
        side = self.rebuilt["droid_diversity_side_experiment"]
        self.assertTrue(side["separate_predeclared_experiment_not_in_lodo_verdict"])
        b = side["binary_lab_months_49"]
        self.assertEqual(b["units_total"], 49)
        self.assertGreater(
            b["v1_0_diversity_setup_exempt"]["roc_auc"],
            b["aq_v1_0"]["roc_auc"],
        )
        self.assertLess(
            b["v1_0_diversity_setup_exempt"]["safeguard_flag"]["healthy_false_alarm"]["rate_pct"],
            b["aq_v1_0"]["safeguard_flag"]["healthy_false_alarm"]["rate_pct"],
        )

    def test_cli_writes_matching_json(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "cal.json")
            rc = cal.main(["--out", out_path, "--print-summary"])
            self.assertEqual(rc, 0)
            with open(out_path, encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded, self.committed)


if __name__ == "__main__":
    unittest.main()
