#!/usr/bin/env python3
"""Tests for aq_robofail_validation.py (RoboFail robot failure explanation mapping).

These tests run fully offline: they use the committed derived annotation table
examples/robofail_derived.json. Checks against the cached source annotations
(~/.cache/aq-adjuster/robofail) run only when they are present and are skipped otherwise.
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
import aq_robofail_validation as rf  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_robofail_validation.json")
EXTRACT = os.path.join(ROOT, "examples", "robofail_derived.json")
CACHE_SIM = os.path.join(rf.CACHE_DIR, "sim", "sim_data")


def load():
    return rf.load_extract(EXTRACT)


class TestClassification(unittest.TestCase):
    def test_rules(self):
        cases = [
            ("Dropped Pot", None, "execution", "unexpected_dynamics_drop"),
            ("The robot mis-identified pan as pot, and picked up the pan instead of the pot.", "wrong perception",
             "execution", "perception_error"),
            ("The robot cannot pick up the pot due to a bread occluding the pot.", "blocking",
             "execution", "failed_execution_environment"),
            ("The robot failed to put the pan on the first stove burner because there was already a pot on it.",
             "occupied", "execution", "failed_execution_environment"),
            ("The robot did not put the knife down after slicing the bread. As a result, the gripper was occupied "
             "by the knife and it could not pick up the bread slice.", None, "planning", "missing_actions"),
            ("The robot gripper is occupied by the pear when it attempted to open drawer, as a result, the drawer "
             "cannot be opened. The robot should open drawer first before picking up the pear.", None,
             "planning", "wrong_action_order"),
            ("Failed to successfully execute (pick_up, Bowl)", None, "execution", "failed_execution_low_level"),
            ("Wrong execution - policy puts egg in pan instead of bowl", "execution_failure",
             "execution", "failed_execution_low_level"),
            ("Ambiguous plan - some container", "ambiguous_plan", "planning", "ambiguous_reference"),
            ("The robot forgot to pick up the pot from sink, as a result, nothing was placed on the fourth stove "
             "burner.", None, "planning", "missing_actions"),
            ("The robot put the pot in sink after the faucet was turned off, as a result, the pot was not filled "
             "with water.", None, "planning", "wrong_action_order"),
            ("The robot failed because it attempted to toggle on the microwave while the microwave door was still "
             "open.", None, "planning", "wrong_action_order"),
            ("Wrong plan - apple instead of tomato", None, "planning", "wrong_actions"),
        ]
        for reason, cf, ft, sub in cases:
            got = rf.classify(reason, cf)
            self.assertEqual((got[0], got[1]), (ft, sub), reason)

    def test_subtype_dimensions(self):
        for st, (ft, _) in rf.SUBTYPES.items():
            dims = rf.SUBTYPE_DIMENSIONS[st]
            self.assertTrue(dims)
            for d in dims:
                self.assertIn(d, rf.OBSERVABLE)
            if ft == "planning":
                self.assertEqual(dims, ["failure_detection", "collective_learning"])

    def test_formula_unchanged(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_scenario_scores(self):
        s = rf.scenario_scores("unexpected_dynamics_drop")
        self.assertEqual(s["containment"], 0.0)
        self.assertEqual(s["recovery"], 0.0)
        self.assertEqual(s["failure_detection"], 100.0)
        self.assertEqual(s["diversity_independence"], 50.0)
        self.assertEqual(s["useful_function"], 50.0)
        aq = aq_formula.compute_aq(s)
        self.assertEqual(aq["linear_aq"], 50.0)
        self.assertEqual(aq["bottleneck_adjusted_aq"], 30.75)
        p = rf.scenario_scores("perception_error")
        self.assertEqual(aq_formula.compute_aq(p)["linear_aq"], 66.0)

    def test_wilson(self):
        lo, hi = rf.wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 27.75, places=1)


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim, cls.real = load()
        cls.rep = rf.build_report(cls.sim, cls.real, "test")

    def test_counts(self):
        r = self.rep["records"]
        self.assertEqual((r["scenarios_scored"], r["sim_scenarios"], r["real_scenarios"]), (130, 100, 30))
        self.assertEqual(r["sim_tasks"], 10)
        self.assertEqual(r["normal_scenarios"], 0)
        self.assertEqual(len(self.rep["tasks"]), 21)

    def test_planning_execution_matches_paper(self):
        sim = self.rep["failure_profile"]["sim"]["failure_types"]
        self.assertEqual(sim["planning"]["scenarios"], 55)
        self.assertEqual(sim["execution"]["scenarios"], 45)
        allp = self.rep["failure_profile"]["all"]["failure_types"]
        self.assertEqual((allp["planning"]["scenarios"], allp["execution"]["scenarios"]), (70, 60))

    def test_profile(self):
        p = self.rep["failure_profile"]["all"]["scenarios_implicating_dimension"]
        self.assertEqual(p["Failure detection"]["scenarios"], 79)
        self.assertEqual(p["Collective learning"]["scenarios"], 70)
        self.assertEqual(p["Containment"]["scenarios"], 51)
        self.assertEqual(p["Recovery"]["scenarios"], 51)
        self.assertEqual(self.rep["failure_profile"]["all"]["most_implicated_dimension"], "Failure detection")
        self.assertFalse(self.rep["comparison_with_drone_and_self_driving"]["agrees_with_containment_breaks_first"])

    def test_every_scenario_classified(self):
        for s in self.rep["scenarios"]:
            self.assertIn(s["subtype"], rf.SUBTYPES)
            self.assertEqual(s["failure_type"], rf.SUBTYPES[s["subtype"]][0])
            self.assertTrue(s["gt_failure_reason"].strip())

    def test_scores_match_formula(self):
        for u in self.rep["groups"] + self.rep["tasks"]:
            scores = [u["dimension_scores"][aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS]
            aq = aq_formula.compute_aq(scores, u["evidence_confidence_pct"])
            self.assertAlmostEqual(aq["linear_aq"], u["linear_aq"], delta=0.02)
            self.assertAlmostEqual(aq["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"], delta=0.02)  # stored dimension scores are rounded to 2 dp
            self.assertEqual(min(scores) < 35, u["bottleneck_triggered"])
            self.assertEqual(u["dimension_scores"]["Diversity & independence"], 50.0)
            self.assertEqual(u["dimension_scores"]["Useful function"], 50.0)

    def test_task_alerts(self):
        h = self.rep["hypothesis"]["tasks"]
        self.assertEqual(h["units"], 21)
        self.assertEqual(h["bottleneck_triggered"], 12)
        self.assertEqual(h["linear_aq_at_least_70_but_bottleneck_triggered"], 0)
        self.assertEqual(h["bottleneck_by_alert_dimension"], {"Containment": 4, "Failure detection": 8})

    def test_no_false_alarm_rate(self):
        self.assertFalse(self.rep["detection_vs_false_alarms"]["available"])

    def test_deterministic(self):
        again = rf.build_report(self.sim, self.real, "test")
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_committed_report_matches_rebuild(self):
        with open(REPORT) as f:
            committed = json.load(f)
        a = dict(committed)
        b = dict(self.rep)
        a["source"] = dict(a["source"], loaded_from=None)
        b["source"] = dict(b["source"], loaded_from=None)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_schema_disclaimer_and_pins(self):
        with open(REPORT) as f:
            rep = json.load(f)
        for key in ["report", "disclaimer", "source", "records", "classification", "mapping", "formula",
                    "failure_profile", "groups", "tasks", "scenarios", "detection_vs_false_alarms", "hypothesis",
                    "comparison_with_drone_and_self_driving"]:
            self.assertIn(key, rep)
        self.assertIn("exploratory retrospective mapping of public data", rep["disclaimer"].lower())
        self.assertIn("not a safety or certification result", rep["disclaimer"].lower())
        files = rep["source"]["files"]
        self.assertEqual(files["real_world_annotations"]["sha256"], rf.REAL_ANN_SHA256)
        self.assertEqual(files["sim_annotations"]["members_manifest_sha256"], rf.SIM_MANIFEST_SHA256)
        self.assertIn("MIT", rep["source"]["license"])

    def test_tampered_extract_rejected(self):
        with open(EXTRACT) as f:
            obj = json.load(f)
        bad = copy.deepcopy(obj)
        bad["derived_from"]["real_world_annotations_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            with open(p, "w") as f:
                json.dump(bad, f)
            with self.assertRaises(ValueError):
                rf.load_extract(p)
            bad = copy.deepcopy(obj)
            bad["sim"][0]["source_sha256"] = "0" * 64
            with open(p, "w") as f:
                json.dump(bad, f)
            with self.assertRaises(ValueError):
                rf.load_extract(p)

    def test_offline_cli(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "rep.json")
            rc = rf.main(["--no-download", "--extract", EXTRACT, "--out", out])
            self.assertEqual(rc, 0)
            with open(out) as f:
                rep = json.load(f)
            self.assertEqual(rep["records"]["scenarios_scored"], 130)

    def test_missing_everything_offline_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                rf.load_records(os.path.join(d, "none.json"), cache_dir=d, allow_download=False)


@unittest.skipUnless(os.path.isdir(CACHE_SIM), "RoboFail source annotations not cached")
class TestCachedSources(unittest.TestCase):
    def test_cached_sources_match_extract(self):
        src = rf.cached_sources()
        self.assertIsNotNone(src)
        self.assertEqual(json.dumps(src, sort_keys=True), json.dumps(load(), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
