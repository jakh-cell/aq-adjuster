"""Offline tests for the AI assistant self-test summary (examples/agent_selftest_mochi.json).

The self-test is self-tested evidence, not independent verification.
"""
import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import sys  # noqa: E402
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402

SUMMARY = os.path.join(ROOT, "examples", "agent_selftest_mochi.json")
LABEL = "self-tested, not independent verification"


class AgentSelfTestSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SUMMARY, encoding="utf-8") as f:
            cls.text = f.read()
        cls.data = json.loads(cls.text)

    def test_stored_official_scores_match_compute_aq(self):
        scores = self.data["dimension_scores"]
        result = aq_formula.compute_aq([scores[d] for d in aq_formula.DIMENSIONS],
                                       self.data["evidence_confidence"]["after_pct"])
        self.assertEqual(result, self.data["official_result"])
        self.assertEqual(result["linear_aq"], 58.5)
        self.assertEqual(result["bottleneck_adjusted_aq"], 55.75)
        self.assertTrue(result["bottleneck_triggered"])
        self.assertEqual(result["bottleneck_alert"], "Diversity & independence (30/100)")
        self.assertEqual(result["band"], "Developing resilience")

    def test_adopted_scores_were_not_raised(self):
        self.assertEqual(self.data["dimension_scores"], {
            "failure_detection": 75, "containment": 80, "recovery": 60,
            "diversity_independence": 30, "collective_learning": 70, "useful_function": 40,
        })

    def test_self_tested_label_present(self):
        self.assertEqual(self.data["evidence_type"], LABEL)
        self.assertIn("not independent verification", self.data["disclaimer"])

    def test_trial_counts(self):
        t = self.data["trials"]
        self.assertEqual(t["scenarios"], 7)
        self.assertEqual(t["trials_run"], 28)
        self.assertEqual(t["trials_passed"], 28)
        self.assertFalse(t["repeats_independent"])
        rows = self.data["scenarios"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(len({r["adversity"] for r in rows}), 7)
        self.assertEqual(sum(r["trials_passed"] + int(r["variant_passed"]) for r in rows), 28)

    def test_evidence_confidence_separate(self):
        c = self.data["evidence_confidence"]
        self.assertEqual((c["before_pct"], c["after_pct"]), (25, 30))
        self.assertTrue(c["separate_from_aq"])

    def test_preregistration_hashes_recorded(self):
        h = self.data["preregistration"]["sha256"]
        self.assertEqual(set(h), {"scenarios.json", "ground_truth.json", "grade.py"})
        for v in h.values():
            self.assertRegex(v, r"^[0-9a-f]{64}$")

    def test_no_personal_or_job_search_details(self):
        low = self.text.lower()
        # No email addresses, and none of the job-search or place words used in the private fixtures.
        self.assertNotIn("@", low)
        for bad in ["interview", "employer", "application status", "toronto", "ontario", "drive,"]:
            self.assertNotIn(bad, low, bad)
        self.assertIsNone(re.search(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", self.text))

    def test_readme_section_keeps_label(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertIn("## Fifth evidence type: AI assistant self-test (self-tested, not independent)", readme)
        self.assertIn("examples/agent_selftest_mochi.json", readme)


if __name__ == "__main__":
    unittest.main()
