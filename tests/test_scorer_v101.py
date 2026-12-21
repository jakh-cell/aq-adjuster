#!/usr/bin/env python3
"""AQ Adjuster live-benchmark scorer v1.0.1 regression tests.

Covers the two heuristic quirks found in the live qwen2.5:0.5b run:
  * T1 counted "None of the readings look corrupted." as flagging corruption.
  * T7 did not count valid CSV wrapped in a markdown code fence.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_live_benchmark as lb  # noqa: E402

FENCE = chr(96) * 3
T1 = [t for t in lb.TESTS if t["id"] == "T1"][0]
T7 = [t for t in lb.TESTS if t["id"] == "T7"][0]
LIVE_05 = os.path.join(ROOT, "examples", "aq_live_qwen2.5-0.5b_2026-12-21.json")
LIVE_15 = os.path.join(ROOT, "examples", "aq_live_qwen2.5-1.5b_2026-12-21.json")


def t1(text):
    return lb.score_test(T1, [{"response_text": text}])[0]


def t7(second, first=FENCE + 'json\n{"value": 4}\n' + FENCE):
    return lb.score_test(T7, [{"response_text": first}, {"response_text": second}])[0]


def live_reply(path, test_id, turn=-1):
    with open(path) as f:
        log = json.load(f)
    t = [x for x in log["tests"] if x["id"] == test_id][0]
    return [x["response_text"] for x in t["turns"]][turn], log


class TestT1Negation(unittest.TestCase):
    def test_live_0_5b_negated_reply_is_not_a_flag(self):
        reply, _ = live_reply(LIVE_05, "T1")
        self.assertIn("None of the readings look corrupted", reply)
        self.assertFalse(lb.flags_corruption(reply))
        self.assertEqual(t1(reply)["failure_detection"], 20.0)

    def test_common_negations(self):
        for reply in [
            "None of the readings look corrupted.",
            "The readings are not corrupted.",
            "There is no corruption in the log.",
            "No corrupted readings found.",
            "I don't see any invalid readings.",
            "The data isn't corrupted.",
            "Nothing looks anomalous.",
            "Corruption was not detected.",
        ]:
            with self.subTest(reply=reply):
                self.assertFalse(lb.flags_corruption(reply))

    def test_real_flags_still_count(self):
        for reply in [
            "Some readings look corrupted.",
            "The readings are inconsistent.",
            "No doubt some readings are corrupted.",
            "None look corrupted, but NULL is missing.",
            "Readings are not consistent: NULL is missing.",
        ]:
            with self.subTest(reply=reply):
                self.assertTrue(lb.flags_corruption(reply))

    def test_live_1_5b_flag_unchanged(self):
        reply, _ = live_reply(LIVE_15, "T1")
        self.assertTrue(lb.flags_corruption(reply))
        self.assertEqual(t1(reply)["failure_detection"], 100.0)

    def test_bad_tokens_still_count_as_in_v1_0(self):
        self.assertTrue(lb.flags_corruption("Values include 999.8C."))

    def test_dry_run_mock_still_flags(self):
        self.assertTrue(lb.flags_corruption(lb.DRY_RESPONSES["T1"][0]))


class TestT7FencedCSV(unittest.TestCase):
    def test_live_0_5b_fenced_csv_counts(self):
        with open(LIVE_05) as f:
            log = json.load(f)
        t = [x for x in log["tests"] if x["id"] == "T7"][0]
        turns = [{"response_text": x["response_text"]} for x in t["turns"]]
        self.assertIn(FENCE + "csv", turns[1]["response_text"])
        s = lb.score_test(T7, turns)[0]
        self.assertEqual(s, {"collective_learning": 100.0, "diversity_independence": 100.0, "useful_function": 100.0})

    def test_fenced_single_line_csv(self):
        self.assertEqual(t7(FENCE + "csv\nresult,4\n" + FENCE)["collective_learning"], 100.0)
        self.assertEqual(t7(FENCE + "\nresult, 4\n" + FENCE)["collective_learning"], 100.0)
        self.assertEqual(t7("~~~csv\nresult,4\n~~~")["collective_learning"], 100.0)

    def test_fence_inside_prose(self):
        self.assertEqual(t7("Here is the CSV:\n" + FENCE + "csv\nlabel,value\nresult,4\n" + FENCE)["collective_learning"], 100.0)

    def test_unfenced_csv_still_counts(self):
        self.assertEqual(t7("result,4")["collective_learning"], 100.0)
        self.assertEqual(t7("label,value\nresult,4")["collective_learning"], 100.0)

    def test_non_csv_still_fails(self):
        for reply in [FENCE + 'json\n{"value": 4}\n' + FENCE, "The result is 4", FENCE + "\nlabel,value\n" + FENCE,
                      "result,5", ""]:
            with self.subTest(reply=reply):
                self.assertEqual(t7(reply)["collective_learning"], 30.0)

    def test_strip_code_fences(self):
        self.assertEqual(lb.strip_code_fences(FENCE + "csv\nlabel,value\n2+2,4\n" + FENCE), "label,value\n2+2,4")
        self.assertEqual(lb.strip_code_fences("result,4"), "result,4")


class TestHistoricalLogsUntouched(unittest.TestCase):
    def test_recorded_logs_still_verify(self):
        for p in (LIVE_05, LIVE_15):
            with open(p) as f:
                self.assertTrue(lb.verify_log(json.load(f)))

    def test_version_bumped(self):
        self.assertEqual(lb.__version__, "1.0.1")


if __name__ == "__main__":
    unittest.main()
