#!/usr/bin/env python3
"""Tests for aq_multiagent_validation.py (MAD / MAST multi-agent failure trace mapping).

These tests run fully offline: they use the committed compact annotation table
examples/mad_mast_annotations.json (derived from the pinned MAD_full_dataset.json)
and synthetic records. Checks against the full 199 MB MAD file run only when it is
cached locally (or AQ_MAD_DATA points to it) and are skipped otherwise.
"""
import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_multiagent_validation as ma  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_multiagent_validation.json")
EXTRACT = os.path.join(ROOT, "examples", "mad_mast_annotations.json")
REAL = os.environ.get("AQ_MAD_DATA", os.path.join(ma.CACHE_DIR, ma.FULL_FILE))


def rec(key, tid, traj, labels, mas="TestMAS", llm="TestLLM", bench="TestBench"):
    lab = [None] * 14 if labels is None else [labels.get(c, 0) for c in ma.CODES]
    return {"mas_name": mas, "llm_name": llm, "benchmark_name": bench, "trace_key": key, "trace_id": tid,
            "trajectory_sha256": hashlib.sha256(traj.encode()).hexdigest(), "labels": lab}


def extract_records():
    with open(EXTRACT) as f:
        return ma.records_from_extract(json.load(f))


class TestMapping(unittest.TestCase):
    def test_every_mode_assigned_once(self):
        assigned = [c for cs in ma.DIMENSION_CODES.values() for c in cs]
        self.assertEqual(sorted(assigned), ma.CODES)
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(ma.DIMENSION_CODES), set(aq_formula.DIMENSIONS))

    def test_formula_unchanged(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)
        self.assertEqual(aq_formula.band_for(75.0, 70.0, True), "Developing (Bottleneck Capped)")

    def test_dimension_scores_from_rates(self):
        rates = {c: 0.0 for c in ma.CODES}
        self.assertEqual(ma.dimension_scores(rates), {d: 100.0 for d in aq_formula.DIMENSIONS})
        rates = {c: 1.0 for c in ma.CODES}
        self.assertEqual(ma.dimension_scores(rates), {d: 0.0 for d in aq_formula.DIMENSIONS})
        rates = {c: 0.0 for c in ma.CODES}
        rates["1.3"] = 1.0
        s = ma.dimension_scores(rates)
        self.assertEqual(s["collective_learning"], 0.0)
        self.assertEqual(s["recovery"], 100.0)
        rates = {c: 0.0 for c in ma.CODES}
        rates["3.2"] = 0.5
        self.assertAlmostEqual(ma.dimension_scores(rates)["failure_detection"], 100 * (1 - 0.5 / 3), places=2)

    def test_clean_collection_scores_100(self):
        rows = [rec("A", i, "traj%d" % i, {}) for i in range(5)]
        u = ma.unit_record("A", rows)
        self.assertEqual(u["linear_aq"], 100.0)
        self.assertEqual(u["bottleneck_adjusted_aq"], 100.0)
        self.assertFalse(u["bottleneck_triggered"])
        self.assertEqual(u["clean_share_pct"], 100.0)

    def test_step_repetition_triggers_collective_learning_bottleneck(self):
        rows = [rec("A", i, "traj%d" % i, {"1.3": 1}) for i in range(5)]
        u = ma.unit_record("A", rows)
        self.assertEqual(u["dimension_scores"]["Collective learning"], 0.0)
        self.assertTrue(u["bottleneck_triggered"])
        self.assertEqual(u["bottleneck_alert"], "Collective learning (0.0/100)")
        self.assertEqual(u["linear_aq"], 84.0)
        self.assertEqual(u["bottleneck_adjusted_aq"], round(84.0 - 35 * 0.55, 2))
        self.assertEqual(u["band_from_linear_only"], "Higher resilience")
        self.assertEqual(u["band_from_adjusted"], "Developing (Bottleneck Capped)")

    def test_copies_are_collapsed_and_averaged(self):
        rows = [rec("A", 0, "same", {"1.1": 1}), rec("A", 1, "same", {"1.1": 0}), rec("A", 2, "other", {})]
        groups = ma.distinct_trajectories(rows)
        self.assertEqual(len(groups), 2)
        self.assertAlmostEqual(ma.mode_rates(groups)["1.1"], 0.25)
        self.assertAlmostEqual(ma.row_rates(rows)["1.1"], 1.0 / 3.0)

    def test_null_labels_ignored(self):
        rows = [rec("A", 0, "x", {"2.3": 1}), rec("A", 1, "x", None), rec("A", 2, "y", {"2.3": 0})]
        groups = ma.distinct_trajectories(rows)
        self.assertAlmostEqual(ma.mode_rates(groups)["2.3"], 0.5)
        self.assertAlmostEqual(ma.label_coverage(rows), 100.0 * 28 / 42)

    def test_bad_label_rejected(self):
        rows = [rec("A", 0, "x", {})]
        rows[0]["labels"][0] = 2
        with self.assertRaises(ValueError):
            ma.build_report(rows)


class TestCommittedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = extract_records()
        cls.rep = ma.build_report(cls.records, "test")

    def test_extract_counts(self):
        r = self.rep["records"]
        self.assertEqual(r["published_rows"], 1642)
        self.assertEqual(r["distinct_trajectories_global"], 1537)
        self.assertEqual(r["trace_collections"], 18)
        self.assertEqual(len(r["mas_frameworks"]), 7)
        self.assertEqual(r["rows_with_all_labels_null"], 4)
        self.assertEqual(r["distinct_trajectories_by_collection"]["ChatDev_ProgramDev-v2_CodeLlama"], 30)
        self.assertEqual(r["rows_by_collection"]["ChatDev_ProgramDev-v2_CodeLlama"], 100)

    def test_deterministic(self):
        again = ma.build_report(extract_records(), "test")
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_committed_report_matches_rebuild(self):
        with open(REPORT) as f:
            committed = json.load(f)
        a = dict(committed)
        b = dict(self.rep)
        a["source"] = dict(a["source"], loaded_from=None)
        b["source"] = dict(b["source"], loaded_from=None)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_schema_disclaimer_and_formula(self):
        with open(REPORT) as f:
            rep = json.load(f)
        for key in ["report", "disclaimer", "source", "records", "mapping", "formula", "collections",
                    "frameworks", "pooled", "trace_level", "hypothesis"]:
            self.assertIn(key, rep)
        self.assertIn("exploratory retrospective mapping of public multi-agent traces", rep["disclaimer"].lower())
        self.assertIn("not a formal safety or production readiness certification", rep["disclaimer"].lower())
        self.assertEqual(rep["source"]["pinned_revision"], ma.HF_REVISION)
        self.assertEqual(rep["source"]["files"]["full"]["sha256"], ma.FULL_SHA256)
        self.assertEqual(len(rep["collections"]), 18)
        self.assertEqual(len(rep["frameworks"]), 7)
        for u in rep["collections"] + rep["frameworks"] + [rep["pooled"]]:
            scores = [u["dimension_scores"][aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS]
            self.assertTrue(all(0 <= s <= 100 for s in scores))
            recomputed = aq_formula.compute_aq(scores, u["evidence_confidence_pct"])
            self.assertEqual(recomputed["linear_aq"], u["linear_aq"])
            self.assertEqual(recomputed["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"])
            self.assertEqual(min(scores) < 35, u["bottleneck_triggered"])
            self.assertLessEqual(u["bottleneck_adjusted_aq"], u["linear_aq"])
            if u["bottleneck_triggered"] and u["linear_aq"] >= 70 and u["bottleneck_adjusted_aq"] >= 40:
                self.assertEqual(u["band_from_adjusted"], "Developing (Bottleneck Capped)")

    def test_hypothesis_counts(self):
        h = self.rep["hypothesis"]["collections"]
        self.assertEqual(h["units"], 18)
        self.assertEqual(h["bottleneck_triggered"], sum(1 for u in self.rep["collections"] if u["bottleneck_triggered"]))
        self.assertEqual(h["linear_aq_at_least_70_but_bottleneck_triggered"],
                         sum(1 for u in self.rep["collections"] if u["bottleneck_triggered"] and u["linear_aq"] >= 70))
        self.assertEqual(h["bottleneck_triggered"], 7)
        self.assertEqual(h["linear_aq_at_least_70_but_bottleneck_triggered"], 2)
        self.assertEqual(h["bottleneck_by_weakest_dimension"], {"Collective learning": 5, "Useful function": 2})

    def test_known_hidden_blind_spots(self):
        by = {u["unit"]: u for u in self.rep["collections"]}
        a = by["AG2_GSM_Plus_GPT4o"]
        self.assertEqual((a["linear_aq"], a["bottleneck_adjusted_aq"]), (79.33, 74.75))
        self.assertEqual(a["band_from_adjusted"], "Developing (Bottleneck Capped)")
        c = by["ChatDev_ProgramDev2_GPT4o"]
        self.assertEqual((c["linear_aq"], c["bottleneck_adjusted_aq"]), (77.66, 76.56))
        self.assertEqual(c["band_from_linear_only"], "Higher resilience")
        self.assertEqual(c["band_from_adjusted"], "Developing (Bottleneck Capped)")

    def test_tampered_extract_rejected(self):
        with open(EXTRACT) as f:
            obj = json.load(f)
        bad = copy.deepcopy(obj)
        bad["derived_from"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            ma.records_from_extract(bad)
        bad = copy.deepcopy(obj)
        bad["label_order"] = list(reversed(ma.CODES))
        with self.assertRaises(ValueError):
            ma.records_from_extract(bad)

    def test_offline_cli_uses_extract(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "rep.json")
            empty_cache = os.path.join(d, "cache")
            old = ma.CACHE_DIR
            try:
                ma.CACHE_DIR = empty_cache
                records, loaded = ma.load_records(None, extract_path=EXTRACT, cache_dir=empty_cache,
                                                  allow_download=False)
            finally:
                ma.CACHE_DIR = old
            self.assertIn("committed derived table", loaded)
            self.assertEqual(len(records), 1642)
            rep = ma.build_report(records, loaded)
            with open(out, "w") as f:
                json.dump(rep, f)
            self.assertEqual(rep["records"]["published_rows"], 1642)

    def test_missing_everything_offline_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                ma.load_records(None, extract_path=os.path.join(d, "none.json"), cache_dir=d, allow_download=False)

    def test_tampered_full_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, ma.FULL_FILE)
            with open(p, "w") as f:
                f.write("[]")
            with self.assertRaises(ValueError):
                ma.load_full(d, cache_dir=d, allow_download=False)


@unittest.skipUnless(os.path.exists(REAL), "full MAD_full_dataset.json not cached")
class TestRealFullFile(unittest.TestCase):
    def test_full_file_hash_and_extract_match(self):
        raw = ma.load_full(REAL, allow_download=False)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), ma.FULL_SHA256)
        self.assertEqual(len(raw), ma.FULL_BYTES)
        full = ma.records_from_full(raw)
        self.assertEqual(json.dumps(full, sort_keys=True), json.dumps(extract_records(), sort_keys=True))


if __name__ == "__main__":
    unittest.main()
