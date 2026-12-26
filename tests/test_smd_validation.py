#!/usr/bin/env python3
"""Tests for aq_smd_validation.py (Server Machine Dataset mapping).

Synthetic machine files are written to a temporary directory, so these tests never
need network access. The committed derived table lets the core report rebuild
offline. Tests that use the raw pinned archive run only when it is cached locally
(or AQ_SMD_DATA points to it) and are skipped otherwise.
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_smd_validation as smd  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_smd_validation.json")
DERIVED = os.path.join(ROOT, "examples", "smd_derived.json")
REAL = os.environ.get("AQ_SMD_DATA", os.path.join(smd.CACHE_DIR, smd.ARCHIVE_NAME))


def load(path):
    with open(path) as f:
        return json.load(f)


def synthetic_machine():
    """A tiny machine: train alternates 0.2/0.4 on every metric; test has one excursion."""
    train = [[0.2 if t % 2 == 0 else 0.4] * smd.N_METRICS for t in range(40)]
    test = [[0.3] * smd.N_METRICS for t in range(40)]
    lab = [0] * 40
    for t in range(20, 25):  # anomaly: metrics 1 (cpu) and 10 (disk) jump out
        test[t][0] = 0.9
        test[t][9] = 0.0
        lab[t] = 1
    return train, test, lab


def features_for(train, test, lab, s, length):
    lo = [min(r[j] for r in train) for j in range(smd.N_METRICS)]
    hi = [max(r[j] for r in train) for j in range(smd.N_METRICS)]
    scale = [max(hi[j] - lo[j], smd.SCALE_FLOOR) for j in range(smd.N_METRICS)]
    outm, exm = [], []
    for row in test:
        o, e = [], []
        for j in range(smd.N_METRICS):
            d = max(0.0, lo[j] - row[j], row[j] - hi[j])
            o.append(d > 0.0)
            e.append(d / scale[j])
        outm.append(o)
        exm.append(e)
    return smd.window_features(outm, exm, s, length, lab)


class TestSmdSynthetic(unittest.TestCase):
    def test_segments_and_matching(self):
        lab = [0, 1, 1, 0, 0, 0, 1, 0]
        self.assertEqual(smd.segments_of(lab), [(1, 2), (6, 6)])
        self.assertEqual(smd.match_normal(lab, 2), (3, 2, False))
        self.assertEqual(smd.match_normal([1, 1, 0, 1], 3), (2, 1, True))

    def test_interpretation_exclusive_end(self):
        rows = smd.parse_interpretation(b"10-15:1,9\n20-21:3\n")
        self.assertEqual(rows[0], {"start": 10, "end": 14, "dims": [1, 9]})
        self.assertEqual(rows[1]["end"], 20)

    def test_window_features_and_scores(self):
        train, test, lab = synthetic_machine()
        f = features_for(train, test, lab, 20, 5)
        self.assertEqual(f["departed_metrics"], [1, 10])
        self.assertEqual(f["departed_groups"], ["cpu", "disk"])
        self.assertEqual(f["outside_time_fraction"], 1.0)
        self.assertEqual(f["post_inside_fraction"], 1.0)
        s = smd.window_scores(f)
        self.assertEqual(s["failure_detection"], round(100 * (1 - 2 / 38), 2))
        self.assertEqual(s["diversity_independence"], 66.67)
        self.assertEqual(s["recovery"], 100.0)
        self.assertEqual(s["useful_function"], 0.0)
        self.assertEqual(s["collective_learning"], 50.0)
        n = features_for(train, test, lab, 0, 5)
        self.assertEqual(n["departed_count"], 0)
        sn = smd.window_scores(n)
        self.assertEqual(sn["containment"], 100.0)
        self.assertEqual(sn["diversity_independence"], 100.0)

    def test_diversity_rule(self):
        base = {"departed_count": 0, "outside_time_fraction": 0.0, "mean_max_normalized_excess": 0.0,
                "post_inside_fraction": 1.0, "inside_time_fraction": 1.0}
        expect = {0: 100.0, 1: 100.0, 2: 66.67, 3: 33.33, 4: 0.0}
        names = ["cpu", "memory", "disk", "network"]
        for g, v in expect.items():
            f = dict(base, departed_groups=names[:g])
            self.assertEqual(smd.window_scores(f)["diversity_independence"], v)

    def test_recovery_neutral_when_no_post_window(self):
        train, test, lab = synthetic_machine()
        lab = [0] * 35 + [1] * 5
        for t in range(35, 40):
            test[t][0] = 0.9
        f = features_for(train, test, lab, 35, 5)
        self.assertIsNone(f["post_inside_fraction"])
        self.assertEqual(smd.window_scores(f)["recovery"], smd.NOT_OBSERVABLE_DEFAULT)

    def test_hash_mismatch_rejected(self):
        tmp = tempfile.mkdtemp()
        try:
            for rel in smd.FILE_MANIFEST:
                p = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(b"not the pinned data")
            with self.assertRaises(ValueError):
                smd.derive_from_raw("dir", tmp)
        finally:
            shutil.rmtree(tmp)


class TestSmdCommitted(unittest.TestCase):
    def setUp(self):
        self.rep = load(REPORT)
        self.derived = load(DERIVED)

    def test_schema_and_disclaimer(self):
        r = self.rep
        self.assertIn("not a safety or certification result", r["disclaimer"].lower())
        for k in ("source", "mapping", "counts", "machine_summary", "window_detection_vs_false_alarms",
                  "interpretation_label_evaluation", "head_to_head_windows",
                  "diversity_setup_exempt_comparison_windows", "machines", "windows"):
            self.assertIn(k, r)
        self.assertEqual(r["counts"]["machines"], 28)
        self.assertEqual(r["counts"]["anomaly_segments"], 327)
        self.assertEqual(len(r["machines"]), 28)
        self.assertEqual(len(r["windows"]), 327)
        self.assertEqual(r["formula"]["weights"], {aq_formula.LABELS[k]: aq_formula.WEIGHTS[k]
                                                 for k in aq_formula.DIMENSIONS})

    def test_pinned_hashes(self):
        s = self.rep["source"]
        self.assertEqual(s["commit"], smd.REPO_COMMIT)
        self.assertEqual(s["archive_sha256"], smd.ARCHIVE_SHA256)
        self.assertEqual(s["archive_bytes"], smd.ARCHIVE_BYTES)
        self.assertEqual(s["files_used"], 113)
        files = {k: (v["bytes"], v["sha256"]) for k, v in s["files"].items()}
        self.assertEqual(files, smd.FILE_MANIFEST)
        self.assertIn("MIT", s["license"])
        d = self.derived["derived_from"]
        self.assertEqual(d["commit"], smd.REPO_COMMIT)

    def test_scores_match_formula_and_bounds(self):
        units = list(self.rep["machines"])
        for w in self.rep["windows"]:
            units += [w["anomaly_segment"], w["matched_normal_window"]]
        for u in units:
            dims = [u["dimension_scores"][aq_formula.LABELS[k]] for k in aq_formula.DIMENSIONS]
            for v in dims:
                self.assertTrue(0.0 <= v <= 100.0)
            aq = aq_formula.compute_aq(dims)
            self.assertEqual(aq["linear_aq"], u["linear_aq"])
            self.assertEqual(aq["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"])
            self.assertEqual(aq["bottleneck_triggered"], u["bottleneck_triggered"])
            self.assertEqual(u["dimension_scores"]["Collective learning"], 50.0)

    def test_interpretation_labels_not_inputs(self):
        """Changing interpretation labels must not change any score."""
        d = copy.deepcopy(self.derived)
        for m in d["machines"]:
            for s in m["segments"]:
                s["interpretation_dims"] = [1, 2, 3]
        a = smd.build_report(self.derived, None)
        b = smd.build_report(d, None)
        self.assertEqual(a["machines"], b["machines"])
        strip = lambda ws: [{k: v for k, v in w.items() if not k.startswith("interpretation")} for w in ws]
        self.assertEqual(strip(a["windows"]), strip(b["windows"]))
        self.assertNotEqual(a["interpretation_label_evaluation"], b["interpretation_label_evaluation"])

    def test_committed_report_rebuilds_exactly(self):
        rebuilt = smd.build_report(smd.load_derived(DERIVED), self.rep["source"]["loaded_from"])
        self.assertEqual(json.loads(smd.dumps(rebuilt)), self.rep)

    def test_determinism(self):
        a = smd.dumps(smd.build_report(smd.load_derived(DERIVED), None))
        b = smd.dumps(smd.build_report(smd.load_derived(DERIVED), None))
        self.assertEqual(a, b)

    def test_cli_offline_from_derived(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "rep.json")
            self.assertEqual(smd.main(["--derived", DERIVED, "--out", out]), 0)
            rep = load(out)
            rep["source"]["loaded_from"] = self.rep["source"]["loaded_from"]
            self.assertEqual(rep, self.rep)
        finally:
            shutil.rmtree(tmp)

    @unittest.skipUnless(os.path.exists(REAL), "raw SMD archive not cached")
    def test_raw_rebuild_matches_derived(self):
        kind, path = smd.locate_raw(REAL, allow_download=False)
        d = smd.derive_from_raw(kind, path)
        self.assertEqual(json.loads(smd.dumps(d)), self.derived)


if __name__ == "__main__":
    unittest.main()
