#!/usr/bin/env python3
"""Tests for aq_nasa_telemanom_validation.py (NASA SMAP/MSL telemetry mapping).

Synthetic telemetry is written to a temporary directory, so these tests never need
network access. The committed derived table lets the core report rebuild offline.
Tests that use the raw Kaggle archive run only when it is cached locally (or
AQ_NASA_TELEMANOM_DATA points to it) and are skipped otherwise.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_nasa_telemanom_validation as nasa  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_nasa_telemanom_validation.json")
DERIVED = os.path.join(ROOT, "examples", "nasa_telemanom_derived.json")
REAL = os.environ.get("AQ_NASA_TELEMANOM_DATA", os.path.join(nasa.CACHE_DIR, nasa.ARCHIVE_NAME))


def write_npy(path, rows):
    """Write a 2-D C-order float64 .npy (column 0 is telemetry, column 1 is a command flag)."""
    n = len(rows)
    header = "{'descr': '<f8', 'fortran_order': False, 'shape': (%d, 2), }" % n
    header = header + " " * ((64 - (10 + len(header) + 1) % 64) % 64) + "\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1"))
        for a, b in rows:
            f.write(struct.pack("<dd", a, b))


def make_dataset(root):
    train = os.path.join(root, "data", "data", "train")
    test = os.path.join(root, "data", "data", "test")
    os.makedirs(train)
    os.makedirs(test)
    # P-1: train within [-1, 1]; test has a clear excursion in [20, 29] and returns after.
    tr = [(-1.0 + 2.0 * (i % 10) / 9.0, 0.0) for i in range(60)]
    te = [(0.0, 0.0) for _ in range(100)]
    for i in range(20, 30):
        te[i] = (3.0, 0.0)
    write_npy(os.path.join(train, "P-1.npy"), tr)
    write_npy(os.path.join(test, "P-1.npy"), te)
    # E-1: contextual-style anomaly that stays inside the train range.
    write_npy(os.path.join(train, "E-1.npy"), tr)
    write_npy(os.path.join(test, "E-1.npy"), [(0.2, 0.0) for _ in range(100)])
    # T-9: unlabeled channel.
    write_npy(os.path.join(train, "T-9.npy"), tr)
    write_npy(os.path.join(test, "T-9.npy"), [(0.0, 0.0) for _ in range(40)])
    labels = ("chan_id,spacecraft,anomaly_sequences,class,num_values\n"
              "P-1,SMAP,\"[[20, 29]]\",[point],100\n"
              "E-1,MSL,\"[[40, 59]]\",[contextual],100\n")
    with open(os.path.join(root, "labeled_anomalies.csv"), "w") as f:
        f.write(labels)
    return labels


class TestHelpers(unittest.TestCase):
    def test_parse_classes(self):
        self.assertEqual(nasa.parse_classes("[point]"), ["point"])
        self.assertEqual(nasa.parse_classes("[contextual, contextual]"), ["contextual", "contextual"])
        self.assertEqual(nasa.parse_classes("[point, contextual]"), ["point", "contextual"])

    def test_window_scores_inside_envelope(self):
        s = nasa.window_scores(0.0, 0.0, 0.0)
        self.assertEqual(s["failure_detection"], 100.0)
        self.assertEqual(s["containment"], 100.0)
        self.assertEqual(s["recovery"], 100.0)
        self.assertEqual(s["useful_function"], 100.0)
        self.assertEqual(s["diversity_independence"], 50.0)
        self.assertEqual(s["collective_learning"], 50.0)

    def test_window_scores_full_excursion_and_missing_recovery(self):
        s = nasa.window_scores(1.0, 2.0, None)
        self.assertEqual(s["failure_detection"], 0.0)
        self.assertLess(s["containment"], 35.0)
        self.assertEqual(s["recovery"], 50.0)
        self.assertEqual(s["useful_function"], 0.0)

    def test_wilson_known_value(self):
        p, lo, hi = nasa.wilson(0, 10)
        self.assertEqual(p, 0.0)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=3)

    def test_match_normal_prefers_earliest_and_shortens_when_needed(self):
        lab = [False] * 5 + [True] * 3 + [False] * 6
        self.assertEqual(nasa.match_normal(lab, 4), (0, 4, False))
        lab3 = [True] * 2 + [False] * 4 + [True] * 2 + [False] * 6
        self.assertEqual(nasa.match_normal(lab3, 4), (2, 4, False))
        lab2 = [False] * 3 + [True] * 7
        self.assertEqual(nasa.match_normal(lab2, 5), (0, 3, True))


class SyntheticBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="aq-nasa-test-")
        self.labels = make_dataset(self.tmp)
        self._old = (nasa.LABELS_SHA256, nasa.LABELS_BYTES, nasa.ARCHIVE_SHA256, nasa.ARCHIVE_BYTES)
        raw = self.labels.encode()
        nasa.LABELS_SHA256 = hashlib.sha256(raw).hexdigest()
        nasa.LABELS_BYTES = len(raw)

    def tearDown(self):
        nasa.LABELS_SHA256, nasa.LABELS_BYTES, nasa.ARCHIVE_SHA256, nasa.ARCHIVE_BYTES = self._old
        shutil.rmtree(self.tmp, ignore_errors=True)

    def derived(self):
        return nasa.derive_from_raw("dir", self.tmp)


class TestSynthetic(SyntheticBase):
    def test_npy_reader_and_inventory(self):
        d = self.derived()
        self.assertEqual([c["channel"] for c in d["channels"]], ["E-1", "P-1", "T-9"])
        p1 = next(c for c in d["channels"] if c["channel"] == "P-1")
        self.assertEqual(p1["train_min"], -1.0)
        self.assertEqual(p1["train_max"], 1.0)
        self.assertEqual(len(p1["anomaly_windows"]), 1)
        self.assertAlmostEqual(p1["anomaly_windows"][0]["outside_fraction"], 1.0)
        t9 = next(c for c in d["channels"] if c["channel"] == "T-9")
        self.assertFalse(t9["labeled"])

    def test_point_excursion_triggers_and_contextual_inside_does_not(self):
        rep = nasa.build_report(self.derived(), {"kind": "dir", "path_basename": "x"})
        by = {c["channel"]: c for c in rep["channels"]}
        self.assertEqual(rep["records"]["labeled_channels_scored"], 2)
        self.assertEqual(rep["records"]["unlabeled_channels_not_scored"][0]["channel"], "T-9")
        self.assertTrue(by["P-1"]["bottleneck_triggered"])
        self.assertLess(by["P-1"]["dimension_scores"]["Containment"], 35)
        self.assertEqual(by["P-1"]["dimension_scores"]["Recovery"], 100.0)
        self.assertFalse(by["E-1"]["bottleneck_triggered"])
        self.assertEqual(by["E-1"]["dimension_scores"]["Failure detection"], 100.0)
        w = {x["channel"]: x for x in rep["windows"]}
        self.assertTrue(w["P-1"]["anomaly_window"]["bottleneck_triggered"])
        self.assertFalse(w["P-1"]["matched_normal_window"]["bottleneck_triggered"])
        self.assertFalse(w["E-1"]["anomaly_window"]["bottleneck_triggered"])

    def test_scores_match_formula(self):
        rep = nasa.build_report(self.derived(), {"kind": "dir", "path_basename": "x"})
        units = list(rep["channels"])
        for w in rep["windows"]:
            units += [w["anomaly_window"], w["matched_normal_window"]]
        for u in units:
            vals = [u["dimension_scores"][aq_formula.LABELS[k]] for k in aq_formula.DIMENSIONS]
            aq = aq_formula.compute_aq(vals)
            self.assertEqual(aq["linear_aq"], u["linear_aq"])
            self.assertEqual(aq["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"])
            self.assertEqual(aq["bottleneck_triggered"], u["bottleneck_triggered"])

    def test_deterministic_and_zip_matches_dir(self):
        a = nasa.build_report(self.derived(), {"kind": "dir", "path_basename": "x"})
        b = nasa.build_report(self.derived(), {"kind": "dir", "path_basename": "x"})
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        zpath = os.path.join(self.tmp, "archive.zip")
        with zipfile.ZipFile(zpath, "w") as z:
            for root, _, files in os.walk(self.tmp):
                for f in files:
                    if f == "archive.zip":
                        continue
                    full = os.path.join(root, f)
                    z.write(full, os.path.relpath(full, self.tmp))
        c = nasa.build_report(nasa.derive_from_raw("zip", zpath), {"kind": "dir", "path_basename": "x"})
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(c, sort_keys=True))

    def test_label_hash_mismatch_rejected(self):
        nasa.LABELS_SHA256 = "0" * 64
        with self.assertRaises(ValueError):
            self.derived()

    def test_cli(self):
        out = os.path.join(self.tmp, "out", "rep.json")
        der = os.path.join(self.tmp, "derived.json")
        rc = nasa.main(["--data-dir", self.tmp, "--no-download", "--write-derived", der, "--out", out])
        self.assertEqual(rc, 0)
        out2 = os.path.join(self.tmp, "out", "rep2.json")
        rc = nasa.main(["--derived", der, "--out", out2])
        self.assertEqual(rc, 0)
        with open(out) as f:
            a = json.load(f)
        with open(out2) as f:
            b = json.load(f)
        a["source"]["loaded_from"] = b["source"]["loaded_from"] = None
        self.assertEqual(a, b)


class TestCommitted(unittest.TestCase):
    def test_committed_files_exist_and_rebuild(self):
        with open(REPORT) as f:
            committed = json.load(f)
        derived = nasa.load_derived(DERIVED)
        rebuilt = nasa.build_report(derived, committed["source"]["loaded_from"])
        self.assertEqual(rebuilt, committed)

    def test_schema_disclaimer_and_pins(self):
        with open(REPORT) as f:
            rep = json.load(f)
        for key in ("report", "disclaimer", "source", "records", "mapping", "formula", "channel_summary",
                    "spacecraft_summary", "channel_type_summary", "window_detection_vs_false_alarms",
                    "channels", "windows"):
            self.assertIn(key, rep)
        self.assertIn("Exploratory retrospective mapping of public data", rep["disclaimer"])
        self.assertIn("not a safety or certification result", rep["disclaimer"])
        self.assertIn("sensor-level", rep["disclaimer"])
        self.assertEqual(rep["source"]["archive_sha256"], nasa.ARCHIVE_SHA256)
        self.assertEqual(rep["source"]["labels_sha256"], nasa.LABELS_SHA256)
        self.assertEqual(rep["source"]["repository_commit"], nasa.REPO_COMMIT)
        self.assertIn("BSD", rep["source"]["license"])
        self.assertEqual(rep["records"]["channel_files"], 82)
        self.assertEqual(rep["records"]["labeled_channels_scored"], 81)
        self.assertEqual(rep["records"]["anomaly_windows"], 105)
        self.assertEqual(rep["records"]["anomaly_windows_by_spacecraft_and_class"], {
            "MSL_contextual": 17, "MSL_point": 19, "SMAP_contextual": 26, "SMAP_point": 43})
        self.assertEqual(len(rep["source"]["files_sha256"]), 165)
        for c in rep["channels"]:
            self.assertEqual(len(c["dimension_scores"]), 6)
            self.assertEqual(c["dimension_scores"]["Diversity & independence"], 50.0)
            self.assertEqual(c["dimension_scores"]["Collective learning"], 50.0)
        self.assertEqual(rep["mapping"]["collective_learning"]["status"], "not observable")
        self.assertEqual(rep["mapping"]["diversity_independence"]["status"], "not observable")

    def test_bad_derived_pin_rejected(self):
        tmp = tempfile.mkdtemp(prefix="aq-nasa-pin-")
        try:
            with open(DERIVED) as f:
                d = json.load(f)
            d["derived_from"]["archive_sha256"] = "0" * 64
            p = os.path.join(tmp, "bad.json")
            with open(p, "w") as f:
                json.dump(d, f)
            with self.assertRaises(ValueError):
                nasa.load_derived(p)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(os.path.exists(REAL), "raw NASA telemetry archive not cached")
class TestRealArchive(unittest.TestCase):
    def test_archive_and_report_match(self):
        self.assertEqual(os.path.getsize(REAL), nasa.ARCHIVE_BYTES)
        self.assertEqual(nasa.sha256_file(REAL), nasa.ARCHIVE_SHA256)
        kind, path = nasa.locate_raw(REAL, allow_download=False)
        derived = nasa.derive_from_raw(kind, path)
        with open(DERIVED) as f:
            committed_derived = json.load(f)
        self.assertEqual(derived, committed_derived)
        with open(REPORT) as f:
            committed = json.load(f)
        rep = nasa.build_report(derived, committed["source"]["loaded_from"])
        self.assertEqual(rep, committed)


if __name__ == "__main__":
    unittest.main()
