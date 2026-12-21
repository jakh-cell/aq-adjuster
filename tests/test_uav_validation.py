#!/usr/bin/env python3
"""Tests for aq_alfa_uav_validation.py (CMU AirLab ALFA UAV fault dataset mapping).

Synthetic flights are generated in a temporary directory, so these tests never need
network access. Tests that use the real ALFA archive run only when it is cached
locally (or AQ_ALFA_DATA points to it) and are skipped otherwise.
"""
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_alfa_uav_validation as uav  # noqa: E402
import aq_formula  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_uav_validation.json")
REAL = os.environ.get("AQ_ALFA_DATA", os.path.join(uav.CACHE_DIR, uav.ARCHIVE_NAME))
if not os.path.exists(REAL) and os.path.exists("/workspace/aq-alfa-data/processed.zip"):
    REAL = "/workspace/aq-alfa-data/processed.zip"

T0_NS = 1531946412603167351


def _ns(t):
    return str(T0_NS + int(round(t * 1e9)))


def write_flight(root, seq, duration, onset=None, surfaces=("engines",), drop_after=None,
                 roll_err_after=2.0, speed_after=16.0, landing_tail=False, skip=None):
    """Write a synthetic ALFA-style sequence folder.

    drop_after: metres of altitude lost linearly between onset and end (fault flights).
    landing_tail: nominal flight that descends in its last 6 s.
    """
    d = os.path.join(root, seq)
    os.makedirs(d, exist_ok=True)
    hz = 20.0
    n = int(duration * hz) + 1
    times = [i / hz for i in range(n)]

    def alt_at(t):
        if onset is not None and drop_after and t > onset:
            return 50.0 - drop_after * (t - onset) / (duration - onset)
        if landing_tail and t > duration - 6.0:
            return 50.0 - 20.0 * (t - (duration - 6.0)) / 6.0
        return 50.0

    def roll_err(t):
        if onset is not None and t >= onset:
            return roll_err_after
        return 2.0

    def speed(t):
        if onset is not None and t >= onset:
            return speed_after
        return 16.0

    files = {
        "-mavros-nav_info-roll.csv": ["%time,field.header.seq,field.header.stamp,field.header.frame_id,field.commanded,field.measured"]
        + ["%s,0,0,NED,0.0,%.4f" % (_ns(t), roll_err(t)) for t in times],
        "-mavros-nav_info-pitch.csv": ["%time,field.header.seq,field.header.stamp,field.header.frame_id,field.commanded,field.measured"]
        + ["%s,0,0,NED,0.0,2.0" % _ns(t) for t in times],
        "-mavros-global_position-rel_alt.csv": ["%time,field.data"]
        + ["%s,%.4f" % (_ns(t), alt_at(t)) for t in times[::4]],
        "-mavros-local_position-velocity.csv": ["%time,field.header.seq,field.header.stamp,field.header.frame_id,"
                                                "field.twist.linear.x,field.twist.linear.y,field.twist.linear.z"]
        + ["%s,0,0,map,%.4f,0.0,0.0" % (_ns(t), speed(t)) for t in times[::4]],
    }
    if onset is not None:
        for s in surfaces:
            files["-failure_status-%s.csv" % s] = ["%time,field.data", "%s,1" % _ns(onset)]
    for suffix, lines in files.items():
        if skip and suffix == skip:
            continue
        with open(os.path.join(d, seq + suffix), "w") as f:
            f.write("\n".join(lines) + "\n")
    return d


class SyntheticBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="aq-alfa-test-")
        self.proc = os.path.join(self.tmp, "processed")
        os.makedirs(self.proc)
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-01_engine_failure", 100.0, onset=85.0, drop_after=40.0,
                     speed_after=11.0)
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-02_right_aileron_failure", 100.0, onset=80.0,
                     roll_err_after=12.0)
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-03_rudder_zero__left_aileron_failure", 100.0, onset=80.0,
                     surfaces=("rudder", "aileron"), roll_err_after=10.0)
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-04_no_failure", 60.0)
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-05_no_failure", 60.0, landing_tail=True)
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-06_no_ground_truth", 60.0)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def report(self):
        kind, path = uav.locate_data(self.proc, allow_download=False)
        return uav.build_report(kind, path)


class TestHelpers(unittest.TestCase):
    def test_category_of(self):
        cases = {
            "carbonZ_2018-07-18-15-53-31_1_engine_failure": "engine_failure",
            "carbonZ_2018-10-18-11-06-06_engine_failure_with_emr_traj": "engine_failure",
            "carbonZ_2018-09-11-17-55-30_1_right_aileron_failure": "aileron",
            "carbonZ_2018-09-11-17-27-13_2_both_ailerons_failure": "aileron",
            "carbonZ_2018-09-11-14-52-54_left_aileron__right_aileron__failure": "aileron",
            "carbonZ_2018-09-11-15-06-34_3_rudder_left_failure": "rudder",
            "carbonZ_2018-09-11-14-41-51_elevator_failure": "elevator",
            "carbonZ_2018-09-11-17-27-13_1_rudder_zero__left_aileron_failure": "rudder_and_aileron",
            "carbonZ_2018-10-18-11-08-24_no_failure": "no_fault",
            "carbonZ_2018-07-18-12-10-11_no_ground_truth": "no_ground_truth",
        }
        for seq, cat in cases.items():
            self.assertEqual(uav.category_of(seq), cat, seq)

    def test_percentile(self):
        self.assertEqual(uav.percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertAlmostEqual(uav.percentile([0, 10], 0.95), 9.5)
        self.assertEqual(uav.percentile([7], 0.05), 7)
        with self.assertRaises(ValueError):
            uav.percentile([], 0.5)

    def test_clamp(self):
        self.assertEqual(uav.clamp(-1), 0.0)
        self.assertEqual(uav.clamp(101), 100.0)
        self.assertEqual(uav.clamp(42.5), 42.5)


class TestParser(SyntheticBase):
    def test_parse_fault_onset_and_series(self):
        src = uav.Source("dir", self.proc)
        self.assertEqual(len(src.sequences()), 6)
        fl = uav.parse_sequence(src, "carbonZ_2018-01-01-00-00-01_engine_failure")
        self.assertAlmostEqual(fl["onset_s"], 85.0, places=3)
        self.assertAlmostEqual(fl["end_s"], 100.0, places=3)
        self.assertEqual(fl["category"], "engine_failure")
        self.assertEqual(len(fl["files_sha256"]), 5)
        for h in fl["files_sha256"].values():
            self.assertEqual(len(h), 64)

    def test_multiple_failure_status_files_use_earliest_onset(self):
        src = uav.Source("dir", self.proc)
        fl = uav.parse_sequence(src, "carbonZ_2018-01-01-00-00-03_rudder_zero__left_aileron_failure")
        self.assertEqual(sorted(f["surface"] for f in fl["fault_status"]), ["aileron", "rudder"])
        self.assertAlmostEqual(fl["onset_s"], 80.0, places=3)

    def test_nominal_has_no_onset(self):
        src = uav.Source("dir", self.proc)
        fl = uav.parse_sequence(src, "carbonZ_2018-01-01-00-00-04_no_failure")
        self.assertIsNone(fl["onset_s"])

    def test_missing_topic_raises(self):
        write_flight(self.proc, "carbonZ_2018-01-01-00-00-07_no_failure", 40.0,
                     skip="-mavros-global_position-rel_alt.csv")
        src = uav.Source("dir", self.proc)
        with self.assertRaises(ValueError):
            uav.parse_sequence(src, "carbonZ_2018-01-01-00-00-07_no_failure")

    def test_zip_and_directory_sources_agree(self):
        zpath = os.path.join(self.tmp, "processed.zip")
        with zipfile.ZipFile(zpath, "w") as z:
            for d in sorted(os.listdir(self.proc)):
                for f in sorted(os.listdir(os.path.join(self.proc, d))):
                    z.write(os.path.join(self.proc, d, f), "processed/%s/%s" % (d, f))
        a = uav.Source("dir", self.proc)
        b = uav.Source("zip", zpath)
        self.assertEqual(a.sequences(), b.sequences())
        for seq in a.sequences():
            fa = uav.parse_sequence(a, seq)
            fb = uav.parse_sequence(b, seq)
            self.assertEqual(fa["onset_s"], fb["onset_s"])
            self.assertEqual(fa["files_sha256"], fb["files_sha256"])

    def test_parent_directory_with_processed_subfolder(self):
        kind, path = uav.locate_data(self.tmp, allow_download=False)
        self.assertEqual(kind, "dir")
        self.assertEqual(len(uav.Source(kind, path).sequences()), 6)


class TestMapping(SyntheticBase):
    def by_seq(self, rep):
        return {u["sequence"]: u for u in rep["flights"]}

    def test_engine_altitude_loss_lowers_containment(self):
        rep = self.report()
        u = self.by_seq(rep)["carbonZ_2018-01-01-00-00-01_engine_failure"]
        self.assertGreater(u["telemetry"]["altitude_loss_fraction"], 0.7)
        self.assertLess(u["dimension_scores"]["Containment"], 35)
        self.assertTrue(u["bottleneck_triggered"])
        self.assertLess(u["dimension_scores"]["Useful function"], 70)

    def test_contained_aileron_fault_keeps_containment(self):
        rep = self.report()
        u = self.by_seq(rep)["carbonZ_2018-01-01-00-00-02_right_aileron_failure"]
        self.assertEqual(u["telemetry"]["altitude_loss_fraction"], 0.0)
        self.assertEqual(u["dimension_scores"]["Containment"], 100.0)
        self.assertTrue(u["telemetry"]["channels"]["roll"]["departed"])
        self.assertFalse(u["telemetry"]["channels"]["altitude"]["departed"])
        self.assertEqual(u["dimension_scores"]["Diversity & independence"], 75.0)

    def test_nominal_flight_scores_high(self):
        rep = self.report()
        u = self.by_seq(rep)["carbonZ_2018-01-01-00-00-04_no_failure"]
        self.assertFalse(u["bottleneck_triggered"])
        self.assertGreaterEqual(u["linear_aq"], 95)
        self.assertEqual(u["nominal_landing_tail_trimmed_s"], 0.0)

    def test_nominal_landing_tail_is_trimmed(self):
        rep = self.report()
        u = self.by_seq(rep)["carbonZ_2018-01-01-00-00-05_no_failure"]
        self.assertGreater(u["nominal_landing_tail_trimmed_s"], 0.0)
        self.assertLess(u["telemetry"]["altitude_loss_fraction"], 0.10)
        self.assertGreater(u["dimension_scores"]["Containment"], 60)
        self.assertFalse(u["bottleneck_triggered"])

    def test_no_ground_truth_excluded(self):
        rep = self.report()
        self.assertEqual(rep["records"]["sequences_in_archive"], 6)
        self.assertEqual(rep["records"]["flights_scored"], 5)
        self.assertEqual([e["sequence"] for e in rep["records"]["excluded"]],
                         ["carbonZ_2018-01-01-00-00-06_no_ground_truth"])

    def test_deterministic(self):
        a = json.dumps(self.report(), sort_keys=True)
        b = json.dumps(self.report(), sort_keys=True)
        self.assertEqual(a, b)

    def test_scores_match_formula_and_bounds(self):
        rep = self.report()
        for u in rep["flights"]:
            vals = [u["dimension_scores"][aq_formula.LABELS[k]] for k in aq_formula.DIMENSIONS]
            for v in vals:
                self.assertTrue(0.0 <= v <= 100.0)
            aq = aq_formula.compute_aq(vals)
            self.assertEqual(aq["linear_aq"], u["linear_aq"])
            self.assertEqual(aq["bottleneck_adjusted_aq"], u["bottleneck_adjusted_aq"])
            self.assertEqual(aq["bottleneck_triggered"], u["bottleneck_triggered"])
            self.assertLessEqual(u["bottleneck_adjusted_aq"], u["linear_aq"])

    def test_windows_for_fault_flight(self):
        src = uav.Source("dir", self.proc)
        fl = uav.parse_sequence(src, "carbonZ_2018-01-01-00-00-01_engine_failure")
        base, ev, trim = uav.choose_windows(fl)
        self.assertAlmostEqual(base[0], 55.0, places=3)
        self.assertAlmostEqual(base[1], 85.0, places=3)
        self.assertAlmostEqual(ev[0], 85.0, places=3)
        self.assertEqual(trim, 0.0)


class TestEdgeCases(unittest.TestCase):
    def _flight(self, **kw):
        base = {
            "sequence": "carbonZ_test",
            "category": "engine_failure",
            "emergency_trajectory": False,
            "onset_s": 50.0,
            "fault_status": [],
            "end_s": 60.0,
            "roll": [(t / 10.0, 0.0, 1.0) for t in range(0, 601)],
            "pitch": [(t / 10.0, 0.0, 1.0) for t in range(0, 601)],
            "alt": [(t / 10.0, 50.0) for t in range(0, 601)],
            "gs": [(t / 10.0, 16.0) for t in range(0, 601)],
            "files_sha256": {},
        }
        base.update(kw)
        return base

    def test_perfectly_stable_fault_flight_has_no_departure(self):
        u = uav.score_flight(self._flight())
        for lab in ("Containment", "Recovery", "Diversity & independence", "Collective learning", "Useful function"):
            self.assertEqual(u["dimension_scores"][lab], 100.0, lab)
        # a fault that never becomes visible in telemetry gets a 0 observability proxy
        self.assertEqual(u["dimension_scores"]["Failure detection"], 0.0)

    def test_altitude_below_zero_reference_is_bounded(self):
        fl = self._flight(alt=[(t / 10.0, 50.0 if t / 10.0 < 50 else -5.0) for t in range(0, 601)])
        u = uav.score_flight(fl)
        self.assertGreaterEqual(u["dimension_scores"]["Containment"], 0.0)
        self.assertGreaterEqual(u["dimension_scores"]["Useful function"], 0.0)
        self.assertLess(u["dimension_scores"]["Containment"], 35)

    def test_short_nominal_flight(self):
        fl = self._flight(onset_s=None, category="no_fault", end_s=20.0,
                          roll=[(t / 10.0, 0.0, 1.0) for t in range(0, 201)],
                          pitch=[(t / 10.0, 0.0, 1.0) for t in range(0, 201)],
                          alt=[(t / 10.0, 50.0) for t in range(0, 201)],
                          gs=[(t / 10.0, 16.0) for t in range(0, 201)])
        u = uav.score_flight(fl)
        self.assertGreaterEqual(u["linear_aq"], 95)
        self.assertEqual(u["baseline_window_s"], [0.0, 10.0])

    def test_bad_archive_hash_rejected(self):
        tmp = tempfile.mkdtemp(prefix="aq-alfa-bad-")
        try:
            z = os.path.join(tmp, "processed.zip")
            with zipfile.ZipFile(z, "w") as zf:
                zf.writestr("processed/x.txt", "not alfa")
            with self.assertRaises(ValueError):
                uav.locate_data(z, allow_download=False)
            with self.assertRaises(FileNotFoundError):
                uav.locate_data(os.path.join(tmp, "empty"), allow_download=False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_no_download_without_cache(self):
        tmp = tempfile.mkdtemp(prefix="aq-alfa-cache-")
        try:
            with self.assertRaises(FileNotFoundError):
                uav.locate_data(None, cache_dir=tmp, allow_download=False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestReportSchema(SyntheticBase):
    def test_schema(self):
        rep = self.report()
        for key in ("report", "disclaimer", "source", "records", "mapping", "formula", "category_summary",
                    "flights", "prediction"):
            self.assertIn(key, rep)
        self.assertIn("not an airworthiness or safety certification", rep["disclaimer"])
        for u in rep["flights"]:
            for key in ("sequence", "category", "dimension_scores", "linear_aq", "bottleneck_adjusted_aq",
                        "bottleneck_triggered", "band_from_adjusted", "evidence_confidence_pct", "files_sha256"):
                self.assertIn(key, u)
            self.assertEqual(len(u["dimension_scores"]), 6)
        self.assertEqual(rep["category_summary"]["engine_failure"]["flights"], 1)
        self.assertEqual(rep["category_summary"]["control_surface_all"]["flights"], 2)
        self.assertEqual(rep["category_summary"]["no_fault"]["flights"], 2)

    def test_cli_writes_report(self):
        out = os.path.join(self.tmp, "out", "rep.json")
        rc = uav.main(["--data-dir", self.proc, "--no-download", "--out", out])
        self.assertEqual(rc, 0)
        with open(out) as f:
            rep = json.load(f)
        self.assertEqual(rep["records"]["flights_scored"], 5)


@unittest.skipUnless(os.path.exists(REAL), "real ALFA processed.zip not cached")
class TestRealAlfa(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kind, cls.path = uav.locate_data(REAL, allow_download=False)
        cls.rep = uav.build_report(cls.kind, cls.path)

    def test_archive_hashes(self):
        sha = hashlib.sha256()
        with open(self.path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                sha.update(chunk)
        self.assertEqual(sha.hexdigest(), uav.ARCHIVE_SHA256)
        self.assertEqual(os.path.getsize(self.path), uav.ARCHIVE_BYTES)

    def test_counts(self):
        r = self.rep["records"]
        self.assertEqual(r["sequences_in_archive"], 47)
        self.assertEqual(r["flights_scored"], 46)
        self.assertEqual(r["sequences_by_category"], {
            "aileron": 7, "elevator": 2, "engine_failure": 23, "no_fault": 10,
            "no_ground_truth": 1, "rudder": 3, "rudder_and_aileron": 1})

    def test_matches_committed_report(self):
        with open(REPORT) as f:
            committed = json.load(f)
        a = dict(self.rep)
        b = dict(committed)
        a["source"] = dict(a["source"], loaded_from=None)
        b["source"] = dict(b["source"], loaded_from=None)
        self.assertEqual(a, b)

    def test_committed_report_schema_and_disclaimer(self):
        with open(REPORT) as f:
            committed = json.load(f)
        self.assertIn("not an airworthiness or safety certification", committed["disclaimer"])
        self.assertEqual(committed["source"]["archive_sha256"], uav.ARCHIVE_SHA256)
        self.assertEqual(len(committed["flights"]), 46)
        for u in committed["flights"]:
            if u["fault_onset_s"] is not None:
                self.assertGreater(u["post_fault_duration_s"], 0)
                self.assertLessEqual(u["baseline_window_s"][1], u["fault_onset_s"] + 1e-6)


if __name__ == "__main__":
    unittest.main()
