#!/usr/bin/env python3
"""Tests for aq_nhtsa_sgo_validation.py (NHTSA SGO 2021-01 ADS incident reports).

These tests run fully offline: they use the committed derived incident table
examples/nhtsa_sgo_derived.json (built from the pinned NHTSA CSV files). Checks against
the raw CSVs run only when they are cached locally (or --data-dir) and are skipped otherwise.
"""
import copy
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_nhtsa_sgo_validation as nh  # noqa: E402

REPORT = os.path.join(ROOT, "examples", "real_world_nhtsa_sgo_validation.json")
DERIVED = os.path.join(ROOT, "examples", "nhtsa_sgo_derived.json")


def derived():
    with open(DERIVED) as f:
        return json.load(f)


def raw_tables():
    try:
        raw = nh.load_raw(allow_download=False)
    except Exception as e:  # offline and not cached
        raise unittest.SkipTest("raw NHTSA files unavailable: %s" % e)
    return {k: nh.parse_csv(v) for k, v in raw.items()}


def inc(sev=0, tow="no", crash="Passenger Car", src="archive", year=2023, month=1, op="Op"):
    return {"operator": op, "year": year, "month": month, "date_from": "incident_date", "source": src,
            "reports_in_incident": 1, "reporting_entities": [op], "severity": sev,
            "severity_label": "x", "crash_with": crash, "sv_movement": "Stopped", "cp_movement": "Backing",
            "automation": "ADS", "operator_type": "None", "within_odd": "Yes", "sv_towed": tow, "sv_airbag": "no"}


class TestMappingFunctions(unittest.TestCase):
    def test_formula_unchanged(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)

    def test_severity_harmonization(self):
        self.assertEqual(nh.severity_of("No Injuries Reported"), 0)
        self.assertEqual(nh.severity_of("Property Damage. No Injured Reported"), 0)
        self.assertEqual(nh.severity_of("No Injured Reported"), 0)
        self.assertEqual(nh.severity_of("Minor"), 1)
        self.assertEqual(nh.severity_of("Minor W/ Hospitalization"), 1)
        self.assertEqual(nh.severity_of("Moderate W/O Hospitalization"), 2)
        self.assertEqual(nh.severity_of("Serious"), 3)
        self.assertEqual(nh.severity_of("Fatality"), 4)
        self.assertIsNone(nh.severity_of("Unknown"))
        self.assertIsNone(nh.severity_of(""))

    def test_tow_harmonization(self):
        self.assertEqual(nh.tow_of({"SV Was Vehicle Towed?": "Yes"}, "archive"), "yes")
        self.assertEqual(nh.tow_of({"Was Any Vehicle Towed?": "Yes Subject Vehicle, No Crash Partner"}, "current"), "yes")
        self.assertEqual(nh.tow_of({"Was Any Vehicle Towed?": "Yes Crash Partner, No Subject Vehicle"}, "current"), "no")
        self.assertEqual(nh.tow_of({"Was Any Vehicle Towed?": "No Subject Vehicle, No Crash Partner"}, "current"), "no")
        self.assertEqual(nh.tow_of({"Was Any Vehicle Towed?": "Unknown"}, "current"), "unknown")

    def test_relative_and_change_scores(self):
        self.assertEqual(nh.relative_bad(0.2, 0.2), 50.0)
        self.assertEqual(nh.relative_bad(0.0, 0.2), 100.0)
        self.assertEqual(nh.relative_bad(0.4, 0.2), 0.0)
        self.assertEqual(nh.relative_bad(0.9, 0.2), 0.0)
        self.assertEqual(nh.change_score(0.2, 0.2), 50.0)
        self.assertEqual(nh.change_score(0.2, 0.1), 75.0)
        self.assertEqual(nh.change_score(0.1, 0.2), 25.0)
        self.assertEqual(nh.change_score(0.0, 0.0), 50.0)
        self.assertEqual(nh.change_score(None, 0.2), 50.0)

    def test_diversity(self):
        rows = [inc(crash=c) for c in ("A", "B", "C", "D")]
        self.assertAlmostEqual(nh.diversity(rows, 4)[0], 100.0)
        rows = [inc(crash="A")] * 5
        self.assertEqual(nh.diversity(rows, 4)[0], 0.0)

    def test_operator_aliases(self):
        self.assertEqual(nh.canonical_operator("Cruise LLC", "General Motors, LLC"), "Cruise")
        self.assertEqual(nh.canonical_operator("Waymo LLC.", "Transdev Alternative Services"), "Waymo")
        self.assertEqual(nh.canonical_operator("Zoox Inc.", "Zoox, Inc."), "Zoox")
        self.assertEqual(nh.canonical_operator("", "Lucid USA, Inc."), "Lucid")
        self.assertEqual(nh.canonical_operator("LLC", "Waymo LLC"), "Waymo")

    def test_unobservable_dimensions_are_neutral(self):
        rows = [inc() for _ in range(12)]
        coh = nh.cohort_constants(rows + [inc(sev=2, src="current")])
        u = nh.score_unit("Op", "Op", "all", rows, coh, 50.0, "test")
        self.assertEqual(u["dimension_scores"]["Failure detection"], 50.0)
        self.assertEqual(u["dimension_scores"]["Useful function"], 50.0)


class TestDerivedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj = derived()
        cls.inc, cls.stats = nh.incidents_from_derived(cls.obj)
        cls.rep = nh.build_report(cls.inc, cls.stats, "test")
        with open(REPORT) as f:
            cls.committed = json.load(f)

    def test_committed_report_rebuilds_exactly(self):
        a = dict(self.committed)
        b = dict(self.rep)
        a["source"] = dict(a["source"], loaded_from=None)
        b["source"] = dict(b["source"], loaded_from=None)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_deterministic(self):
        again = nh.build_report(self.inc, self.stats, "test")
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.rep, sort_keys=True))

    def test_pinned_hashes_and_schema(self):
        src = self.committed["source"]["files"]
        for k in nh.FILES:
            self.assertEqual(src[k]["sha256"], nh.SHA256[k])
            self.assertEqual(src[k]["bytes"], nh.SIZES[k])
            self.assertEqual(self.obj["derived_from"][k]["sha256"], nh.SHA256[k])
        for key in ["report", "disclaimer", "source", "dedupe", "records", "cohort_constants", "mapping",
                    "formula", "operators", "operator_half_years", "hypothesis", "california_dmv_cross_check"]:
            self.assertIn(key, self.committed)
        for d in aq_formula.DIMENSIONS:
            self.assertIn("formula", self.committed["mapping"][d])

    def test_disclaimer(self):
        d = self.committed["disclaimer"].lower()
        self.assertIn("exploratory retrospective mapping of public data", d)
        self.assertIn("not a safety or certification result", d)
        self.assertIn("not normalized", d)

    def test_dedupe_counts(self):
        s = self.committed["dedupe"]
        self.assertEqual(s["rows_archive"], 2295)
        self.assertEqual(s["rows_current"], 2008)
        self.assertEqual(s["report_ids_in_both_files"], 0)
        self.assertEqual(s["same_incident_ids_in_both_files"], 0)
        self.assertEqual(s["incidents"], 3464)
        self.assertEqual(len(self.inc), 3464)
        self.assertEqual(sum(u["incidents"] for u in self.committed["operators"])
                         + sum(u["incidents"] for u in self.committed["excluded_operators"]), 3464)

    def test_scores_consistent_with_formula(self):
        for u in self.committed["operators"] + self.committed["operator_half_years"]:
            scores = [u["dimension_scores"][aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS]
            self.assertTrue(all(0 <= s <= 100 for s in scores))
            aq = aq_formula.compute_aq(scores)
            self.assertEqual(round(aq["linear_aq"], 2), u["linear_aq"])
            self.assertEqual(round(aq["bottleneck_adjusted_aq"], 2), u["bottleneck_adjusted_aq"])
            self.assertEqual(min(scores) < 35, u["bottleneck_triggered"])
            self.assertGreaterEqual(u["incidents"], nh.MIN_INCIDENTS)

    def test_california_cross_check(self):
        cc = self.committed["california_dmv_cross_check"]
        names = {e["california_dmv_fleet"] for e in cc["entities"]}
        self.assertEqual(names, {"Cruise", "PonyAI", "Waymo", "Zoox"})
        self.assertEqual(cc["entities_in_both"], 3)

    def test_no_vins_or_narratives_in_committed_files(self):
        allowed = {"operator", "year", "month", "date_from", "source", "reports_in_incident", "reporting_entities",
                   "severity", "severity_label", "crash_with", "sv_movement", "cp_movement", "automation",
                   "operator_type", "within_odd", "sv_towed", "sv_airbag"}
        for d in self.inc:
            self.assertEqual(set(d), allowed)
        for path in (DERIVED, REPORT):
            with open(path) as f:
                text = f.read().lower()
            for bad in ['"vin"', '"narrative"', "latitude", "longitude", "address"]:
                self.assertNotIn(bad, text)
            # "narrative" may only appear in the category label "Other, see Narrative" or the
            # derived-table description ("no narratives"); no narrative text is stored.
            rest = text.replace("see narrative", "").replace("no narratives", "")
            self.assertNotIn("narrative", rest)

    def test_tampered_derived_rejected(self):
        bad = copy.deepcopy(self.obj)
        bad["derived_from"]["current"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            nh.incidents_from_derived(bad)


class TestRawFiles(unittest.TestCase):
    def test_raw_matches_derived(self):
        tables = raw_tables()
        inc_raw, stats_raw = nh.dedupe(tables)
        inc_der, stats_der = nh.incidents_from_derived(derived())
        self.assertEqual(json.dumps(inc_raw, sort_keys=True), json.dumps(inc_der, sort_keys=True))
        self.assertEqual(json.dumps(stats_raw, sort_keys=True), json.dumps(stats_der, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
