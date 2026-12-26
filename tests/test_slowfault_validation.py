"""Offline tests for pre-registered slow-fault drift check validation (S1 & S2)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import aq_formula
import aq_slowfault_validation as mod


def test_preregistration_hash_matches():
    path = os.path.join(ROOT, mod.PREREGISTRATION_REL_PATH)
    assert os.path.isfile(path)
    assert mod._sha256_file(path) == mod.PREREGISTRATION_SHA256


def test_v1_formula_untouched():
    assert list(aq_formula.WEIGHTS.values()) == [18, 12, 22, 18, 16, 14]
    assert aq_formula.BOTTLENECK_THRESHOLD == 35.0
    assert aq_formula.BOTTLENECK_SLOPE == 0.55


def test_offline_rebuild_deterministic_and_exact():
    rebuilt_confirm = mod.run_all(from_raw=False, write_reports=False)
    with open(mod.CONFIRM_REPORT_PATH, "r", encoding="utf-8") as f:
        committed_confirm = json.load(f)
    assert rebuilt_confirm == committed_confirm

    rebuilt_ims, _ = mod.build_bearing_report(
        "ims_bearing",
        "AQ Adjuster real-world NASA IMS bearing run-to-failure validation (v1.0 vs slow-fault drift candidate)",
        mod.IMS_DERIVED_PATH,
        None,
    )
    with open(mod.IMS_REPORT_PATH, "r", encoding="utf-8") as f:
        committed_ims = json.load(f)
    assert rebuilt_ims == committed_ims

    rebuilt_femto, _ = mod.build_bearing_report(
        "femto_bearing",
        "AQ Adjuster real-world FEMTO-ST/PRONOSTIA IEEE PHM 2012 bearing validation (v1.0 vs slow-fault drift candidate)",
        mod.FEMTO_DERIVED_PATH,
        None,
    )
    with open(mod.FEMTO_REPORT_PATH, "r", encoding="utf-8") as f:
        committed_femto = json.load(f)
    assert rebuilt_femto == committed_femto


def test_pinned_hashes_and_disclaimers():
    for path, expected_sha in (
        (mod.IMS_REPORT_PATH, mod.IMS_ZIP_SHA256),
        (mod.FEMTO_REPORT_PATH, mod.FEMTO_TAR_SHA256),
    ):
        with open(path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        assert rep["source"]["archive_sha256"] == expected_sha
        assert "not a safety or certification result" in rep["disclaimer"].lower()
        assert rep["preregistration"]["sha256"] == mod.PREREGISTRATION_SHA256
        assert rep["unit_summary"]["diversity_setup_exempt_applies"] is False


def test_verdicts_and_key_counts():
    with open(mod.CONFIRM_REPORT_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    assert res["fresh_datasets"]["ims_bearing"]["n_units"] == 228
    assert res["fresh_datasets"]["femto_bearing"]["n_units"] == 486
    assert res["verdicts"]["S1_fresh_bearings"]["verdict"] == "NOT_CONFIRMED"
    assert res["verdicts"]["S2_nasa_contextual_replication"]["verdict"] == "CONFIRMED"
    s2 = res["verdicts"]["S2_nasa_contextual_replication"]["criteria"]
    assert s2["v1_0_contextual_detected"] == 1
    assert s2["slowfault_contextual_detected"] == 11
    assert s2["contextual_total"] == 43
    assert s2["all_105_matched_normal_far"] <= 0.10
