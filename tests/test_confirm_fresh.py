"""Offline tests for pre-registered fresh-dataset confirmation (H1, H2, replication)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import aq_confirm_fresh as mod
import aq_formula


def test_preregistration_hash_matches():
    path = os.path.join(ROOT, mod.PREREGISTRATION_REL_PATH)
    assert os.path.isfile(path)
    assert mod._sha256_file(path) == mod.PREREGISTRATION_SHA256


def test_confirm_fresh_deterministic_and_matches_committed():
    res = mod.run_confirmation(out_path=None)
    with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
        committed = json.load(f)
    assert res == committed


def test_confirm_fresh_verdicts_and_v1_untouched():
    with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
        res = json.load(f)
    # v1.0 formula constants remain untouched
    assert list(aq_formula.WEIGHTS.values()) == [18, 12, 22, 18, 16, 14]
    assert aq_formula.BOTTLENECK_THRESHOLD == 35.0
    assert aq_formula.BOTTLENECK_SLOPE == 0.55

    v = res["verdicts"]
    assert v["H1_equal_weights"]["verdict"] == "NOT_CONFIRMED"
    assert v["H1_equal_weights"]["wins"] == 3
    assert v["H2_diversity_setup_exempt"]["verdict"] == "CONFIRMED"
    assert v["H2_diversity_setup_exempt"]["criteria"]["fa_drop_pp"] >= 25.0
    assert v["H2_diversity_setup_exempt"]["auc_exempt_vs_v1_0"]["delta_auc"] > 0.03
    assert set(res["datasets"].keys()) == {"uci_robot", "skab", "cmapss"}
