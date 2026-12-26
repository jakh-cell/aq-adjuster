"""Offline tests for NASA C-MAPSS turbofan engine degradation validation."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import aq_cmapss_validation as mod


def test_cmapss_reproducible_and_matches_committed():
    rep = mod.run_validation(mod.DEFAULT_DERIVED, out_path=None)
    with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
        committed = json.load(f)
    assert rep == committed
    assert rep["counts"]["evaluated_total"] == 707
    assert rep["counts"]["faulty"] == 159
    assert rep["counts"]["healthy"] == 548
    assert rep["diversity_is_setup"] is True


def test_cmapss_diversity_reflects_test_cell_setup():
    with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
        rep = json.load(f)
    assert rep["source"]["sha256"] == mod.DATASET_SHA256
    for u in rep["units"]:
        if u["subset"] in ("FD001", "FD003"):
            assert u["n_regimes"] == 1
            assert u["scores"]["diversity_independence"] == 0.0
        else:
            assert u["n_regimes"] >= 2
            assert u["scores"]["diversity_independence"] > 35.0
