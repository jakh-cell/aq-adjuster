"""Offline tests for SKAB water-circulation testbed validation."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import aq_skab_validation as mod


def test_skab_reproducible_and_matches_committed():
    rep = mod.run_validation(mod.DEFAULT_DERIVED, out_path=None)
    with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
        committed = json.load(f)
    assert rep == committed
    assert rep["counts"]["evaluated_total"] == 68
    assert rep["counts"]["faulty"] == 34
    assert rep["counts"]["healthy"] == 34
    assert rep["diversity_is_setup"] is False


def test_skab_scores_in_bounds_and_pinned():
    with open(mod.DEFAULT_OUT, "r", encoding="utf-8") as f:
        rep = json.load(f)
    assert "not a safety or certification result" in rep["disclaimer"].lower()
    assert rep["source"]["commit"] == mod.REPO_COMMIT
    assert rep["source"]["sha256"] == mod.DATASET_SHA256
    for u in rep["units"]:
        assert 0.0 <= u["linear_aq"] <= 100.0
        assert 0.0 <= u["adjusted_aq"] <= u["linear_aq"] + 1e-9
