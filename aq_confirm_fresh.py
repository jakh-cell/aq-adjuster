#!/usr/bin/env python3
"""
AQ Adjuster v1.1 candidate (experimental) - pre-registered confirmation test
on three fresh, never-before-used public datasets (UCI Robot Execution Failures,
SKAB water-circulation testbed, NASA C-MAPSS turbofan engine degradation).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Strictly evaluates the pre-registered hypotheses in
calibration/PREREGISTRATION_FRESH.md (commit 317bee325f160b8c04b530a5e2284d3c0ad3b2a3):
  - H1: equal_weight_adjusted vs aq_v1_0 across the 3 fresh datasets
  - H2: v1_0_diversity_setup_exempt vs aq_v1_0 on cmapss (where Diversity is setup)
  - Replication: aq_v1_0 vs plain_average, lowest_skill, equal_weight_average

v1.0 in aq_formula.py is NOT modified. Standard library only, math.fsum,
deterministic across Python 3.10-3.12.

    python3 aq_confirm_fresh.py --out examples/confirm_fresh.json --print-summary
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402
import aq_head_to_head as h2h  # noqa: E402
import aq_calibration_lodo as lodo  # noqa: E402

__version__ = "1.1.0-candidate"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DEFAULT_OUT = os.path.join(ROOT, "examples", "confirm_fresh.json")
PREREGISTRATION_REL_PATH = os.path.join("calibration", "PREREGISTRATION_FRESH.md")
PREREGISTRATION_COMMIT = "317bee325f160b8c04b530a5e2284d3c0ad3b2a3"
PREREGISTRATION_SHA256 = "009b6c5c2ac09bdd66c93b9ec1dfe11bf8685bc73010ed6e181b4e5a03942742"

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_BASE_SEED = 20261240
TIE_EPS = 1e-12

DIM_ORDER = list(aq_formula.DIMENSIONS)
DIVERSITY_IDX = DIM_ORDER.index("diversity_independence")
V1_WEIGHTS = [float(aq_formula.WEIGHTS[d]) for d in DIM_ORDER]
EQUAL_WEIGHTS = [100.0 / 6.0] * 6
V1_THRESHOLD = float(aq_formula.BOTTLENECK_THRESHOLD)
V1_SLOPE = float(aq_formula.BOTTLENECK_SLOPE)

FRESH_DATASETS = [
    ("uci_robot", "examples/real_world_uci_robot_validation.json", False),
    ("skab", "examples/real_world_skab_validation.json", False),
    ("cmapss", "examples/real_world_cmapss_validation.json", True),
]

DISCLAIMER = (
    "Exploratory retrospective analysis of public datasets, not a safety or "
    "certification result. AQ v1.0 in aq_formula.py remains unchanged as the "
    "published formula."
)


def _r(val, digits=4):
    if val is None:
        return None
    return round(float(val), digits)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_fresh_units(rel_path):
    full_path = os.path.join(ROOT, rel_path)
    with open(full_path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    units = []
    for u in rep["units"]:
        dims = [float(u["scores"][d]) for d in DIM_ORDER]
        entry = {
            "id": u["id"],
            "label": int(u["label"]),
            "dims": dims,
        }
        if "rul" in u:
            entry["rul"] = int(u["rul"])
        units.append(entry)
    return rep, units, _sha256_file(full_path)


def _score_vectors(units):
    """Return dict of competitor_id -> list of scores (lower = riskier)."""
    out = {
        "plain_average": [],
        "aq_adjusted": [],
        "lowest_skill": [],
        "equal_weight_average": [],
        "equal_weight_adjusted": [],
        "v1_0_diversity_setup_exempt": [],
        "equal_weight_diversity_setup_exempt": [],
    }
    for u in units:
        d = u["dims"]
        lin_v1 = math.fsum((d[i] / 100.0) * V1_WEIGHTS[i] for i in range(6))
        lin_eq = math.fsum(d) / 6.0
        out["plain_average"].append(lin_v1)
        out["aq_adjusted"].append(lodo.adjusted_score(d, V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=None))
        out["lowest_skill"].append(min(d))
        out["equal_weight_average"].append(lin_eq)
        out["equal_weight_adjusted"].append(lodo.adjusted_score(d, EQUAL_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=None))
        out["v1_0_diversity_setup_exempt"].append(
            lodo.adjusted_score(d, V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=DIVERSITY_IDX)
        )
        out["equal_weight_diversity_setup_exempt"].append(
            lodo.adjusted_score(d, EQUAL_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=DIVERSITY_IDX)
        )
    return out


def _paired_bootstrap_deltas(scores_a, scores_b, labels, seed, n_resamples=BOOTSTRAP_RESAMPLES):
    """Stratified paired bootstrap of AUC(a) - AUC(b)."""
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    point_a = h2h.roc_auc_lower_riskier(scores_a, labels)
    point_b = h2h.roc_auc_lower_riskier(scores_b, labels)
    point_delta = point_a - point_b

    rng = random.Random(seed)
    boot_deltas = []
    boot_a = []
    boot_b = []
    for _ in range(n_resamples):
        p_draw = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)]
        n_draw = [neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)]
        idx = p_draw + n_draw
        y_s = [1] * n_pos + [0] * n_neg
        sa = [scores_a[i] for i in idx]
        sb = [scores_b[i] for i in idx]
        aa = h2h.roc_auc_lower_riskier(sa, y_s)
        ab = h2h.roc_auc_lower_riskier(sb, y_s)
        boot_a.append(aa)
        boot_b.append(ab)
        boot_deltas.append(aa - ab)

    summary = lodo._summarize_bootstrap_deltas(point_delta, boot_deltas)
    summary["auc_a"] = _r(point_a, 4)
    summary["auc_b"] = _r(point_b, 4)
    return summary, boot_deltas


def _spearman_bootstrap(scores, targets, seed, n_resamples=BOOTSTRAP_RESAMPLES):
    """Spearman rho between (-score) and target (higher = worse) with bootstrap 95% CI."""
    neg_scores = [-float(s) for s in scores]
    point = h2h.spearman_rho(neg_scores, targets)
    n = len(scores)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        xs = [neg_scores[i] for i in idx]
        ys = [targets[i] for i in idx]
        r = h2h.spearman_rho(xs, ys)
        if r is not None:
            boots.append(r)
    boots.sort()
    return {
        "spearman_rho": _r(point, 4),
        "ci95_low": _r(h2h._quantile(boots, 0.025), 4),
        "ci95_high": _r(h2h._quantile(boots, 0.975), 4),
    }


def run_confirmation(out_path=None):
    prereg_path = os.path.join(ROOT, PREREGISTRATION_REL_PATH)
    prereg_sha = _sha256_file(prereg_path)
    if prereg_sha != PREREGISTRATION_SHA256:
        raise ValueError(
            f"PREREGISTRATION_FRESH.md SHA-256 mismatch: {prereg_sha} != {PREREGISTRATION_SHA256}"
        )

    per_dataset = {}
    h1_boot_draws = []
    h1_exempt_boot_draws = []
    h1_wins = 0
    h1_exempt_wins = 0
    h2_result = None

    for ds_idx, (slug, rel_path, div_is_setup) in enumerate(FRESH_DATASETS):
        rep, units, rep_sha = _load_fresh_units(rel_path)
        labels = [u["label"] for u in units]
        scores = _score_vectors(units)
        seed = BOOTSTRAP_BASE_SEED + ds_idx

        aucs = {k: _r(h2h.roc_auc_lower_riskier(v, labels), 4) for k, v in scores.items()}

        # H1: equal_weight_adjusted vs aq_adjusted
        h1_cmp, h1_boots = _paired_bootstrap_deltas(
            scores["equal_weight_adjusted"], scores["aq_adjusted"], labels, seed
        )
        h1_boot_draws.append(h1_boots)
        if h1_cmp["outcome"] == "win":
            h1_wins += 1

        # Sensitivity H1 (using diversity_setup_exempt on cmapss)
        if div_is_setup:
            h1_ex_cmp, h1_ex_boots = _paired_bootstrap_deltas(
                scores["equal_weight_diversity_setup_exempt"],
                scores["v1_0_diversity_setup_exempt"],
                labels,
                seed + 100,
            )
            h1_exempt_boot_draws.append(h1_ex_boots)
            if h1_ex_cmp["outcome"] == "win":
                h1_exempt_wins += 1
        else:
            h1_ex_cmp = h1_cmp
            h1_exempt_boot_draws.append(h1_boots)
            if h1_cmp["outcome"] == "win":
                h1_exempt_wins += 1

        # Replication comparisons (aq_adjusted vs baselines)
        rep_vs_plain, _ = _paired_bootstrap_deltas(
            scores["aq_adjusted"], scores["plain_average"], labels, seed + 10
        )
        rep_vs_lowest, _ = _paired_bootstrap_deltas(
            scores["aq_adjusted"], scores["lowest_skill"], labels, seed + 20
        )
        rep_vs_eq_avg, _ = _paired_bootstrap_deltas(
            scores["aq_adjusted"], scores["equal_weight_average"], labels, seed + 30
        )

        safeguard_v1 = lodo._safeguard_rates(units, V1_THRESHOLD, exempt_idx=None)

        ds_entry = {
            "dataset": rep["dataset"],
            "slug": slug,
            "diversity_is_setup": div_is_setup,
            "report_path": rel_path,
            "report_sha256": rep_sha,
            "counts": rep["counts"],
            "aucs": aucs,
            "safeguard_v1_0": safeguard_v1,
            "hidden_risk_caught_total": rep["summary"]["hidden_risk_caught_total"],
            "hidden_risk_caught_faulty": rep["summary"]["hidden_risk_caught_faulty"],
            "h1_equal_vs_v1": h1_cmp,
            "replication": {
                "aq_v1_vs_plain_average": rep_vs_plain,
                "aq_v1_vs_lowest_skill": rep_vs_lowest,
                "aq_v1_vs_equal_weight_average": rep_vs_eq_avg,
            },
        }

        if div_is_setup:
            h2_auc_cmp, _ = _paired_bootstrap_deltas(
                scores["v1_0_diversity_setup_exempt"], scores["aq_adjusted"], labels, seed + 50
            )
            safeguard_ex = lodo._safeguard_rates(units, V1_THRESHOLD, exempt_idx=DIVERSITY_IDX)

            fa_v1 = safeguard_v1["healthy_false_alarm"]
            fa_ex = safeguard_ex["healthy_false_alarm"]
            fa_drop_pp = round(fa_v1["rate_pct"] - fa_ex["rate_pct"], 2)
            non_overlapping_ci = bool(fa_ex["ci95_high_pct"] < fa_v1["ci95_low_pct"])
            auc_preserved = bool(h2_auc_cmp["ci95_low"] >= -0.02)
            h2_confirmed = bool((fa_drop_pp >= 5.0 and non_overlapping_ci) and auc_preserved)

            neg_ruls = [-u["rul"] for u in units]
            rho_v1 = _spearman_bootstrap(scores["aq_adjusted"], neg_ruls, seed + 60)
            rho_ex = _spearman_bootstrap(scores["v1_0_diversity_setup_exempt"], neg_ruls, seed + 61)

            h2_result = {
                "applicable_dataset": slug,
                "verdict": "CONFIRMED" if h2_confirmed else "NOT_CONFIRMED",
                "criteria": {
                    "fa_drop_pp": fa_drop_pp,
                    "fa_drop_at_least_5pp": bool(fa_drop_pp >= 5.0),
                    "wilson_cis_non_overlapping": non_overlapping_ci,
                    "auc_ci95_low_ge_minus_0_02": auc_preserved,
                },
                "safeguard_v1_0": safeguard_v1,
                "safeguard_diversity_setup_exempt": safeguard_ex,
                "auc_exempt_vs_v1_0": h2_auc_cmp,
                "continuous_spearman_vs_neg_rul": {
                    "aq_v1_0": rho_v1,
                    "v1_0_diversity_setup_exempt": rho_ex,
                },
            }
            ds_entry["h1_sensitivity_with_exempt"] = h1_ex_cmp

        per_dataset[slug] = ds_entry

    # Pooled macro-average for H1
    pooled_point = math.fsum(
        per_dataset[s]["h1_equal_vs_v1"]["delta_auc"] for s, _, _ in FRESH_DATASETS
    ) / len(FRESH_DATASETS)
    pooled_boots = [
        math.fsum(h1_boot_draws[i][b] for i in range(len(FRESH_DATASETS))) / len(FRESH_DATASETS)
        for b in range(BOOTSTRAP_RESAMPLES)
    ]
    pooled_h1 = lodo._summarize_bootstrap_deltas(pooled_point, pooled_boots)
    h1_confirmed = bool(h1_wins >= 2 and pooled_h1["ci95_low"] > 0.0)

    # Sensitivity pooled macro-average for H1 (with exempt on cmapss)
    pooled_ex_point = math.fsum(
        (per_dataset[s]["h1_sensitivity_with_exempt"]["delta_auc"]
         if s == "cmapss" else per_dataset[s]["h1_equal_vs_v1"]["delta_auc"])
        for s, _, _ in FRESH_DATASETS
    ) / len(FRESH_DATASETS)
    pooled_ex_boots = [
        math.fsum(h1_exempt_boot_draws[i][b] for i in range(len(FRESH_DATASETS))) / len(FRESH_DATASETS)
        for b in range(BOOTSTRAP_RESAMPLES)
    ]
    pooled_h1_ex = lodo._summarize_bootstrap_deltas(pooled_ex_point, pooled_ex_boots)

    # Replication summary
    rep_wins_lowest = sum(
        1 for s, _, _ in FRESH_DATASETS
        if per_dataset[s]["replication"]["aq_v1_vs_lowest_skill"]["outcome"] == "win"
    )
    rep_wins_plain = sum(
        1 for s, _, _ in FRESH_DATASETS
        if per_dataset[s]["replication"]["aq_v1_vs_plain_average"]["outcome"] == "win"
    )

    result = {
        "schema_version": "1.1.0-candidate",
        "disclaimer": DISCLAIMER,
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "sha256": prereg_sha,
        },
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_base_seed": BOOTSTRAP_BASE_SEED,
        "verdicts": {
            "H1_equal_weights": {
                "verdict": "CONFIRMED" if h1_confirmed else "NOT_CONFIRMED",
                "wins": h1_wins,
                "total_datasets": len(FRESH_DATASETS),
                "pooled_macro_delta_auc": pooled_h1,
                "sensitivity_with_cmapss_exempt": {
                    "wins": h1_exempt_wins,
                    "pooled_macro_delta_auc": pooled_h1_ex,
                },
            },
            "H2_diversity_setup_exempt": h2_result,
            "replication_head_to_head": {
                "aq_v1_beats_lowest_skill": f"{rep_wins_lowest}/{len(FRESH_DATASETS)}",
                "aq_v1_beats_plain_average": f"{rep_wins_plain}/{len(FRESH_DATASETS)}",
            },
        },
        "datasets": per_dataset,
    }

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser(description="Pre-registered fresh-dataset confirmation for AQ v1.1 hints")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output JSON path")
    ap.add_argument("--print-summary", action="store_true", help="Print compact verdict summary")
    args = ap.parse_args()
    res = run_confirmation(args.out)
    if args.print_summary:
        v = res["verdicts"]
        h1 = v["H1_equal_weights"]
        h2 = v["H2_diversity_setup_exempt"]
        print("=== H1 (Equal weights vs v1.0) ===")
        print(f"Verdict: {h1['verdict']} | wins={h1['wins']}/{h1['total_datasets']} | pooled dAUC={h1['pooled_macro_delta_auc']['delta_auc']} [{h1['pooled_macro_delta_auc']['ci95_low']}, {h1['pooled_macro_delta_auc']['ci95_high']}]")
        print(f"  Sensitivity (w/ C-MAPSS exempt): wins={h1['sensitivity_with_cmapss_exempt']['wins']}/3 | pooled dAUC={h1['sensitivity_with_cmapss_exempt']['pooled_macro_delta_auc']['delta_auc']} [{h1['sensitivity_with_cmapss_exempt']['pooled_macro_delta_auc']['ci95_low']}, {h1['sensitivity_with_cmapss_exempt']['pooled_macro_delta_auc']['ci95_high']}]")
        print("=== H2 (diversity_setup_exempt on C-MAPSS) ===")
        print(f"Verdict: {h2['verdict']} | FA: {h2['safeguard_v1_0']['healthy_false_alarm']['rate_pct']}% -> {h2['safeguard_diversity_setup_exempt']['healthy_false_alarm']['rate_pct']}% (drop {h2['criteria']['fa_drop_pp']} pp) | dAUC={h2['auc_exempt_vs_v1_0']['delta_auc']} [{h2['auc_exempt_vs_v1_0']['ci95_low']}, {h2['auc_exempt_vs_v1_0']['ci95_high']}]")
        print(f"  Spearman vs -RUL: v1.0={h2['continuous_spearman_vs_neg_rul']['aq_v1_0']['spearman_rho']} -> exempt={h2['continuous_spearman_vs_neg_rul']['v1_0_diversity_setup_exempt']['spearman_rho']}")
        print("=== Replication ===")
        print(f"AQ v1.0 beats lowest_skill: {v['replication_head_to_head']['aq_v1_beats_lowest_skill']} | beats plain_average: {v['replication_head_to_head']['aq_v1_beats_plain_average']}")
        for slug, d in res["datasets"].items():
            a = d["aucs"]
            print(f"  [{slug}] v1={a['aq_adjusted']} eq={a['equal_weight_adjusted']} plain={a['plain_average']} low={a['lowest_skill']} ex={a['v1_0_diversity_setup_exempt']}")


if __name__ == "__main__":
    main()
