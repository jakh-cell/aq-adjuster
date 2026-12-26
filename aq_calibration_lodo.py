#!/usr/bin/env python3
"""
AQ Adjuster v1.1 candidate (experimental) - pre-registered LODO weight calibration.

Copyright (c) 2026 Jackson Korakianitis - MIT License

Tests whether calibrated dimension weights beat the published AQ v1.0 weights
[18, 12, 22, 18, 16, 14] on held-out real-world datasets using leave-one-dataset-out
(LODO) cross-validation, strictly following calibration/PREREGISTRATION.md.

v1.0 in aq_formula.py is NOT modified. All outputs here are labeled
"v1.1 candidate (experimental)".

Standard library only. Uses math.fsum and deterministic PRNG across Python 3.10-3.12.

    python3 aq_calibration_lodo.py --out examples/calibration_lodo.json --print-summary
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

__version__ = "1.1.0-candidate"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DEFAULT_OUT = os.path.join(ROOT, "examples", "calibration_lodo.json")
PREREGISTRATION_REL_PATH = os.path.join("calibration", "PREREGISTRATION.md")
PREREGISTRATION_COMMIT = "928c65a42aabe22370e1610b40f79185449c00be"
PREREGISTRATION_SHA256 = "8670e927f3ec4f6adcdc4a31f24382af5e217c3f0d874da819f87f4d6cf7fda4"

DIRICHLET_CANDIDATES = 5000
DIRICHLET_SEED = 20261227
GRID_STEPS = 5  # steps of 20 summing to 100 -> C(5+6-1, 5) = 252 points
JOINT_TOP_K = 50
JOINT_THRESHOLDS = (25.0, 30.0, 35.0, 40.0, 45.0)
JOINT_SLOPES = (0.3, 0.55, 0.8)

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_BASE_SEED = 20261228
DROID_SIDE_BOOT_SEED = 20261239
TIE_EPS = 1e-12

DISCLAIMER = (
    "Exploratory analysis of public datasets, not a safety or certification result. "
    "All results are labeled v1.1 candidate (experimental); AQ v1.0 in aq_formula.py "
    "remains unchanged as the published formula."
)

DIM_ORDER = list(aq_formula.DIMENSIONS)
DIM_LABELS = [aq_formula.LABELS[d] for d in DIM_ORDER]
DIVERSITY_IDX = DIM_ORDER.index("diversity_independence")
V1_WEIGHTS = [float(aq_formula.WEIGHTS[d]) for d in DIM_ORDER]
EQUAL_WEIGHTS = [100.0 / 6.0] * 6
V1_THRESHOLD = float(aq_formula.BOTTLENECK_THRESHOLD)
V1_SLOPE = float(aq_formula.BOTTLENECK_SLOPE)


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


def _l2_dist_to_equal(weights):
    return math.sqrt(math.fsum((w - EQUAL_WEIGHTS[i]) ** 2 for i, w in enumerate(weights)))


def _weights_dict(weights, digits=4):
    return {DIM_ORDER[i]: round(float(weights[i]), digits) for i in range(6)}


def generate_simplex_grid(steps=GRID_STEPS):
    """All 6-tuples summing to 100 in steps of 100/steps (C(steps+5, 5) = 252 for steps=5)."""
    step_val = 100.0 / steps
    out = []

    def _rec(dim_idx, remaining, current):
        if dim_idx == 5:
            out.append(current + [remaining * step_val])
            return
        for k in range(remaining + 1):
            _rec(dim_idx + 1, remaining - k, current + [k * step_val])

    _rec(0, steps, [])
    return out


def build_candidate_pool():
    """Return deterministic list of (source, weights) tuples (size 5,254)."""
    pool = []
    pool.append(("v1_0", list(V1_WEIGHTS)))
    pool.append(("equal", list(EQUAL_WEIGHTS)))
    for w in generate_simplex_grid(GRID_STEPS):
        pool.append(("grid", w))
    for w in h2h.generate_random_weights(DIRICHLET_CANDIDATES, DIRICHLET_SEED):
        pool.append(("dirichlet", w))
    return pool


def adjusted_score(dims, weights, threshold=V1_THRESHOLD, slope=V1_SLOPE, exempt_idx=None):
    """Adjusted AQ for arbitrary weights/threshold/slope, optionally exempting one dim from safeguard."""
    lin = math.fsum((dims[i] / 100.0) * weights[i] for i in range(6))
    if exempt_idx is None:
        m = min(dims)
    else:
        m = min(dims[i] for i in range(6) if i != exempt_idx)
    if m < threshold:
        val = lin - (threshold - m) * slope
        return 0.0 if val < 0.0 else val
    return lin


def _dataset_auc_for_params(scaled_dims, min_dims, labels, weights, threshold, slope):
    w0, w1, w2, w3, w4, w5 = weights
    scores = []
    for s, m in zip(scaled_dims, min_dims):
        lin = math.fsum((s[0] * w0, s[1] * w1, s[2] * w2, s[3] * w3, s[4] * w4, s[5] * w5))
        if m < threshold:
            val = lin - (threshold - m) * slope
            scores.append(0.0 if val < 0.0 else val)
        else:
            scores.append(lin)
    return h2h.roc_auc_lower_riskier(scores, labels)


def _safeguard_rates(units, threshold=V1_THRESHOLD, exempt_idx=None):
    faulty_k = 0
    faulty_n = 0
    healthy_k = 0
    healthy_n = 0
    for u in units:
        d = u["dims"]
        m = min(d) if exempt_idx is None else min(d[i] for i in range(6) if i != exempt_idx)
        flagged = m < threshold
        if u["label"] == 1:
            faulty_n += 1
            if flagged:
                faulty_k += 1
        else:
            healthy_n += 1
            if flagged:
                healthy_k += 1
    return {
        "threshold": threshold,
        "faulty_detection": h2h.wilson(faulty_k, faulty_n),
        "healthy_false_alarm": h2h.wilson(healthy_k, healthy_n),
    }


def _outcome_from_delta(delta):
    if delta > TIE_EPS:
        return "win"
    if delta < -TIE_EPS:
        return "loss"
    return "tie"


def _summarize_bootstrap_deltas(point_delta, boot_deltas):
    b_sorted = sorted(boot_deltas)
    lo = h2h._quantile(b_sorted, 0.025)
    hi = h2h._quantile(b_sorted, 0.975)
    return {
        "delta_auc": _r(point_delta, 4),
        "ci95_low": _r(lo, 4),
        "ci95_high": _r(hi, 4),
        "outcome": _outcome_from_delta(point_delta),
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _summarize_bootstrap_auc(point_auc, boot_aucs):
    b_sorted = sorted(boot_aucs)
    return {
        "roc_auc": _r(point_auc, 4),
        "ci95_low": _r(h2h._quantile(b_sorted, 0.025), 4),
        "ci95_high": _r(h2h._quantile(b_sorted, 0.975), 4),
    }


def _weight_stability_stats(weight_vectors):
    """Compute per-dimension summary and pairwise L1 / cosine similarity across folds."""
    k = len(weight_vectors)
    per_dim = {}
    for idx, dim_id in enumerate(DIM_ORDER):
        vals = [w[idx] for w in weight_vectors]
        mean = math.fsum(vals) / k
        var = math.fsum((v - mean) ** 2 for v in vals) / k
        per_dim[dim_id] = {
            "label": DIM_LABELS[idx],
            "v1_0_weight": V1_WEIGHTS[idx],
            "mean": _r(mean, 2),
            "min": _r(min(vals), 2),
            "max": _r(max(vals), 2),
            "stdev": _r(math.sqrt(var), 2),
        }
    l1s = []
    cosines = []
    for i in range(k):
        for j in range(i + 1, k):
            wi, wj = weight_vectors[i], weight_vectors[j]
            l1s.append(math.fsum(abs(wi[d] - wj[d]) for d in range(6)))
            dot = math.fsum(wi[d] * wj[d] for d in range(6))
            ni = math.sqrt(math.fsum(wi[d] ** 2 for d in range(6)))
            nj = math.sqrt(math.fsum(wj[d] ** 2 for d in range(6)))
            cosines.append(dot / (ni * nj) if ni > 0.0 and nj > 0.0 else 0.0)
    return {
        "per_dimension": per_dim,
        "mean_pairwise_l1_distance": _r(math.fsum(l1s) / len(l1s), 2),
        "mean_pairwise_cosine_similarity": _r(math.fsum(cosines) / len(cosines), 4),
    }


def run_droid_diversity_side_experiment(droid_bin, droid_lab_months, droid_labs):
    """Pre-declared separate experiment: exempt Diversity & independence from <35 safeguard on DROID."""
    labels = [u["label"] for u in droid_bin]
    scores_v1 = [adjusted_score(u["dims"], V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=None) for u in droid_bin]
    scores_ex = [adjusted_score(u["dims"], V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=DIVERSITY_IDX) for u in droid_bin]
    scores_pl = [h2h.score_vector(u["dims"], V1_WEIGHTS) for u in droid_bin]

    auc_v1 = h2h.roc_auc_lower_riskier(scores_v1, labels)
    auc_ex = h2h.roc_auc_lower_riskier(scores_ex, labels)
    auc_pl = h2h.roc_auc_lower_riskier(scores_pl, labels)

    boot_idx = h2h._stratified_bootstrap_indices(labels, BOOTSTRAP_RESAMPLES, DROID_SIDE_BOOT_SEED)
    b_v1, b_ex, b_pl, b_d_v1, b_d_pl = [], [], [], [], []
    for p_idx, n_idx in boot_idx:
        av1 = h2h._roc_auc_from_pos_neg([scores_v1[i] for i in p_idx], [scores_v1[i] for i in n_idx])
        aex = h2h._roc_auc_from_pos_neg([scores_ex[i] for i in p_idx], [scores_ex[i] for i in n_idx])
        apl = h2h._roc_auc_from_pos_neg([scores_pl[i] for i in p_idx], [scores_pl[i] for i in n_idx])
        b_v1.append(av1)
        b_ex.append(aex)
        b_pl.append(apl)
        b_d_v1.append(aex - av1)
        b_d_pl.append(aex - apl)

    def _continuous_block(records, seed):
        rates = [float(r["failure_rate_pct"]) for r in records]
        dims_list = [h2h.dims_from_labeled_dict(r["dimension_scores"]) for r in records]
        sv1 = [adjusted_score(d, V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=None) for d in dims_list]
        sex = [adjusted_score(d, V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE, exempt_idx=DIVERSITY_IDX) for d in dims_list]
        spl = [h2h.score_vector(d, V1_WEIGHTS) for d in dims_list]
        rv1 = h2h.spearman_rho(sv1, rates)
        rex = h2h.spearman_rho(sex, rates)
        rpl = h2h.spearman_rho(spl, rates)

        u_idx = h2h._unstratified_bootstrap_indices(len(records), BOOTSTRAP_RESAMPLES, seed)
        bv1, bex, bpl, bd = [], [], [], []
        for idx in u_idx:
            yr = [rates[i] for i in idx]
            r1 = h2h.spearman_rho([sv1[i] for i in idx], yr)
            r2 = h2h.spearman_rho([sex[i] for i in idx], yr)
            r3 = h2h.spearman_rho([spl[i] for i in idx], yr)
            if r1 is not None and r2 is not None and r3 is not None:
                bv1.append(r1)
                bex.append(r2)
                bpl.append(r3)
                bd.append(r2 - r1)  # more negative is stronger alignment

        def _rho_stat(val, arr):
            s = sorted(arr)
            return {
                "spearman_rho": _r(val, 4),
                "ci95_low": _r(h2h._quantile(s, 0.025), 4),
                "ci95_high": _r(h2h._quantile(s, 0.975), 4),
            }

        bd_s = sorted(bd)
        return {
            "units": len(records),
            "note": "Lower AQ should mean higher failure_rate_pct -> more negative rho is better.",
            "aq_v1_0": _rho_stat(rv1, bv1),
            "v1_0_diversity_setup_exempt": _rho_stat(rex, bex),
            "plain_average": _rho_stat(rpl, bpl),
            "delta_rho_exempt_minus_v1_0": {
                "delta_rho": _r(rex - rv1, 4),
                "ci95_low": _r(h2h._quantile(bd_s, 0.025), 4),
                "ci95_high": _r(h2h._quantile(bd_s, 0.975), 4),
                "improved_alignment": bool((rex - rv1) < -TIE_EPS),
            },
        }

    return {
        "separate_predeclared_experiment_not_in_lodo_verdict": True,
        "rule_name": "diversity_setup_exempt",
        "description": (
            "Keeps Diversity & independence in the v1.0 linear weighted sum (weight 18) "
            "but excludes it from triggering the <35 bottleneck safeguard when Diversity "
            "measures data-collection/operator-count setup rather than system fault behaviour."
        ),
        "binary_lab_months_49": {
            "units_total": len(droid_bin),
            "faulty_units": sum(labels),
            "healthy_units": len(labels) - sum(labels),
            "aq_v1_0": {
                **_summarize_bootstrap_auc(auc_v1, b_v1),
                "safeguard_flag": _safeguard_rates(droid_bin, V1_THRESHOLD, exempt_idx=None),
            },
            "v1_0_diversity_setup_exempt": {
                **_summarize_bootstrap_auc(auc_ex, b_ex),
                "safeguard_flag": _safeguard_rates(droid_bin, V1_THRESHOLD, exempt_idx=DIVERSITY_IDX),
            },
            "plain_average": _summarize_bootstrap_auc(auc_pl, b_pl),
            "delta_auc_exempt_vs_v1_0": _summarize_bootstrap_deltas(auc_ex - auc_v1, b_d_v1),
            "delta_auc_exempt_vs_plain_average": _summarize_bootstrap_deltas(auc_ex - auc_pl, b_d_pl),
        },
        "continuous_spearman": {
            "lab_months_76": _continuous_block(droid_lab_months, DROID_SIDE_BOOT_SEED + 1),
            "labs_13": _continuous_block(droid_labs, DROID_SIDE_BOOT_SEED + 2),
        },
    }


def build_report(root=ROOT):
    prereg_path = os.path.join(root, PREREGISTRATION_REL_PATH)
    actual_prereg_sha = _sha256_file(prereg_path)

    uav_units, uav_path = h2h.load_cmu_alfa_uav(root)
    voraus_units, voraus_path = h2h.load_voraus_ad(root)
    nasa_units, nasa_path = h2h.load_nasa_smap_msl(root)
    droid_bin, droid_lab_months, droid_labs, droid_path = h2h.load_droid(root)

    dataset_specs = [
        ("cmu_alfa_uav", "CMU ALFA UAV (drones)", uav_units, uav_path),
        ("voraus_ad", "voraus-AD (robot arm)", voraus_units, voraus_path),
        ("nasa_smap_msl", "NASA SMAP/MSL (spacecraft)", nasa_units, nasa_path),
        ("droid_lab_months", "DROID (robot lab-months)", droid_bin, droid_path),
    ]

    # Precompute scaled dims, min dims, labels, and constant dimensions for each dataset
    ds_cache = []
    for ds_id, ds_name, units, src_path in dataset_specs:
        labels = [u["label"] for u in units]
        scaled_dims = [[v / 100.0 for v in u["dims"]] for u in units]
        min_dims = [min(u["dims"]) for u in units]
        constant_dims = []
        for idx, dim_label in enumerate(DIM_LABELS):
            vals = {round(u["dims"][idx], 6) for u in units}
            if len(vals) == 1:
                constant_dims.append({"dimension": dim_label, "value": next(iter(vals))})
        ds_cache.append({
            "id": ds_id,
            "name": ds_name,
            "units": units,
            "labels": labels,
            "scaled_dims": scaled_dims,
            "min_dims": min_dims,
            "constant_dims": constant_dims,
            "path": src_path,
        })

    # Candidate weight pool (5,254 fixed vectors)
    pool = build_candidate_pool()
    pool_l2 = [_l2_dist_to_equal(w) for _, w in pool]

    # Exact precomputation: AUC of every candidate weight vector on each of the 4 datasets
    # (mathematically identical to computing per fold, 3x faster)
    cand_aucs = []
    for ds in ds_cache:
        aucs = [
            _dataset_auc_for_params(ds["scaled_dims"], ds["min_dims"], ds["labels"], w, V1_THRESHOLD, V1_SLOPE)
            for _, w in pool
        ]
        cand_aucs.append(aucs)

    folds_out = []
    # Store per-fold bootstrap replicate arrays for exact 4-fold mean delta CI
    rep_deltas = {
        "v1_1_weights_vs_v1_0": [],
        "v1_1_weights_vs_equal_adjusted": [],
        "v1_1_joint_vs_v1_0": [],
        "equal_adjusted_vs_v1_0": [],
        "plain_average_vs_v1_0": [],
    }
    point_deltas = {k: [] for k in rep_deltas}
    held_out_aucs = {
        "v1_1_weights": [],
        "v1_1_joint": [],
        "aq_v1_0": [],
        "equal_weight_adjusted": [],
        "plain_average": [],
        "equal_weight_average": [],
    }
    weights_by_fold = []
    joint_weights_by_fold = []

    for fold_idx, held_ds in enumerate(ds_cache):
        train_indices = [i for i in range(len(ds_cache)) if i != fold_idx]

        # 1. Primary fit: weights only (threshold=35, slope=0.55)
        best_idx = None
        best_train_mean = -1.0
        train_means = []
        for c_idx in range(len(pool)):
            m_auc = math.fsum(cand_aucs[ti][c_idx] for ti in train_indices) / len(train_indices)
            train_means.append(m_auc)
            if best_idx is None or m_auc > best_train_mean + TIE_EPS:
                best_idx = c_idx
                best_train_mean = m_auc
            elif abs(m_auc - best_train_mean) <= TIE_EPS:
                if pool_l2[c_idx] < pool_l2[best_idx] - TIE_EPS:
                    best_idx = c_idx

        best_src, best_w = pool[best_idx]
        weights_by_fold.append(best_w)

        # 2. Secondary sensitivity fit: top-50 weights + v1_0 + equal x thresholds x slopes
        ranked_c = sorted(range(len(pool)), key=lambda i: (-train_means[i], pool_l2[i], i))
        joint_cand_indices = list(ranked_c[:JOINT_TOP_K])
        for anchor_idx in (0, 1):  # 0=v1_0, 1=equal
            if anchor_idx not in joint_cand_indices:
                joint_cand_indices.append(anchor_idx)

        best_joint = None  # tuple: (train_mean, -l2, -param_dist, -order, c_idx, tau, slope, train_aucs)
        order_counter = 0
        for c_idx in joint_cand_indices:
            w = pool[c_idx][1]
            l2 = pool_l2[c_idx]
            for tau in JOINT_THRESHOLDS:
                for slope in JOINT_SLOPES:
                    order_counter += 1
                    t_aucs = {
                        ds_cache[ti]["id"]: _dataset_auc_for_params(
                            ds_cache[ti]["scaled_dims"],
                            ds_cache[ti]["min_dims"],
                            ds_cache[ti]["labels"],
                            w,
                            tau,
                            slope,
                        )
                        for ti in train_indices
                    }
                    m_auc = math.fsum(t_aucs.values()) / len(train_indices)
                    p_dist = abs(tau - V1_THRESHOLD) / 5.0 + abs(slope - V1_SLOPE) / 0.25
                    if best_joint is None or m_auc > best_joint[0] + TIE_EPS:
                        best_joint = (m_auc, l2, p_dist, order_counter, c_idx, tau, slope, t_aucs)
                    elif abs(m_auc - best_joint[0]) <= TIE_EPS:
                        if (l2, p_dist, order_counter) < (best_joint[1], best_joint[2], best_joint[3]):
                            best_joint = (m_auc, l2, p_dist, order_counter, c_idx, tau, slope, t_aucs)

        j_train_mean, _, _, _, j_c_idx, j_tau, j_slope, j_train_aucs = best_joint
        j_src, j_w = pool[j_c_idx]
        joint_weights_by_fold.append(j_w)

        # 3. Held-out scoring and paired stratified bootstrap (2,000 resamples)
        units = held_ds["units"]
        labels = held_ds["labels"]
        sc = {
            "v1_1_weights": [adjusted_score(u["dims"], best_w, V1_THRESHOLD, V1_SLOPE) for u in units],
            "v1_1_joint": [adjusted_score(u["dims"], j_w, j_tau, j_slope) for u in units],
            "aq_v1_0": [adjusted_score(u["dims"], V1_WEIGHTS, V1_THRESHOLD, V1_SLOPE) for u in units],
            "equal_weight_adjusted": [adjusted_score(u["dims"], EQUAL_WEIGHTS, V1_THRESHOLD, V1_SLOPE) for u in units],
            "plain_average": [h2h.score_vector(u["dims"], V1_WEIGHTS) for u in units],
            "equal_weight_average": [h2h.score_vector(u["dims"], EQUAL_WEIGHTS) for u in units],
        }
        aucs_pt = {k: h2h.roc_auc_lower_riskier(v, labels) for k, v in sc.items()}
        for k, v in aucs_pt.items():
            held_out_aucs[k].append(v)

        boot_seed = BOOTSTRAP_BASE_SEED + (fold_idx + 1)
        boot_idx = h2h._stratified_bootstrap_indices(labels, BOOTSTRAP_RESAMPLES, boot_seed)
        boot_aucs = {k: [] for k in sc}
        for p_idx, n_idx in boot_idx:
            for k, vals in sc.items():
                boot_aucs[k].append(
                    h2h._roc_auc_from_pos_neg([vals[i] for i in p_idx], [vals[i] for i in n_idx])
                )

        d_w_v1 = [a - b for a, b in zip(boot_aucs["v1_1_weights"], boot_aucs["aq_v1_0"])]
        d_w_eq = [a - b for a, b in zip(boot_aucs["v1_1_weights"], boot_aucs["equal_weight_adjusted"])]
        d_j_v1 = [a - b for a, b in zip(boot_aucs["v1_1_joint"], boot_aucs["aq_v1_0"])]
        d_eq_v1 = [a - b for a, b in zip(boot_aucs["equal_weight_adjusted"], boot_aucs["aq_v1_0"])]
        d_pl_v1 = [a - b for a, b in zip(boot_aucs["plain_average"], boot_aucs["aq_v1_0"])]

        rep_deltas["v1_1_weights_vs_v1_0"].append(d_w_v1)
        rep_deltas["v1_1_weights_vs_equal_adjusted"].append(d_w_eq)
        rep_deltas["v1_1_joint_vs_v1_0"].append(d_j_v1)
        rep_deltas["equal_adjusted_vs_v1_0"].append(d_eq_v1)
        rep_deltas["plain_average_vs_v1_0"].append(d_pl_v1)

        pt_w_v1 = aucs_pt["v1_1_weights"] - aucs_pt["aq_v1_0"]
        pt_w_eq = aucs_pt["v1_1_weights"] - aucs_pt["equal_weight_adjusted"]
        pt_j_v1 = aucs_pt["v1_1_joint"] - aucs_pt["aq_v1_0"]
        pt_eq_v1 = aucs_pt["equal_weight_adjusted"] - aucs_pt["aq_v1_0"]
        pt_pl_v1 = aucs_pt["plain_average"] - aucs_pt["aq_v1_0"]

        point_deltas["v1_1_weights_vs_v1_0"].append(pt_w_v1)
        point_deltas["v1_1_weights_vs_equal_adjusted"].append(pt_w_eq)
        point_deltas["v1_1_joint_vs_v1_0"].append(pt_j_v1)
        point_deltas["equal_adjusted_vs_v1_0"].append(pt_eq_v1)
        point_deltas["plain_average_vs_v1_0"].append(pt_pl_v1)

        v1_flag = _safeguard_rates(units, V1_THRESHOLD)
        joint_flag = _safeguard_rates(units, j_tau)

        folds_out.append({
            "fold_index": fold_idx + 1,
            "held_out_id": held_ds["id"],
            "held_out_name": held_ds["name"],
            "train_ids": [ds_cache[ti]["id"] for ti in train_indices],
            "units_total": len(units),
            "faulty_units": sum(labels),
            "healthy_units": len(labels) - sum(labels),
            "constant_dimensions": held_ds["constant_dims"],
            "bootstrap_seed": boot_seed,
            "v1_1_weights_candidate": {
                "candidate_source": best_src,
                "fitted_weights": _weights_dict(best_w, 4),
                "fitted_weights_list": [_r(x, 4) for x in best_w],
                "threshold": V1_THRESHOLD,
                "slope": V1_SLOPE,
                "train_mean_auc": _r(best_train_mean, 4),
                "train_aucs": {ds_cache[ti]["id"]: _r(cand_aucs[ti][best_idx], 4) for ti in train_indices},
                "held_out": _summarize_bootstrap_auc(aucs_pt["v1_1_weights"], boot_aucs["v1_1_weights"]),
                "delta_vs_v1_0": _summarize_bootstrap_deltas(pt_w_v1, d_w_v1),
                "delta_vs_equal_adjusted": _summarize_bootstrap_deltas(pt_w_eq, d_w_eq),
                "safeguard_flag": v1_flag,
                "safeguard_flag_note": "Identical to v1.0 because <35 depends only on min(dims), not weights.",
            },
            "v1_1_joint_candidate": {
                "candidate_source": j_src,
                "fitted_weights": _weights_dict(j_w, 4),
                "fitted_weights_list": [_r(x, 4) for x in j_w],
                "fitted_threshold": j_tau,
                "fitted_slope": j_slope,
                "train_mean_auc": _r(j_train_mean, 4),
                "train_aucs": {k: _r(v, 4) for k, v in j_train_aucs.items()},
                "held_out": _summarize_bootstrap_auc(aucs_pt["v1_1_joint"], boot_aucs["v1_1_joint"]),
                "delta_vs_v1_0": _summarize_bootstrap_deltas(pt_j_v1, d_j_v1),
                "safeguard_flag": joint_flag,
            },
            "baselines": {
                "aq_v1_0": {
                    **_summarize_bootstrap_auc(aucs_pt["aq_v1_0"], boot_aucs["aq_v1_0"]),
                    "safeguard_flag": v1_flag,
                },
                "equal_weight_adjusted": {
                    **_summarize_bootstrap_auc(aucs_pt["equal_weight_adjusted"], boot_aucs["equal_weight_adjusted"]),
                    "delta_vs_v1_0": _summarize_bootstrap_deltas(pt_eq_v1, d_eq_v1),
                },
                "plain_average": {
                    **_summarize_bootstrap_auc(aucs_pt["plain_average"], boot_aucs["plain_average"]),
                    "delta_vs_v1_0": _summarize_bootstrap_deltas(pt_pl_v1, d_pl_v1),
                },
                "equal_weight_average": _summarize_bootstrap_auc(
                    aucs_pt["equal_weight_average"], boot_aucs["equal_weight_average"]
                ),
            },
        })

    def _across_fold_summary(key, auc_a_key, auc_b_key, include_verdict=False):
        pts = point_deltas[key]
        reps = rep_deltas[key]
        wins = sum(1 for d in pts if d > TIE_EPS)
        losses = sum(1 for d in pts if d < -TIE_EPS)
        ties = len(pts) - wins - losses
        mean_pt = math.fsum(pts) / len(pts)
        mean_reps = [
            math.fsum(reps[f][b] for f in range(len(reps))) / len(reps)
            for b in range(BOOTSTRAP_RESAMPLES)
        ]
        mean_reps.sort()
        lo = h2h._quantile(mean_reps, 0.025)
        hi = h2h._quantile(mean_reps, 0.975)
        out = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_held_out_auc_candidate": _r(math.fsum(held_out_aucs[auc_a_key]) / len(ds_cache), 4),
            "mean_held_out_auc_reference": _r(math.fsum(held_out_aucs[auc_b_key]) / len(ds_cache), 4),
            "mean_delta_auc": _r(mean_pt, 4),
            "mean_delta_auc_ci95_low": _r(lo, 4),
            "mean_delta_auc_ci95_high": _r(hi, 4),
            "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
        if include_verdict:
            meets_wins = wins >= 3
            meets_ci = bool(mean_pt > 0.0 and lo > 0.0)
            out["meets_win_count_criterion"] = meets_wins
            out["meets_ci_criterion"] = meets_ci
            out["verdict"] = (
                "v1.1 candidate supported" if (meets_wins and meets_ci) else "not supported; keep v1.0"
            )
        return out

    droid_side = run_droid_diversity_side_experiment(droid_bin, droid_lab_months, droid_labs)

    return {
        "report": "AQ Adjuster v1.1 candidate (experimental) - pre-registered LODO weight calibration",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "expected_sha256": PREREGISTRATION_SHA256,
            "actual_sha256": actual_prereg_sha,
            "sha256_matches": actual_prereg_sha == PREREGISTRATION_SHA256,
        },
        "v1_0_constants_unchanged": {
            "weights": _weights_dict(V1_WEIGHTS, 2),
            "threshold": V1_THRESHOLD,
            "slope": V1_SLOPE,
        },
        "protocol": {
            "method": "Leave-one-dataset-out (LODO) cross-validation across 4 independent labeled datasets",
            "excluded_datasets": ["mad_mast_multiagent (circular labels)"],
            "candidate_pool_size": len(pool),
            "simplex_grid_points": len(generate_simplex_grid(GRID_STEPS)),
            "dirichlet_samples": DIRICHLET_CANDIDATES,
            "dirichlet_seed": DIRICHLET_SEED,
            "joint_top_k_weights": JOINT_TOP_K,
            "joint_thresholds": list(JOINT_THRESHOLDS),
            "joint_slopes": list(JOINT_SLOPES),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_base_seed": BOOTSTRAP_BASE_SEED,
            "success_criterion": (
                "v1.1 candidate supported ONLY IF wins >= 3 of 4 held-out datasets AND "
                "mean held-out delta_AUC > 0 with 95% paired bootstrap CI strictly > 0; "
                "otherwise not supported; keep v1.0."
            ),
        },
        "sources": [
            {
                "id": ds["id"],
                "path": os.path.relpath(ds["path"], root),
                "sha256": _sha256_file(ds["path"]),
            }
            for ds in ds_cache
        ],
        "folds": folds_out,
        "summary": {
            "primary_v1_1_weights_vs_v1_0": _across_fold_summary(
                "v1_1_weights_vs_v1_0", "v1_1_weights", "aq_v1_0", include_verdict=True
            ),
            "v1_1_weights_vs_equal_adjusted": _across_fold_summary(
                "v1_1_weights_vs_equal_adjusted", "v1_1_weights", "equal_weight_adjusted", include_verdict=False
            ),
            "sensitivity_v1_1_joint_vs_v1_0": _across_fold_summary(
                "v1_1_joint_vs_v1_0", "v1_1_joint", "aq_v1_0", include_verdict=True
            ),
            "equal_weight_adjusted_vs_v1_0": _across_fold_summary(
                "equal_adjusted_vs_v1_0", "equal_weight_adjusted", "aq_v1_0", include_verdict=False
            ),
            "plain_average_vs_v1_0": _across_fold_summary(
                "plain_average_vs_v1_0", "plain_average", "aq_v1_0", include_verdict=False
            ),
        },
        "weight_stability": {
            "v1_1_weights_candidate": _weight_stability_stats(weights_by_fold),
            "v1_1_joint_candidate": _weight_stability_stats(joint_weights_by_fold),
        },
        "droid_diversity_side_experiment": droid_side,
    }


def _print_summary(report):
    s = report["summary"]["primary_v1_1_weights_vs_v1_0"]
    print("=== AQ v1.1 Candidate (Experimental) LODO Calibration ===")
    print("Preregistration SHA-256 match:", report["preregistration"]["sha256_matches"])
    print("PRIMARY VERDICT:", s["verdict"])
    print(
        "Primary v1.1 weights vs v1.0: wins=%d ties=%d losses=%d | mean_delta=%.4f [%.4f, %.4f]"
        % (s["wins"], s["ties"], s["losses"], s["mean_delta_auc"], s["mean_delta_auc_ci95_low"], s["mean_delta_auc_ci95_high"])
    )
    for f in report["folds"]:
        c = f["v1_1_weights_candidate"]
        b = f["baselines"]
        print(
            "  Fold %d (%s): train=%.4f | v1.1=%.4f vs v1.0=%.4f (delta=%+.4f [%+.4f, %+.4f], %s) | eq_adj=%.4f | plain=%.4f"
            % (
                f["fold_index"],
                f["held_out_id"],
                c["train_mean_auc"],
                c["held_out"]["roc_auc"],
                b["aq_v1_0"]["roc_auc"],
                c["delta_vs_v1_0"]["delta_auc"],
                c["delta_vs_v1_0"]["ci95_low"],
                c["delta_vs_v1_0"]["ci95_high"],
                c["delta_vs_v1_0"]["outcome"],
                b["equal_weight_adjusted"]["roc_auc"],
                b["plain_average"]["roc_auc"],
            )
        )
    sj = report["summary"]["sensitivity_v1_1_joint_vs_v1_0"]
    print(
        "Joint sensitivity (weights+thresh+slope) vs v1.0: %s | wins=%d losses=%d | mean_delta=%.4f [%.4f, %.4f]"
        % (sj["verdict"], sj["wins"], sj["losses"], sj["mean_delta_auc"], sj["mean_delta_auc_ci95_low"], sj["mean_delta_auc_ci95_high"])
    )
    se = report["summary"]["equal_weight_adjusted_vs_v1_0"]
    print(
        "Equal-weight adjusted vs v1.0: wins=%d losses=%d | mean_delta=%.4f [%.4f, %.4f]"
        % (se["wins"], se["losses"], se["mean_delta_auc"], se["mean_delta_auc_ci95_low"], se["mean_delta_auc_ci95_high"])
    )
    ds = report["droid_diversity_side_experiment"]["binary_lab_months_49"]
    print(
        "DROID Diversity side-experiment (49 binary): v1.0=%.4f (FPR=%.1f%%) -> exempt=%.4f (FPR=%.1f%%), delta=%+.4f [%+.4f, %+.4f]"
        % (
            ds["aq_v1_0"]["roc_auc"],
            ds["aq_v1_0"]["safeguard_flag"]["healthy_false_alarm"]["rate_pct"],
            ds["v1_0_diversity_setup_exempt"]["roc_auc"],
            ds["v1_0_diversity_setup_exempt"]["safeguard_flag"]["healthy_false_alarm"]["rate_pct"],
            ds["delta_auc_exempt_vs_v1_0"]["delta_auc"],
            ds["delta_auc_exempt_vs_v1_0"]["ci95_low"],
            ds["delta_auc_exempt_vs_v1_0"]["ci95_high"],
        )
    )


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ v1.1 candidate (experimental) LODO calibration")
    p.add_argument("--out", default=DEFAULT_OUT, help="output JSON path")
    p.add_argument("--print-summary", action="store_true", help="print compact summary")
    args = p.parse_args(argv)
    report = build_report(ROOT)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if args.print_summary:
        _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
