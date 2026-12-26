#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - head-to-head comparison against simpler scoring baselines.

Copyright (c) 2026 Jackson Korakianitis - MIT License

Compares the official bottleneck-adjusted AQ v1.0 formula against simpler
scoring rules on every committed real-world validation dataset that contains
both faulty and healthy units:

  1. CMU ALFA UAV (46 flights: 36 fault vs 10 no-fault)
  2. voraus-AD industrial robot arm (1,174 test cycles: 755 anomalous vs 419 normal)
  3. NASA SMAP/MSL telemetry (210 windows: 105 anomaly vs 105 matched normal)
  4. DROID robot manipulation (49 binary lab-months: 30 high- vs 19 low-failure;
     plus continuous Spearman correlation across all 76 lab-months and 13 labs)
  5. MAD/MAST multi-agent traces (1,567 distinct collection-trajectories:
     1,093 failure-flagged vs 474 clean; explicitly marked as a consistency
     check because the six dimension scores derive from the MAST labels)

Competitors (single score per unit, lower = riskier):
  - plain_average:          Linear AQ with v1.0 weights
  - aq_adjusted:            Official AQ v1.0 (v1.0 weights + <35 safeguard)
  - lowest_skill:           min(S_1..S_6)
  - equal_weight_average:   Unweighted mean (all weights 1/6)
  - equal_weight_adjusted:  Unweighted mean + <35 safeguard
  - random_weights:         1,000 Dirichlet(1,...,1) linear weight vectors (fixed seed)

Standard library only. Uses math.fsum and deterministic PRNG across Python 3.10-3.12.

    python3 aq_head_to_head.py --out examples/head_to_head.json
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
import aq_multiagent_validation as ma_val  # noqa: E402
import aq_voraus_validation as voraus_val  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DEFAULT_OUT = os.path.join(ROOT, "examples", "head_to_head.json")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261226
RANDOM_WEIGHT_SAMPLES = 1000
RANDOM_WEIGHT_SEED = 20260401
TIE_EPS = 1e-12

DISCLAIMER = (
    "Exploratory analysis of public data, not a safety or certification result. "
    "All per-unit scores and labels come strictly from the committed validation "
    "reports and derived tables in this repository."
)

COMPETITOR_IDS = [
    "plain_average",
    "aq_adjusted",
    "lowest_skill",
    "equal_weight_average",
    "equal_weight_adjusted",
]
COMPETITOR_LABELS = {
    "plain_average": "Plain average (v1.0 weights)",
    "aq_adjusted": "AQ Adjusted (v1.0)",
    "lowest_skill": "Lowest skill only",
    "equal_weight_average": "Equal-weight average",
    "equal_weight_adjusted": "AQ Adjusted (equal weights)",
}

DIM_ORDER = list(aq_formula.DIMENSIONS)
DIM_LABELS = [aq_formula.LABELS[d] for d in DIM_ORDER]
V1_WEIGHTS = [float(aq_formula.WEIGHTS[d]) for d in DIM_ORDER]
EQUAL_WEIGHTS = [100.0 / 6.0] * 6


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


def wilson(k, n, z=1.959963984540054):
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": None, "ci95_low_pct": None, "ci95_high_pct": None}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return {
        "k": int(k),
        "n": int(n),
        "rate_pct": round(100.0 * p, 2),
        "ci95_low_pct": round(100.0 * low, 2),
        "ci95_high_pct": round(100.0 * high, 2),
    }


def dims_from_labeled_dict(d):
    """Extract 6 dimension floats in canonical DIM_ORDER from a label-keyed or id-keyed dict."""
    out = []
    for dim_id, dim_label in zip(DIM_ORDER, DIM_LABELS):
        if dim_id in d:
            out.append(float(d[dim_id]))
        elif dim_label in d:
            out.append(float(d[dim_label]))
        else:
            raise KeyError("missing dimension %r / %r" % (dim_id, dim_label))
    return out


def score_vector(dims, weights):
    """Linear weighted score on 0-100 scale using math.fsum."""
    return math.fsum((dims[i] / 100.0) * weights[i] for i in range(6))


def score_competitors(dims):
    """Compute all 5 deterministic competitor scores for one unit's 6-element dims list."""
    lin_v1 = score_vector(dims, V1_WEIGHTS)
    min_dim = min(dims)
    adj_v1 = aq_formula.bottleneck_adjusted_aq(lin_v1, min_dim)
    lin_eq = score_vector(dims, EQUAL_WEIGHTS)
    adj_eq = aq_formula.bottleneck_adjusted_aq(lin_eq, min_dim)
    return {
        "plain_average": lin_v1,
        "aq_adjusted": adj_v1,
        "lowest_skill": min_dim,
        "equal_weight_average": lin_eq,
        "equal_weight_adjusted": adj_eq,
    }


def generate_random_weights(n=RANDOM_WEIGHT_SAMPLES, seed=RANDOM_WEIGHT_SEED):
    """Generate n deterministic Dirichlet(1,...,1) weight vectors summing to 100.

    Uses explicit -log(1 - U) exponential draws from Mersenne Twister so output is
    bit-for-bit identical across Python 3.10, 3.11, and 3.12.
    """
    rng = random.Random(seed)
    vectors = []
    for _ in range(n):
        draws = []
        for _ in range(6):
            u = rng.random()
            while u >= 1.0:
                u = rng.random()
            draws.append(-math.log(1.0 - u))
        total = math.fsum(draws)
        vectors.append([100.0 * x / total for x in draws])
    return vectors


def _midranks(values):
    """Return 1-based midranks (average rank for ties) for a sequence of floats."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        vi = values[order[i]]
        while j < n and values[order[j]] == vi:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def roc_auc_lower_riskier(scores, labels):
    """Mann-Whitney ROC AUC where label=1 is faulty and lower score predicts faulty."""
    n1 = sum(1 for y in labels if y == 1)
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return None
    neg_scores = [-float(s) for s in scores]
    ranks = _midranks(neg_scores)
    rank_sum_pos = math.fsum(ranks[i] for i in range(len(labels)) if labels[i] == 1)
    u = rank_sum_pos - (n1 * (n1 + 1)) / 2.0
    return u / (n1 * n0)


def detection_at_fixed_fpr(scores, labels, max_fpr):
    """Highest achievable detection rate (TPR) with threshold rule score <= t and FPR <= max_fpr."""
    pos_scores = [float(s) for s, y in zip(scores, labels) if y == 1]
    neg_scores = sorted(float(s) for s, y in zip(scores, labels) if y == 0)
    n1 = len(pos_scores)
    n0 = len(neg_scores)
    if n1 == 0 or n0 == 0:
        return None

    min_n0_for_nonzero = int(math.ceil(1.0 / max_fpr))
    sample_allows = n0 >= min_n0_for_nonzero

    # Candidate thresholds: strictly below min score (0 flagged), plus every unique observed score.
    unique_scores = sorted(set(float(s) for s in scores))
    best_tpr = 0.0
    best_fpr = 0.0
    best_thresh = None
    best_k1 = 0
    best_k0 = 0

    for t in unique_scores:
        k0 = sum(1 for x in neg_scores if x <= t)
        fpr = k0 / n0
        if fpr <= max_fpr + 1e-12:
            k1 = sum(1 for x in pos_scores if x <= t)
            tpr = k1 / n1
            if tpr > best_tpr or (tpr == best_tpr and best_thresh is None):
                best_tpr = tpr
                best_fpr = fpr
                best_thresh = t
                best_k1 = k1
                best_k0 = k0

    return {
        "target_max_fpr_pct": round(100.0 * max_fpr, 2),
        "sample_size_allows_nonzero_fpr": sample_allows,
        "detection_rate_pct": round(100.0 * best_tpr, 2),
        "achieved_fpr_pct": round(100.0 * best_fpr, 2),
        "detected": best_k1,
        "total_faulty": n1,
        "false_alarms": best_k0,
        "total_healthy": n0,
        "threshold_le": _r(best_thresh, 4),
    }


def cohens_d_healthy_minus_faulty(scores, labels):
    """Standardized mean gap (mean_healthy - mean_faulty) / pooled_sd."""
    pos = [float(s) for s, y in zip(scores, labels) if y == 1]
    neg = [float(s) for s, y in zip(scores, labels) if y == 0]
    n1, n0 = len(pos), len(neg)
    if n1 < 2 or n0 < 2:
        return None
    m1 = math.fsum(pos) / n1
    m0 = math.fsum(neg) / n0
    v1 = math.fsum((x - m1) ** 2 for x in pos) / (n1 - 1)
    v0 = math.fsum((x - m0) ** 2 for x in neg) / (n0 - 1)
    pooled_var = ((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2)
    if pooled_var <= 0.0:
        return None
    return (m0 - m1) / math.sqrt(pooled_var)


def spearman_rho(xs, ys):
    """Spearman rank correlation with midranks for ties."""
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    rx = _midranks([float(x) for x in xs])
    ry = _midranks([float(y) for y in ys])
    mx = math.fsum(rx) / n
    my = math.fsum(ry) / n
    num = math.fsum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.fsum((rx[i] - mx) ** 2 for i in range(n))
    dy = math.fsum((ry[i] - my) ** 2 for i in range(n))
    if dx <= 0.0 or dy <= 0.0:
        return None
    return num / math.sqrt(dx * dy)


def _quantile(sorted_vals, q):
    """Linear-interpolation quantile on a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _stratified_bootstrap_indices(labels, n_boot, seed):
    """Generate stratified bootstrap index tuples (pos_idx, neg_idx)."""
    pos_pool = [i for i, y in enumerate(labels) if y == 1]
    neg_pool = [i for i, y in enumerate(labels) if y == 0]
    n1, n0 = len(pos_pool), len(neg_pool)
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        p_idx = [pos_pool[rng.randrange(n1)] for _ in range(n1)]
        n_idx = [neg_pool[rng.randrange(n0)] for _ in range(n0)]
        out.append((p_idx, n_idx))
    return out


def _unstratified_bootstrap_indices(n, n_boot, seed):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]


def _roc_auc_from_pos_neg(pos_scores, neg_scores):
    n1, n0 = len(pos_scores), len(neg_scores)
    scores = pos_scores + neg_scores
    labels = [1] * n1 + [0] * n0
    return roc_auc_lower_riskier(scores, labels)


def evaluate_binary_dataset(dataset_id, name, unit_label, units, random_weights, note=None, is_consistency_check=False, boot_seed=BOOTSTRAP_SEED):
    """Evaluate all competitors and 1,000 random weights on one binary-labeled dataset.

    Each element of units: {"id": str, "label": 0|1, "dims": [6 floats]}
    """
    n = len(units)
    labels = [u["label"] for u in units]
    n1 = sum(labels)
    n0 = n - n1

    # Detect constant / neutral-50 dimensions
    constant_dims = []
    for idx, dim_label in enumerate(DIM_LABELS):
        vals = {round(u["dims"][idx], 6) for u in units}
        if len(vals) == 1:
            constant_dims.append({"dimension": dim_label, "value": next(iter(vals))})

    # Compute competitor scores per unit
    comp_scores = {cid: [] for cid in COMPETITOR_IDS}
    for u in units:
        sc = score_competitors(u["dims"])
        for cid in COMPETITOR_IDS:
            comp_scores[cid].append(sc[cid])

    # Stratified bootstrap resamples (shared across competitors for exact paired diffs)
    boot_idx = _stratified_bootstrap_indices(labels, BOOTSTRAP_RESAMPLES, boot_seed)
    boot_aucs = {cid: [] for cid in COMPETITOR_IDS}
    for p_idx, n_idx in boot_idx:
        for cid in COMPETITOR_IDS:
            s = comp_scores[cid]
            boot_aucs[cid].append(_roc_auc_from_pos_neg([s[i] for i in p_idx], [s[i] for i in n_idx]))

    competitors_out = {}
    for cid in COMPETITOR_IDS:
        s = comp_scores[cid]
        auc = roc_auc_lower_riskier(s, labels)
        b_sorted = sorted(boot_aucs[cid])
        pos_s = [s[i] for i in range(n) if labels[i] == 1]
        neg_s = [s[i] for i in range(n) if labels[i] == 0]
        m_faulty = math.fsum(pos_s) / n1
        m_healthy = math.fsum(neg_s) / n0
        competitors_out[cid] = {
            "label": COMPETITOR_LABELS[cid],
            "roc_auc": _r(auc, 4),
            "roc_auc_ci95_low": _r(_quantile(b_sorted, 0.025), 4),
            "roc_auc_ci95_high": _r(_quantile(b_sorted, 0.975), 4),
            "detection_at_5pct_fpr": detection_at_fixed_fpr(s, labels, 0.05),
            "detection_at_1pct_fpr": detection_at_fixed_fpr(s, labels, 0.01),
            "mean_healthy": _r(m_healthy, 2),
            "mean_faulty": _r(m_faulty, 2),
            "mean_gap_healthy_minus_faulty": _r(m_healthy - m_faulty, 2),
            "cohens_d": _r(cohens_d_healthy_minus_faulty(s, labels), 4),
        }

    # Paired bootstrap differences: aq_adjusted vs each other competitor
    paired_vs_aq = {}
    aq_auc = roc_auc_lower_riskier(comp_scores["aq_adjusted"], labels)
    for other in ["plain_average", "lowest_skill", "equal_weight_average", "equal_weight_adjusted"]:
        other_auc = roc_auc_lower_riskier(comp_scores[other], labels)
        diffs = sorted(boot_aucs["aq_adjusted"][b] - boot_aucs[other][b] for b in range(BOOTSTRAP_RESAMPLES))
        delta = aq_auc - other_auc
        ci_lo = _quantile(diffs, 0.025)
        ci_hi = _quantile(diffs, 0.975)
        if abs(delta) <= TIE_EPS:
            outcome = "tie"
        elif delta > 0:
            outcome = "win"
        else:
            outcome = "loss"
        paired_vs_aq[other] = {
            "delta_auc_aq_minus_other": _r(delta, 4),
            "ci95_low": _r(ci_lo, 4),
            "ci95_high": _r(ci_hi, 4),
            "ci95_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
            "outcome": outcome,
        }

    # Binary <35 safeguard flag
    det_k = sum(1 for u in units if u["label"] == 1 and min(u["dims"]) < aq_formula.BOTTLENECK_THRESHOLD)
    fa_k = sum(1 for u in units if u["label"] == 0 and min(u["dims"]) < aq_formula.BOTTLENECK_THRESHOLD)
    safeguard_binary = {
        "rule": "min(dimension_scores) < 35",
        "detection": wilson(det_k, n1),
        "false_alarm": wilson(fa_k, n0),
    }

    # Random weights (1,000 Dirichlet vectors)
    rw_aucs = []
    for w in random_weights:
        rw_scores = [score_vector(u["dims"], w) for u in units]
        rw_aucs.append(roc_auc_lower_riskier(rw_scores, labels))
    rw_sorted = sorted(rw_aucs)
    n_rw = len(rw_sorted)

    def _rank_against_rw(val):
        strictly_better = sum(1 for x in rw_sorted if val > x + TIE_EPS)
        tied = sum(1 for x in rw_sorted if abs(val - x) <= TIE_EPS)
        strictly_worse = n_rw - strictly_better - tied
        # Midrank percentile: (strictly_better + 0.5 * tied) / n_rw * 100
        pct = 100.0 * (strictly_better + 0.5 * tied) / n_rw
        # 1-based rank where 1 = best (number strictly better than val + 1)
        rank_best_is_1 = strictly_worse + 1
        return {
            "beats_count": strictly_better,
            "ties_count": tied,
            "loses_to_count": strictly_worse,
            "rank_out_of_1000_best_is_1": rank_best_is_1,
            "percentile": round(pct, 2),
        }

    random_weights_out = {
        "samples": n_rw,
        "seed": RANDOM_WEIGHT_SEED,
        "distribution": "Dirichlet(1,1,1,1,1,1) linear weighted average",
        "roc_auc_min": _r(rw_sorted[0], 4),
        "roc_auc_p05": _r(_quantile(rw_sorted, 0.05), 4),
        "roc_auc_p25": _r(_quantile(rw_sorted, 0.25), 4),
        "roc_auc_median": _r(_quantile(rw_sorted, 0.50), 4),
        "roc_auc_mean": _r(math.fsum(rw_sorted) / n_rw, 4),
        "roc_auc_p75": _r(_quantile(rw_sorted, 0.75), 4),
        "roc_auc_p95": _r(_quantile(rw_sorted, 0.95), 4),
        "roc_auc_max": _r(rw_sorted[-1], 4),
        "aq_adjusted_rank": _rank_against_rw(aq_auc),
        "plain_average_rank": _rank_against_rw(roc_auc_lower_riskier(comp_scores["plain_average"], labels)),
        "histogram_bins_20": _histogram(rw_sorted, 20),
    }

    return {
        "id": dataset_id,
        "name": name,
        "unit_label": unit_label,
        "is_consistency_check": is_consistency_check,
        "units_total": n,
        "faulty_units": n1,
        "healthy_units": n0,
        "constant_dimensions": constant_dims,
        "note": note,
        "competitors": competitors_out,
        "paired_aq_adjusted_vs": paired_vs_aq,
        "safeguard_binary_flag": safeguard_binary,
        "random_weights": random_weights_out,
    }


def _histogram(sorted_vals, n_bins):
    lo, hi = sorted_vals[0], sorted_vals[-1]
    if abs(hi - lo) <= TIE_EPS:
        return {"edges": [_r(lo, 4), _r(hi, 4)], "counts": [len(sorted_vals)]}
    step = (hi - lo) / n_bins
    edges = [lo + i * step for i in range(n_bins + 1)]
    counts = [0] * n_bins
    for v in sorted_vals:
        idx = int((v - lo) / step)
        if idx >= n_bins:
            idx = n_bins - 1
        counts[idx] += 1
    return {"edges": [_r(e, 4) for e in edges], "counts": counts}


def evaluate_droid_continuous(name, records, random_weights, boot_seed):
    """Spearman correlation with failure_rate_pct (more negative = better alignment)."""
    n = len(records)
    rates = [float(r["failure_rate_pct"]) for r in records]
    dims_list = [dims_from_labeled_dict(r["dimension_scores"]) for r in records]

    comp_scores = {cid: [] for cid in COMPETITOR_IDS}
    for d in dims_list:
        sc = score_competitors(d)
        for cid in COMPETITOR_IDS:
            comp_scores[cid].append(sc[cid])

    boot_idx = _unstratified_bootstrap_indices(n, BOOTSTRAP_RESAMPLES, boot_seed)
    boot_rhos = {cid: [] for cid in COMPETITOR_IDS}
    for idx in boot_idx:
        yr = [rates[i] for i in idx]
        for cid in COMPETITOR_IDS:
            s = comp_scores[cid]
            rho = spearman_rho([s[i] for i in idx], yr)
            if rho is not None:
                boot_rhos[cid].append(rho)

    competitors_out = {}
    for cid in COMPETITOR_IDS:
        rho = spearman_rho(comp_scores[cid], rates)
        b_sorted = sorted(boot_rhos[cid])
        competitors_out[cid] = {
            "label": COMPETITOR_LABELS[cid],
            "spearman_rho": _r(rho, 4),
            "spearman_rho_ci95_low": _r(_quantile(b_sorted, 0.025), 4) if b_sorted else None,
            "spearman_rho_ci95_high": _r(_quantile(b_sorted, 0.975), 4) if b_sorted else None,
        }

    # Random weights Spearman rho (more negative is stronger alignment -> rank by -rho)
    rw_rhos = []
    for w in random_weights:
        rw_s = [score_vector(d, w) for d in dims_list]
        rho = spearman_rho(rw_s, rates)
        if rho is not None:
            rw_rhos.append(rho)
    rw_sorted = sorted(rw_rhos)  # most negative first
    aq_rho = spearman_rho(comp_scores["aq_adjusted"], rates)
    pl_rho = spearman_rho(comp_scores["plain_average"], rates)

    def _rank_neg(val):
        # Better means more negative (val < x - eps)
        beats = sum(1 for x in rw_sorted if val < x - TIE_EPS)
        ties = sum(1 for x in rw_sorted if abs(val - x) <= TIE_EPS)
        loses = len(rw_sorted) - beats - ties
        return {
            "beats_count": beats,
            "ties_count": ties,
            "loses_to_count": loses,
            "rank_out_of_1000_best_is_1": loses + 1,
            "percentile": round(100.0 * (beats + 0.5 * ties) / len(rw_sorted), 2),
        }

    return {
        "name": name,
        "units": n,
        "target": "failure_rate_pct (lower AQ should mean higher failure rate -> more negative rho is better)",
        "competitors": competitors_out,
        "random_weights": {
            "samples": len(rw_sorted),
            "spearman_rho_best_most_negative": _r(rw_sorted[0], 4),
            "spearman_rho_median": _r(_quantile(rw_sorted, 0.50), 4),
            "spearman_rho_worst": _r(rw_sorted[-1], 4),
            "aq_adjusted_rank": _rank_neg(aq_rho),
            "plain_average_rank": _rank_neg(pl_rho),
        },
    }


# ---------------------------------------------------------------------------
# Dataset loaders (strictly from committed repo files, zero network calls)
# ---------------------------------------------------------------------------

def load_cmu_alfa_uav(root=ROOT):
    path = os.path.join(root, "examples", "real_world_uav_validation.json")
    with open(path) as f:
        data = json.load(f)
    units = []
    for fl in data["flights"]:
        units.append({
            "id": fl["sequence"],
            "label": 0 if fl["category"] == "no_fault" else 1,
            "dims": dims_from_labeled_dict(fl["dimension_scores"]),
        })
    return units, path


def load_voraus_ad(root=ROOT):
    path = os.path.join(root, "examples", "voraus_derived.json")
    with open(path) as f:
        derived = json.load(f)
    voraus_val.validate_derived(derived)
    units = []
    for row in derived["test_cycles"]:
        sample_id, _cat, _var, anom, e_c, e_e, e_u, dep_ax = row
        res = voraus_val.score_cycle_features(float(e_c), float(e_e), float(e_u), int(dep_ax))
        units.append({
            "id": "cycle_%d" % int(sample_id),
            "label": int(anom),
            "dims": dims_from_labeled_dict(res["dimension_scores"]),
        })
    return units, path


def load_nasa_smap_msl(root=ROOT):
    path = os.path.join(root, "examples", "real_world_nasa_telemanom_validation.json")
    with open(path) as f:
        data = json.load(f)
    units = []
    for w in data["windows"]:
        wid = w["window_id"]
        units.append({
            "id": wid + ":anomaly",
            "label": 1,
            "dims": dims_from_labeled_dict(w["anomaly_window"]["dimension_scores"]),
        })
        units.append({
            "id": wid + ":normal",
            "label": 0,
            "dims": dims_from_labeled_dict(w["matched_normal_window"]["dimension_scores"]),
        })
    return units, path


def load_droid(root=ROOT):
    path = os.path.join(root, "examples", "real_world_droid_validation.json")
    with open(path) as f:
        data = json.load(f)
    binary_units = []
    for lm in data["lab_months"]:
        rate = float(lm["failure_rate_pct"])
        if rate >= 30.0:
            binary_units.append({
                "id": lm["unit"],
                "label": 1,
                "dims": dims_from_labeled_dict(lm["dimension_scores"]),
            })
        elif rate < 10.0:
            binary_units.append({
                "id": lm["unit"],
                "label": 0,
                "dims": dims_from_labeled_dict(lm["dimension_scores"]),
            })
    return binary_units, data["lab_months"], data["labs"], path


def load_mad_mast_multiagent(root=ROOT):
    path = os.path.join(root, "examples", "mad_mast_annotations.json")
    with open(path) as f:
        records = ma_val.records_from_extract(json.load(f))
    by_key = {}
    for r in records:
        by_key.setdefault(r["trace_key"], []).append(r)
    units = []
    for k in sorted(by_key):
        rows = by_key[k]
        for h, members in ma_val.distinct_trajectories(rows).items():
            labels = []
            for i in range(len(ma_val.CODES)):
                lab = [m["labels"][i] for m in members if m["labels"][i] is not None]
                labels.append((math.fsum(lab) / len(lab)) if lab else None)
            if all(v is None for v in labels):
                continue
            rates = {c: (labels[i] if labels[i] is not None else 0.0) for i, c in enumerate(ma_val.CODES)}
            s = ma_val.dimension_scores(rates)
            clean = not any(v for v in labels if v is not None)
            units.append({
                "id": k + ":" + h[:12],
                "label": 0 if clean else 1,
                "dims": dims_from_labeled_dict(s),
            })
    return units, path


def build_report(root=ROOT):
    random_weights = generate_random_weights(RANDOM_WEIGHT_SAMPLES, RANDOM_WEIGHT_SEED)

    uav_units, uav_path = load_cmu_alfa_uav(root)
    voraus_units, voraus_path = load_voraus_ad(root)
    nasa_units, nasa_path = load_nasa_smap_msl(root)
    droid_bin, droid_lab_months, droid_labs, droid_path = load_droid(root)
    ma_units, ma_path = load_mad_mast_multiagent(root)

    datasets = [
        evaluate_binary_dataset(
            "cmu_alfa_uav",
            "CMU ALFA UAV (drones)",
            "flights (36 fault vs 10 no-fault)",
            uav_units,
            random_weights,
            note=(
                "All 6 dimensions vary across flights (none pinned to 50). With only 10 healthy "
                "flights, both 5% and 1% FPR targets require 0 false alarms."
            ),
            is_consistency_check=False,
            boot_seed=BOOTSTRAP_SEED + 1,
        ),
        evaluate_binary_dataset(
            "voraus_ad",
            "voraus-AD (robot arm)",
            "test cycles (755 anomalous vs 419 normal)",
            voraus_units,
            random_weights,
            note=(
                "Failure detection and Collective learning are unobservable and pinned to neutral 50, "
                "so linear weights on those two dimensions only shift scores by a constant and do not "
                "affect ranking."
            ),
            is_consistency_check=False,
            boot_seed=BOOTSTRAP_SEED + 2,
        ),
        evaluate_binary_dataset(
            "nasa_smap_msl",
            "NASA SMAP/MSL (spacecraft)",
            "windows (105 anomaly vs 105 matched normal)",
            nasa_units,
            random_weights,
            note=(
                "Diversity & independence and Collective learning are unobservable and pinned to "
                "neutral 50, so weights on those two dimensions do not affect ranking. Includes both "
                "point anomalies (62) and contextual anomalies (43)."
            ),
            is_consistency_check=False,
            boot_seed=BOOTSTRAP_SEED + 3,
        ),
        evaluate_binary_dataset(
            "droid_lab_months",
            "DROID (robot arm lab-months)",
            "lab-months (30 high-failure >=30% vs 19 low-failure <10%)",
            droid_bin,
            random_weights,
            note=(
                "Failure detection is pinned to neutral 50. Useful function equals success rate "
                "(100 - failure_rate_pct), so it correlates directly with the target label, while "
                "Diversity & independence measures collector/rig spread and can trigger <35 on "
                "low-failure single-collector months. With 19 low-failure units, 5% and 1% FPR "
                "targets require 0 false alarms."
            ),
            is_consistency_check=False,
            boot_seed=BOOTSTRAP_SEED + 4,
        ),
        evaluate_binary_dataset(
            "mad_mast_multiagent",
            "MAD/MAST (multi-agent AI, consistency check)",
            "distinct traces (1,093 failure-flagged vs 474 clean)",
            ma_units,
            random_weights,
            note=(
                "Consistency check only: the six dimension scores are derived directly from the "
                "14 MAST failure-mode labels. Every clean trace scores 100 on all 6 dimensions and "
                "every flagged trace has at least one dimension below 100, so every positive-weight "
                "linear score, AQ Adjusted, and Lowest skill tie at ROC AUC = 1.0000."
            ),
            is_consistency_check=True,
            boot_seed=BOOTSTRAP_SEED + 5,
        ),
    ]

    droid_continuous = {
        "lab_months_76": evaluate_droid_continuous(
            "DROID all 76 lab-months", droid_lab_months, random_weights, BOOTSTRAP_SEED + 10
        ),
        "labs_13": evaluate_droid_continuous(
            "DROID all 13 labs", droid_labs, random_weights, BOOTSTRAP_SEED + 11
        ),
    }

    # Cross-dataset summary (separating the 4 independent-label datasets from the 1 consistency check)
    non_consistency = [d for d in datasets if not d["is_consistency_check"]]

    def _tally(ds_list, other_id):
        wins = [d["id"] for d in ds_list if d["paired_aq_adjusted_vs"][other_id]["outcome"] == "win"]
        ties = [d["id"] for d in ds_list if d["paired_aq_adjusted_vs"][other_id]["outcome"] == "tie"]
        losses = [d["id"] for d in ds_list if d["paired_aq_adjusted_vs"][other_id]["outcome"] == "loss"]
        sig_wins = [
            d["id"] for d in ds_list
            if d["paired_aq_adjusted_vs"][other_id]["outcome"] == "win"
            and d["paired_aq_adjusted_vs"][other_id]["ci95_excludes_zero"]
        ]
        sig_losses = [
            d["id"] for d in ds_list
            if d["paired_aq_adjusted_vs"][other_id]["outcome"] == "loss"
            and d["paired_aq_adjusted_vs"][other_id]["ci95_excludes_zero"]
        ]
        return {
            "wins": len(wins),
            "ties": len(ties),
            "losses": len(losses),
            "significant_wins_ci95": len(sig_wins),
            "significant_losses_ci95": len(sig_losses),
            "win_datasets": wins,
            "tie_datasets": ties,
            "loss_datasets": losses,
            "significant_win_datasets": sig_wins,
            "significant_loss_datasets": sig_losses,
        }

    summary = {
        "datasets_evaluated_total": len(datasets),
        "datasets_independent_labels": len(non_consistency),
        "datasets_consistency_check": len(datasets) - len(non_consistency),
        "aq_adjusted_vs_plain_average_independent": _tally(non_consistency, "plain_average"),
        "aq_adjusted_vs_lowest_skill_independent": _tally(non_consistency, "lowest_skill"),
        "aq_adjusted_vs_equal_weight_average_independent": _tally(non_consistency, "equal_weight_average"),
        "aq_adjusted_vs_equal_weight_adjusted_independent": _tally(non_consistency, "equal_weight_adjusted"),
        "aq_adjusted_vs_plain_average_all_5": _tally(datasets, "plain_average"),
        "aq_adjusted_vs_lowest_skill_all_5": _tally(datasets, "lowest_skill"),
        "aq_adjusted_random_weights_percentiles_independent": {
            d["id"]: d["random_weights"]["aq_adjusted_rank"]["percentile"] for d in non_consistency
        },
        "mean_cohens_d_independent": {
            cid: _r(
                math.fsum(d["competitors"][cid]["cohens_d"] for d in non_consistency) / len(non_consistency),
                4,
            )
            for cid in COMPETITOR_IDS
        },
    }

    return {
        "schema_version": "1.0.0",
        "title": "AQ Adjuster v1.0 - Head-to-Head Comparison vs Simpler Baselines",
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "methodology": {
            "competitors": COMPETITOR_LABELS,
            "roc_auc": "Rank-based Mann-Whitney U (midranks for ties); lower score = riskier (faulty label=1).",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_type": "Stratified (binary ROC AUC and paired AUC deltas); unstratified (DROID Spearman rho).",
            "random_weights_samples": RANDOM_WEIGHT_SAMPLES,
            "random_weights_seed": RANDOM_WEIGHT_SEED,
            "random_weights_distribution": "Dirichlet(1,1,1,1,1,1) via normalized -log(1-U) draws.",
            "fixed_fpr_rule": "Highest TPR for threshold score <= t achieving FPR <= target (5% or 1%).",
            "cohens_d": "(mean_healthy - mean_faulty) / pooled_sd.",
        },
        "sources": {
            "cmu_alfa_uav": {"file": "examples/real_world_uav_validation.json", "sha256": _sha256_file(uav_path)},
            "voraus_ad": {"file": "examples/voraus_derived.json", "sha256": _sha256_file(voraus_path)},
            "nasa_smap_msl": {"file": "examples/real_world_nasa_telemanom_validation.json", "sha256": _sha256_file(nasa_path)},
            "droid": {"file": "examples/real_world_droid_validation.json", "sha256": _sha256_file(droid_path)},
            "mad_mast_multiagent": {"file": "examples/mad_mast_annotations.json", "sha256": _sha256_file(ma_path)},
        },
        "datasets": datasets,
        "droid_continuous_spearman": droid_continuous,
        "summary": summary,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Run AQ Adjuster v1.0 head-to-head baseline comparison.")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output JSON path (default: %s)" % DEFAULT_OUT)
    p.add_argument("--print-summary", action="store_true", help="Print a compact text table to stdout.")
    args = p.parse_args(argv)

    report = build_report()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    if args.print_summary:
        for d in report["datasets"]:
            c = d["competitors"]
            rw = d["random_weights"]
            pa = d["paired_aq_adjusted_vs"]["plain_average"]
            ls = d["paired_aq_adjusted_vs"]["lowest_skill"]
            print(
                "%s (%d faulty / %d healthy): AQ=%.4f, Plain=%.4f (d=%.4f, %s), Lowest=%.4f (d=%.4f, %s), EqAvg=%.4f, EqAdj=%.4f | RW med=%.4f, AQ pct=%.1f%%"
                % (
                    d["id"], d["faulty_units"], d["healthy_units"],
                    c["aq_adjusted"]["roc_auc"], c["plain_average"]["roc_auc"],
                    pa["delta_auc_aq_minus_other"], pa["outcome"],
                    c["lowest_skill"]["roc_auc"], ls["delta_auc_aq_minus_other"], ls["outcome"],
                    c["equal_weight_average"]["roc_auc"], c["equal_weight_adjusted"]["roc_auc"],
                    rw["roc_auc_median"], rw["aq_adjusted_rank"]["percentile"],
                )
            )
    else:
        print("Wrote %s (%d datasets)" % (args.out, len(report["datasets"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
