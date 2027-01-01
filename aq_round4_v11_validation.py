#!/usr/bin/env python3
"""
AQ Adjuster v1.1 candidate (diversity_setup_exempt) — Round 4 pre-registered
third fresh confirmation on the Solar Photovoltaic (PV) Plant Fault Dataset
(Lazzaretti et al., Sensors MDPI 2020, DOI: 10.3390/s20174688).

Copyright (c) 2026-2027 Jackson Korakianitis - MIT License

Strictly implements calibration/PREREGISTRATION_ROUND4_V11.md
(commit c933df6ad19968fb5a78158fd55e22072562cb56,
 SHA-256 44f157630e29bcfedcc8d4059e35e299a22a0e41dc59337da0f4423c4bca5cff).

AQ v1.0 in aq_formula.py is NOT modified and remains the published default.
Standard library only, math.fsum, deterministic across Python 3.10-3.12.

Usage:
    python3 aq_round4_v11_validation.py --from-raw --print-summary
    python3 aq_round4_v11_validation.py --print-summary
"""
import argparse
import hashlib
import json
import math
import os
import random
import struct
import sys
import zlib

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402
import aq_formula_v11  # noqa: E402
import aq_head_to_head as h2h  # noqa: E402

__version__ = "1.1.0-candidate.1-round4-pv"
COPYRIGHT = "Copyright (c) 2026-2027 Jackson Korakianitis - MIT License"

PREREGISTRATION_REL_PATH = os.path.join("calibration", "PREREGISTRATION_ROUND4_V11.md")
PREREGISTRATION_COMMIT = "c933df6ad19968fb5a78158fd55e22072562cb56"
PREREGISTRATION_SHA256 = "44f157630e29bcfedcc8d4059e35e299a22a0e41dc59337da0f4423c4bca5cff"

DATASET_REPO = "https://github.com/clayton-h-costa/pv_fault_dataset"
DATASET_COMMIT = "e9ed8ad8072dcb3ffc643b0f3604219798708551"
DATASET_TAR_URL = DATASET_REPO + "/archive/" + DATASET_COMMIT + ".tar.gz"
DATASET_TAR_NAME = "pv_fault_e9ed8ad8.tar.gz"
DATASET_TAR_BYTES = 27957978
DATASET_TAR_SHA256 = "7acdb6435d8e992aa61249f7bd2d3dde32fad5110e0d82c912029d933862b6ff"
DATASET_AMB_BYTES = 9933741
DATASET_AMB_SHA256 = "e4619812a5b6c1331332248f052cb09938f9a43ccac8bcc512796c6e906da7e0"
DATASET_ELEC_BYTES = 18143444
DATASET_ELEC_SHA256 = "c04ed3fcc0e338703e87d387b1ce6ef51da1848e77b4d491e62afe08934ce494"

CACHE_DIR = os.path.expanduser("~/.cache/aq-adjuster/pv_fault")
EXTRACTED_SUBDIR = "pv_fault_dataset-" + DATASET_COMMIT
DEFAULT_DERIVED = os.path.join(ROOT, "examples", "round4_v11_pv_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_round4_v11_validation.json")

WINDOW_SIZE = 300
LAST_WINDOW_SAMPLES = 60
ENVELOPE_FLOOR = 1e-6
ALPHA_ENV = 0.50
NOT_OBSERVABLE_DEFAULT = 50.0
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20270101

SETUP_CATEGORY = "environment_or_site_count"
SETUP_REASON = (
    "All PV plant windows are recorded at a single fixed 5 kW grid-tie solar "
    "installation (1 physical site); Diversity=0 reflects the single-site "
    "data-collection setup rather than PV fault behaviour."
)
DECLARED_BY = (
    "AQ Adjuster benchmark designer (pre-registered in "
    "calibration/PREREGISTRATION_ROUND4_V11.md)"
)

FAULT_CLASS_NAMES = {
    0: "Normal",
    1: "Short-Circuit",
    2: "Degradation",
    3: "Open Circuit",
    4: "Shadowing",
}

DISCLAIMER = (
    "Exploratory retrospective mapping of public data, not a safety or "
    "certification result. AQ v1.0 in aq_formula.py remains unchanged as the "
    "published formula; v1.1 (diversity_setup_exempt) is a candidate."
)

DIM_ORDER = list(aq_formula.DIMENSIONS)


def _r(val, digits=4):
    if val is None:
        return None
    return round(float(val), digits)


def _r6(val):
    if val is None:
        return None
    return round(float(val), 6)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def quantile(vals, q):
    """Linear-interpolation quantile on a non-empty sequence."""
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _read_mat5_vars(path):
    """Pure-stdlib MATLAB v5 .mat reader for compressed numeric vectors."""
    with open(path, "rb") as f:
        f.read(128)
        data = f.read()
    pos = 0
    out = {}
    fmt_map = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 9: "d"}
    while pos + 8 <= len(data):
        dtype, nbytes = struct.unpack_from("<II", data, pos)
        pos += 8
        chunk = data[pos:pos + nbytes]
        pos += nbytes
        if dtype == 15:  # miCOMPRESSED
            raw = zlib.decompress(chunk)
            p = 8  # skip miMATRIX tag
            _, fn = struct.unpack_from("<II", raw, p)
            p += 8 + fn + ((8 - fn % 8) % 8)
            _, dn = struct.unpack_from("<II", raw, p)
            p += 8
            dims = struct.unpack_from("<" + "i" * (dn // 4), raw, p)
            p += dn + ((8 - dn % 8) % 8)
            _, tag_hi = struct.unpack_from("<HH", raw, p)
            if tag_hi != 0:
                name = raw[p + 4:p + 4 + tag_hi].decode("ascii", "replace")
                p += 8
            else:
                _, nlen = struct.unpack_from("<II", raw, p)
                name = raw[p + 8:p + 8 + nlen].decode("ascii", "replace")
                p += 8 + nlen + ((8 - nlen % 8) % 8)
            vt, vn = struct.unpack_from("<II", raw, p)
            n = dims[0] * dims[1]
            fmt = fmt_map[vt]
            out[name] = struct.unpack_from("<" + fmt * n, raw, p + 8)
    return out


def extract_derived(cache_dir=CACHE_DIR, out_path=DEFAULT_DERIVED):
    """Extract compact per-window statistics from raw .mat files (zero-leakage split)."""
    tar_path = os.path.join(cache_dir, DATASET_TAR_NAME)
    ext_dir = os.path.join(cache_dir, EXTRACTED_SUBDIR)
    amb_path = os.path.join(ext_dir, "dataset_amb.mat")
    elec_path = os.path.join(ext_dir, "dataset_elec.mat")

    if os.path.isfile(tar_path):
        if os.path.getsize(tar_path) != DATASET_TAR_BYTES or _sha256_file(tar_path) != DATASET_TAR_SHA256:
            raise ValueError("Tarball size/hash mismatch: " + tar_path)
    if not (os.path.isfile(amb_path) and os.path.isfile(elec_path)):
        raise FileNotFoundError("Missing extracted .mat files in " + ext_dir)
    if os.path.getsize(amb_path) != DATASET_AMB_BYTES or _sha256_file(amb_path) != DATASET_AMB_SHA256:
        raise ValueError("dataset_amb.mat size/hash mismatch")
    if os.path.getsize(elec_path) != DATASET_ELEC_BYTES or _sha256_file(elec_path) != DATASET_ELEC_SHA256:
        raise ValueError("dataset_elec.mat size/hash mismatch")

    amb = _read_mat5_vars(amb_path)
    elec = _read_mat5_vars(elec_path)
    f_nv = amb["f_nv"]
    irr = amb["irr"]
    vdc1 = elec["vdc1"]
    vdc2 = elec["vdc2"]
    idc1 = elec["idc1"]
    idc2 = elec["idc2"]
    n_total = len(f_nv)
    half = n_total // 2

    # 1. Calibration-normal envelopes from first-half pure-normal windows ONLY
    cal_v_diff = []
    cal_i_diff = []
    cal_p_asym = []
    cal_yield = []
    cal_windows = 0
    for start in range(0, half - WINDOW_SIZE + 1, WINDOW_SIZE):
        seg_lbl = f_nv[start:start + WINDOW_SIZE]
        if any(v != 0 for v in seg_lbl):
            continue
        cal_windows += 1
        for i in range(start, start + WINDOW_SIZE):
            v1, v2 = vdc1[i], vdc2[i]
            i1, i2 = idc1[i], idc2[i]
            p1, p2 = v1 * i1, v2 * i2
            cal_v_diff.append(abs(v1 - v2))
            cal_i_diff.append(abs(i1 - i2))
            cal_p_asym.append(abs(p1 - p2) / max(abs(p1) + abs(p2), 1.0))
            cal_yield.append((p1 + p2) / max(irr[i], 10.0))

    envelopes = {}
    for ch_name, arr in (
        ("v_diff", cal_v_diff),
        ("i_diff", cal_i_diff),
        ("p_asym", cal_p_asym),
        ("yield_ratio", cal_yield),
    ):
        lo = quantile(arr, 0.01)
        hi = quantile(arr, 0.99)
        hw = max((hi - lo) / 2.0, ENVELOPE_FLOOR)
        envelopes[ch_name] = {"p01": _r6(lo), "p99": _r6(hi), "half_width": _r6(hw)}

    # 2. Held-out second half evaluation units
    units = []
    win_idx = 0
    for start in range(half, n_total - WINDOW_SIZE + 1, WINDOW_SIZE):
        first_lbl = f_nv[start]
        if any(f_nv[i] != first_lbl for i in range(start + 1, start + WINDOW_SIZE)):
            continue
        win_idx += 1
        exc = {"v_diff": [], "i_diff": [], "p_asym": [], "yield_ratio": []}
        for i in range(start, start + WINDOW_SIZE):
            v1, v2 = vdc1[i], vdc2[i]
            i1, i2 = idc1[i], idc2[i]
            p1, p2 = v1 * i1, v2 * i2
            vals = {
                "v_diff": abs(v1 - v2),
                "i_diff": abs(i1 - i2),
                "p_asym": abs(p1 - p2) / max(abs(p1) + abs(p2), 1.0),
                "yield_ratio": (p1 + p2) / max(irr[i], 10.0),
            }
            for ch_name, val in vals.items():
                env = envelopes[ch_name]
                d = max(0.0, env["p01"] - val, val - env["p99"])
                exc[ch_name].append(d / env["half_width"])

        e_contain = max(
            quantile(exc["v_diff"], 0.95),
            quantile(exc["i_diff"], 0.95),
            quantile(exc["p_asym"], 0.95),
        )
        e_rec = math.fsum(
            math.fsum(exc[ch][-LAST_WINDOW_SAMPLES:]) / LAST_WINDOW_SAMPLES
            for ch in ("v_diff", "i_diff", "p_asym")
        ) / 3.0
        e_func = math.fsum(exc["yield_ratio"]) / WINDOW_SIZE

        units.append({
            "id": "pv_w%04d" % win_idx,
            "start_sample": start,
            "fault_class": int(first_lbl),
            "fault_name": FAULT_CLASS_NAMES[int(first_lbl)],
            "label": 0 if first_lbl == 0 else 1,
            "e_contain": _r6(e_contain),
            "e_rec": _r6(e_rec),
            "e_func": _r6(e_func),
        })

    derived = {
        "description": (
            "Compact derived table from Solar PV Plant Online Fault Detection Dataset "
            "(Lazzaretti et al., Sensors 2020). No raw waveforms redistributed."
        ),
        "source": {
            "repository": DATASET_REPO,
            "commit": DATASET_COMMIT,
            "archive_url": DATASET_TAR_URL,
            "archive_name": DATASET_TAR_NAME,
            "archive_bytes": DATASET_TAR_BYTES,
            "archive_sha256": DATASET_TAR_SHA256,
            "files": {
                "dataset_amb.mat": {"bytes": DATASET_AMB_BYTES, "sha256": DATASET_AMB_SHA256},
                "dataset_elec.mat": {"bytes": DATASET_ELEC_BYTES, "sha256": DATASET_ELEC_SHA256},
            },
            "license": "Apache-2.0",
            "citation": (
                "Lazzaretti, A. E., da Costa, C. H., Rodrigues, M. P., et al. (2020). "
                "A Monitoring System for Online Fault Detection and Classification in "
                "Photovoltaic Plants. Sensors, 20(17), 4688. doi:10.3390/s20174688."
            ),
        },
        "split": {
            "total_samples": n_total,
            "midpoint_sample": half,
            "window_size": WINDOW_SIZE,
            "calibration_normal_windows": cal_windows,
            "calibration_normal_samples": cal_windows * WINDOW_SIZE,
            "evaluation_units": len(units),
            "evaluation_healthy": sum(1 for u in units if u["label"] == 0),
            "evaluation_faulty": sum(1 for u in units if u["label"] == 1),
        },
        "envelopes": envelopes,
        "units": units,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2)
    return derived


def score_unit(u):
    """Map one derived unit to 6 AQ dimensions and score with v1.0 and v1.1 candidate."""
    s_det = NOT_OBSERVABLE_DEFAULT
    s_con = max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_ENV * u["e_contain"])))
    s_rec = max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_ENV * u["e_rec"])))
    s_div = 0.0  # Single physical 5 kW PV plant site (setup-driven)
    s_col = NOT_OBSERVABLE_DEFAULT
    s_fun = max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_ENV * u["e_func"])))

    dims = {
        "failure_detection": round(s_det, 2),
        "containment": round(s_con, 2),
        "recovery": round(s_rec, 2),
        "diversity_independence": round(s_div, 2),
        "collective_learning": round(s_col, 2),
        "useful_function": round(s_fun, 2),
    }
    v10 = aq_formula.compute_aq(dims)
    v11 = aq_formula_v11.compute_aq(
        dims,
        diversity_setup_exempt=True,
        diversity_setup_category=SETUP_CATEGORY,
        diversity_setup_reason=SETUP_REASON,
        declared_by=DECLARED_BY,
    )
    dim_vals = [dims[d] for d in DIM_ORDER]
    other5_vals = [dims[d] for d in DIM_ORDER if d != "diversity_independence"]
    return {
        "id": u["id"],
        "label": u["label"],
        "fault_class": u["fault_class"],
        "fault_name": u["fault_name"],
        "dimensions": dims,
        "linear_aq": v10["linear_aq"],
        "v1_0_adjusted": v10["bottleneck_adjusted_aq"],
        "v1_0_alert": v10["bottleneck_alert"],
        "v1_0_triggered": v10["bottleneck_triggered"],
        "v1_1_adjusted": v11["bottleneck_adjusted_aq"],
        "v1_1_alert": v11["bottleneck_alert"],
        "v1_1_triggered": v11["bottleneck_triggered"],
        "lowest_skill": min(dim_vals),
        "lowest_skill_other5": min(other5_vals),
    }


def paired_bootstrap_auc(scores_a, scores_b, labels, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Stratified paired bootstrap for AUC(A), AUC(B), and Delta = AUC(B) - AUC(A)."""
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    rng = random.Random(seed)
    aucs_a = []
    aucs_b = []
    deltas = []
    boot_labels = [1] * n_pos + [0] * n_neg
    for _ in range(n_boot):
        s_pos = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)]
        s_neg = [neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)]
        idx = s_pos + s_neg
        aa = h2h.roc_auc_lower_riskier([scores_a[i] for i in idx], boot_labels)
        ab = h2h.roc_auc_lower_riskier([scores_b[i] for i in idx], boot_labels)
        aucs_a.append(aa)
        aucs_b.append(ab)
        deltas.append(ab - aa)
    return {
        "auc_a": _r(h2h.roc_auc_lower_riskier(scores_a, labels), 4),
        "auc_a_ci95": [_r(quantile(aucs_a, 0.025), 4), _r(quantile(aucs_a, 0.975), 4)],
        "auc_b": _r(h2h.roc_auc_lower_riskier(scores_b, labels), 4),
        "auc_b_ci95": [_r(quantile(aucs_b, 0.025), 4), _r(quantile(aucs_b, 0.975), 4)],
        "delta_b_minus_a": _r(
            h2h.roc_auc_lower_riskier(scores_b, labels) - h2h.roc_auc_lower_riskier(scores_a, labels), 4
        ),
        "delta_ci95": [_r(quantile(deltas, 0.025), 4), _r(quantile(deltas, 0.975), 4)],
    }


def single_bootstrap_auc(scores, labels, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    rng = random.Random(seed)
    boot_labels = [1] * n_pos + [0] * n_neg
    aucs = []
    for _ in range(n_boot):
        idx = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)] + [
            neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)
        ]
        aucs.append(h2h.roc_auc_lower_riskier([scores[i] for i in idx], boot_labels))
    return {
        "roc_auc": _r(h2h.roc_auc_lower_riskier(scores, labels), 4),
        "ci95": [_r(quantile(aucs, 0.025), 4), _r(quantile(aucs, 0.975), 4)],
    }


def build_report(loaded_from=DEFAULT_DERIVED, out_path=DEFAULT_OUT):
    with open(loaded_from, "r", encoding="utf-8") as f:
        derived = json.load(f)

    scored = [score_unit(u) for u in derived["units"]]
    labels = [s["label"] for s in scored]
    healthy = [s for s in scored if s["label"] == 0]
    faulty = [s for s in scored if s["label"] == 1]

    v10_scores = [s["v1_0_adjusted"] for s in scored]
    v11_scores = [s["v1_1_adjusted"] for s in scored]
    lin_scores = [s["linear_aq"] for s in scored]
    low_scores = [s["lowest_skill"] for s in scored]
    low5_scores = [s["lowest_skill_other5"] for s in scored]

    v10_fa_k = sum(1 for s in healthy if s["v1_0_triggered"])
    v10_det_k = sum(1 for s in faulty if s["v1_0_triggered"])
    v11_fa_k = sum(1 for s in healthy if s["v1_1_triggered"])
    v11_det_k = sum(1 for s in faulty if s["v1_1_triggered"])

    v10_fa = h2h.wilson(v10_fa_k, len(healthy))
    v10_det = h2h.wilson(v10_det_k, len(faulty))
    v11_fa = h2h.wilson(v11_fa_k, len(healthy))
    v11_det = h2h.wilson(v11_det_k, len(faulty))

    paired = paired_bootstrap_auc(v10_scores, v11_scores, labels)

    fa_drop_pp = round(v10_fa["rate_pct"] - v11_fa["rate_pct"], 2)
    wilson_non_overlap = v11_fa["ci95_high_pct"] < v10_fa["ci95_low_pct"]
    fa_criterion_met = wilson_non_overlap or (fa_drop_pp >= 10.0)
    auc_criterion_met = paired["delta_ci95"][0] >= -0.02

    if v10_fa_k == 0:
        outcome = "NOT_TESTABLE"
    elif fa_criterion_met and auc_criterion_met:
        outcome = "CONFIRMED"
    else:
        outcome = "NOT_CONFIRMED"

    def _gap(key):
        hm = math.fsum(s[key] for s in healthy) / len(healthy)
        fm = math.fsum(s[key] for s in faulty) / len(faulty)
        return {"healthy_mean": _r(hm, 2), "faulty_mean": _r(fm, 2), "gap": _r(hm - fm, 2)}

    # Trigger breakdown on faulty units under v1.1
    trig_counts_v11 = {}
    for s in faulty:
        if s["v1_1_triggered"]:
            k = s["v1_1_alert"]
            trig_counts_v11[k] = trig_counts_v11.get(k, 0) + 1

    # Per-fault-class breakdown
    by_fault = {}
    for fc in (1, 2, 3, 4):
        sub = [s for s in faulty if s["fault_class"] == fc]
        det11 = sum(1 for s in sub if s["v1_1_triggered"])
        det10 = sum(1 for s in sub if s["v1_0_triggered"])
        by_fault[FAULT_CLASS_NAMES[fc]] = {
            "n": len(sub),
            "v1_0_detected": h2h.wilson(det10, len(sub)),
            "v1_1_detected": h2h.wilson(det11, len(sub)),
            "mean_linear_aq": _r(math.fsum(s["linear_aq"] for s in sub) / len(sub), 2),
            "mean_v1_1_adjusted": _r(math.fsum(s["v1_1_adjusted"] for s in sub) / len(sub), 2),
        }

    # Hidden-risk catches (Linear >= 70 & capped)
    hidden_v10_faulty = sum(1 for s in faulty if s["linear_aq"] >= 70.0 and s["v1_0_triggered"])
    hidden_v11_faulty = sum(1 for s in faulty if s["linear_aq"] >= 70.0 and s["v1_1_triggered"])
    hidden_v10_healthy = sum(1 for s in healthy if s["linear_aq"] >= 70.0 and s["v1_0_triggered"])
    hidden_v11_healthy = sum(1 for s in healthy if s["linear_aq"] >= 70.0 and s["v1_1_triggered"])

    report = {
        "schema_version": "1.0",
        "version": __version__,
        "formula_status": aq_formula_v11.STATUS,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "sha256": PREREGISTRATION_SHA256,
        },
        "source": derived["source"],
        "split": derived["split"],
        "diversity_exemption_audit": {
            "diversity_setup_exempt": True,
            "category": SETUP_CATEGORY,
            "reason": SETUP_REASON,
            "declared_by": DECLARED_BY,
        },
        "verdict": {
            "outcome": outcome,
            "criteria": {
                "not_testable_guard_passed": v10_fa_k > 0,
                "fa_drop_pp": fa_drop_pp,
                "wilson_cis_non_overlapping": wilson_non_overlap,
                "fa_criterion_met_nonoverlap_or_ge_10pp": fa_criterion_met,
                "delta_auc_v11_minus_v10": paired["delta_b_minus_a"],
                "delta_auc_ci95": paired["delta_ci95"],
                "auc_ci95_low_ge_minus_0_02": auc_criterion_met,
            },
        },
        "safeguard_comparison": {
            "aq_v1_0": {
                "healthy_false_alarm": v10_fa,
                "faulty_detection": v10_det,
                "hidden_risk_faulty_linear_ge_70": hidden_v10_faulty,
                "hidden_risk_healthy_linear_ge_70": hidden_v10_healthy,
            },
            "v1_1_diversity_setup_exempt": {
                "healthy_false_alarm": v11_fa,
                "faulty_detection": v11_det,
                "hidden_risk_faulty_linear_ge_70": hidden_v11_faulty,
                "hidden_risk_healthy_linear_ge_70": hidden_v11_healthy,
                "faulty_trigger_dimensions": trig_counts_v11,
            },
        },
        "score_gaps_healthy_minus_faulty": {
            "linear_aq": _gap("linear_aq"),
            "aq_v1_0": _gap("v1_0_adjusted"),
            "v1_1_diversity_setup_exempt": _gap("v1_1_adjusted"),
        },
        "head_to_head": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "paired_v11_vs_v10": paired,
            "roc_auc": {
                "aq_v1_0": single_bootstrap_auc(v10_scores, labels),
                "v1_1_diversity_setup_exempt": single_bootstrap_auc(v11_scores, labels),
                "plain_average": single_bootstrap_auc(lin_scores, labels),
                "lowest_skill": single_bootstrap_auc(low_scores, labels),
                "lowest_skill_other5": single_bootstrap_auc(low5_scores, labels),
            },
            "detection_at_1pct_fpr": {
                "aq_v1_0": h2h.detection_at_fixed_fpr(v10_scores, labels, 0.01),
                "v1_1_diversity_setup_exempt": h2h.detection_at_fixed_fpr(v11_scores, labels, 0.01),
                "plain_average": h2h.detection_at_fixed_fpr(lin_scores, labels, 0.01),
                "lowest_skill_other5": h2h.detection_at_fixed_fpr(low5_scores, labels, 0.01),
            },
        },
        "by_fault_class": by_fault,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Round 4 v1.1 confirmation on Solar PV Plant Fault Dataset")
    p.add_argument("--from-raw", action="store_true", help="Extract derived table from raw cached .mat files first")
    p.add_argument("--cache-dir", default=CACHE_DIR)
    p.add_argument("--derived", default=DEFAULT_DERIVED)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--print-summary", action="store_true")
    a = p.parse_args(argv)

    if a.from_raw:
        extract_derived(cache_dir=a.cache_dir, out_path=a.derived)
    rep = build_report(loaded_from=a.derived, out_path=a.out)
    if a.print_summary:
        v = rep["verdict"]
        sc = rep["safeguard_comparison"]
        h = rep["head_to_head"]["roc_auc"]
        print("ROUND 4 TEST 1 (PV PLANT) VERDICT:", v["outcome"])
        print("  v1.0 healthy FA:", sc["aq_v1_0"]["healthy_false_alarm"])
        print("  v1.1 healthy FA:", sc["v1_1_diversity_setup_exempt"]["healthy_false_alarm"])
        print("  v1.0 faulty det:", sc["aq_v1_0"]["faulty_detection"])
        print("  v1.1 faulty det:", sc["v1_1_diversity_setup_exempt"]["faulty_detection"])
        print("  FA drop pp:", v["criteria"]["fa_drop_pp"], "non-overlap:", v["criteria"]["wilson_cis_non_overlapping"])
        print("  AUC v1.0:", h["aq_v1_0"], "AUC v1.1:", h["v1_1_diversity_setup_exempt"])
        print("  AUC plain_avg:", h["plain_average"], "lowest_skill:", h["lowest_skill"], "lowest_other5:", h["lowest_skill_other5"])
        print("  Delta AUC (v1.1 - v1.0):", v["criteria"]["delta_auc_v11_minus_v10"], v["criteria"]["delta_auc_ci95"])
        print("  Score gaps:", rep["score_gaps_healthy_minus_faulty"])
        print("  By fault class:")
        for k, val in rep["by_fault_class"].items():
            print("   ", k, "n=", val["n"], "v1.1 det=", val["v1_1_detected"]["k"], "/", val["n"], "(", val["v1_1_detected"]["rate_pct"], "%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
