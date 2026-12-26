#!/usr/bin/env python3
"""
AQ Adjuster v1.1 candidate — pre-registered fresh-dataset confirmation on the
Case Western Reserve University (CWRU) Bearing Dataset (48 kHz Drive-End subset).

Copyright (c) 2026 Jackson Korakianitis — MIT License

Follows calibration/PREREGISTRATION_V11.md (commit ab8a7defe7290a43694ff8158bcd9346c00205e1,
SHA-256 eec4d11d046da6c044673f60bbfb8ca9437838fef36604d8c733d5b597aeebe2) verbatim.

Dataset: Case Western Reserve University Bearing Data Center (48 kHz Drive-End
subset: 4 Normal baselines + 52 DE48 fault recordings across 4 motor loads:
0, 1, 2, 3 hp = 1797, 1772, 1750, 1730 RPM).
Source mirror: https://github.com/srigas/CWRU_Bearing_NumPy
Pinned commit: b1179d28761048530daa4f04a5c1659eff529499

Usage:
    # Extract derived table from cached raw .npz files and build report:
    python3 aq_v11_validation.py --extract-dir ~/.cache/aq-adjuster/v11/CWRU_Bearing_NumPy/Data

    # Offline rebuild of report from committed examples/v11_derived.json:
    python3 aq_v11_validation.py --out examples/real_world_v11_validation.json

DISCLAIMER: Exploratory retrospective mapping of public data, not a safety or
certification result.

Standard library only. Python 3.9+. Uses math.fsum for bit-identical floats
across Python 3.10-3.12.
"""
import argparse
import array
import ast
import glob
import hashlib
import json
import math
import os
import re
import struct
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402
import aq_formula_v11 as v11  # noqa: E402
import aq_head_to_head as h2h  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis — MIT License"

DATASET_NAME = "Case Western Reserve University (CWRU) Bearing Dataset (48 kHz Drive-End)"
DATASET_URL = "https://github.com/srigas/CWRU_Bearing_NumPy"
DATASET_COMMIT = "b1179d28761048530daa4f04a5c1659eff529499"
DATASET_FILE_COUNT = 56
DATASET_TOTAL_BYTES = 369873360
DATASET_MANIFEST_SHA256 = "8225def1363f4ad2c5ffd5d2b1572a41d82302403404dc56074026ffeca95670"
DATASET_LICENSE = "Public academic benchmark (CWRU Bearing Data Center); cleaned NumPy package by S. Rigas et al."
DATASET_CITATION = (
    "Smith, W. A., & Randall, R. B. (2015). Rolling element bearing diagnostics using "
    "the Case Western Reserve University data: A benchmark study. Mechanical Systems "
    "and Signal Processing, 64-65, 100-131. Distribution: srigas/CWRU_Bearing_NumPy "
    "(commit b1179d28761048530daa4f04a5c1659eff529499)."
)

PREREGISTRATION_REL_PATH = os.path.join("calibration", "PREREGISTRATION_V11.md")
PREREGISTRATION_COMMIT = "ab8a7defe7290a43694ff8158bcd9346c00205e1"
PREREGISTRATION_SHA256 = "eec4d11d046da6c044673f60bbfb8ca9437838fef36604d8c733d5b597aeebe2"

DEFAULT_DERIVED = os.path.join(ROOT, "examples", "v11_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_v11_validation.json")

WINDOW_SAMPLES = 12000
SUBFRAME_SAMPLES = 1200
SUBFRAMES_PER_WINDOW = 10
MAX_FAULT_WINDOWS_PER_FILE = 10
N_LOADS_TOTAL = 4

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261226
FA_DROP_MIN_PP = 5.0
AUC_DROP_FLOOR = -0.02

EXEMPT_AUDIT = {
    "diversity_setup_category": "operating_condition_count",
    "diversity_setup_reason": (
        "Each CWRU bearing recording is collected at a single fixed dynamometer "
        "load (1 of 4 test-rig loads: 0-3 hp); Diversity=0 reflects the test-rig "
        "protocol rather than bearing fault behaviour."
    ),
    "declared_by": "AQ Adjuster benchmark designer (pre-registered in calibration/PREREGISTRATION_V11.md)",
}

DISCLAIMER = (
    "Exploratory retrospective mapping of public data, not a safety or certification result."
)


def _r(val, digits=4):
    if val is None:
        return None
    return round(float(val), digits)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_npy_float64(zf, member_name):
    """Read a 1-D or 2-D <f8 numpy array from an open ZipFile using stdlib only."""
    with zf.open(member_name, "r") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Not a .npy member: {member_name}")
        major, _minor = struct.unpack("BB", f.read(2))
        hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        header = ast.literal_eval(f.read(hlen).decode("latin1").strip())
        if header["descr"] != "<f8":
            raise ValueError(f"Unexpected dtype {header['descr']} in {member_name}")
        raw = f.read()
    arr = array.array("d")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _rms(vals, start, end):
    n = end - start
    ss = math.fsum(vals[i] * vals[i] for i in range(start, end))
    return math.sqrt(ss / n)


def _peak_abs(vals, start, end):
    m = 0.0
    for i in range(start, end):
        a = abs(vals[i])
        if a > m:
            m = a
    return m


def _mean_and_std(values):
    n = len(values)
    mu = math.fsum(values) / n
    var = math.fsum((x - mu) * (x - mu) for x in values) / (n - 1) if n > 1 else 0.0
    return mu, math.sqrt(var)


def _parse_filename(fname):
    """Parse rpm, fault_type, fault_size_mil from CWRU filename."""
    base = os.path.basename(fname)
    m_norm = re.match(r"^(\d+)_Normal\.npz$", base)
    if m_norm:
        return int(m_norm.group(1)), "Normal", 0, 0
    m_fault = re.match(r"^(\d+)_([A-Za-z@0-9]+)_(\d+)_DE48\.npz$", base)
    if m_fault:
        return int(m_fault.group(1)), m_fault.group(2), int(m_fault.group(3)), 1
    raise ValueError(f"Unexpected CWRU filename: {base}")


def extract_derived_from_dir(data_dir, out_path=DEFAULT_DERIVED):
    """Extract per-window features from cached CWRU .npz files (zero-leakage split)."""
    data_dir = os.path.expanduser(data_dir)
    paths = sorted(glob.glob(os.path.join(data_dir, "*", "*.npz")))
    paths = [p for p in paths if os.path.basename(p).endswith(("Normal.npz", "DE48.npz"))]
    if len(paths) != DATASET_FILE_COUNT:
        raise ValueError(f"Expected {DATASET_FILE_COUNT} .npz files, found {len(paths)}")

    # Verify manifest and build per-load reference envelopes from first half of Normal files ONLY
    manifest = []
    total_bytes = 0
    ref_stats = {}

    for p in paths:
        rel = os.path.relpath(p, os.path.dirname(data_dir))
        sz = os.path.getsize(p)
        total_bytes += sz
        sha = _sha256_file(p)
        rpm, ftype, fsize, label = _parse_filename(p)
        with zipfile.ZipFile(p, "r") as zf:
            de = _read_npy_float64(zf, "DE.npy")
            fe = _read_npy_float64(zf, "FE.npy")
        de_len = len(de)
        half = de_len // 2
        n_eval_avail = (de_len - half) // WINDOW_SAMPLES
        n_eval = n_eval_avail if label == 0 else min(n_eval_avail, MAX_FAULT_WINDOWS_PER_FILE)
        manifest.append({
            "path": rel,
            "bytes": sz,
            "sha256": sha,
            "keys": ["DE", "FE"],
            "de_len": de_len,
            "fe_len": len(fe),
            "dtype": "<f8",
            "eval_windows": n_eval,
        })
        if label == 0:
            # First half [0 : half] strictly for per-load healthy reference envelope
            n_ref_wins = half // WINDOW_SAMPLES
            de_sub_rms = []
            fe_sub_rms = []
            de_win_peaks = []
            for w in range(n_ref_wins):
                w0 = w * WINDOW_SAMPLES
                w1 = w0 + WINDOW_SAMPLES
                de_win_peaks.append(_peak_abs(de, w0, w1))
                for k in range(SUBFRAMES_PER_WINDOW):
                    s0 = w0 + k * SUBFRAME_SAMPLES
                    s1 = s0 + SUBFRAME_SAMPLES
                    de_sub_rms.append(_rms(de, s0, s1))
                    fe_sub_rms.append(_rms(fe, s0, s1))
            mu_de, sd_de = _mean_and_std(de_sub_rms)
            mu_fe, sd_fe = _mean_and_std(fe_sub_rms)
            mu_peak = math.fsum(de_win_peaks) / len(de_win_peaks)
            ref_stats[rpm] = {
                "ref_windows": n_ref_wins,
                "ref_subframes": len(de_sub_rms),
                "mu_de_rms": round(mu_de, 8),
                "sd_de_rms": round(sd_de, 8),
                "mu_fe_rms": round(mu_fe, 8),
                "sd_fe_rms": round(sd_fe, 8),
                "mu_de_peak": round(mu_peak, 8),
            }

    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if total_bytes != DATASET_TOTAL_BYTES or manifest_sha != DATASET_MANIFEST_SHA256:
        raise ValueError(
            f"Manifest mismatch: bytes={total_bytes} (expected {DATASET_TOTAL_BYTES}), "
            f"sha256={manifest_sha} (expected {DATASET_MANIFEST_SHA256})"
        )

    # Extract evaluation windows strictly from held-out second half [half : len]
    units = []
    for p in paths:
        rpm, ftype, fsize, label = _parse_filename(p)
        ref = ref_stats[rpm]
        mu_de = ref["mu_de_rms"]
        sd_de = max(ref["sd_de_rms"], 1e-9)
        mu_fe = ref["mu_fe_rms"]
        sd_fe = max(ref["sd_fe_rms"], 1e-9)
        mu_peak = max(ref["mu_de_peak"], 1e-9)

        with zipfile.ZipFile(p, "r") as zf:
            de = _read_npy_float64(zf, "DE.npy")
            fe = _read_npy_float64(zf, "FE.npy")
        half = len(de) // 2
        n_avail = (len(de) - half) // WINDOW_SAMPLES
        n_take = n_avail if label == 0 else min(n_avail, MAX_FAULT_WINDOWS_PER_FILE)
        base_id = os.path.splitext(os.path.basename(p))[0]

        for w in range(n_take):
            w0 = half + w * WINDOW_SAMPLES
            w1 = w0 + WINDOW_SAMPLES
            win_rms_de = _rms(de, w0, w1)
            win_rms_fe = _rms(fe, w0, w1)
            win_peak_de = _peak_abs(de, w0, w1)

            z_de = max(0.0, (win_rms_de - mu_de) / sd_de)
            z_fe = max(0.0, (win_rms_fe - mu_fe) / sd_fe)
            z_comb = 0.7 * z_de + 0.3 * z_fe
            p_ratio = win_peak_de / mu_peak

            elev_count = 0
            de_thresh = mu_de + 3.0 * sd_de
            fe_thresh = mu_fe + 3.0 * sd_fe
            for k in range(SUBFRAMES_PER_WINDOW):
                s0 = w0 + k * SUBFRAME_SAMPLES
                s1 = s0 + SUBFRAME_SAMPLES
                if _rms(de, s0, s1) > de_thresh or _rms(fe, s0, s1) > fe_thresh:
                    elev_count += 1

            units.append({
                "id": f"{base_id}_w{w:02d}",
                "file": os.path.basename(p),
                "rpm": rpm,
                "fault_type": ftype,
                "fault_size_mil": fsize,
                "label": label,
                "n_loads": 1,
                "z_de": round(z_de, 6),
                "z_fe": round(z_fe, 6),
                "z_comb": round(z_comb, 6),
                "elev_subframes": elev_count,
                "p_ratio": round(p_ratio, 6),
            })

    derived = {
        "schema_version": "1.0.0",
        "dataset": DATASET_NAME,
        "disclaimer": DISCLAIMER,
        "source": {
            "url": DATASET_URL,
            "commit": DATASET_COMMIT,
            "file_count": DATASET_FILE_COUNT,
            "total_bytes": DATASET_TOTAL_BYTES,
            "manifest_sha256": DATASET_MANIFEST_SHA256,
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "preregistration_path": PREREGISTRATION_REL_PATH,
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "preregistration_sha256": PREREGISTRATION_SHA256,
        },
        "window_config": {
            "sampling_rate_hz": 48000,
            "window_samples": WINDOW_SAMPLES,
            "subframe_samples": SUBFRAME_SAMPLES,
            "subframes_per_window": SUBFRAMES_PER_WINDOW,
            "max_fault_windows_per_file": MAX_FAULT_WINDOWS_PER_FILE,
            "n_loads_total": N_LOADS_TOTAL,
            "reference_split": "First half [0 : len//2] of 4 Normal files (never scored)",
            "eval_split": "Held-out second half [len//2 : len] of all 56 files",
        },
        "per_load_reference": {str(k): v for k, v in sorted(ref_stats.items())},
        "files": manifest,
        "units": units,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2, ensure_ascii=False)
            f.write("\n")
    return derived


def score_unit(u):
    """Map one derived CWRU window to the 6 AQ dimensions and score under v1.0 & v1.1."""
    z_comb = u["z_comb"]
    f_elev = u["elev_subframes"] / float(SUBFRAMES_PER_WINDOW)
    p_ratio = u["p_ratio"]
    n_loads = u["n_loads"]

    detect = 50.0  # not observable
    contain = max(0.0, min(100.0, 100.0 * math.exp(-max(0.0, z_comb - 2.0) / 8.0)))
    recover = max(0.0, min(100.0, 100.0 * (1.0 - f_elev)))
    diversity = max(0.0, min(100.0, 100.0 * (n_loads - 1.0) / (N_LOADS_TOTAL - 1.0)))
    learn = 50.0  # not observable
    useful = max(0.0, min(100.0, 100.0 * math.exp(-max(0.0, p_ratio - 1.5) / 2.5)))

    dims = {
        "failure_detection": round(detect, 4),
        "containment": round(contain, 4),
        "recovery": round(recover, 4),
        "diversity_independence": round(diversity, 4),
        "collective_learning": round(learn, 4),
        "useful_function": round(useful, 4),
    }
    r10 = aq_formula.compute_aq(dims)
    r11 = v11.compute_aq(dims, diversity_setup_exempt=True, **EXEMPT_AUDIT)
    raw_lin = aq_formula.linear_aq(dims)
    raw_v10 = v11.adjusted_score_v11(dims, diversity_setup_exempt=False)
    raw_v11 = v11.adjusted_score_v11(dims, diversity_setup_exempt=True)
    raw_low6 = min(dims.values())
    raw_low5 = min(dims[d] for d in v11.SAFEGUARD_DIMS_WHEN_EXEMPT)

    return {
        "id": u["id"],
        "rpm": u["rpm"],
        "fault_type": u["fault_type"],
        "fault_size_mil": u["fault_size_mil"],
        "label": u["label"],
        "scores": dims,
        "linear_aq": r10["linear_aq"],
        "v1_0_adjusted_aq": r10["bottleneck_adjusted_aq"],
        "v1_0_bottleneck_triggered": r10["bottleneck_triggered"],
        "v1_0_weakest_dimension": r10["weakest_dimension"],
        "v1_0_band": r10["band"],
        "v1_0_hidden_risk_caught": bool(r10["linear_aq"] >= 70.0 and r10["bottleneck_triggered"]),
        "v1_1_adjusted_aq": r11["bottleneck_adjusted_aq"],
        "v1_1_bottleneck_triggered": r11["bottleneck_triggered"],
        "v1_1_safeguard_dimension": r11["safeguard_min_dimension"],
        "v1_1_band": r11["band"],
        "v1_1_hidden_risk_caught": bool(r11["linear_aq"] >= 70.0 and r11["bottleneck_triggered"]),
        "_raw": {
            "linear": raw_lin,
            "v1_0": raw_v10,
            "v1_1_exempt": raw_v11,
            "lowest_skill": raw_low6,
            "lowest_skill_5": raw_low5,
        },
    }


def _rate_block(k, n):
    return h2h.wilson(k, n)


def _bootstrap_auc_single(scores, labels, boot_indices):
    auc = h2h.roc_auc_lower_riskier(scores, labels)
    boots = []
    for pos_idx, neg_idx in boot_indices:
        pos_s = [scores[i] for i in pos_idx]
        neg_s = [scores[i] for i in neg_idx]
        boots.append(h2h._roc_auc_from_pos_neg(pos_s, neg_s))
    boots.sort()
    return {
        "roc_auc": _r(auc, 4),
        "ci95_low": _r(h2h._quantile(boots, 0.025), 4),
        "ci95_high": _r(h2h._quantile(boots, 0.975), 4),
    }


def _paired_bootstrap_delta(scores_a, scores_b, labels, boot_indices):
    auc_a = h2h.roc_auc_lower_riskier(scores_a, labels)
    auc_b = h2h.roc_auc_lower_riskier(scores_b, labels)
    delta = auc_a - auc_b
    deltas = []
    for pos_idx, neg_idx in boot_indices:
        da = h2h._roc_auc_from_pos_neg([scores_a[i] for i in pos_idx], [scores_a[i] for i in neg_idx])
        db = h2h._roc_auc_from_pos_neg([scores_b[i] for i in pos_idx], [scores_b[i] for i in neg_idx])
        deltas.append(da - db)
    deltas.sort()
    lo = h2h._quantile(deltas, 0.025)
    hi = h2h._quantile(deltas, 0.975)
    if delta > h2h.TIE_EPS:
        outcome = "win"
    elif delta < -h2h.TIE_EPS:
        outcome = "loss"
    else:
        outcome = "tie"
    return {
        "auc_a": _r(auc_a, 4),
        "auc_b": _r(auc_b, 4),
        "delta_auc": _r(delta, 4),
        "ci95_low": _r(lo, 4),
        "ci95_high": _r(hi, 4),
        "outcome": outcome,
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def build_report(derived=None, loaded_from=DEFAULT_DERIVED, out_path=None):
    """Build deterministic confirmation report from derived table (offline-safe)."""
    if derived is None:
        with open(loaded_from, "r", encoding="utf-8") as f:
            derived = json.load(f)

    scored = [score_unit(u) for u in derived["units"]]
    labels = [s["label"] for s in scored]
    faulty = [s for s in scored if s["label"] == 1]
    healthy = [s for s in scored if s["label"] == 0]

    # Safeguard alert counts
    v10_fault_k = sum(1 for s in faulty if s["v1_0_bottleneck_triggered"])
    v10_health_k = sum(1 for s in healthy if s["v1_0_bottleneck_triggered"])
    v11_fault_k = sum(1 for s in faulty if s["v1_1_bottleneck_triggered"])
    v11_health_k = sum(1 for s in healthy if s["v1_1_bottleneck_triggered"])

    v10_fa = _rate_block(v10_health_k, len(healthy))
    v10_det = _rate_block(v10_fault_k, len(faulty))
    v11_fa = _rate_block(v11_health_k, len(healthy))
    v11_det = _rate_block(v11_fault_k, len(faulty))

    # Mean gaps (healthy - faulty)
    mean = lambda xs: math.fsum(xs) / len(xs)
    lin_h = mean([s["_raw"]["linear"] for s in healthy])
    lin_f = mean([s["_raw"]["linear"] for s in faulty])
    v10_h = mean([s["_raw"]["v1_0"] for s in healthy])
    v10_f = mean([s["_raw"]["v1_0"] for s in faulty])
    v11_h = mean([s["_raw"]["v1_1_exempt"] for s in healthy])
    v11_f = mean([s["_raw"]["v1_1_exempt"] for s in faulty])

    # Triggered dimension counts
    v10_triggers = {}
    v11_triggers = {}
    for s in scored:
        if s["v1_0_bottleneck_triggered"]:
            d = s["v1_0_weakest_dimension"]
            v10_triggers[d] = v10_triggers.get(d, 0) + 1
        if s["v1_1_bottleneck_triggered"]:
            d = s["v1_1_safeguard_dimension"]
            v11_triggers[d] = v11_triggers.get(d, 0) + 1

    # Head-to-head ROC AUC + paired bootstrap
    boot_indices = h2h._stratified_bootstrap_indices(labels, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    s_v10 = [s["_raw"]["v1_0"] for s in scored]
    s_v11 = [s["_raw"]["v1_1_exempt"] for s in scored]
    s_lin = [s["_raw"]["linear"] for s in scored]
    s_low6 = [s["_raw"]["lowest_skill"] for s in scored]
    s_low5 = [s["_raw"]["lowest_skill_5"] for s in scored]

    auc_v10 = _bootstrap_auc_single(s_v10, labels, boot_indices)
    auc_v11 = _bootstrap_auc_single(s_v11, labels, boot_indices)
    auc_lin = _bootstrap_auc_single(s_lin, labels, boot_indices)
    auc_low6 = _bootstrap_auc_single(s_low6, labels, boot_indices)
    auc_low5 = _bootstrap_auc_single(s_low5, labels, boot_indices)

    delta_v11_vs_v10 = _paired_bootstrap_delta(s_v11, s_v10, labels, boot_indices)
    delta_v11_vs_lin = _paired_bootstrap_delta(s_v11, s_lin, labels, boot_indices)
    delta_v11_vs_low6 = _paired_bootstrap_delta(s_v11, s_low6, labels, boot_indices)
    delta_v11_vs_low5 = _paired_bootstrap_delta(s_v11, s_low5, labels, boot_indices)
    delta_v10_vs_low6 = _paired_bootstrap_delta(s_v10, s_low6, labels, boot_indices)

    # Pre-registered verdict logic
    fa_drop_pp = _r(v10_fa["rate_pct"] - v11_fa["rate_pct"], 2)
    wilson_non_overlapping = bool(v11_fa["ci95_high_pct"] < v10_fa["ci95_low_pct"])
    fa_criterion = bool(fa_drop_pp >= FA_DROP_MIN_PP and wilson_non_overlapping)
    auc_criterion = bool(delta_v11_vs_v10["ci95_low"] >= AUC_DROP_FLOOR)

    if v10_health_k == 0:
        verdict = "NOT_TESTABLE"
    elif fa_criterion and auc_criterion:
        verdict = "CONFIRMED"
    else:
        verdict = "NOT_CONFIRMED"

    # Breakdowns by fault type and motor load
    by_fault_type = {}
    for ft in sorted(set(s["fault_type"] for s in scored)):
        sub = [s for s in scored if s["fault_type"] == ft]
        by_fault_type[ft] = {
            "units": len(sub),
            "mean_linear_aq": _r(mean([x["_raw"]["linear"] for x in sub]), 2),
            "mean_v1_0_adjusted_aq": _r(mean([x["_raw"]["v1_0"] for x in sub]), 2),
            "mean_v1_1_adjusted_aq": _r(mean([x["_raw"]["v1_1_exempt"] for x in sub]), 2),
            "v1_0_alert_rate_pct": _r(100.0 * sum(1 for x in sub if x["v1_0_bottleneck_triggered"]) / len(sub), 2),
            "v1_1_alert_rate_pct": _r(100.0 * sum(1 for x in sub if x["v1_1_bottleneck_triggered"]) / len(sub), 2),
        }

    by_rpm = {}
    for rpm in sorted(set(s["rpm"] for s in scored)):
        sub_h = [s for s in healthy if s["rpm"] == rpm]
        sub_f = [s for s in faulty if s["rpm"] == rpm]
        by_rpm[str(rpm)] = {
            "healthy_units": len(sub_h),
            "faulty_units": len(sub_f),
            "v1_0_healthy_fa_pct": _r(100.0 * sum(1 for x in sub_h if x["v1_0_bottleneck_triggered"]) / len(sub_h), 2),
            "v1_1_healthy_fa_pct": _r(100.0 * sum(1 for x in sub_h if x["v1_1_bottleneck_triggered"]) / len(sub_h), 2),
            "v1_1_faulty_det_pct": _r(100.0 * sum(1 for x in sub_f if x["v1_1_bottleneck_triggered"]) / len(sub_f), 2),
        }

    report = {
        "schema_version": "1.0.0",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "formula_status": v11.STATUS,
        "dataset": derived["dataset"],
        "source": derived["source"],
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "sha256": PREREGISTRATION_SHA256,
        },
        "exemption_audit": EXEMPT_AUDIT,
        "mapping_summary": {
            "failure_detection": "Not observable (neutral 50.0) — passive accelerometer recording has no onboard detector.",
            "containment": "100 * exp(-max(0, (0.7*z_de + 0.3*z_fe) - 2.0) / 8.0) vs per-load healthy first-half reference.",
            "recovery": "100 * (1 - fraction of 10 sub-frames exceeding mu + 3*sd on DE or FE).",
            "diversity_independence": "Setup-driven: 100 * (n_loads - 1) / (4 - 1) = 0.0 (1 fixed dynamometer load per recording).",
            "collective_learning": "Not observable (neutral 50.0) — no adaptive controller or multi-run learning loop.",
            "useful_function": "100 * exp(-max(0, peak(|DE|)/mu_de_peak - 1.5) / 2.5).",
        },
        "unit_counts": {
            "total": len(scored),
            "healthy": len(healthy),
            "faulty": len(faulty),
        },
        "verdict": {
            "outcome": verdict,
            "criteria": {
                "healthy_fa_v1_0_nonzero": bool(v10_health_k > 0),
                "fa_drop_pp": fa_drop_pp,
                "fa_drop_at_least_5pp": bool(fa_drop_pp >= FA_DROP_MIN_PP),
                "wilson_cis_non_overlapping": wilson_non_overlapping,
                "auc_ci95_low_ge_minus_0_02": auc_criterion,
            },
        },
        "safeguard_comparison": {
            "threshold": aq_formula.BOTTLENECK_THRESHOLD,
            "aq_v1_0": {
                "faulty_detection": v10_det,
                "healthy_false_alarm": v10_fa,
                "hidden_risk_catches": sum(1 for s in scored if s["v1_0_hidden_risk_caught"]),
                "triggered_by_dimension": v10_triggers,
            },
            "v1_1_diversity_setup_exempt": {
                "faulty_detection": v11_det,
                "healthy_false_alarm": v11_fa,
                "hidden_risk_catches": sum(1 for s in scored if s["v1_1_hidden_risk_caught"]),
                "triggered_by_dimension": v11_triggers,
            },
        },
        "score_gaps_healthy_minus_faulty": {
            "linear_aq": {
                "healthy_mean": _r(lin_h, 2),
                "faulty_mean": _r(lin_f, 2),
                "gap": _r(lin_h - lin_f, 2),
            },
            "aq_v1_0": {
                "healthy_mean": _r(v10_h, 2),
                "faulty_mean": _r(v10_f, 2),
                "gap": _r(v10_h - v10_f, 2),
            },
            "v1_1_diversity_setup_exempt": {
                "healthy_mean": _r(v11_h, 2),
                "faulty_mean": _r(v11_f, 2),
                "gap": _r(v11_h - v11_f, 2),
            },
        },
        "head_to_head": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "roc_auc": {
                "aq_v1_0": auc_v10,
                "v1_1_diversity_setup_exempt": auc_v11,
                "plain_average": auc_lin,
                "lowest_skill": auc_low6,
                "lowest_skill_excluding_setup_diversity": auc_low5,
            },
            "paired_deltas": {
                "v1_1_exempt_vs_v1_0": delta_v11_vs_v10,
                "v1_1_exempt_vs_plain_average": delta_v11_vs_lin,
                "v1_1_exempt_vs_lowest_skill": delta_v11_vs_low6,
                "v1_1_exempt_vs_lowest_skill_5": delta_v11_vs_low5,
                "v1_0_vs_lowest_skill": delta_v10_vs_low6,
            },
        },
        "by_fault_type": by_fault_type,
        "by_motor_load_rpm": by_rpm,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ v1.1 candidate confirmation on CWRU bearing dataset")
    p.add_argument("--extract-dir", type=str, default=None, help="Path to cached CWRU Data/ directory")
    p.add_argument("--derived", type=str, default=DEFAULT_DERIVED, help="Path to derived JSON table")
    p.add_argument("--out", type=str, default=DEFAULT_OUT, help="Path to output report JSON")
    a = p.parse_args(argv)
    if a.extract_dir:
        derived = extract_derived_from_dir(a.extract_dir, out_path=a.derived)
    else:
        derived = None
    rep = build_report(derived=derived, loaded_from=a.derived, out_path=a.out)
    v = rep["verdict"]
    sc = rep["safeguard_comparison"]
    h = rep["head_to_head"]
    print(f"CWRU v1.1 Confirmation Verdict: {v['outcome']}")
    print(
        f"  Healthy FA: v1.0={sc['aq_v1_0']['healthy_false_alarm']['rate_pct']}% "
        f"({sc['aq_v1_0']['healthy_false_alarm']['k']}/{sc['aq_v1_0']['healthy_false_alarm']['n']}) "
        f"-> v1.1={sc['v1_1_diversity_setup_exempt']['healthy_false_alarm']['rate_pct']}% "
        f"({sc['v1_1_diversity_setup_exempt']['healthy_false_alarm']['k']}/{sc['v1_1_diversity_setup_exempt']['healthy_false_alarm']['n']})"
    )
    print(
        f"  Faulty Det: v1.0={sc['aq_v1_0']['faulty_detection']['rate_pct']}% "
        f"-> v1.1={sc['v1_1_diversity_setup_exempt']['faulty_detection']['rate_pct']}% "
        f"({sc['v1_1_diversity_setup_exempt']['faulty_detection']['k']}/{sc['v1_1_diversity_setup_exempt']['faulty_detection']['n']})"
    )
    print(
        f"  ROC AUC: v1.0={h['roc_auc']['aq_v1_0']['roc_auc']} "
        f"-> v1.1={h['roc_auc']['v1_1_diversity_setup_exempt']['roc_auc']} "
        f"(delta={h['paired_deltas']['v1_1_exempt_vs_v1_0']['delta_auc']}, "
        f"CI=[{h['paired_deltas']['v1_1_exempt_vs_v1_0']['ci95_low']}, {h['paired_deltas']['v1_1_exempt_vs_v1_0']['ci95_high']}])"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
