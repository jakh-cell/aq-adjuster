#!/usr/bin/env python3
"""
AQ Adjuster slow-fault drift check (candidate) — pre-registered validation
on two fresh bearing run-to-failure datasets (NASA IMS, FEMTO-ST/PRONOSTIA)
plus replication on NASA SMAP/MSL contextual anomalies.

Copyright (c) 2026 Jackson Korakianitis — MIT License

Strictly implements calibration/PREREGISTRATION_SLOWFAULT.md
(commit cbf863b706fead0e40e08d9c12d7ecba911fe12c,
 SHA-256 5b3576a6a32afe1657d940f810771dc059463708a0a0f44346e08f40e85f7bbd).

AQ v1.0 in aq_formula.py is NOT modified. Standard library only, math.fsum,
deterministic across Python 3.10-3.12.

Usage:
    python3 aq_slowfault_validation.py --from-raw --print-summary
    python3 aq_slowfault_validation.py --print-summary
"""
import argparse
import concurrent.futures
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
import aq_nasa_telemanom_validation as nasa_val  # noqa: E402

__version__ = "1.0.0-slowfault-candidate"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

PREREGISTRATION_REL_PATH = os.path.join("calibration", "PREREGISTRATION_SLOWFAULT.md")
PREREGISTRATION_COMMIT = "cbf863b706fead0e40e08d9c12d7ecba911fe12c"
PREREGISTRATION_SHA256 = "5b3576a6a32afe1657d940f810771dc059463708a0a0f44346e08f40e85f7bbd"

CACHE_DIR = os.path.expanduser("~/.cache/aq-adjuster/slowfault")
IMS_ZIP_NAME = "IMS.zip"
IMS_ZIP_URL = "https://data.nasa.gov/docs/legacy/IMS.zip"
IMS_ZIP_BYTES = 1061902801
IMS_ZIP_SHA256 = "6cb42c263b0281c725abf99f4b9fcf49915c949f31dbd2333877dc2e06ce9ec2"
IMS_INNER_HASHES = {
    "1st_test.rar": "c25241571583948462a3916d97dc11c984a839f38a0da0907fff18c958c0a484",
    "2nd_test.rar": "b154d5ba1ae5f7f01cdd4f1bde5b08cfdc2f3134d51ad2f6614b1270a86ab632",
    "3rd_test.rar": "01e9ec83c6c55adc0300a20003a261f9a2ac2b714aae4984050325e589252bc8",
    "Readme Document for IMS Bearing Data.pdf": "cf46d37c21f7f292c11bbbdd4695d876c417ed1d6425e3d87c962ae2182ae6ed",
}

FEMTO_TAR_NAME = "femto-phm2012-577c77f1.tar.gz"
FEMTO_REPO = "https://github.com/wkzs111/phm-ieee-2012-data-challenge-dataset"
FEMTO_COMMIT = "577c77f1d8d284e2eadc8e17fe49d58907d7ad01"
FEMTO_TAR_URL = FEMTO_REPO + "/archive/" + FEMTO_COMMIT + ".tar.gz"
FEMTO_TAR_BYTES = 748473591
FEMTO_TAR_SHA256 = "11ab0a59ad1ddd1cb09c91ec92755723175611555c9b23e8f400837f2ba7dab4"

IMS_DERIVED_PATH = os.path.join(ROOT, "examples", "ims_bearing_derived.json")
FEMTO_DERIVED_PATH = os.path.join(ROOT, "examples", "femto_bearing_derived.json")
NASA_DRIFT_DERIVED_PATH = os.path.join(ROOT, "examples", "nasa_telemanom_drift_derived.json")

IMS_REPORT_PATH = os.path.join(ROOT, "examples", "real_world_ims_bearing_validation.json")
FEMTO_REPORT_PATH = os.path.join(ROOT, "examples", "real_world_femto_bearing_validation.json")
CONFIRM_REPORT_PATH = os.path.join(ROOT, "examples", "slowfault_confirmation.json")

# Pre-registered constants (do not alter)
WINDOW_SIZE = 20
CAL_FRAC = 0.10
HEALTHY_END_FRAC = 0.30
DEGRADED_START_FRAC = 0.80
CUSUM_ALLOWANCE = 0.5
TAU_FLOOR = 0.5
SIGMA_FLOOR = 1e-6
ENVELOPE_FLOOR = 1e-6
ALPHA_DRIFT = 0.70
ALPHA_ENV = 0.50
NOT_OBSERVABLE_DEFAULT = 50.0
BOOTSTRAP_RESAMPLES = 2000
SEEDS = {
    "ims_bearing": 20261250,
    "femto_bearing": 20261251,
    "nasa_telemanom": 20261252,
}
TIE_EPS = 1e-12
DIM_ORDER = list(aq_formula.DIMENSIONS)

DISCLAIMER = (
    "Exploratory retrospective mapping of public data, not a safety or "
    "certification result. AQ v1.0 in aq_formula.py remains unchanged as the "
    "published formula; the slow-fault drift check is a candidate input."
)

IMS_BEARINGS = [
    ("Set1_B3", "1st_test", [4, 5], "inner_race_defect"),
    ("Set1_B4", "1st_test", [6, 7], "roller_element_defect"),
    ("Set2_B1", "2nd_test", [0], "outer_race_failure"),
    ("Set3_B3", os.path.join("4th_test", "txt"), [2], "outer_race_failure"),
]

FEMTO_BEARINGS = [
    ("Bearing1_1", "Learning_set", "Cond1_1800rpm_4000N"),
    ("Bearing1_2", "Learning_set", "Cond1_1800rpm_4000N"),
    ("Bearing2_1", "Learning_set", "Cond2_1650rpm_4200N"),
    ("Bearing2_2", "Learning_set", "Cond2_1650rpm_4200N"),
    ("Bearing3_1", "Learning_set", "Cond3_1500rpm_5000N"),
    ("Bearing3_2", "Learning_set", "Cond3_1500rpm_5000N"),
    ("Bearing1_3", "Full_Test_Set", "Cond1_1800rpm_4000N"),
    ("Bearing1_4", "Full_Test_Set", "Cond1_1800rpm_4000N"),
    ("Bearing1_5", "Full_Test_Set", "Cond1_1800rpm_4000N"),
    ("Bearing1_6", "Full_Test_Set", "Cond1_1800rpm_4000N"),
    ("Bearing1_7", "Full_Test_Set", "Cond1_1800rpm_4000N"),
    ("Bearing2_3", "Full_Test_Set", "Cond2_1650rpm_4200N"),
    ("Bearing2_4", "Full_Test_Set", "Cond2_1650rpm_4200N"),
    ("Bearing2_5", "Full_Test_Set", "Cond2_1650rpm_4200N"),
    ("Bearing2_6", "Full_Test_Set", "Cond2_1650rpm_4200N"),
    ("Bearing2_7", "Full_Test_Set", "Cond2_1650rpm_4200N"),
    ("Bearing3_3", "Full_Test_Set", "Cond3_1500rpm_5000N"),
]


# ---------------------------------------------------------------- helpers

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


def mean(vals):
    return math.fsum(vals) / len(vals)


def pop_std(vals, mu=None):
    if mu is None:
        mu = mean(vals)
    return math.sqrt(math.fsum((x - mu) * (x - mu) for x in vals) / len(vals))


def clamp(x):
    return max(0.0, min(100.0, x))


# ---------------------------------------------------------------- drift math

def raw_drift_stat(z_seq):
    """Pre-registered raw drift statistic d_raw on a standardized sequence z_1..z_T."""
    T = len(z_seq)
    if T == 0:
        return 0.0
    sp = 0.0
    sm = 0.0
    max_s = 0.0
    for z in z_seq:
        sp = max(0.0, sp + z - CUSUM_ALLOWANCE)
        sm = max(0.0, sm - z - CUSUM_ALLOWANCE)
        if sp > max_s:
            max_s = sp
        if sm > max_s:
            max_s = sm
    c_mean = max_s / math.sqrt(T)

    mu_w = mean(z_seq)
    s_win = pop_std(z_seq, mu_w)
    d_var = abs(math.log((s_win + 0.05) / 1.05))

    m = max(1, T // 2)
    if T == 1:
        d_trend = 0.0
    else:
        d_trend = abs(mean(z_seq[m:]) - mean(z_seq[:m]))

    return math.fsum([c_mean, d_var, d_trend])


def fit_drift_baseline_bearing(cal_series, window_size=WINDOW_SIZE):
    """Fit (mu, sigma, tau) strictly on calibration-normal bearing snapshots."""
    mu = mean(cal_series)
    sigma = max(pop_std(cal_series, mu), SIGMA_FLOOR)
    z_cal = [(x - mu) / sigma for x in cal_series]
    n = len(z_cal)
    w = min(window_size, n)
    if n >= 5 * w:
        starts = list(range(0, n - w + 1, w))
    else:
        max_start = n - w
        if max_start <= 0:
            starts = [0]
        elif max_start + 1 <= 20:
            starts = list(range(0, max_start + 1))
        else:
            starts = [int(round(i * max_start / 19.0)) for i in range(20)]
    d_vals = [raw_drift_stat(z_cal[s:s + w]) for s in starts]
    tau = max(quantile(d_vals, 0.99), TAU_FLOOR)
    return mu, sigma, tau


def fit_drift_baseline_nasa(train_series, win_len):
    """Fit (mu, sigma, tau) strictly on NASA channel train series for window length win_len."""
    mu = mean(train_series)
    sigma = max(pop_std(train_series, mu), SIGMA_FLOOR)
    z_tr = [(x - mu) / sigma for x in train_series]
    n = len(z_tr)
    w_ref = min(win_len, max(10, n // 5))
    w_ref = max(1, min(w_ref, n))
    if n // w_ref >= 5:
        starts = list(range(0, n - w_ref + 1, w_ref))
    else:
        max_start = max(0, n - w_ref)
        if max_start == 0:
            starts = [0]
        else:
            starts = [int(round(i * max_start / 9.0)) for i in range(10)]
    d_vals = [raw_drift_stat(z_tr[s:s + w_ref]) for s in starts]
    tau = max(quantile(d_vals, 0.99), TAU_FLOOR)
    return mu, sigma, tau


# ---------------------------------------------------------------- raw extraction

def _ims_snapshot_features(args):
    """Compute 4 vibration features [rms, std, p95_abs, kurtosis] for one IMS file."""
    path, col_indices = args
    cols = [[] for _ in col_indices]
    with open(path, "r", encoding="latin1") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            for j, cidx in enumerate(col_indices):
                cols[j].append(float(parts[cidx]))
    feats_per_ch = []
    for vals in cols:
        n = len(vals)
        mu = math.fsum(vals) / n
        sq_sum = math.fsum(x * x for x in vals)
        rms = math.sqrt(sq_sum / n)
        diffs = [x - mu for x in vals]
        var = math.fsum(d * d for d in diffs) / n
        std = math.sqrt(var)
        abs_sorted = sorted(abs(x) for x in vals)
        p95 = quantile(abs_sorted, 0.95)
        if var > 1e-18:
            m4 = math.fsum((d * d) * (d * d) for d in diffs) / n
            kurt = m4 / (var * var) - 3.0
        else:
            kurt = 0.0
        feats_per_ch.append([rms, std, p95, kurt])
    if len(feats_per_ch) == 1:
        return feats_per_ch[0]
    return [
        math.fsum(ch[k] for ch in feats_per_ch) / len(feats_per_ch)
        for k in range(4)
    ]


def _femto_snapshot_features(path):
    """Compute 4 vibration features [h_rms, v_rms, h_p95, v_p95] for one FEMTO acc CSV."""
    h_vals = []
    v_vals = []
    with open(path, "r", encoding="latin1") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            sep = ";" if ";" in s else ","
            parts = s.split(sep)
            h_vals.append(float(parts[4]))
            v_vals.append(float(parts[5]))
    nh = len(h_vals)
    nv = len(v_vals)
    h_rms = math.sqrt(math.fsum(x * x for x in h_vals) / nh)
    v_rms = math.sqrt(math.fsum(x * x for x in v_vals) / nv)
    h_p95 = quantile(sorted(abs(x) for x in h_vals), 0.95)
    v_p95 = quantile(sorted(abs(x) for x in v_vals), 0.95)
    return [h_rms, v_rms, h_p95, v_p95]


def _split_indices(n_total):
    """Exact pre-registered 0-10% cal, 10-30% healthy, 80-100% degraded slice bounds."""
    cal_end = int(math.floor(CAL_FRAC * n_total))
    h_start = cal_end
    h_end = int(math.floor(HEALTHY_END_FRAC * n_total))
    d_start = int(math.floor(DEGRADED_START_FRAC * n_total))
    d_end = n_total
    return (0, cal_end), (h_start, h_end), (d_start, d_end)


def _summarize_bearing_windows(bearing_id, meta, cal_feats, healthy_feats, degraded_feats, feat_names):
    """Given per-snapshot 4-feature lists for cal/healthy/degraded, compute compact window stats."""
    n_feat = len(feat_names)
    envelopes = []
    drift_baselines = []
    for k in range(n_feat):
        col = [row[k] for row in cal_feats]
        lo = quantile(col, 0.01)
        hi = quantile(col, 0.99)
        w = max((hi - lo) / 2.0, ENVELOPE_FLOOR)
        envelopes.append({"name": feat_names[k], "p01": _r6(lo), "p99": _r6(hi), "half_width": _r6(w)})
        mu, sigma, tau = fit_drift_baseline_bearing(col, WINDOW_SIZE)
        drift_baselines.append({"name": feat_names[k], "mu": _r6(mu), "sigma": _r6(sigma), "tau": _r6(tau)})

    windows = []
    for label, split_name, rows in ((0, "healthy", healthy_feats), (1, "degraded", degraded_feats)):
        n_win = len(rows) // WINDOW_SIZE
        for wi in range(n_win):
            seg = rows[wi * WINDOW_SIZE:(wi + 1) * WINDOW_SIZE]
            outside_cnt = 0
            per_k_p95 = []
            per_k_rec = []
            in_bounds_med = 0
            all_exc = []
            e_drifts = []
            d_raws = []
            for k in range(n_feat):
                lo = envelopes[k]["p01"]
                hi = envelopes[k]["p99"]
                hw = envelopes[k]["half_width"]
                vals = [r[k] for r in seg]
                excs = []
                for v in vals:
                    d = max(0.0, lo - v, v - hi)
                    if d > 0.0:
                        outside_cnt += 1
                    e = d / hw
                    excs.append(e)
                    all_exc.append(e)
                per_k_p95.append(quantile(excs, 0.95))
                # Final 20% = last 4 snapshots of 20
                last_n = max(1, WINDOW_SIZE // 5)
                per_k_rec.append(mean(excs[-last_n:]))
                med = quantile(vals, 0.50)
                if lo <= med <= hi:
                    in_bounds_med += 1

                mu = drift_baselines[k]["mu"]
                sigma = drift_baselines[k]["sigma"]
                tau = drift_baselines[k]["tau"]
                z_seq = [(v - mu) / sigma for v in vals]
                dr = raw_drift_stat(z_seq)
                d_raws.append(_r6(dr))
                e_drifts.append(max(0.0, (dr - tau) / max(tau, TAU_FLOOR)))

            windows.append({
                "id": "%s_%s_w%03d" % (bearing_id, split_name, wi + 1),
                "bearing_id": bearing_id,
                "label": label,
                "split": split_name,
                "window_index": wi + 1,
                "outside_fraction": _r6(outside_cnt / (WINDOW_SIZE * n_feat)),
                "e_contain": _r6(max(per_k_p95)),
                "e_rec": _r6(mean(per_k_rec)),
                "n_in_bounds": in_bounds_med,
                "e_func": _r6(mean(all_exc)),
                "d_raw_per_feature": d_raws,
                "e_drift": _r6(mean(e_drifts)),
            })

    return {
        "bearing_id": bearing_id,
        "meta": meta,
        "envelopes": envelopes,
        "drift_baselines": drift_baselines,
        "windows": windows,
    }


def extract_ims_derived(cache_dir=CACHE_DIR, out_path=IMS_DERIVED_PATH):
    ims_zip = os.path.join(cache_dir, IMS_ZIP_NAME)
    if not os.path.isfile(ims_zip):
        raise FileNotFoundError("Missing IMS.zip at " + ims_zip)
    if _sha256_file(ims_zip) != IMS_ZIP_SHA256 or os.path.getsize(ims_zip) != IMS_ZIP_BYTES:
        raise ValueError("IMS.zip hash or size mismatch")
    ext_root = os.path.join(cache_dir, "ims", "IMS", "extracted")
    feat_names = ["rms", "std", "p95_abs", "kurtosis"]

    bearings_out = []
    with concurrent.futures.ProcessPoolExecutor() as pool:
        for bid, rel_dir, cols, fault_type in IMS_BEARINGS:
            folder = os.path.join(ext_root, rel_dir)
            files = sorted(
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if os.path.isfile(os.path.join(folder, f)) and not f.startswith(".")
            )
            n_total = len(files)
            (cs, ce), (hs, he), (ds, de) = _split_indices(n_total)
            needed_idx = list(range(cs, ce)) + list(range(hs, he)) + list(range(ds, de))
            tasks = [(files[i], cols) for i in needed_idx]
            feats = list(pool.map(_ims_snapshot_features, tasks, chunksize=32))
            n_cal = ce - cs
            n_h = he - hs
            cal_f = feats[:n_cal]
            h_f = feats[n_cal:n_cal + n_h]
            d_f = feats[n_cal + n_h:]
            meta = {
                "source_dir": rel_dir,
                "channels_0based": cols,
                "fault_type": fault_type,
                "total_snapshots": n_total,
                "cal_snapshots": n_cal,
                "healthy_snapshots": n_h,
                "degraded_snapshots": de - ds,
            }
            bearings_out.append(_summarize_bearing_windows(bid, meta, cal_f, h_f, d_f, feat_names))

    derived = {
        "description": "Compact derived table from NASA IMS Bearing Run-to-Failure Dataset (Sets 1-3, 4 failed bearings). No raw waveforms redistributed.",
        "derived_from": {
            "url": IMS_ZIP_URL,
            "archive_name": IMS_ZIP_NAME,
            "archive_bytes": IMS_ZIP_BYTES,
            "archive_sha256": IMS_ZIP_SHA256,
            "inner_hashes": IMS_INNER_HASHES,
            "license": "Public Domain (US Government Works, https://www.usa.gov/government-works)",
            "citation": "Qiu, H., Lee, J., Lin, J., & Yu, G. (2006). Wavelet filter-based weak signature detection method and its application on roller bearing prognostics. Journal of Sound and Vibration, 289(4-5), 1066-1090.",
        },
        "window_size": WINDOW_SIZE,
        "feature_names": feat_names,
        "bearings": bearings_out,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2)
    return derived


def extract_femto_derived(cache_dir=CACHE_DIR, out_path=FEMTO_DERIVED_PATH):
    femto_tar = os.path.join(cache_dir, FEMTO_TAR_NAME)
    if not os.path.isfile(femto_tar):
        raise FileNotFoundError("Missing FEMTO tarball at " + femto_tar)
    if _sha256_file(femto_tar) != FEMTO_TAR_SHA256 or os.path.getsize(femto_tar) != FEMTO_TAR_BYTES:
        raise ValueError("FEMTO tarball hash or size mismatch")
    ext_root = os.path.join(
        cache_dir, "femto",
        "phm-ieee-2012-data-challenge-dataset-" + FEMTO_COMMIT,
    )
    feat_names = ["h_rms", "v_rms", "h_p95", "v_p95"]

    bearings_out = []
    with concurrent.futures.ProcessPoolExecutor() as pool:
        for bid, subset, cond in FEMTO_BEARINGS:
            folder = os.path.join(ext_root, subset, bid)
            files = sorted(
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.startswith("acc_") and f.endswith(".csv")
            )
            n_total = len(files)
            (cs, ce), (hs, he), (ds, de) = _split_indices(n_total)
            needed_idx = list(range(cs, ce)) + list(range(hs, he)) + list(range(ds, de))
            tasks = [files[i] for i in needed_idx]
            feats = list(pool.map(_femto_snapshot_features, tasks, chunksize=64))
            n_cal = ce - cs
            n_h = he - hs
            cal_f = feats[:n_cal]
            h_f = feats[n_cal:n_cal + n_h]
            d_f = feats[n_cal + n_h:]
            meta = {
                "subset": subset,
                "operating_condition": cond,
                "total_snapshots": n_total,
                "cal_snapshots": n_cal,
                "healthy_snapshots": n_h,
                "degraded_snapshots": de - ds,
            }
            bearings_out.append(_summarize_bearing_windows(bid, meta, cal_f, h_f, d_f, feat_names))

    derived = {
        "description": "Compact derived table from FEMTO-ST/PRONOSTIA IEEE PHM 2012 Bearing Dataset (all 17 run-to-failure bearings). No raw waveforms redistributed.",
        "derived_from": {
            "repository": FEMTO_REPO,
            "commit": FEMTO_COMMIT,
            "archive_url": FEMTO_TAR_URL,
            "archive_name": FEMTO_TAR_NAME,
            "archive_bytes": FEMTO_TAR_BYTES,
            "archive_sha256": FEMTO_TAR_SHA256,
            "license": "Public academic challenge dataset (IEEE PHM 2012; no formal SPDX license in mirror; citation required)",
            "citation": "Nectoux, P., Gouriveau, R., Medjaher, K., Ramasso, E., Chebel-Morello, B., Zerhouni, N., & Varnier, C. (2012). PRONOSTIA: An experimental platform for bearings accelerated degradation tests. IEEE International Conference on Prognostics and Health Management (PHM), 1-8.",
        },
        "window_size": WINDOW_SIZE,
        "feature_names": feat_names,
        "bearings": bearings_out,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2)
    return derived


def extract_nasa_drift_derived(out_path=NASA_DRIFT_DERIVED_PATH):
    """Extract pre-registered drift statistics for all 105 NASA SMAP/MSL anomaly & matched-normal windows."""
    kind, path = nasa_val.locate_raw(allow_download=False)
    nasa_val.check_archive(kind, path)
    src = nasa_val.RawSource(kind, path)
    labels_raw = src.labels()
    rows = nasa_val.parse_labels(labels_raw.decode("utf-8"))
    train_files = src.channel_files("train")
    test_files = src.channel_files("test")

    with open(os.path.join(ROOT, "examples", "nasa_telemanom_derived.json"), "r", encoding="utf-8") as f:
        base_derived = json.load(f)

    windows_out = []
    for ch_rec in base_derived["channels"]:
        if not ch_rec.get("labeled"):
            continue
        ch = ch_rec["channel"]
        train = nasa_val.read_npy_first_column(src.read(train_files[ch]))
        test = nasa_val.read_npy_first_column(src.read(test_files[ch]))
        tau_cache = {}
        for idx, w in enumerate(ch_rec["anomaly_windows"]):
            L = int(w["length"])
            if L not in tau_cache:
                tau_cache[L] = fit_drift_baseline_nasa(train, L)
            mu_a, sig_a, tau_a = tau_cache[L]
            seg_a = test[w["start"]:w["end"] + 1]
            z_a = [(x - mu_a) / sig_a for x in seg_a]
            dr_a = raw_drift_stat(z_a)
            ed_a = max(0.0, (dr_a - tau_a) / max(tau_a, TAU_FLOOR))

            mn = w["matched_normal"]
            ml = int(mn["length"])
            if ml not in tau_cache:
                tau_cache[ml] = fit_drift_baseline_nasa(train, ml)
            mu_n, sig_n, tau_n = tau_cache[ml]
            seg_n = test[mn["start"]:mn["start"] + ml]
            z_n = [(x - mu_n) / sig_n for x in seg_n]
            dr_n = raw_drift_stat(z_n)
            ed_n = max(0.0, (dr_n - tau_n) / max(tau_n, TAU_FLOOR))

            windows_out.append({
                "window_id": "%s_w%02d" % (ch, idx + 1),
                "channel": ch,
                "spacecraft": ch_rec["spacecraft"],
                "class": w["class"],
                "anomaly": {
                    "start": w["start"],
                    "end": w["end"],
                    "length": L,
                    "outside_fraction": w["outside_fraction"],
                    "mean_normalized_excess": w["mean_normalized_excess"],
                    "post_outside_fraction": w["post_outside_fraction"],
                    "tau": _r6(tau_a),
                    "d_raw": _r6(dr_a),
                    "e_drift": _r6(ed_a),
                },
                "matched_normal": {
                    "start": mn["start"],
                    "length": ml,
                    "outside_fraction": mn["outside_fraction"],
                    "mean_normalized_excess": mn["mean_normalized_excess"],
                    "post_outside_fraction": mn["post_outside_fraction"],
                    "tau": _r6(tau_n),
                    "d_raw": _r6(dr_n),
                    "e_drift": _r6(ed_n),
                },
            })

    derived = {
        "description": "Compact derived drift statistics for NASA SMAP/MSL 105 anomaly and 105 matched-normal windows (replication on known weakness).",
        "derived_from": base_derived["derived_from"],
        "n_windows": len(windows_out),
        "windows": windows_out,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2)
    return derived


# ---------------------------------------------------------------- scoring & stats

def score_bearing_unit(w):
    """Return (scores_v1, scores_cand, aq_v1, aq_cand) for one bearing window."""
    s_det_v1 = round(clamp(100.0 * (1.0 - w["outside_fraction"])), 2)
    s_drift = round(clamp(100.0 * math.exp(-ALPHA_DRIFT * w["e_drift"])), 2)
    s_det_cand = min(s_det_v1, s_drift)

    s_cont = round(clamp(100.0 * math.exp(-ALPHA_ENV * w["e_contain"])), 2)
    s_rec = round(clamp(100.0 * math.exp(-ALPHA_ENV * w["e_rec"])), 2)
    s_div = round(clamp(100.0 * (w["n_in_bounds"] / 4.0)), 2)
    s_learn = NOT_OBSERVABLE_DEFAULT
    s_func = round(clamp(100.0 * math.exp(-ALPHA_ENV * w["e_func"])), 2)

    scores_v1 = {
        "failure_detection": s_det_v1,
        "containment": s_cont,
        "recovery": s_rec,
        "diversity_independence": s_div,
        "collective_learning": s_learn,
        "useful_function": s_func,
    }
    scores_cand = dict(scores_v1)
    scores_cand["failure_detection"] = s_det_cand

    return scores_v1, scores_cand, aq_formula.compute_aq(scores_v1), aq_formula.compute_aq(scores_cand), s_drift


def _paired_bootstrap_delta_auc(scores_a, scores_b, labels, seed, n_resamples=BOOTSTRAP_RESAMPLES):
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    auc_a = h2h.roc_auc_lower_riskier(scores_a, labels)
    auc_b = h2h.roc_auc_lower_riskier(scores_b, labels)
    delta = auc_a - auc_b

    rng = random.Random(seed)
    draws_a = []
    draws_b = []
    draws_delta = []
    for _ in range(n_resamples):
        p_s = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)]
        n_s = [neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)]
        idx = p_s + n_s
        lbl = [1] * n_pos + [0] * n_neg
        sa = [scores_a[i] for i in idx]
        sb = [scores_b[i] for i in idx]
        aa = h2h.roc_auc_lower_riskier(sa, lbl)
        ab = h2h.roc_auc_lower_riskier(sb, lbl)
        draws_a.append(aa)
        draws_b.append(ab)
        draws_delta.append(aa - ab)

    sd = sorted(draws_delta)
    sa_s = sorted(draws_a)
    sb_s = sorted(draws_b)
    return {
        "auc_a": _r(auc_a, 4),
        "auc_a_ci95": [_r(quantile(sa_s, 0.025), 4), _r(quantile(sa_s, 0.975), 4)],
        "auc_b": _r(auc_b, 4),
        "auc_b_ci95": [_r(quantile(sb_s, 0.025), 4), _r(quantile(sb_s, 0.975), 4)],
        "delta_auc": _r(delta, 4),
        "delta_ci95": [_r(quantile(sd, 0.025), 4), _r(quantile(sd, 0.975), 4)],
        "win": delta > TIE_EPS,
        "loss": delta < -TIE_EPS,
        "draws_delta": draws_delta,
    }


def _rate_block(hits, total):
    w = h2h.wilson(hits, total)
    return {
        "hits": hits,
        "total": total,
        "rate": _r(hits / total if total else 0.0, 4),
        "wilson_ci95": [_r(w["ci95_low_pct"] / 100.0, 4), _r(w["ci95_high_pct"] / 100.0, 4)],
    }


def _summarize_variant(units, key_prefix):
    """Compute detection/FAR/gap/hidden-risk summary for either 'v1' or 'cand'."""
    faulty = [u for u in units if u["label"] == 1]
    healthy = [u for u in units if u["label"] == 0]
    f_det = sum(1 for u in faulty if u[key_prefix]["bottleneck_triggered"])
    h_fa = sum(1 for u in healthy if u[key_prefix]["bottleneck_triggered"])
    hidden_f = sum(1 for u in faulty if u[key_prefix]["linear_aq"] >= 70.0 and u[key_prefix]["bottleneck_triggered"])
    hidden_h = sum(1 for u in healthy if u[key_prefix]["linear_aq"] >= 70.0 and u[key_prefix]["bottleneck_triggered"])

    mean_lin_h = mean([u[key_prefix]["linear_aq"] for u in healthy])
    mean_lin_f = mean([u[key_prefix]["linear_aq"] for u in faulty])
    mean_adj_h = mean([u[key_prefix]["bottleneck_adjusted_aq"] for u in healthy])
    mean_adj_f = mean([u[key_prefix]["bottleneck_adjusted_aq"] for u in faulty])

    trig_counts = {}
    for u in units:
        if u[key_prefix]["bottleneck_triggered"]:
            d = u[key_prefix]["weakest_dimension"]
            trig_counts[d] = trig_counts.get(d, 0) + 1

    return {
        "faulty_detection_lt35": _rate_block(f_det, len(faulty)),
        "healthy_false_alarm_lt35": _rate_block(h_fa, len(healthy)),
        "hidden_risk_catches_faulty": hidden_f,
        "hidden_risk_catches_healthy": hidden_h,
        "mean_linear_healthy": _r(mean_lin_h, 2),
        "mean_linear_faulty": _r(mean_lin_f, 2),
        "linear_gap_healthy_minus_faulty": _r(mean_lin_h - mean_lin_f, 2),
        "mean_adjusted_healthy": _r(mean_adj_h, 2),
        "mean_adjusted_faulty": _r(mean_adj_f, 2),
        "adjusted_gap_healthy_minus_faulty": _r(mean_adj_h - mean_adj_f, 2),
        "trigger_dimension_counts": dict(sorted(trig_counts.items())),
    }


def build_bearing_report(slug, title, derived_path, out_path):
    with open(derived_path, "r", encoding="utf-8") as f:
        derived = json.load(f)

    units = []
    for b in derived["bearings"]:
        for w in b["windows"]:
            sv1, scand, aqv1, aqcand, s_drift = score_bearing_unit(w)
            units.append({
                "id": w["id"],
                "bearing_id": w["bearing_id"],
                "label": w["label"],
                "split": w["split"],
                "window_index": w["window_index"],
                "e_drift": w["e_drift"],
                "s_drift": s_drift,
                "scores": sv1,
                "scores_slowfault_candidate": scand,
                "v1": {
                    "linear_aq": aqv1["linear_aq"],
                    "bottleneck_adjusted_aq": aqv1["bottleneck_adjusted_aq"],
                    "bottleneck_triggered": aqv1["bottleneck_triggered"],
                    "bottleneck_alert": aqv1["bottleneck_alert"],
                    "weakest_dimension": aqv1["weakest_dimension"],
                    "band": aqv1["band"],
                },
                "cand": {
                    "linear_aq": aqcand["linear_aq"],
                    "bottleneck_adjusted_aq": aqcand["bottleneck_adjusted_aq"],
                    "bottleneck_triggered": aqcand["bottleneck_triggered"],
                    "bottleneck_alert": aqcand["bottleneck_alert"],
                    "weakest_dimension": aqcand["weakest_dimension"],
                    "band": aqcand["band"],
                },
            })

    labels = [u["label"] for u in units]
    v1_adj = [u["v1"]["bottleneck_adjusted_aq"] for u in units]
    v1_lin = [u["v1"]["linear_aq"] for u in units]
    v1_min = [min(u["scores"][d] for d in DIM_ORDER) for u in units]
    cand_adj = [u["cand"]["bottleneck_adjusted_aq"] for u in units]
    cand_lin = [u["cand"]["linear_aq"] for u in units]

    seed = SEEDS[slug]
    cand_vs_v1 = _paired_bootstrap_delta_auc(cand_adj, v1_adj, labels, seed)
    v1_vs_lin = _paired_bootstrap_delta_auc(v1_adj, v1_lin, labels, seed + 100)
    v1_vs_min = _paired_bootstrap_delta_auc(v1_adj, v1_min, labels, seed + 200)
    cand_vs_lin = _paired_bootstrap_delta_auc(cand_adj, v1_lin, labels, seed + 300)
    cand_vs_min = _paired_bootstrap_delta_auc(cand_adj, v1_min, labels, seed + 400)

    def _strip(d):
        return {k: v for k, v in d.items() if k != "draws_delta"}

    n_healthy = sum(1 for y in labels if y == 0)
    n_faulty = sum(1 for y in labels if y == 1)

    report = {
        "report": title,
        "slug": slug,
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "sha256": PREREGISTRATION_SHA256,
        },
        "source": derived["derived_from"],
        "derived_table": os.path.relpath(derived_path, ROOT),
        "derived_table_sha256": _sha256_file(derived_path),
        "unit_summary": {
            "n_bearings": len(derived["bearings"]),
            "window_size_snapshots": derived["window_size"],
            "n_units": len(units),
            "n_healthy": n_healthy,
            "n_degraded": n_faulty,
            "labeling_rule": "0-10% calibration-normal (never evaluated); 10-30% healthy (label=0); 80-100% degraded (label=1); 30-80% excluded.",
            "diversity_setup_exempt_applies": False,
        },
        "v1_0_summary": _summarize_variant(units, "v1"),
        "slowfault_candidate_summary": _summarize_variant(units, "cand"),
        "head_to_head": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "seed": seed,
            "aucs": {
                "aq_v1_0_adjusted": cand_vs_v1["auc_b"],
                "aq_v1_0_adjusted_ci95": cand_vs_v1["auc_b_ci95"],
                "slowfault_drift_adjusted": cand_vs_v1["auc_a"],
                "slowfault_drift_adjusted_ci95": cand_vs_v1["auc_a_ci95"],
                "plain_average_v1_linear": v1_vs_lin["auc_b"],
                "plain_average_v1_linear_ci95": v1_vs_lin["auc_b_ci95"],
                "lowest_skill_v1": v1_vs_min["auc_b"],
                "lowest_skill_v1_ci95": v1_vs_min["auc_b_ci95"],
                "slowfault_drift_linear": _r(h2h.roc_auc_lower_riskier(cand_lin, labels), 4),
            },
            "paired_comparisons": {
                "slowfault_vs_v1_0": _strip(cand_vs_v1),
                "v1_0_vs_plain_average": _strip(v1_vs_lin),
                "v1_0_vs_lowest_skill": _strip(v1_vs_min),
                "slowfault_vs_plain_average": _strip(cand_vs_lin),
                "slowfault_vs_lowest_skill": _strip(cand_vs_min),
            },
        },
        "units": units,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report, cand_vs_v1["draws_delta"]


def evaluate_nasa_replication(derived_path=NASA_DRIFT_DERIVED_PATH):
    with open(derived_path, "r", encoding="utf-8") as f:
        derived = json.load(f)

    records = []
    for w in derived["windows"]:
        a = w["anomaly"]
        n = w["matched_normal"]
        sv1_a = nasa_val.window_scores(a["outside_fraction"], a["mean_normalized_excess"], a["post_outside_fraction"])
        sdrift_a = round(clamp(100.0 * math.exp(-ALPHA_DRIFT * a["e_drift"])), 2)
        scand_a = dict(sv1_a)
        scand_a["failure_detection"] = min(sv1_a["failure_detection"], sdrift_a)

        sv1_n = nasa_val.window_scores(n["outside_fraction"], n["mean_normalized_excess"], n["post_outside_fraction"])
        sdrift_n = round(clamp(100.0 * math.exp(-ALPHA_DRIFT * n["e_drift"])), 2)
        scand_n = dict(sv1_n)
        scand_n["failure_detection"] = min(sv1_n["failure_detection"], sdrift_n)

        records.append({
            "window_id": w["window_id"],
            "channel": w["channel"],
            "spacecraft": w["spacecraft"],
            "class": w["class"],
            "anomaly_e_drift": a["e_drift"],
            "normal_e_drift": n["e_drift"],
            "anomaly_v1": aq_formula.compute_aq(sv1_a),
            "anomaly_cand": aq_formula.compute_aq(scand_a),
            "normal_v1": aq_formula.compute_aq(sv1_n),
            "normal_cand": aq_formula.compute_aq(scand_n),
        })

    ctx = [r for r in records if r["class"] == "contextual"]
    pts = [r for r in records if r["class"] == "point"]

    # Contextual detection & matched normal FAR
    ctx_v1_det = sum(1 for r in ctx if r["anomaly_v1"]["bottleneck_triggered"])
    ctx_cand_det = sum(1 for r in ctx if r["anomaly_cand"]["bottleneck_triggered"])
    ctx_v1_fa = sum(1 for r in ctx if r["normal_v1"]["bottleneck_triggered"])
    ctx_cand_fa = sum(1 for r in ctx if r["normal_cand"]["bottleneck_triggered"])

    # Point & all-105 stats
    pts_v1_det = sum(1 for r in pts if r["anomaly_v1"]["bottleneck_triggered"])
    pts_cand_det = sum(1 for r in pts if r["anomaly_cand"]["bottleneck_triggered"])
    all_v1_det = sum(1 for r in records if r["anomaly_v1"]["bottleneck_triggered"])
    all_cand_det = sum(1 for r in records if r["anomaly_cand"]["bottleneck_triggered"])
    all_v1_fa = sum(1 for r in records if r["normal_v1"]["bottleneck_triggered"])
    all_cand_fa = sum(1 for r in records if r["normal_cand"]["bottleneck_triggered"])

    # Paired bootstrap AUC on contextual (43 pos + 43 matched neg) and all (105 pos + 105 matched neg)
    def _auc_block(subset, seed):
        labels = [1] * len(subset) + [0] * len(subset)
        s_v1 = [r["anomaly_v1"]["bottleneck_adjusted_aq"] for r in subset] + [r["normal_v1"]["bottleneck_adjusted_aq"] for r in subset]
        s_cand = [r["anomaly_cand"]["bottleneck_adjusted_aq"] for r in subset] + [r["normal_cand"]["bottleneck_adjusted_aq"] for r in subset]
        res = _paired_bootstrap_delta_auc(s_cand, s_v1, labels, seed)
        return {k: v for k, v in res.items() if k != "draws_delta"}

    return {
        "label": "REPLICATION ON A KNOWN WEAKNESS (NOT FRESH — KEPT SEPARATE FROM S1)",
        "derived_table": os.path.relpath(derived_path, ROOT),
        "derived_table_sha256": _sha256_file(derived_path),
        "counts": {
            "total_windows": len(records),
            "contextual_windows": len(ctx),
            "point_windows": len(pts),
        },
        "contextual": {
            "v1_0_detection_lt35": _rate_block(ctx_v1_det, len(ctx)),
            "slowfault_detection_lt35": _rate_block(ctx_cand_det, len(ctx)),
            "v1_0_matched_normal_far_lt35": _rate_block(ctx_v1_fa, len(ctx)),
            "slowfault_matched_normal_far_lt35": _rate_block(ctx_cand_fa, len(ctx)),
            "auc_slowfault_vs_v1_0": _auc_block(ctx, SEEDS["nasa_telemanom"]),
        },
        "point": {
            "v1_0_detection_lt35": _rate_block(pts_v1_det, len(pts)),
            "slowfault_detection_lt35": _rate_block(pts_cand_det, len(pts)),
        },
        "all_105": {
            "v1_0_detection_lt35": _rate_block(all_v1_det, len(records)),
            "slowfault_detection_lt35": _rate_block(all_cand_det, len(records)),
            "v1_0_matched_normal_far_lt35": _rate_block(all_v1_fa, len(records)),
            "slowfault_matched_normal_far_lt35": _rate_block(all_cand_fa, len(records)),
            "auc_slowfault_vs_v1_0": _auc_block(records, SEEDS["nasa_telemanom"] + 10),
        },
    }


def run_all(from_raw=False, write_reports=True):
    prereg_path = os.path.join(ROOT, PREREGISTRATION_REL_PATH)
    prereg_sha = _sha256_file(prereg_path)
    if prereg_sha != PREREGISTRATION_SHA256:
        raise ValueError("Pre-registration SHA-256 mismatch: %s != %s" % (prereg_sha, PREREGISTRATION_SHA256))

    if from_raw:
        extract_ims_derived()
        extract_femto_derived()
        extract_nasa_drift_derived()

    ims_rep, ims_draws = build_bearing_report(
        "ims_bearing",
        "AQ Adjuster real-world NASA IMS bearing run-to-failure validation (v1.0 vs slow-fault drift candidate)",
        IMS_DERIVED_PATH,
        IMS_REPORT_PATH if write_reports else None,
    )
    femto_rep, femto_draws = build_bearing_report(
        "femto_bearing",
        "AQ Adjuster real-world FEMTO-ST/PRONOSTIA IEEE PHM 2012 bearing validation (v1.0 vs slow-fault drift candidate)",
        FEMTO_DERIVED_PATH,
        FEMTO_REPORT_PATH if write_reports else None,
    )
    nasa_rep = evaluate_nasa_replication(NASA_DRIFT_DERIVED_PATH)

    # Pooled fresh-data macro-average Delta_AUC
    pooled_draws = sorted((ims_draws[i] + femto_draws[i]) / 2.0 for i in range(BOOTSTRAP_RESAMPLES))
    ims_delta = ims_rep["head_to_head"]["paired_comparisons"]["slowfault_vs_v1_0"]["delta_auc"]
    femto_delta = femto_rep["head_to_head"]["paired_comparisons"]["slowfault_vs_v1_0"]["delta_auc"]
    pooled_delta = _r((ims_delta + femto_delta) / 2.0, 4)
    pooled_ci = [_r(quantile(pooled_draws, 0.025), 4), _r(quantile(pooled_draws, 0.975), 4)]

    ims_far_v1 = ims_rep["v1_0_summary"]["healthy_false_alarm_lt35"]["rate"]
    ims_far_cand = ims_rep["slowfault_candidate_summary"]["healthy_false_alarm_lt35"]["rate"]
    ims_far_diff = _r(ims_far_cand - ims_far_v1, 4)

    femto_far_v1 = femto_rep["v1_0_summary"]["healthy_false_alarm_lt35"]["rate"]
    femto_far_cand = femto_rep["slowfault_candidate_summary"]["healthy_false_alarm_lt35"]["rate"]
    femto_far_diff = _r(femto_far_cand - femto_far_v1, 4)

    s1_both_win = (
        ims_rep["head_to_head"]["paired_comparisons"]["slowfault_vs_v1_0"]["win"]
        and femto_rep["head_to_head"]["paired_comparisons"]["slowfault_vs_v1_0"]["win"]
    )
    s1_pooled_pos = pooled_ci[0] > 0.0
    s1_far_ok = (ims_far_diff <= 0.02 + 1e-12) and (femto_far_diff <= 0.02 + 1e-12)
    s1_confirmed = s1_both_win and s1_pooled_pos and s1_far_ok

    ctx_det_cand = nasa_rep["contextual"]["slowfault_detection_lt35"]["hits"]
    ctx_far_cand = nasa_rep["contextual"]["slowfault_matched_normal_far_lt35"]["rate"]
    all_far_cand = nasa_rep["all_105"]["slowfault_matched_normal_far_lt35"]["rate"]
    s2_det_ok = ctx_det_cand > 1
    s2_far_ok = (ctx_far_cand <= 0.10 + 1e-12) and (all_far_cand <= 0.10 + 1e-12)
    s2_confirmed = s2_det_ok and s2_far_ok

    confirm = {
        "report": "AQ Adjuster slow-fault drift check (candidate) — pre-registered confirmation report",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "sha256": PREREGISTRATION_SHA256,
            "verified_sha256": prereg_sha,
        },
        "v1_0_formula_untouched": {
            "weights": aq_formula.WEIGHTS,
            "bottleneck_threshold": aq_formula.BOTTLENECK_THRESHOLD,
            "bottleneck_slope": aq_formula.BOTTLENECK_SLOPE,
        },
        "fresh_datasets": {
            "ims_bearing": {
                "n_units": ims_rep["unit_summary"]["n_units"],
                "n_healthy": ims_rep["unit_summary"]["n_healthy"],
                "n_degraded": ims_rep["unit_summary"]["n_degraded"],
                "v1_0_summary": ims_rep["v1_0_summary"],
                "slowfault_candidate_summary": ims_rep["slowfault_candidate_summary"],
                "head_to_head": ims_rep["head_to_head"],
            },
            "femto_bearing": {
                "n_units": femto_rep["unit_summary"]["n_units"],
                "n_healthy": femto_rep["unit_summary"]["n_healthy"],
                "n_degraded": femto_rep["unit_summary"]["n_degraded"],
                "v1_0_summary": femto_rep["v1_0_summary"],
                "slowfault_candidate_summary": femto_rep["slowfault_candidate_summary"],
                "head_to_head": femto_rep["head_to_head"],
            },
            "pooled_macro_delta_auc": {
                "delta_auc": pooled_delta,
                "ci95": pooled_ci,
            },
        },
        "replication_known_weakness": {
            "nasa_telemanom": nasa_rep,
        },
        "verdicts": {
            "S1_fresh_bearings": {
                "verdict": "CONFIRMED" if s1_confirmed else "NOT_CONFIRMED",
                "criteria": {
                    "both_datasets_auc_win": s1_both_win,
                    "ims_delta_auc": ims_delta,
                    "femto_delta_auc": femto_delta,
                    "pooled_delta_auc": pooled_delta,
                    "pooled_delta_auc_ci95": pooled_ci,
                    "pooled_ci95_low_gt_0": s1_pooled_pos,
                    "ims_far_change": ims_far_diff,
                    "femto_far_change": femto_far_diff,
                    "far_increase_le_2pp_both": s1_far_ok,
                },
            },
            "S2_nasa_contextual_replication": {
                "verdict": "CONFIRMED" if s2_confirmed else "NOT_CONFIRMED",
                "note": "Replication on a known weakness — kept strictly separate from the S1 fresh-data verdict.",
                "criteria": {
                    "v1_0_contextual_detected": nasa_rep["contextual"]["v1_0_detection_lt35"]["hits"],
                    "slowfault_contextual_detected": ctx_det_cand,
                    "contextual_total": nasa_rep["contextual"]["slowfault_detection_lt35"]["total"],
                    "detected_gt_1_of_43": s2_det_ok,
                    "contextual_matched_normal_far": ctx_far_cand,
                    "all_105_matched_normal_far": all_far_cand,
                    "matched_normal_far_le_10pct": s2_far_ok,
                },
            },
        },
    }
    if write_reports:
        with open(CONFIRM_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(confirm, f, indent=2)
    return confirm


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster slow-fault drift check validation")
    p.add_argument("--from-raw", action="store_true", help="Re-extract derived tables from cached raw archives")
    p.add_argument("--print-summary", action="store_true", help="Print a concise summary")
    a = p.parse_args(argv)
    res = run_all(from_raw=a.from_raw, write_reports=True)
    if a.print_summary:
        print("=== S1 (Fresh Bearings) ===")
        print(json.dumps(res["verdicts"]["S1_fresh_bearings"], indent=2))
        print("=== S2 (NASA Replication — Known Weakness) ===")
        print(json.dumps(res["verdicts"]["S2_nasa_contextual_replication"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
