#!/usr/bin/env python3
"""
AQ Adjuster slow-fault drift check (candidate) — Round 4 pre-registered fresh
confirmation on the UCR Time Series Anomaly Archive (KDD Cup 2021; Wu & Keogh 2021).

Copyright (c) 2026-2027 Jackson Korakianitis - MIT License

Strictly implements calibration/PREREGISTRATION_ROUND4_SLOWFAULT.md
(commit 8145885505f7857dabd76680701830b5e65c9ad9,
 SHA-256 3ca039cf0079a3e3f567d175e3e1f8c0e7348bb7028503a1202be571735538f6).

Reuses raw_drift_stat and fit_drift_baseline_nasa UNCHANGED from
aq_slowfault_validation.py. AQ v1.0 in aq_formula.py is NOT modified.
Standard library only, math.fsum, deterministic across Python 3.10-3.12.

Usage:
    python3 aq_round4_slowfault_validation.py --from-raw --print-summary
    python3 aq_round4_slowfault_validation.py --print-summary
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402
import aq_head_to_head as h2h  # noqa: E402
import aq_slowfault_validation as sf  # noqa: E402

__version__ = "1.0.0-slowfault-candidate-round4-ucr"
COPYRIGHT = "Copyright (c) 2026-2027 Jackson Korakianitis - MIT License"

PREREGISTRATION_REL_PATH = os.path.join("calibration", "PREREGISTRATION_ROUND4_SLOWFAULT.md")
PREREGISTRATION_COMMIT = "8145885505f7857dabd76680701830b5e65c9ad9"
PREREGISTRATION_SHA256 = "3ca039cf0079a3e3f567d175e3e1f8c0e7348bb7028503a1202be571735538f6"

DATASET_URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"
DATASET_ZIP_NAME = "UCR_TimeSeriesAnomalyDatasets2021.zip"
DATASET_ZIP_BYTES = 184066400
DATASET_ZIP_SHA256 = "ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4"

CACHE_DIR = os.path.expanduser("~/.cache/aq-adjuster/ucr_anomaly")
DEFAULT_DERIVED = os.path.join(ROOT, "examples", "round4_slowfault_ucr_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_round4_slowfault_validation.json")

MIN_WINDOW_LEN = 20
BUFFER_CAP = 50
ENVELOPE_FLOOR = 1e-6
ALPHA_ENV = 0.50
ALPHA_DRIFT = sf.ALPHA_DRIFT
TAU_FLOOR = sf.TAU_FLOOR
NOT_OBSERVABLE_DEFAULT = 50.0
IN_RANGE_OUTSIDE_THRESH = 0.05
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20270102

FILENAME_RE = re.compile(r"^(\d+)_UCR_Anomaly_(.+)_(\d+)_(\d+)_(\d+)\.txt$")

DISCLAIMER = (
    "Exploratory retrospective mapping of public data, not a safety or "
    "certification result. AQ v1.0 in aq_formula.py remains unchanged as the "
    "published formula; the slow-fault drift check is a candidate input."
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


def _select_windows(n_total, train_end, anom_start_1b, anom_end_1b):
    """Exact pre-registered anomaly and matched-normal window bounds (0-based half-open)."""
    a0 = max(train_end, anom_start_1b - 1)
    a1 = min(n_total, anom_end_1b)
    if a1 <= a0:
        a1 = min(n_total, a0 + 1)
    anom_len = a1 - a0
    if anom_len < MIN_WINDOW_LEN:
        mid = (a0 + a1) // 2
        half_l = MIN_WINDOW_LEN // 2
        a0 = max(train_end, mid - half_l)
        a1 = a0 + MIN_WINDOW_LEN
        if a1 > n_total:
            a1 = n_total
            a0 = max(train_end, a1 - MIN_WINDOW_LEN)
    win_len = a1 - a0

    buf = min(win_len, BUFFER_CAP)
    left_lo, left_hi = train_end, max(train_end, a0 - buf)
    right_lo, right_hi = min(n_total, a1 + buf), n_total
    left_len = left_hi - left_lo
    right_len = right_hi - right_lo

    if max(left_len, right_len) < win_len:
        left_lo, left_hi = train_end, a0
        right_lo, right_hi = a1, n_total
        left_len = left_hi - left_lo
        right_len = right_hi - right_lo

    if left_len >= right_len:
        region_lo, region_hi = left_lo, left_hi
    else:
        region_lo, region_hi = right_lo, right_hi

    n0 = region_lo + (region_hi - region_lo - win_len) // 2
    n1 = n0 + win_len
    return (a0, a1), (n0, n1), win_len


def _process_one_ucr_member(args):
    zip_path, member_name = args
    base = member_name.split("/")[-1]
    m = FILENAME_RE.match(base)
    if not m:
        raise ValueError("Unexpected UCR filename: " + base)
    idx_str, series_name = m.group(1), m.group(2)
    train_end, anom_start, anom_end = int(m.group(3)), int(m.group(4)), int(m.group(5))

    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_text = zf.read(member_name).decode("ascii", "replace")
    vals = [float(tok) for tok in raw_text.split()]
    n_total = len(vals)
    train = vals[:train_end]

    lo = sf.quantile(train, 0.01)
    hi = sf.quantile(train, 0.99)
    hw = max((hi - lo) / 2.0, ENVELOPE_FLOOR)

    (a0, a1), (n0, n1), win_len = _select_windows(n_total, train_end, anom_start, anom_end)
    mu, sigma, tau = sf.fit_drift_baseline_nasa(train, win_len)

    def _summarize(seg, label, kind, s0, s1):
        n = len(seg)
        outside_cnt = 0
        excs = []
        for x in seg:
            d = max(0.0, lo - x, x - hi)
            if d > 0.0:
                outside_cnt += 1
            excs.append(d / hw)
        e_contain = sf.quantile(excs, 0.95)
        last_n = max(1, n // 5)
        e_rec = sf.mean(excs[-last_n:])
        e_func = sf.mean(excs)
        z_seq = [(x - mu) / sigma for x in seg]
        d_raw = sf.raw_drift_stat(z_seq)
        e_drift = max(0.0, (d_raw - tau) / max(tau, TAU_FLOOR))
        return {
            "id": "ucr_%s_%s" % (idx_str, kind),
            "series_idx": idx_str,
            "series_name": series_name,
            "kind": kind,
            "label": label,
            "start": s0,
            "end": s1,
            "window_len": n,
            "raw_anom_len": anom_end - anom_start + 1,
            "outside_fraction": _r6(outside_cnt / n),
            "e_contain": _r6(e_contain),
            "e_rec": _r6(e_rec),
            "e_func": _r6(e_func),
            "d_raw": _r6(d_raw),
            "e_drift": _r6(e_drift),
        }

    return {
        "series_idx": idx_str,
        "series_name": series_name,
        "n_total": n_total,
        "train_end": train_end,
        "anom_start_1b": anom_start,
        "anom_end_1b": anom_end,
        "window_len": win_len,
        "envelope": {"p01": _r6(lo), "p99": _r6(hi), "half_width": _r6(hw)},
        "drift_baseline": {"mu": _r6(mu), "sigma": _r6(sigma), "tau": _r6(tau)},
        "anomaly_window": _summarize(vals[a0:a1], 1, "anomaly", a0, a1),
        "normal_window": _summarize(vals[n0:n1], 0, "normal", n0, n1),
    }


def extract_derived(cache_dir=CACHE_DIR, out_path=DEFAULT_DERIVED):
    zip_path = os.path.join(cache_dir, DATASET_ZIP_NAME)
    if not os.path.isfile(zip_path):
        raise FileNotFoundError("Missing UCR archive at " + zip_path)
    if os.path.getsize(zip_path) != DATASET_ZIP_BYTES or _sha256_file(zip_path) != DATASET_ZIP_SHA256:
        raise ValueError("UCR archive size/hash mismatch")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(
            n for n in zf.namelist()
            if "UCR_Anomaly_FullData/" in n and n.endswith(".txt")
        )
    if len(members) != 250:
        raise ValueError("Expected 250 UCR_Anomaly_FullData files, found %d" % len(members))

    tasks = [(zip_path, m) for m in members]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        series_list = list(pool.map(_process_one_ucr_member, tasks, chunksize=8))

    derived = {
        "description": (
            "Compact derived table from UCR Time Series Anomaly Archive (KDD Cup 2021; "
            "all 250 UCR_Anomaly_FullData series, 500 paired windows). No raw series redistributed."
        ),
        "source": {
            "url": DATASET_URL,
            "archive_name": DATASET_ZIP_NAME,
            "archive_bytes": DATASET_ZIP_BYTES,
            "archive_sha256": DATASET_ZIP_SHA256,
            "series_count": len(series_list),
            "window_count": len(series_list) * 2,
            "license": "Public academic benchmark (UC Riverside / KDD Cup 2021)",
            "citation": (
                "Wu, R., & Keogh, E. J. (2021). Current Time Series Anomaly Detection "
                "Benchmarks are Flawed and are Creating the Illusion of Progress. "
                "IEEE Transactions on Knowledge and Data Engineering, 35(3), 2421-2429."
            ),
        },
        "series": series_list,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(derived, f, indent=2)
    return derived


def score_window(w):
    s_det_v1 = round(max(0.0, min(100.0, 100.0 * (1.0 - w["outside_fraction"]))), 2)
    s_drift = max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_DRIFT * w["e_drift"])))
    s_det_cand = round(min(s_det_v1, s_drift), 2)
    s_con = round(max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_ENV * w["e_contain"]))), 2)
    s_rec = round(max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_ENV * w["e_rec"]))), 2)
    s_div = NOT_OBSERVABLE_DEFAULT
    s_col = NOT_OBSERVABLE_DEFAULT
    s_fun = round(max(0.0, min(100.0, 100.0 * math.exp(-ALPHA_ENV * w["e_func"]))), 2)

    dims_v1 = {
        "failure_detection": s_det_v1,
        "containment": s_con,
        "recovery": s_rec,
        "diversity_independence": s_div,
        "collective_learning": s_col,
        "useful_function": s_fun,
    }
    dims_cand = dict(dims_v1)
    dims_cand["failure_detection"] = s_det_cand

    r_v1 = aq_formula.compute_aq(dims_v1)
    r_cand = aq_formula.compute_aq(dims_cand)
    return {
        "id": w["id"],
        "series_idx": w["series_idx"],
        "series_name": w["series_name"],
        "label": w["label"],
        "outside_fraction": w["outside_fraction"],
        "v1_linear": r_v1["linear_aq"],
        "v1_adjusted": r_v1["bottleneck_adjusted_aq"],
        "v1_triggered": r_v1["bottleneck_triggered"],
        "v1_alert": r_v1["bottleneck_alert"],
        "cand_linear": r_cand["linear_aq"],
        "cand_adjusted": r_cand["bottleneck_adjusted_aq"],
        "cand_triggered": r_cand["bottleneck_triggered"],
        "cand_alert": r_cand["bottleneck_alert"],
        "lowest_skill_v1": min(dims_v1[d] for d in DIM_ORDER),
        "lowest_skill_cand": min(dims_cand[d] for d in DIM_ORDER),
    }


def _paired_bootstrap(scores_v1, scores_cand, labels, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    rng = random.Random(seed)
    boot_labels = [1] * n_pos + [0] * n_neg
    aucs_v1, aucs_cand, deltas = [], [], []
    for _ in range(n_boot):
        idx = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)] + [
            neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)
        ]
        a1 = h2h.roc_auc_lower_riskier([scores_v1[i] for i in idx], boot_labels)
        ac = h2h.roc_auc_lower_riskier([scores_cand[i] for i in idx], boot_labels)
        aucs_v1.append(a1)
        aucs_cand.append(ac)
        deltas.append(ac - a1)
    auc1 = h2h.roc_auc_lower_riskier(scores_v1, labels)
    aucc = h2h.roc_auc_lower_riskier(scores_cand, labels)
    return {
        "auc_v1": _r(auc1, 4),
        "auc_v1_ci95": [_r(sf.quantile(aucs_v1, 0.025), 4), _r(sf.quantile(aucs_v1, 0.975), 4)],
        "auc_cand": _r(aucc, 4),
        "auc_cand_ci95": [_r(sf.quantile(aucs_cand, 0.025), 4), _r(sf.quantile(aucs_cand, 0.975), 4)],
        "delta_cand_minus_v1": _r(aucc - auc1, 4),
        "delta_ci95": [_r(sf.quantile(deltas, 0.025), 4), _r(sf.quantile(deltas, 0.975), 4)],
    }


def _single_auc(scores, labels, n_boot=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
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
        "ci95": [_r(sf.quantile(aucs, 0.025), 4), _r(sf.quantile(aucs, 0.975), 4)],
    }


def _eval_subset(scored_windows, seed=BOOTSTRAP_SEED):
    labels = [s["label"] for s in scored_windows]
    anom = [s for s in scored_windows if s["label"] == 1]
    norm = [s for s in scored_windows if s["label"] == 0]
    v1_det = h2h.wilson(sum(1 for s in anom if s["v1_triggered"]), len(anom))
    v1_fa = h2h.wilson(sum(1 for s in norm if s["v1_triggered"]), len(norm))
    cand_det = h2h.wilson(sum(1 for s in anom if s["cand_triggered"]), len(anom))
    cand_fa = h2h.wilson(sum(1 for s in norm if s["cand_triggered"]), len(norm))
    paired = _paired_bootstrap(
        [s["v1_adjusted"] for s in scored_windows],
        [s["cand_adjusted"] for s in scored_windows],
        labels,
        seed=seed,
    )
    def _gap(key):
        nm = math.fsum(s[key] for s in norm) / len(norm)
        am = math.fsum(s[key] for s in anom) / len(anom)
        return {"normal_mean": _r(nm, 2), "anomaly_mean": _r(am, 2), "gap": _r(nm - am, 2)}

    trig_cand = {}
    for s in anom:
        if s["cand_triggered"]:
            k = s["cand_alert"]
            trig_cand[k] = trig_cand.get(k, 0) + 1

    return {
        "n_anomalies": len(anom),
        "n_matched_normal": len(norm),
        "aq_v1_0": {"anomaly_detection": v1_det, "normal_false_alarm": v1_fa},
        "slowfault_drift_adjusted": {
            "anomaly_detection": cand_det,
            "normal_false_alarm": cand_fa,
            "anomaly_trigger_dimensions": trig_cand,
        },
        "paired_auc": paired,
        "score_gaps_normal_minus_anomaly": {
            "v1_linear": _gap("v1_linear"),
            "aq_v1_0": _gap("v1_adjusted"),
            "slowfault_drift_adjusted": _gap("cand_adjusted"),
        },
        "head_to_head_roc_auc": {
            "aq_v1_0": _single_auc([s["v1_adjusted"] for s in scored_windows], labels, seed=seed),
            "slowfault_drift_adjusted": _single_auc([s["cand_adjusted"] for s in scored_windows], labels, seed=seed),
            "plain_average_v1": _single_auc([s["v1_linear"] for s in scored_windows], labels, seed=seed),
            "lowest_skill_v1": _single_auc([s["lowest_skill_v1"] for s in scored_windows], labels, seed=seed),
            "lowest_skill_cand": _single_auc([s["lowest_skill_cand"] for s in scored_windows], labels, seed=seed),
        },
    }


def build_report(loaded_from=DEFAULT_DERIVED, out_path=DEFAULT_OUT):
    with open(loaded_from, "r", encoding="utf-8") as f:
        derived = json.load(f)

    all_scored = []
    in_range_scored = []
    out_range_scored = []
    for s in derived["series"]:
        sa = score_window(s["anomaly_window"])
        sn = score_window(s["normal_window"])
        all_scored.append(sa)
        all_scored.append(sn)
        if s["anomaly_window"]["outside_fraction"] < IN_RANGE_OUTSIDE_THRESH:
            in_range_scored.append(sa)
            in_range_scored.append(sn)
        else:
            out_range_scored.append(sa)
            out_range_scored.append(sn)

    full = _eval_subset(all_scored, seed=BOOTSTRAP_SEED)
    in_range = _eval_subset(in_range_scored, seed=BOOTSTRAP_SEED + 1) if in_range_scored else None
    out_range = _eval_subset(out_range_scored, seed=BOOTSTRAP_SEED + 2) if out_range_scored else None

    det_v1 = full["aq_v1_0"]["anomaly_detection"]["k"]
    det_cand = full["slowfault_drift_adjusted"]["anomaly_detection"]["k"]
    fa_cand_rate = full["slowfault_drift_adjusted"]["normal_false_alarm"]["k"] / full["n_matched_normal"]
    delta_ci_low = full["paired_auc"]["delta_ci95"][0]

    c1 = det_cand > det_v1
    c2 = fa_cand_rate <= 0.10 + 1e-12
    c3 = delta_ci_low > 0.0
    outcome = "CONFIRMED" if (c1 and c2 and c3) else "NOT_CONFIRMED"

    report = {
        "schema_version": "1.0",
        "version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "preregistration": {
            "path": PREREGISTRATION_REL_PATH,
            "commit": PREREGISTRATION_COMMIT,
            "sha256": PREREGISTRATION_SHA256,
        },
        "source": derived["source"],
        "verdict": {
            "outcome": outcome,
            "criteria": {
                "detection_improved_over_v1": c1,
                "v1_detected": det_v1,
                "cand_detected": det_cand,
                "matched_normal_far_le_10pct": c2,
                "cand_matched_normal_far_pct": full["slowfault_drift_adjusted"]["normal_false_alarm"]["rate_pct"],
                "delta_auc_ci95_low_gt_0": c3,
                "delta_auc": full["paired_auc"]["delta_cand_minus_v1"],
                "delta_auc_ci95": full["paired_auc"]["delta_ci95"],
            },
        },
        "full_benchmark_500_windows": full,
        "secondary_in_range_anomalies_outside_lt_5pct": in_range,
        "secondary_out_of_range_anomalies_outside_ge_5pct": out_range,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Round 4 slow-fault drift confirmation on UCR Anomaly Archive")
    p.add_argument("--from-raw", action="store_true")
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
        f = rep["full_benchmark_500_windows"]
        ir = rep["secondary_in_range_anomalies_outside_lt_5pct"]
        print("ROUND 4 TEST 2 (UCR ANOMALY 250 SERIES / 500 WINDOWS) VERDICT:", v["outcome"])
        print("  v1.0 det:", f["aq_v1_0"]["anomaly_detection"], "FA:", f["aq_v1_0"]["normal_false_alarm"])
        print("  cand det:", f["slowfault_drift_adjusted"]["anomaly_detection"], "FA:", f["slowfault_drift_adjusted"]["normal_false_alarm"])
        print("  Paired AUC:", f["paired_auc"])
        print("  H2H AUC:", f["head_to_head_roc_auc"])
        print("  Score gaps:", f["score_gaps_normal_minus_anomaly"])
        if ir:
            print("  IN-RANGE SUBSET (n_anom=%d):" % ir["n_anomalies"])
            print("    v1.0 det:", ir["aq_v1_0"]["anomaly_detection"], "FA:", ir["aq_v1_0"]["normal_false_alarm"])
            print("    cand det:", ir["slowfault_drift_adjusted"]["anomaly_detection"], "FA:", ir["slowfault_drift_adjusted"]["normal_false_alarm"])
            print("    Paired AUC:", ir["paired_auc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
