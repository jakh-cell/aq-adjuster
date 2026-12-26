#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
Skoltech Anomaly Benchmark (SKAB) industrial water-circulation testbed.

Copyright (c) 2026 Jackson Korakianitis - MIT License

Dataset: Katser, I. D., & Kozitsin, V. O. (2020).
"Skoltech Anomaly Benchmark (SKAB)." https://github.com/waico/SKAB
Pinned commit: b2c0d46c2971dcbfe71e26087b6d231998bb91c2
License: GPL-3.0.

Follows the exact pre-registered mapping in calibration/PREREGISTRATION_FRESH.md
(commit 317bee325f160b8c04b530a5e2284d3c0ad3b2a3).

    python3 aq_skab_validation.py --out examples/real_world_skab_validation.json
    python3 aq_skab_validation.py --extract-tar /workspace/aq-fresh-cache/skab-b2c0d46c.tar.gz

DISCLAIMER: Exploratory retrospective mapping of public data, not a safety or
certification result.

Standard library only. Python 3.9+.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DATASET_NAME = "Skoltech Anomaly Benchmark (SKAB)"
REPO_URL = "https://github.com/waico/SKAB"
REPO_COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
DATASET_URL = f"https://github.com/waico/SKAB/archive/{REPO_COMMIT}.tar.gz"
DATASET_FILE = "skab-b2c0d46c.tar.gz"
DATASET_BYTES = 5391409
DATASET_SHA256 = "94697857befc4481ddb328ad097acc8f7db688fae20870946e6eda37a2cd52b1"
DATASET_LICENSE = "GPL-3.0"
DATASET_CITATION = (
    "Katser, I. D., & Kozitsin, V. O. (2020). Skoltech Anomaly Benchmark (SKAB). "
    "Kaggle / GitHub (waico/SKAB). https://doi.org/10.34740/KAGGLE/DSV/1693952"
)
PREREG_COMMIT = "317bee325f160b8c04b530a5e2284d3c0ad3b2a3"

DEFAULT_DERIVED = os.path.join(ROOT, "examples", "skab_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_skab_validation.json")

SENSORS = (
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
)
HYDRAULIC_IDX = (3, 7)  # Pressure, Volume Flow RateRMS
ENVELOPE_FLOOR = 1e-4
EXP_ALPHA = 0.50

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
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return {"k": 0, "n": 0, "rate_pct": None, "ci95_low_pct": None, "ci95_high_pct": None}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return {
        "k": int(k),
        "n": int(n),
        "rate_pct": round(100.0 * p, 2),
        "ci95_low_pct": round(100.0 * max(0.0, centre - half), 2),
        "ci95_high_pct": round(100.0 * min(1.0, centre + half), 2),
    }


def _exceedance(val, lo, hi, w):
    if val < lo:
        return (lo - val) / w
    if val > hi:
        return (val - hi) / w
    return 0.0


def _read_csv_from_tar(tf, member_name):
    f = tf.extractfile(member_name)
    text = io.TextIOWrapper(f, encoding="utf-8")
    return list(csv.DictReader(text, delimiter=";"))


def _summarize_segment(rows, env):
    n = len(rows)
    n_sensors = len(SENSORS)
    ex_per_sensor = [[] for _ in range(n_sensors)]
    raw_per_sensor = [[] for _ in range(n_sensors)]
    for row in rows:
        for k, col in enumerate(SENSORS):
            val = float(row[col])
            raw_per_sensor[k].append(val)
            ex_per_sensor[k].append(_exceedance(val, *env[k]))

    p95_list = [_quantile(sorted(ex_per_sensor[k]), 0.95) for k in range(n_sensors)]
    e_contain = max(p95_list)

    tail_start = max(0, n - max(1, int(math.ceil(0.20 * n))))
    tail_means = [
        math.fsum(ex_per_sensor[k][tail_start:]) / (n - tail_start)
        for k in range(n_sensors)
    ]
    e_rec = math.fsum(tail_means) / n_sensors

    n_in_bounds = 0
    for k in range(n_sensors):
        med = _quantile(sorted(raw_per_sensor[k]), 0.50)
        if env[k][0] <= med <= env[k][1]:
            n_in_bounds += 1

    hyd_means = [
        math.fsum(ex_per_sensor[k]) / n for k in HYDRAULIC_IDX
    ]
    e_hyd = math.fsum(hyd_means) / len(HYDRAULIC_IDX)

    return {
        "n_rows": n,
        "e_contain": _r(e_contain, 6),
        "e_rec": _r(e_rec, 6),
        "n_sensors_in_bounds": int(n_in_bounds),
        "e_hyd": _r(e_hyd, 6),
    }


def extract_derived_from_tar(tar_path, out_path=DEFAULT_DERIVED):
    actual_bytes = os.path.getsize(tar_path)
    actual_sha = _sha256_file(tar_path)
    if actual_bytes != DATASET_BYTES or actual_sha != DATASET_SHA256:
        raise ValueError(
            f"Archive mismatch: bytes={actual_bytes} (expected {DATASET_BYTES}), "
            f"sha256={actual_sha} (expected {DATASET_SHA256})"
        )

    prefix = f"SKAB-{REPO_COMMIT}/data/"
    with tarfile.open(tar_path, "r:gz") as tf:
        af_rows = _read_csv_from_tar(tf, prefix + "anomaly-free/anomaly-free.csv")
        env = []
        for col in SENSORS:
            vals = sorted(float(r[col]) for r in af_rows)
            lo = _quantile(vals, 0.01)
            hi = _quantile(vals, 0.99)
            w = max((hi - lo) / 2.0, ENVELOPE_FLOOR)
            env.append([_r(lo, 6), _r(hi, 6), _r(w, 6)])

        members = sorted(
            m.name for m in tf.getmembers()
            if m.isfile() and m.name.startswith(prefix) and m.name.endswith(".csv")
            and "/anomaly-free/" not in m.name
        )

        units = []
        for mname in members:
            rel = mname[len(prefix):]
            group, fname = rel.split("/", 1)
            stem = fname[:-4]
            rows = _read_csv_from_tar(tf, mname)
            first_anom = next(i for i, r in enumerate(rows) if float(r["anomaly"]) == 1.0)
            pre_rows = rows[:first_anom]
            fault_rows = [r for r in rows if float(r["anomaly"]) == 1.0]

            s_pre = _summarize_segment(pre_rows, env)
            s_pre.update({
                "id": f"{group}_{stem}_healthy",
                "group": group,
                "experiment": f"{group}/{fname}",
                "label": 0,
            })
            units.append(s_pre)

            s_flt = _summarize_segment(fault_rows, env)
            s_flt.update({
                "id": f"{group}_{stem}_fault",
                "group": group,
                "experiment": f"{group}/{fname}",
                "label": 1,
            })
            units.append(s_flt)

    payload = {
        "dataset": DATASET_NAME,
        "source": {
            "repo_url": REPO_URL,
            "commit": REPO_COMMIT,
            "url": DATASET_URL,
            "file": DATASET_FILE,
            "bytes": DATASET_BYTES,
            "sha256": DATASET_SHA256,
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "preregistration_commit": PREREG_COMMIT,
        },
        "baseline_anomaly_free_rows": len(af_rows),
        "evaluated_count": len(units),
        "units": units,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def score_unit(u):
    dims = {
        "failure_detection": 50.0,
        "containment": 100.0 * math.exp(-EXP_ALPHA * u["e_contain"]),
        "recovery": 100.0 * math.exp(-EXP_ALPHA * u["e_rec"]),
        "diversity_independence": 100.0 * (u["n_sensors_in_bounds"] / 8.0),
        "collective_learning": 50.0,
        "useful_function": 100.0 * math.exp(-EXP_ALPHA * u["e_hyd"]),
    }
    res = aq_formula.compute_aq(dims)
    lin = aq_formula.linear_aq(dims)
    min_dim = min(dims.values())
    adj = aq_formula.bottleneck_adjusted_aq(lin, min_dim)
    return {
        "id": u["id"],
        "group": u["group"],
        "experiment": u["experiment"],
        "n_rows": int(u["n_rows"]),
        "label": int(u["label"]),
        "scores": {k: _r(v, 4) for k, v in dims.items()},
        "linear_aq": _r(lin, 4),
        "adjusted_aq": _r(adj, 4),
        "bottleneck_triggered": bool(res["bottleneck_triggered"]),
        "weakest_dimension": res["weakest_dimension"],
        "weakest_score": _r(min_dim, 4),
        "band": res["band"],
        "hidden_risk_caught": bool(lin >= 70.0 and res["bottleneck_triggered"]),
    }


def run_validation(derived_path=DEFAULT_DERIVED, out_path=None):
    with open(derived_path, "r", encoding="utf-8") as f:
        derived = json.load(f)
    derived_sha = _sha256_file(derived_path)

    scored = [score_unit(u) for u in derived["units"]]
    faulty = [s for s in scored if s["label"] == 1]
    healthy = [s for s in scored if s["label"] == 0]

    faulty_flagged = sum(1 for s in faulty if s["bottleneck_triggered"])
    healthy_flagged = sum(1 for s in healthy if s["bottleneck_triggered"])
    hidden_all = sum(1 for s in scored if s["hidden_risk_caught"])
    hidden_faulty = sum(1 for s in faulty if s["hidden_risk_caught"])

    lin_h = math.fsum(s["linear_aq"] for s in healthy) / len(healthy)
    lin_f = math.fsum(s["linear_aq"] for s in faulty) / len(faulty)
    adj_h = math.fsum(s["adjusted_aq"] for s in healthy) / len(healthy)
    adj_f = math.fsum(s["adjusted_aq"] for s in faulty) / len(faulty)

    weak_counts = {}
    for s in scored:
        if s["bottleneck_triggered"]:
            w = s["weakest_dimension"]
            weak_counts[w] = weak_counts.get(w, 0) + 1

    report = {
        "schema_version": "1.0.0",
        "disclaimer": DISCLAIMER,
        "dataset": DATASET_NAME,
        "slug": "skab",
        "diversity_is_setup": False,
        "source": derived["source"],
        "derived_table": {
            "path": os.path.relpath(derived_path, ROOT),
            "sha256": derived_sha,
        },
        "counts": {
            "baseline_anomaly_free_rows": derived["baseline_anomaly_free_rows"],
            "evaluated_total": len(scored),
            "faulty": len(faulty),
            "healthy": len(healthy),
        },
        "summary": {
            "faulty_detection": _wilson(faulty_flagged, len(faulty)),
            "healthy_false_alarm": _wilson(healthy_flagged, len(healthy)),
            "hidden_risk_caught_total": hidden_all,
            "hidden_risk_caught_faulty": hidden_faulty,
            "mean_linear_healthy": _r(lin_h, 2),
            "mean_linear_faulty": _r(lin_f, 2),
            "linear_gap": _r(lin_h - lin_f, 2),
            "mean_adjusted_healthy": _r(adj_h, 2),
            "mean_adjusted_faulty": _r(adj_f, 2),
            "adjusted_gap": _r(adj_h - adj_f, 2),
            "triggered_by_dimension": weak_counts,
        },
        "units": scored,
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description="AQ Adjuster validation on SKAB")
    ap.add_argument("--extract-tar", help="Path to skab-b2c0d46c.tar.gz to regenerate derived table")
    ap.add_argument("--derived", default=DEFAULT_DERIVED, help="Path to derived JSON")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Path to output report JSON")
    args = ap.parse_args()
    if args.extract_tar:
        extract_derived_from_tar(args.extract_tar, args.derived)
    rep = run_validation(args.derived, args.out)
    s = rep["summary"]
    print(
        f"SKAB ({rep['counts']['evaluated_total']} segments: "
        f"{rep['counts']['faulty']} faulty, {rep['counts']['healthy']} healthy): "
        f"det={s['faulty_detection']['k']}/{s['faulty_detection']['n']} ({s['faulty_detection']['rate_pct']}%), "
        f"fa={s['healthy_false_alarm']['k']}/{s['healthy_false_alarm']['n']} ({s['healthy_false_alarm']['rate_pct']}%), "
        f"gap lin={s['linear_gap']} -> adj={s['adjusted_gap']}"
    )


if __name__ == "__main__":
    main()
