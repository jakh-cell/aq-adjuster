#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
UCI Robot Execution Failures dataset (LP1-LP5, 6-axis wrist force/torque).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Dataset: Seabra Lopes, L. & Camarinha-Matos, L. M. (1998/1999).
"Robot Execution Failures." UCI Machine Learning Repository (ID 138).
Download: https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip
License: CC BY 4.0.

Follows the exact pre-registered mapping in calibration/PREREGISTRATION_FRESH.md
(commit 317bee325f160b8c04b530a5e2284d3c0ad3b2a3).

The raw zip archive is NOT committed. A compact derived per-execution table
(examples/uci_robot_derived.json) is committed so scoring and offline CI tests
run with Python's standard library only and zero network access.

    python3 aq_uci_robot_validation.py --out examples/real_world_uci_robot_validation.json
    python3 aq_uci_robot_validation.py --extract-zip /workspace/aq-fresh-cache/robot_execution_failures.zip

DISCLAIMER: Exploratory retrospective mapping of public data, not a safety or
certification result.

Standard library only. Python 3.9+.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DATASET_NAME = "UCI Robot Execution Failures (LP1-LP5)"
DATASET_URL = "https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip"
DATASET_FILE = "robot_execution_failures.zip"
DATASET_BYTES = 59365
DATASET_SHA256 = "cdfbe0b260f4a21c5249fe0da4b1baf4041959663a9182253885ee1f41a4568e"
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Seabra Lopes, L., & Camarinha-Matos, L. M. (1999). Robot Execution Failures. "
    "UCI Machine Learning Repository (Dataset ID 138). https://doi.org/10.24432/C5F88K"
)
PREREG_COMMIT = "317bee325f160b8c04b530a5e2284d3c0ad3b2a3"

DEFAULT_DERIVED = os.path.join(ROOT, "examples", "uci_robot_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_uci_robot_validation.json")

TASKS = ("lp1", "lp2", "lp3", "lp4", "lp5")
AXES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
HEALTHY_LABELS = {"normal", "ok"}
ENVELOPE_FLOOR = 1.0
EXP_ALPHA = 0.70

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


def _rms(vals):
    return math.sqrt(math.fsum(v * v for v in vals) / len(vals))


def _fit_envelope(matrix_rows):
    """Fit per-axis [P1, P99] and half-width w_k = max((U-L)/2, floor)."""
    env = []
    for k in range(6):
        col = sorted(row[k] for row in matrix_rows)
        lo = _quantile(col, 0.01)
        hi = _quantile(col, 0.99)
        w = max((hi - lo) / 2.0, ENVELOPE_FLOOR)
        env.append([_r(lo, 6), _r(hi, 6), _r(w, 6)])
    return env


def _exceedance(val, lo, hi, w):
    if val < lo:
        return (lo - val) / w
    if val > hi:
        return (val - hi) / w
    return 0.0


def extract_derived_from_zip(zip_path, out_path=DEFAULT_DERIVED):
    actual_bytes = os.path.getsize(zip_path)
    actual_sha = _sha256_file(zip_path)
    if actual_bytes != DATASET_BYTES or actual_sha != DATASET_SHA256:
        raise ValueError(
            f"Archive mismatch: bytes={actual_bytes} (expected {DATASET_BYTES}), "
            f"sha256={actual_sha} (expected {DATASET_SHA256})"
        )

    evaluated = []
    cal_counts = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for task in TASKS:
            raw = zf.read(f"{task}.data").decode("utf-8", errors="replace").strip()
            blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
            parsed = []
            for idx, blk in enumerate(blocks):
                lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
                lbl = lines[0]
                steps = [[float(x) for x in ln.split()] for ln in lines[1:]]
                if len(steps) != 15 or any(len(s) != 6 for s in steps):
                    raise ValueError(f"Unexpected shape in {task} block {idx}")
                full_rms = [_rms([steps[t][k] for t in range(15)]) for k in range(6)]
                end_rms = [_rms([steps[t][k] for t in range(12, 15)]) for k in range(6)]
                diff_rms = [_rms([steps[t + 1][k] - steps[t][k] for t in range(14)]) for k in range(6)]
                parsed.append({
                    "id": f"{task}_{idx:03d}",
                    "task": task,
                    "raw_label": lbl,
                    "is_faulty": 0 if lbl in HEALTHY_LABELS else 1,
                    "full_rms": full_rms,
                    "end_rms": end_rms,
                    "diff_rms": diff_rms,
                })

            healthy_list = [p for p in parsed if p["is_faulty"] == 0]
            n_cal = len(healthy_list) // 2
            cal_ids = {p["id"] for p in healthy_list[:n_cal]}
            cal_set = [p for p in parsed if p["id"] in cal_ids]
            cal_counts[task] = n_cal

            env_full = _fit_envelope([p["full_rms"] for p in cal_set])
            env_end = _fit_envelope([p["end_rms"] for p in cal_set])
            env_diff = _fit_envelope([p["diff_rms"] for p in cal_set])

            for p in parsed:
                if p["id"] in cal_ids:
                    continue
                ex_full = [_exceedance(p["full_rms"][k], *env_full[k]) for k in range(6)]
                ex_end = [_exceedance(p["end_rms"][k], *env_end[k]) for k in range(6)]
                ex_diff = [_exceedance(p["diff_rms"][k], *env_diff[k]) for k in range(6)]
                e_contain = max(ex_full)
                e_rec = max(ex_end)
                n_axes_ex = sum(1 for e in ex_full if e > 1.0)
                e_func = math.fsum(ex_diff) / 6.0
                evaluated.append({
                    "id": p["id"],
                    "task": p["task"],
                    "raw_label": p["raw_label"],
                    "label": p["is_faulty"],
                    "e_contain": _r(e_contain, 6),
                    "e_rec": _r(e_rec, 6),
                    "n_axes_exceeding_1w": int(n_axes_ex),
                    "e_func": _r(e_func, 6),
                })

    payload = {
        "dataset": DATASET_NAME,
        "source": {
            "url": DATASET_URL,
            "file": DATASET_FILE,
            "bytes": DATASET_BYTES,
            "sha256": DATASET_SHA256,
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "preregistration_commit": PREREG_COMMIT,
        },
        "calibration_normal_counts": cal_counts,
        "calibration_normal_total": sum(cal_counts.values()),
        "evaluated_count": len(evaluated),
        "units": evaluated,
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
        "diversity_independence": 100.0 * (1.0 - u["n_axes_exceeding_1w"] / 6.0),
        "collective_learning": 50.0,
        "useful_function": 100.0 * math.exp(-EXP_ALPHA * u["e_func"]),
    }
    res = aq_formula.compute_aq(dims)
    lin = aq_formula.linear_aq(dims)
    min_dim = min(dims.values())
    adj = aq_formula.bottleneck_adjusted_aq(lin, min_dim)
    return {
        "id": u["id"],
        "task": u["task"],
        "raw_label": u["raw_label"],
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
        "slug": "uci_robot",
        "diversity_is_setup": False,
        "source": derived["source"],
        "derived_table": {
            "path": os.path.relpath(derived_path, ROOT),
            "sha256": derived_sha,
        },
        "counts": {
            "calibration_normal_excluded": derived["calibration_normal_total"],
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
    ap = argparse.ArgumentParser(description="AQ Adjuster validation on UCI Robot Execution Failures")
    ap.add_argument("--extract-zip", help="Path to robot_execution_failures.zip to regenerate derived table")
    ap.add_argument("--derived", default=DEFAULT_DERIVED, help="Path to derived JSON")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Path to output report JSON")
    args = ap.parse_args()
    if args.extract_zip:
        extract_derived_from_zip(args.extract_zip, args.derived)
    rep = run_validation(args.derived, args.out)
    s = rep["summary"]
    print(
        f"UCI Robot ({rep['counts']['evaluated_total']} units: "
        f"{rep['counts']['faulty']} faulty, {rep['counts']['healthy']} healthy): "
        f"det={s['faulty_detection']['k']}/{s['faulty_detection']['n']} ({s['faulty_detection']['rate_pct']}%), "
        f"fa={s['healthy_false_alarm']['k']}/{s['healthy_false_alarm']['n']} ({s['healthy_false_alarm']['rate_pct']}%), "
        f"gap lin={s['linear_gap']} -> adj={s['adjusted_gap']}"
    )


if __name__ == "__main__":
    main()
