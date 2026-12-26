#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
NASA C-MAPSS Turbofan Engine Degradation dataset (FD001-FD004).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Dataset: Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008).
"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation."
PHM 2008 / NASA Prognostics Data Repository.
Download: https://data.nasa.gov/docs/legacy/CMAPSSData.zip
License: Public Domain (NASA Open Data).

Follows the exact pre-registered mapping in calibration/PREREGISTRATION_FRESH.md
(commit 317bee325f160b8c04b530a5e2284d3c0ad3b2a3).

NOTE ON H2 (diversity_setup_exempt):
diversity_independence measures normalized Shannon entropy across the 6 NASA
operating regimes observed in each test engine's cycles. In FD001 and FD003,
the test cell ran engines at a single fixed sea-level condition (diversity = 0),
whereas FD002 and FD004 span 6 conditions (~95-100). This reflects test-cell
data-collection setup rather than engine degradation, so diversity_is_setup=True.

    python3 aq_cmapss_validation.py --out examples/real_world_cmapss_validation.json
    python3 aq_cmapss_validation.py --extract-zip /workspace/aq-fresh-cache/CMAPSSData.zip

DISCLAIMER: Exploratory retrospective mapping of public data, not a safety or
certification result.

Standard library only. Python 3.9+.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DATASET_NAME = "NASA C-MAPSS Turbofan Engine Degradation (FD001-FD004)"
DATASET_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
DATASET_FILE = "CMAPSSData.zip"
DATASET_BYTES = 12425978
DATASET_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
DATASET_LICENSE = "Public Domain (NASA Open Data)"
DATASET_CITATION = (
    "Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage Propagation "
    "Modeling for Aircraft Engine Run-to-Failure Simulation. International Conference "
    "on Prognostics and Health Management (PHM 2008). NASA Prognostics Data Repository."
)
PREREG_COMMIT = "317bee325f160b8c04b530a5e2284d3c0ad3b2a3"

DEFAULT_DERIVED = os.path.join(ROOT, "examples", "cmapss_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_cmapss_validation.json")

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
N_SENSORS = 21
EARLY_CYCLE_CUTOFF = 30
RUL_FAULT_THRESHOLD = 30
WINDOW_LEN = 10
REGIMES = ((0, 100), (10, 100), (20, 100), (25, 60), (35, 100), (42, 100))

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


def _regime_key(op1, op3):
    return (int(round(op1)), int(round(op3)))


def _exceedance(val, lo, hi, w):
    if val < lo:
        return (lo - val) / w
    if val > hi:
        return (val - hi) / w
    return 0.0


def _shannon_diversity(regime_counts):
    total = sum(regime_counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in regime_counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return 100.0 * h / math.log(len(REGIMES))


def extract_derived_from_zip(zip_path, out_path=DEFAULT_DERIVED):
    actual_bytes = os.path.getsize(zip_path)
    actual_sha = _sha256_file(zip_path)
    if actual_bytes != DATASET_BYTES or actual_sha != DATASET_SHA256:
        raise ValueError(
            f"Archive mismatch: bytes={actual_bytes} (expected {DATASET_BYTES}), "
            f"sha256={actual_sha} (expected {DATASET_SHA256})"
        )

    # 1. Fit regime-conditioned normal envelopes strictly on early-life training cycles (cycle <= 30)
    regime_sensor_vals = {reg: [[] for _ in range(N_SENSORS)] for reg in REGIMES}
    train_engine_count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for fd in SUBSETS:
            text = zf.read(f"train_{fd}.txt").decode("utf-8")
            seen_units = set()
            for ln in text.splitlines():
                parts = ln.split()
                if not parts:
                    continue
                unit = int(parts[0])
                cycle = int(parts[1])
                seen_units.add(unit)
                if cycle > EARLY_CYCLE_CUTOFF:
                    continue
                reg = _regime_key(float(parts[2]), float(parts[4]))
                if reg not in regime_sensor_vals:
                    raise ValueError(f"Unexpected regime {reg} in train_{fd}")
                for k in range(N_SENSORS):
                    regime_sensor_vals[reg][k].append(float(parts[5 + k]))
            train_engine_count += len(seen_units)

        envelopes = {}
        informative_sensors = {}
        for reg in REGIMES:
            env_list = []
            inf_list = []
            for k in range(N_SENSORS):
                vals = sorted(regime_sensor_vals[reg][k])
                lo = _quantile(vals, 0.01)
                hi = _quantile(vals, 0.99)
                span = hi - lo
                if span > 1e-6:
                    w = span / 2.0
                    env_list.append((lo, hi, w))
                    inf_list.append(k)
                else:
                    env_list.append(None)
            envelopes[reg] = env_list
            informative_sensors[reg] = inf_list

        # 2. Extract per-test-engine derived statistics
        units = []
        for fd in SUBSETS:
            rul_text = zf.read(f"RUL_{fd}.txt").decode("utf-8")
            ruls = [int(ln.strip()) for ln in rul_text.splitlines() if ln.strip()]

            test_text = zf.read(f"test_{fd}.txt").decode("utf-8")
            by_unit = {}
            for ln in test_text.splitlines():
                parts = ln.split()
                if not parts:
                    continue
                u = int(parts[0])
                reg = _regime_key(float(parts[2]), float(parts[4]))
                sensors = [float(parts[5 + k]) for k in range(N_SENSORS)]
                by_unit.setdefault(u, []).append((int(parts[1]), reg, sensors))

            if len(by_unit) != len(ruls):
                raise ValueError(f"Unit count mismatch in {fd}: {len(by_unit)} vs {len(ruls)}")

            for u_idx in sorted(by_unit.keys()):
                rows = by_unit[u_idx]
                rul = ruls[u_idx - 1]
                n_cycles = len(rows)

                regime_counts = {}
                for _, reg, _ in rows:
                    regime_counts[reg] = regime_counts.get(reg, 0) + 1
                div_score = _shannon_diversity(regime_counts)

                early_rows = rows[:min(WINDOW_LEN, n_cycles)]
                late_rows = rows[max(0, n_cycles - WINDOW_LEN):]

                def _window_sensor_exceedances(wrows):
                    per_sensor_sums = {}
                    per_sensor_cnts = {}
                    for _, reg, sensors in wrows:
                        env_reg = envelopes[reg]
                        for k in informative_sensors[reg]:
                            lo, hi, w = env_reg[k]
                            ex = _exceedance(sensors[k], lo, hi, w)
                            per_sensor_sums[k] = per_sensor_sums.get(k, 0.0) + ex
                            per_sensor_cnts[k] = per_sensor_cnts.get(k, 0) + 1
                    means = [per_sensor_sums[k] / per_sensor_cnts[k] for k in sorted(per_sensor_sums.keys())]
                    return means

                early_means = _window_sensor_exceedances(early_rows)
                late_means = _window_sensor_exceedances(late_rows)

                e_contain = _quantile(sorted(late_means), 0.90)
                e_early = math.fsum(early_means) / len(early_means)
                e_late = math.fsum(late_means) / len(late_means)
                delta_deg = max(0.0, e_late - e_early)

                units.append({
                    "id": f"{fd}_u{u_idx:03d}",
                    "subset": fd,
                    "n_cycles": n_cycles,
                    "n_regimes": len(regime_counts),
                    "rul": int(rul),
                    "label": 1 if rul <= RUL_FAULT_THRESHOLD else 0,
                    "e_contain": _r(e_contain, 6),
                    "delta_deg": _r(delta_deg, 6),
                    "diversity_score": _r(div_score, 4),
                    "e_func": _r(e_late, 6),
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
        "train_engines_envelope_only": train_engine_count,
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
        "containment": 100.0 * math.exp(-0.70 * u["e_contain"]),
        "recovery": 100.0 * math.exp(-1.0 * u["delta_deg"]),
        "diversity_independence": float(u["diversity_score"]),
        "collective_learning": 50.0,
        "useful_function": 100.0 * math.exp(-0.70 * u["e_func"]),
    }
    res = aq_formula.compute_aq(dims)
    lin = aq_formula.linear_aq(dims)
    min_dim = min(dims.values())
    adj = aq_formula.bottleneck_adjusted_aq(lin, min_dim)
    return {
        "id": u["id"],
        "subset": u["subset"],
        "n_cycles": int(u["n_cycles"]),
        "n_regimes": int(u["n_regimes"]),
        "rul": int(u["rul"]),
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
        "slug": "cmapss",
        "diversity_is_setup": True,
        "source": derived["source"],
        "derived_table": {
            "path": os.path.relpath(derived_path, ROOT),
            "sha256": derived_sha,
        },
        "counts": {
            "train_engines_envelope_only": derived["train_engines_envelope_only"],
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
    ap = argparse.ArgumentParser(description="AQ Adjuster validation on NASA C-MAPSS")
    ap.add_argument("--extract-zip", help="Path to CMAPSSData.zip to regenerate derived table")
    ap.add_argument("--derived", default=DEFAULT_DERIVED, help="Path to derived JSON")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Path to output report JSON")
    args = ap.parse_args()
    if args.extract_zip:
        extract_derived_from_zip(args.extract_zip, args.derived)
    rep = run_validation(args.derived, args.out)
    s = rep["summary"]
    print(
        f"C-MAPSS ({rep['counts']['evaluated_total']} engines: "
        f"{rep['counts']['faulty']} near-failure, {rep['counts']['healthy']} healthy): "
        f"det={s['faulty_detection']['k']}/{s['faulty_detection']['n']} ({s['faulty_detection']['rate_pct']}%), "
        f"fa={s['healthy_false_alarm']['k']}/{s['healthy_false_alarm']['n']} ({s['healthy_false_alarm']['rate_pct']}%), "
        f"gap lin={s['linear_gap']} -> adj={s['adjusted_gap']}"
    )


if __name__ == "__main__":
    main()
