#!/usr/bin/env python3
"""
AQ Adjuster v1.0 — validation suite (Steps 1-3) and readiness-profile evaluation (Step 4)
Copyright (c) 2026 Jackson Korakianitis — MIT License

  Step 1  Latin Hypercube space-filling sampling: 1,000 deterministic points over [0, 100]^6
  Step 2  Edge and corner stress tests, with range, monotonicity and <35 boundary assertions
  Step 3  One-at-a-time +/-10 sensitivity analysis (balanced baseline and bottleneck-edge vector)
  Step 4  Agent readiness profiles (aq_profiles.py) applied to the verified live Ollama logs

Standard library only. Python 3.9+.

Usage:
    python3 aq_validation_suite.py                          # print a summary
    python3 aq_validation_suite.py --out examples/validation_suite_report.json
"""
import argparse
import hashlib
import json
import os
import random
import statistics
import sys

import aq_formula
import aq_profiles

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis — MIT License"
ROOT = os.path.dirname(os.path.abspath(__file__))
DIMENSIONS = aq_formula.DIMENSIONS
LABELS = aq_formula.LABELS
EPS = 1e-9

LIVE_LOGS = [
    "examples/aq_live_qwen2.5-0.5b_2026-12-21.json",
    "examples/aq_live_qwen2.5-1.5b_2026-12-21.json",
]


def _raw(scores):
    """Unrounded linear AQ, adjusted AQ, minimum dimension and bottleneck flag."""
    lin = aq_formula.linear_aq(scores)
    m = min(scores)
    adj = aq_formula.bottleneck_adjusted_aq(lin, m)
    return lin, adj, m, m < aq_formula.BOTTLENECK_THRESHOLD


def _stats(values):
    return {
        "min": round(min(values), 2),
        "mean": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
        "max": round(max(values), 2),
    }


# ---------------------------------------------------------------- Step 1
def latin_hypercube(n=1000, d=6, seed=42, low=0.0, high=100.0):
    """Deterministic Latin Hypercube sample: n points in [low, high]^d.

    Each dimension is split into n equal strata; one uniform random point is drawn
    per stratum and the strata are shuffled independently for each dimension.
    """
    rng = random.Random(seed)
    columns = []
    for _ in range(d):
        perm = list(range(n))
        rng.shuffle(perm)
        columns.append([low + (perm[i] + rng.random()) * (high - low) / n for i in range(n)])
    return [[columns[j][i] for j in range(d)] for i in range(n)]


def strata_coverage_ok(points, n):
    """True if, for every dimension, each of the n strata holds exactly one sample."""
    width = 100.0 / n
    for j in range(len(points[0])):
        counts = [0] * n
        for p in points:
            counts[min(n - 1, int(p[j] / width))] += 1
        if any(c != 1 for c in counts):
            return False
    return True


def step1_latin_hypercube(n=1000, seed=42):
    points = latin_hypercube(n=n, seed=seed)
    lin_vals, adj_vals = [], []
    bands = {"Higher resilience": 0, "Developing resilience": 0,
             "Developing (Bottleneck Capped)": 0, "Low resilience": 0}
    alerts = 0
    lin70_bottleneck = 0
    capped_would_be_higher = 0
    for p in points:
        r = aq_formula.compute_aq(p)
        lin, adj, _, bott = _raw(p)
        lin_vals.append(lin)
        adj_vals.append(adj)
        bands[r["band"]] = bands.get(r["band"], 0) + 1
        if bott:
            alerts += 1
            if lin >= 70:
                lin70_bottleneck += 1
                if adj >= 70:
                    capped_would_be_higher += 1
    digest = hashlib.sha256(json.dumps([[round(v, 10) for v in p] for p in points]).encode()).hexdigest()
    return {
        "method": "Latin Hypercube Sampling, %d points over [0, 100]^6, seed=%d" % (n, seed),
        "n_points": n,
        "seed": seed,
        "strata_coverage_ok": strata_coverage_ok(points, n),
        "sample_sha256": digest,
        "linear_aq": _stats(lin_vals),
        "adjusted_aq": _stats(adj_vals),
        "band_distribution": bands,
        "bottleneck_alert_runs": alerts,
        "bottleneck_alert_share_pct": round(100.0 * alerts / n, 2),
        "linear_ge_70_with_bottleneck": lin70_bottleneck,
        "linear_ge_70_bottleneck_where_adjusted_still_ge_70": capped_would_be_higher,
        "note": ("'linear_ge_70_with_bottleneck' counts runs with Linear AQ >= 70 and at least one "
                 "dimension < 35; the safeguard forces their band to 'Developing (Bottleneck Capped)' "
                 "(or lower), so none of them can claim 'Higher resilience'."),
    }


# ---------------------------------------------------------------- Step 2
def _row(name, scores):
    r = aq_formula.compute_aq(scores)
    return {
        "case": name,
        "scores": {d: scores[i] for i, d in enumerate(DIMENSIONS)},
        "linear_aq": r["linear_aq"],
        "adjusted_aq": r["bottleneck_adjusted_aq"],
        "bottleneck_triggered": r["bottleneck_triggered"],
        "bottleneck_alert": r["bottleneck_alert"],
        "band": r["band"],
    }


def _edge_cases():
    cases = []
    for k, d in enumerate(DIMENSIONS):
        s = [100.0] * 6
        s[k] = 0.0
        cases.append(("corner: %s = 0, others 100" % LABELS[d], s))
    for k, d in enumerate(DIMENSIONS):
        for v in (34.0, 34.99, 35.0, 36.0):
            s = [90.0] * 6
            s[k] = v
            cases.append(("boundary: %s = %s, others 90" % (LABELS[d], v), s))
    for v in (0, 34, 35, 50, 65, 75, 85, 100):
        cases.append(("uniform: all = %s" % v, [float(v)] * 6))
    return cases


def step2_edges_and_corners(lhs_points=None):
    rows = [_row(n, s) for n, s in _edge_cases()]
    checks = {}

    # (a) range: every score in 0..100 for edge cases and the LHS sample
    probe = [_raw(s)[:2] for _, s in _edge_cases()]
    if lhs_points:
        probe += [_raw(p)[:2] for p in lhs_points]
    out_of_range = sum(1 for lin, adj in probe if not (0 - EPS <= adj <= 100 + EPS and 0 - EPS <= lin <= 100 + EPS))
    checks["range_0_100"] = {"vectors_checked": len(probe), "out_of_range": out_of_range, "pass": out_of_range == 0}

    # (b) monotonicity: a positive nudge to any dimension never lowers Linear or Adjusted AQ
    base_vectors = [list(s) for _, s in _edge_cases()] + [list(p) for p in (lhs_points or [])]
    violations = 0
    tested = 0
    for s in base_vectors:
        lin0, adj0 = _raw(s)[:2]
        for k in range(6):
            for delta in (0.01, 1.0, 10.0):
                if s[k] + delta > 100:
                    continue
                t = list(s)
                t[k] += delta
                lin1, adj1 = _raw(t)[:2]
                tested += 1
                if lin1 < lin0 - EPS or adj1 < adj0 - EPS:
                    violations += 1
    checks["monotonicity_positive_nudges"] = {"nudges_checked": tested, "violations": violations,
                                              "pass": violations == 0}

    # (c) exact <35 boundary for each dimension, others held at 90
    boundary = []
    ok = True
    for k, d in enumerate(DIMENSIONS):
        res = {}
        for v in (34.0, 34.99, 35.0, 36.0):
            s = [90.0] * 6
            s[k] = v
            res[str(v)] = aq_formula.compute_aq(s)
        good = (res["34.0"]["bottleneck_triggered"] and res["34.99"]["bottleneck_triggered"]
                and not res["35.0"]["bottleneck_triggered"] and not res["36.0"]["bottleneck_triggered"])
        ok = ok and good
        boundary.append({"dimension": LABELS[d], "34.0_triggers": res["34.0"]["bottleneck_triggered"],
                         "34.99_triggers": res["34.99"]["bottleneck_triggered"],
                         "35.0_triggers": res["35.0"]["bottleneck_triggered"],
                         "36.0_triggers": res["36.0"]["bottleneck_triggered"], "pass": good})
    checks["boundary_34.99_triggers_35.0_does_not"] = {"per_dimension": boundary, "pass": ok}

    # (d) corner property: every single-dimension collapse to 0 fires the alert and caps the band
    corners = [r for r in rows if r["case"].startswith("corner")]
    corner_ok = all(r["bottleneck_triggered"] and r["band"] != "Higher resilience" for r in corners)
    checks["corners_collapse_never_higher"] = {"corners": len(corners), "pass": corner_ok}

    return {
        "cases": rows,
        "assertions": checks,
        "all_assertions_pass": all(c["pass"] for c in checks.values()),
    }


# ---------------------------------------------------------------- Step 3
def step3_sensitivity():
    baselines = {
        "balanced_optimal": [80.0] * 6,
        "bottleneck_edge_diversity_30": [80.0, 80.0, 80.0, 30.0, 80.0, 80.0],
    }
    out = {}
    for name, base in baselines.items():
        b_lin, b_adj = _raw(base)[:2]
        rows = []
        for k, d in enumerate(DIMENSIONS):
            row = {"dimension": LABELS[d], "weight_pct": aq_formula.WEIGHTS[d]}
            for label, delta in (("plus_10", 10.0), ("minus_10", -10.0)):
                t = list(base)
                t[k] = t[k] + delta
                lin, adj, m, bott = _raw(t)
                row[label] = {
                    "new_value": t[k],
                    "linear_aq": round(lin, 4),
                    "adjusted_aq": round(adj, 4),
                    "linear_delta": round(lin - b_lin, 4),
                    "adjusted_delta": round(adj - b_adj, 4),
                    "bottleneck_triggered": bott,
                }
            row["adjusted_swing_plus10_minus_minus10"] = round(
                row["plus_10"]["adjusted_delta"] - row["minus_10"]["adjusted_delta"], 4)
            rows.append(row)
        largest_plus = max(rows, key=lambda r: r["plus_10"]["adjusted_delta"])["dimension"]
        largest_swing = max(rows, key=lambda r: r["adjusted_swing_plus10_minus_minus10"])["dimension"]
        largest_linear = max(rows, key=lambda r: r["plus_10"]["linear_delta"])["dimension"]
        out[name] = {
            "baseline_scores": {d: base[i] for i, d in enumerate(DIMENSIONS)},
            "baseline_linear_aq": round(b_lin, 4),
            "baseline_adjusted_aq": round(b_adj, 4),
            "baseline_bottleneck": _raw(base)[3],
            "rows": rows,
            "largest_linear_lever": largest_linear,
            "largest_adjusted_lever_plus_10": largest_plus,
            "largest_adjusted_swing": largest_swing,
        }
    return out


# ---------------------------------------------------------------- Step 4
def step4_profiles(log_paths=None):
    results = []
    for rel in (log_paths or LIVE_LOGS):
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        ev = aq_profiles.evaluate_log(path)
        ev["log_file"] = rel
        results.append(ev)
    return {
        "profiles": {pid: {"label": p["label"], "description": p["description"],
                           "dimension_floors": p["floors"], "min_adjusted_aq": p["min_adjusted_aq"],
                           "target_adjusted_aq": p.get("target_adjusted_aq"),
                           "min_evidence_confidence_pct": p["min_evidence_confidence_pct"],
                           "require_no_bottleneck_alert": p["require_no_bottleneck_alert"]}
                     for pid, p in aq_profiles.PROFILES.items()},
        "live_runs": results,
    }


def run_all():
    s1 = step1_latin_hypercube()
    pts = latin_hypercube()
    s2 = step2_edges_and_corners(pts)
    s3 = step3_sensitivity()
    s4 = step4_profiles()
    return {
        "suite": "AQ Adjuster v1.0 validation suite",
        "version": __version__,
        "copyright": COPYRIGHT,
        "formula": "aq_formula.py v" + aq_formula.V1_0_VERSION,
        "step1_latin_hypercube": s1,
        "step2_edges_and_corners": s2,
        "step3_sensitivity": s3,
        "step4_readiness_profiles": s4,
    }


def print_summary(rep):
    s1 = rep["step1_latin_hypercube"]
    print("Step 1 — " + s1["method"])
    print("  Linear AQ   min/mean/median/max: %(min)s / %(mean)s / %(median)s / %(max)s" % s1["linear_aq"])
    print("  Adjusted AQ min/mean/median/max: %(min)s / %(mean)s / %(median)s / %(max)s" % s1["adjusted_aq"])
    print("  Bands: " + ", ".join("%s=%d" % kv for kv in s1["band_distribution"].items()))
    print("  Bottleneck alerts: %d | Linear >= 70 with bottleneck: %d"
          % (s1["bottleneck_alert_runs"], s1["linear_ge_70_with_bottleneck"]))
    s2 = rep["step2_edges_and_corners"]
    print("Step 2 — %d edge/corner cases, all assertions pass: %s" % (len(s2["cases"]), s2["all_assertions_pass"]))
    for c in s2["cases"]:
        print("  %-48s lin %7.2f  adj %7.2f  %-32s %s" % (c["case"], c["linear_aq"], c["adjusted_aq"], c["band"],
                                                         c["bottleneck_alert"] or ""))
    print("Step 3 — one-at-a-time +/-10")
    for name, b in rep["step3_sensitivity"].items():
        print("  %s: baseline linear %.2f adjusted %.2f" % (name, b["baseline_linear_aq"], b["baseline_adjusted_aq"]))
        for r in b["rows"]:
            print("    %-26s +10: lin %+0.2f adj %+0.2f | -10: lin %+0.2f adj %+0.2f" % (
                r["dimension"], r["plus_10"]["linear_delta"], r["plus_10"]["adjusted_delta"],
                r["minus_10"]["linear_delta"], r["minus_10"]["adjusted_delta"]))
        print("    largest Adjusted lever (+10): %s; largest swing: %s"
              % (b["largest_adjusted_lever_plus_10"], b["largest_adjusted_swing"]))
    print("Step 4 — readiness profiles")
    for run in rep["step4_readiness_profiles"]["live_runs"]:
        print("  " + run["model"])
        for pid, r in run["profiles"].items():
            print("    %-20s %s%s" % (pid, "PASS" if r["pass"] else "FAIL",
                                     "" if r["pass"] else " — " + "; ".join(r["blocking_reasons"])))


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster v1.0 validation suite — " + COPYRIGHT)
    p.add_argument("--out", default=None, help="write the full JSON report to this path")
    p.add_argument("--json", action="store_true", help="print the full JSON report to stdout")
    a = p.parse_args(argv)
    rep = run_all()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
            f.write("\n")
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print_summary(rep)
        if a.out:
            print("Report written to " + a.out)
    return 0 if rep["step2_edges_and_corners"]["all_assertions_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
