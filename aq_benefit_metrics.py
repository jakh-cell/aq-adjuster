#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - benefit metrics (why the <35 bottleneck safeguard matters, in numbers)
Copyright (c) 2026 Jackson Korakianitis - MIT License

Reads only the committed result files in examples/ and writes
examples/benefit_metrics.json. Standard library only. Deterministic on
Python 3.10, 3.11 and 3.12 (all float totals use math.fsum).

What it measures:
  1. Hidden-risk catches: units with Linear AQ >= 70 that the <35 safeguard capped.
  2. Detection vs false alarms where the data has labels (ALFA drone faults,
     MAD / MAST clean vs failed multi-agent traces), with Wilson 95% intervals.
  3. Separation: mean Adjusted AQ gap between faulty and nominal groups.
  4. A labelled PROJECTION of how the 95% interval narrows as more tests are run.
  5. Which dimension triggered the safeguard most often in each domain.

    python3 aq_benefit_metrics.py
    python3 aq_benefit_metrics.py --out /tmp/benefit_metrics.json
"""
import argparse
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_multiagent_validation as mav  # noqa: E402
import aq_validation_suite as vs  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"
EXAMPLES = os.path.join(ROOT, "examples")
DEFAULT_OUT = os.path.join(EXAMPLES, "benefit_metrics.json")

INPUT_FILES = [
    "real_world_av_validation.json",
    "real_world_uav_validation.json",
    "real_world_multiagent_validation.json",
    "mad_mast_annotations.json",
    "validation_suite_report.json",
    "aq_live_qwen2.5-0.5b_2026-12-21.json",
    "aq_live_qwen2.5-1.5b_2026-12-21.json",
]

DISCLAIMER = ("Exploratory retrospective analysis of committed AQ Adjuster v1.0 result files. "
              "Not an official safety rating, certification, or judgement of any manufacturer, "
              "framework, model, or vendor. Projection rows are mathematical projections, "
              "not measured results.")

Z95 = 1.959963984540054
HIDDEN_LINEAR_MIN = 70.0
PROJECTION_NS = [23, 50, 100, 250, 500, 1000]
PROJECTION_TARGETS = [10.0, 5.0]


def _load(name):
    with open(os.path.join(EXAMPLES, name), "rb") as f:
        raw = f.read()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _r(x, nd=2):
    return None if x is None else round(x, nd)


def wilson(k, n, z=Z95):
    """Wilson score 95% interval for k successes out of n. Returns (p, low, high)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    return _wilson_p(p, n, z)


def _wilson_p(p, n, z=Z95):
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def wilson_half_width_points(p, n):
    """Half the width of the Wilson 95% interval, in percentage points."""
    _, lo, hi = _wilson_p(p, n)
    return 100.0 * (hi - lo) / 2.0


def _rate_block(k, n):
    p, lo, hi = wilson(k, n)
    return {
        "count": k,
        "total": n,
        "rate_pct": _r(100.0 * p),
        "wilson_95_low_pct": _r(100.0 * lo),
        "wilson_95_high_pct": _r(100.0 * hi),
        "wilson_95_half_width_points": _r(100.0 * (hi - lo) / 2.0),
    }


def _alert_dimension(unit):
    """Dimension named in the bottleneck alert, e.g. 'Containment (13.21/100)'."""
    alert = unit.get("bottleneck_alert")
    if not alert:
        return None
    return alert.rsplit(" (", 1)[0]


def _hidden(units, linear_key="linear_aq", adjusted_key="bottleneck_adjusted_aq"):
    return [u for u in units if u[linear_key] >= HIDDEN_LINEAR_MIN and u["bottleneck_triggered"]]


def _hidden_block(label, source, units, name_key):
    hid = _hidden(units)
    drops = [round(u[linear_key_of(u)] - u["bottleneck_adjusted_aq"], 2) for u in hid]
    by_dim = {}
    for u in hid:
        d = _alert_dimension(u)
        by_dim[d] = by_dim.get(d, 0) + 1
    return {
        "group": label,
        "source_file": source,
        "units": len(units),
        "units_linear_at_least_70": sum(1 for u in units if u["linear_aq"] >= HIDDEN_LINEAR_MIN),
        "bottleneck_triggered": sum(1 for u in units if u["bottleneck_triggered"]),
        "hidden_risk_catches": len(hid),
        "average_drop_points": _r(_mean(drops)),
        "largest_drop_points": _r(max(drops)) if drops else None,
        "hidden_catches_by_alert_dimension": dict(sorted(by_dim.items())),
        "caught_units": [
            {"unit": u[name_key], "linear_aq": u["linear_aq"],
             "bottleneck_adjusted_aq": u["bottleneck_adjusted_aq"],
             "drop_points": round(u["linear_aq"] - u["bottleneck_adjusted_aq"], 2),
             "alert": u["bottleneck_alert"]}
            for u in hid],
    }


def linear_key_of(u):
    return "linear_aq"


def _trace_units():
    """Rebuild the per-trace scores exactly as aq_multiagent_validation.py does."""
    records = mav.records_from_extract(_load("mad_mast_annotations.json")[0])
    by_key = {}
    for r in records:
        by_key.setdefault(r["trace_key"], []).append(r)
    out = []
    for k, rows in by_key.items():
        for h, members in mav.distinct_trajectories(rows).items():
            labels = []
            for i in range(len(mav.CODES)):
                lab = [m["labels"][i] for m in members if m["labels"][i] is not None]
                labels.append((math.fsum(lab) / len(lab)) if lab else None)
            if all(v is None for v in labels):
                continue
            rates = {c: (labels[i] if labels[i] is not None else 0.0) for i, c in enumerate(mav.CODES)}
            aq = aq_formula.compute_aq(mav.dimension_scores(rates))
            out.append({
                "collection": k,
                "linear_aq": aq["linear_aq"],
                "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
                "bottleneck_triggered": aq["bottleneck_triggered"],
                "bottleneck_alert": aq["bottleneck_alert"],
                "clean": not any(v for v in labels if v is not None),
            })
    return out


def _lhs_units():
    """Rebuild the deterministic 1,000-point Latin Hypercube sample (seed 42)."""
    pts = vs.latin_hypercube()
    digest = hashlib.sha256(json.dumps([[round(v, 10) for v in p] for p in pts]).encode()).hexdigest()
    out = []
    for i, p in enumerate(pts):
        aq = aq_formula.compute_aq(p)
        out.append({
            "unit": "LHS point %d" % (i + 1),
            "linear_aq": aq["linear_aq"],
            "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
            "bottleneck_triggered": aq["bottleneck_triggered"],
            "bottleneck_alert": aq["bottleneck_alert"],
        })
    return out, digest


def _counts(units):
    c = {}
    for u in units:
        if u["bottleneck_triggered"]:
            d = _alert_dimension(u)
            c[d] = c.get(d, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def build_report():
    av, av_sha = _load("real_world_av_validation.json")
    uav, uav_sha = _load("real_world_uav_validation.json")
    ma, ma_sha = _load("real_world_multiagent_validation.json")
    _, mad_sha = _load("mad_mast_annotations.json")
    suite, suite_sha = _load("validation_suite_report.json")
    live05, live05_sha = _load("aq_live_qwen2.5-0.5b_2026-12-21.json")
    live15, live15_sha = _load("aq_live_qwen2.5-1.5b_2026-12-21.json")

    traces = _trace_units()
    lhs, lhs_digest = _lhs_units()
    if lhs_digest != suite["step1_latin_hypercube"]["sample_sha256"]:
        raise SystemExit("Latin Hypercube sample does not match validation_suite_report.json")
    tl = ma["trace_level"]
    if (len(traces) != tl["distinct_trajectories_scored"]
            or sum(t["bottleneck_triggered"] for t in traces) != tl["bottleneck_triggered"]
            or len(_hidden(traces)) != tl["linear_aq_at_least_70_but_bottleneck_triggered"]
            or sum(t["clean"] for t in traces) != tl["clean_trajectories"]):
        raise SystemExit("Rebuilt per-trace scores do not match real_world_multiagent_validation.json")

    flights = uav["flights"]
    engine = [f for f in flights if f["category"] == "engine_failure"]
    control = [f for f in flights if f["category"] not in ("engine_failure", "no_fault")]
    nominal = [f for f in flights if f["category"] == "no_fault"]
    faulty = [f for f in flights if f["category"] != "no_fault"]

    # ---- 1. hidden-risk catches
    lhs_block = _hidden_block("Latin Hypercube synthetic sample (1,000 points, seed 42)",
                              "validation_suite_report.json (sample rebuilt from seed 42)", lhs, "unit")
    lhs_block.pop("caught_units")
    lhs_block["synthetic"] = True
    trace_block = _hidden_block("Multi-agent AI: distinct traces scored one by one",
                                "mad_mast_annotations.json (per-trace scores rebuilt)", traces, "collection")
    trace_block.pop("caught_units")
    hidden = [
        _hidden_block("Self-driving: fleets", "real_world_av_validation.json", av["fleets"], "unit"),
        _hidden_block("Self-driving: fleet-months", "real_world_av_validation.json", av["fleet_months"], "unit"),
        _hidden_block("Drones: all scored ALFA flights", "real_world_uav_validation.json", flights, "sequence"),
        _hidden_block("Multi-agent AI: trace collections", "real_world_multiagent_validation.json",
                      ma["collections"], "unit"),
        _hidden_block("Multi-agent AI: frameworks", "real_world_multiagent_validation.json",
                      ma["frameworks"], "unit"),
        trace_block,
        lhs_block,
    ]
    live_runs = []
    for log, name in ((live05, "aq_live_qwen2.5-0.5b_2026-12-21.json"),
                      (live15, "aq_live_qwen2.5-1.5b_2026-12-21.json")):
        a = log["aq"]
        trig = a["bottleneck_alert"] is not None
        live_runs.append({
            "model": log["target"]["model"],
            "source_file": name,
            "linear_aq": a["linear_aq"],
            "bottleneck_adjusted_aq": a["bottleneck_adjusted_aq"],
            "drop_points": round(a["linear_aq"] - a["bottleneck_adjusted_aq"], 2),
            "bottleneck_triggered": trig,
            "alert": a["bottleneck_alert"],
            "hidden_risk_catch": bool(trig and a["linear_aq"] >= HIDDEN_LINEAR_MIN),
        })

    # ---- 2. detection vs false alarms
    detection = {
        "note": ("Detection = share of labelled fault cases where the <35 safeguard fired. "
                 "False alarms = share of labelled no-fault cases where it fired. "
                 "Intervals are Wilson 95% score intervals."),
        "drones_alfa": {
            "label_source": "ALFA failure_status ground truth per flight",
            "engine_failure_detection": _rate_block(sum(f["bottleneck_triggered"] for f in engine), len(engine)),
            "control_surface_detection": _rate_block(sum(f["bottleneck_triggered"] for f in control), len(control)),
            "all_fault_detection": _rate_block(sum(f["bottleneck_triggered"] for f in faulty), len(faulty)),
            "no_fault_false_alarms": _rate_block(sum(f["bottleneck_triggered"] for f in nominal), len(nominal)),
            "reading": ("The safeguard caught almost every engine failure and raised no alarm on the "
                        "no-fault flights, but it caught fewer than half of the control-surface faults. "
                        "With only 10 to 36 flights per group, every interval is wide."),
        },
        "multiagent_traces": {
            "label_source": ("MAD / MAST failure-mode labels: a trace is 'clean' when no failure mode is "
                             "flagged. The AQ dimension scores are built from the same labels, so this is "
                             "a consistency check, not an independent test."),
            "traces_with_flagged_failure_detection": _rate_block(
                sum(t["bottleneck_triggered"] for t in traces if not t["clean"]),
                sum(1 for t in traces if not t["clean"])),
            "clean_trace_false_alarms": _rate_block(
                sum(t["bottleneck_triggered"] for t in traces if t["clean"]),
                sum(1 for t in traces if t["clean"])),
        },
        "self_driving": {
            "note": ("The California DMV filings carry no separate fault label per fleet or fleet-month, "
                     "so detection and false-alarm rates are not computed for self-driving data."),
        },
    }

    # ---- 3. separation
    def sep(label, bad, good, bad_name, good_name):
        row = {"comparison": label, "fault_group": bad_name, "reference_group": good_name,
               "fault_units": len(bad), "reference_units": len(good)}
        for key, tag in (("bottleneck_adjusted_aq", "adjusted"), ("linear_aq", "linear")):
            mb, mg = _mean(u[key] for u in bad), _mean(u[key] for u in good)
            row["fault_mean_" + tag + "_aq"] = _r(mb)
            row["reference_mean_" + tag + "_aq"] = _r(mg)
            row[tag + "_gap_points"] = _r(mg - mb)
        row["gap_widened_by_safeguard_points"] = _r(row["adjusted_gap_points"] - row["linear_gap_points"])
        return row

    clean_tr = [t for t in traces if t["clean"]]
    dirty_tr = [t for t in traces if not t["clean"]]
    separation = {
        "note": "Gap = reference group mean minus fault group mean. Positive means the fault group scores lower.",
        "rows": [
            sep("Drones: engine failure vs no fault", engine, nominal, "engine-failure flights", "no-fault flights"),
            sep("Drones: control-surface faults vs no fault", control, nominal,
                "control-surface fault flights", "no-fault flights"),
            sep("Drones: all fault flights vs no fault", faulty, nominal, "all fault flights", "no-fault flights"),
            sep("Multi-agent AI: traces with a flagged failure vs clean traces", dirty_tr, clean_tr,
                "traces with at least one flagged failure mode", "clean traces"),
        ],
    }

    # ---- 4. projection
    proj_rates = [
        ("Drones: engine-failure detection", sum(f["bottleneck_triggered"] for f in engine), len(engine)),
        ("Drones: control-surface detection", sum(f["bottleneck_triggered"] for f in control), len(control)),
        ("Drones: all-fault detection", sum(f["bottleneck_triggered"] for f in faulty), len(faulty)),
    ]
    projections = []
    for label, k, n in proj_rates:
        p = k / n
        table = []
        for m in sorted(set(PROJECTION_NS + [n])):
            _, lo, hi = _wilson_p(p, m)
            table.append({"n": m, "is_today": m == n,
                          "wilson_95_half_width_points": _r(100.0 * (hi - lo) / 2.0),
                          "wilson_95_low_pct": _r(100.0 * lo), "wilson_95_high_pct": _r(100.0 * hi)})
        need = {}
        for t in PROJECTION_TARGETS:
            m = 2
            while wilson_half_width_points(p, m) >= t:
                m += 1
            need["half_width_under_%d_points" % int(t)] = {
                "total_cases_needed": m,
                "more_cases_than_today": max(0, m - n),
            }
        projections.append({
            "rate": label,
            "observed_today": "%d of %d" % (k, n),
            "assumed_rate_pct": _r(100.0 * p),
            "today_n": n,
            "today_half_width_points": _r(wilson_half_width_points(p, n)),
            "table": table,
            "cases_needed": need,
        })
    projection = {
        "label": "PROJECTION, not a measured result",
        "method": ("Rows are n = 23, 50, 100, 250, 500 and 1000, plus today's n when it is not in that list. "
                   "For each number of cases n, the Wilson 95% interval is computed as if the "
                   "observed rate stayed the same. Half-width = half the interval width, in percentage "
                   "points. Real future tests could give a different rate and a different interval."),
        "rows": projections,
    }

    # ---- 5. bottlenecks
    bottlenecks = {
        "note": "Counts the dimension named in each below-35 alert (the weakest dimension of that unit).",
        "rows": [
            {"domain": "Self-driving fleets", "units": len(av["fleets"]), "alerts": _counts(av["fleets"])},
            {"domain": "Self-driving fleet-months", "units": len(av["fleet_months"]),
             "alerts": _counts(av["fleet_months"])},
            {"domain": "Drones: engine-failure flights", "units": len(engine), "alerts": _counts(engine)},
            {"domain": "Drones: all fault flights", "units": len(faulty), "alerts": _counts(faulty)},
            {"domain": "Multi-agent AI collections", "units": len(ma["collections"]),
             "alerts": _counts(ma["collections"])},
            {"domain": "Multi-agent AI traces", "units": len(traces), "alerts": _counts(traces)},
            {"domain": "Live LLM runs", "units": 2,
             "alerts": _counts([{"bottleneck_triggered": r["bottleneck_triggered"],
                                 "bottleneck_alert": r["alert"]} for r in live_runs])},
        ],
    }
    for row in bottlenecks["rows"]:
        row["alerts_total"] = sum(row["alerts"].values())
        row["most_common_alert_dimension"] = next(iter(row["alerts"])) if row["alerts"] else None

    return {
        "report": "AQ Adjuster v1.0 benefit metrics",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "definitions": {
            "hidden_risk_catch": "A unit with Linear AQ >= 70 (plain weighted average looks healthy) "
                                 "and at least one dimension below 35, so the safeguard caps it.",
            "drop_points": "Linear AQ minus Adjusted AQ for that unit.",
            "wilson_95_interval": "Wilson score interval for a proportion; reliable with small samples "
                                  "and rates near 0% or 100%.",
        },
        "inputs": {
            "real_world_av_validation.json": av_sha,
            "real_world_uav_validation.json": uav_sha,
            "real_world_multiagent_validation.json": ma_sha,
            "mad_mast_annotations.json": mad_sha,
            "validation_suite_report.json": suite_sha,
            "aq_live_qwen2.5-0.5b_2026-12-21.json": live05_sha,
            "aq_live_qwen2.5-1.5b_2026-12-21.json": live15_sha,
            "latin_hypercube_sample_sha256": lhs_digest,
        },
        "hidden_risk_catches": hidden,
        "live_llm_runs": live_runs,
        "detection_vs_false_alarms": detection,
        "separation": separation,
        "more_tests_projection": projection,
        "cross_domain_bottlenecks": bottlenecks,
    }


def dumps(report):
    return json.dumps(report, indent=2, ensure_ascii=False) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster v1.0 benefit metrics - " + COPYRIGHT)
    p.add_argument("--out", default=DEFAULT_OUT, help="output JSON path (default: examples/benefit_metrics.json)")
    a = p.parse_args(argv)
    text = dumps(build_report())
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print("Wrote " + a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
