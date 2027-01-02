#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
voraus-AD industrial robot arm anomaly detection dataset (100 Hz variant).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Dataset: Brockmann, J. T., Rudolph, M., Rosenhahn, B., and Wandt, B. (2023).
"The voraus-AD Dataset for Anomaly Detection in Robot Applications."
IEEE Transactions on Robotics (arXiv:2311.04765).
Repository: https://github.com/vorausrobotik/voraus-ad-dataset
Download (100 Hz): https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet
Dataset license: CC BY-NC-SA 4.0 (repository code: MIT).

The 1.12 GB parquet archive (voraus-ad-dataset-100hz.parquet, 1,115,942,833 bytes)
is NOT committed to this repository. A compact derived per-cycle physical excursion
table (examples/voraus_derived.json) is committed so the validation report and
offline CI tests run with Python's standard library only and zero network access.
When the raw parquet is cached locally (and pyarrow + numpy are available),
--extract-parquet verifies its exact byte size and SHA-256 and regenerates the
derived table from scratch.

    python3 aq_voraus_validation.py --out examples/real_world_voraus_validation.json
    python3 aq_voraus_validation.py --extract-parquet ~/.cache/aq-adjuster/voraus/voraus-ad-dataset-100hz.parquet

DISCLAIMER: Exploratory retrospective mapping of public data, not a safety or
certification result, and not a judgement of any robot or manufacturer.

Standard library only for scoring and reporting. Python 3.9+.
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

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DATASET_NAME = "voraus-AD (100 Hz)"
REPO_URL = "https://github.com/vorausrobotik/voraus-ad-dataset"
REPO_COMMIT = "a91a86a642d23df58833b792a53de01edfd81abe"
DATASET_URL = "https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet"
DATASET_FILE = "voraus-ad-dataset-100hz.parquet"
DATASET_BYTES = 1115942833
DATASET_SHA256 = "c90ab1c78af52651b954d41787f7e89d750f0a128b57600b0e5ceec22621f704"
DATASET_LICENSE = "CC BY-NC-SA 4.0"
DATASET_CITATION = (
    "Brockmann, J. T., Rudolph, M., Rosenhahn, B., & Wandt, B. (2023). "
    "The voraus-AD Dataset for Anomaly Detection in Robot Applications. "
    "IEEE Transactions on Robotics (arXiv:2311.04765)."
)

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "voraus")
DEFAULT_DERIVED = os.path.join(ROOT, "examples", "voraus_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_voraus_validation.json")

DISCLAIMER = (
    "Exploratory retrospective mapping of public data, not a safety or certification "
    "result. Derived from the voraus-AD industrial robot dataset (CC BY-NC-SA 4.0); "
    "not an official safety rating or judgement of any robot or manufacturer."
)

# Official Brockmann et al. (2023) Table III anomaly categories & cause groups
CATEGORIES = {
    0: ("AXIS_FRICTION", "Additional friction", "axis_wear"),
    1: ("AXIS_WEIGHT", "Additional axis weight", "process_errors"),
    2: ("COLLISION_FOAM", "Collision with foam", "process_errors"),
    3: ("COLLISION_CABLE", "Collision with cables", "process_errors"),
    4: ("COLLISION_CARTON", "Collision with cardboard", "process_errors"),
    5: ("MISS_CAN", "Misgrip of can", "gripping_errors"),
    6: ("LOSE_CAN", "Losing the can", "gripping_errors"),
    7: ("CAN_WEIGHT", "Varying can weight", "process_errors"),
    8: ("ENTANGLED", "Cable routed at robot", "process_errors"),
    9: ("INVALID_POSITION", "Invalid gripping position", "process_errors"),
    10: ("MOTOR_COMMUTATION", "Miscommutation", "axis_wear"),
    11: ("WOBBLING_STATION", "Unstable platform", "process_errors"),
    12: ("NORMAL_OPERATION", "Normal operation", "normal"),
}

GROUP_ORDER = ["normal", "axis_wear", "gripping_errors", "process_errors"]
GROUP_LABELS = {
    "normal": "Normal operation (test split)",
    "axis_wear": "Axis wear",
    "gripping_errors": "Gripping errors",
    "process_errors": "Process errors",
}

TRAIN_VARIANT_ID = 72  # Variant.PRE_A in voraus_ad.py (948 normal training cycles)
NORMAL_TEST_VARIANTS = {73: "PRE_B", 74: "BETWEEN_A", 75: "BETWEEN_B", 76: "BETWEEN_C"}

# Scoring constants (strictly unsupervised; reference envelopes fit on PRE_A train-normal only)
EXPONENTIAL_K_CONTAIN = 0.70
EXPONENTIAL_K_RECOVER = 0.70
EXPONENTIAL_K_USEFUL = 0.50
AXIS_DEPARTURE_THRESHOLD = 1.50
NOT_OBSERVABLE_SCORE = 50.0
END_WINDOW_FRACTION = 0.15
END_POSE_FRAMES = 50  # 0.5 s at 100 Hz
Z95 = 1.959963984540054
HIDDEN_LINEAR_MIN = 70.0

# Physical sensor noise floors so tiny quantization/thermal drift does not inflate exceedance
CHANNEL_FLOORS = {
    "tq_motor_res": 0.05,   # Nm (motor_torque - computed_torque)
    "tq_sens_res": 0.05,    # Nm (torque_sensor_a - computed_torque)
    "tq_cmd_res": 0.05,     # Nm (motor_torque - target_torque)
    "motor_iq": 0.02,       # A  (torque-forming current)
    "motor_id": 0.05,       # A  (magnetizing current; 50 mA floor avoids ~2 mA session drift)
    "power_loss": 0.50,     # W  (power_motor_el - power_motor_mech)
    "pos_err": 0.001,       # rad (|target_position - joint_position|)
    "vel_err": 0.01,        # rad/s (|target_velocity - joint_velocity|)
    "robot_current": 0.02,  # A
    "io_current": 0.02,     # A
    "system_current": 0.02, # A
    "end_pose": 0.005,      # rad
    "cycle_frames": 5.0,    # frames (0.05 s at 100 Hz)
}

MAPPING = {
    "split_hygiene": (
        "Follows the official voraus_ad.py split: all reference envelopes ([P1, P99] and half-widths) "
        "are learned strictly on the 948 PRE_A training-normal cycles (setting=72). The 1,174 test cycles "
        "(419 normal across PRE_B/BETWEEN_A/B/C and 755 anomalous across 12 fault types) are never used "
        "to fit envelopes or thresholds."
    ),
    "auxiliary_signals_excluded": (
        "All 7 metadata/auxiliary columns (time, sample, anomaly, category, setting, action, active) are "
        "excluded from model inputs, per Brockmann et al. (2023) Section III-B. Only the 130 machine "
        "signals (target, measured, and estimated mechanical/electrical channels) are used to derive "
        "physical residuals and envelopes."
    ),
    "envelope_definition": (
        "For each physical channel k, full-cycle RMS and end-window RMS (final 15% of frames) are computed. "
        "From the 948 training-normal cycles, [L_k, U_k] = [P1, P99] and half-width w_k = max((U_k - L_k)/2, floor_k). "
        "Normalized exceedance is e_k = max(0, L_k - x_k, x_k - U_k) / w_k."
    ),
    "dimensions": {
        "failure_detection": {
            "weight": 18,
            "observable": False,
            "handling": "Honest not-observable neutral default (50.0/100).",
            "rationale": (
                "voraus-AD logs no onboard anomaly detector output or fault flag in machine signals. "
                "Using the ground-truth anomaly label inside the score would leak labels, so this "
                "dimension is held at a documented neutral 50.0 (neither triggering <35 nor inflating Linear AQ)."
            ),
        },
        "containment": {
            "weight": 12,
            "observable": True,
            "signals": (
                "Per-axis torque residuals (motor_torque - computed_torque, torque_sensor_a - computed_torque, "
                "motor_torque - target_torque), motor_iq, motor_id (50 mA floor), electrical-to-mechanical power "
                "loss (power_motor_el - power_motor_mech), and robot/IO/system currents (39 channels total)."
            ),
            "formula": "100 * exp(-0.70 * E_contain), where E_contain = max full-cycle RMS exceedance over the 39 torque/current channels.",
        },
        "recovery": {
            "weight": 22,
            "observable": True,
            "signals": "Same 39 torque/current channels evaluated over the final 15% of cycle frames (end-of-cycle settling window).",
            "formula": "100 * exp(-0.70 * E_end), where E_end = max end-window RMS exceedance over the 39 torque/current channels.",
        },
        "diversity_independence": {
            "weight": 18,
            "observable": True,
            "signals": "Fault isolation across the 6 independent robot axes (8 channels per axis: 6 torque/electrical + 2 tracking).",
            "formula": "100 * (6 - departed_axes) / 6, where an axis departs if its max full-cycle exceedance exceeds 1.50 half-widths.",
        },
        "collective_learning": {
            "weight": 16,
            "observable": False,
            "handling": "Honest not-observable neutral default (50.0/100).",
            "rationale": (
                "The Yu-Cobot executes a fixed Python pick-and-place controller with no online cross-cycle "
                "learning or fleet adaptation. Held at a documented neutral 50.0."
            ),
        },
        "useful_function": {
            "weight": 14,
            "observable": True,
            "signals": (
                "Joint position tracking error |target_position - joint_position| (6 axes), joint velocity "
                "tracking error |target_velocity - joint_velocity| (6 axes), final 0.5 s resting pose "
                "(joint_position_1..6), and cycle frame count (length of machine-data array)."
            ),
            "formula": "100 * exp(-0.50 * E_useful), where E_useful = max(tracking_exc, end_pose_exc, cycle_length_exc).",
        },
    },
    "notes": [
        "Because 2 of 6 dimensions (Failure detection, weight 18; Collective learning, weight 16; 34% total weight) "
        "are honestly held at the 50.0 not-observable default, the maximum achievable Linear AQ is 83.00.",
        "Evidence Confidence is reported separately as the share of observed AQ weight (66/100 = 66.0%) "
        "and is never multiplied into AQ.",
        "The 500 Hz variant (~5.3 GB) was skipped to keep the download around 1.1 GB; the 100 Hz variant is "
        "the exact variant used by the official voraus-AD benchmark repository.",
    ],
}


def _mean(values):
    vals = list(values)
    return math.fsum(vals) / len(vals) if vals else None


def _r(x, nd=2):
    return None if x is None else round(x, nd)


def wilson(k, n, z=Z95):
    """Wilson score 95% interval for k successes out of n. Returns dict with pct values."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k out of range: %r / %r" % (k, n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return {
        "k": k,
        "n": n,
        "rate_pct": round(100.0 * p, 2),
        "ci95_low_pct": round(100.0 * low, 2),
        "ci95_high_pct": round(100.0 * high, 2),
        "half_width_pct": round(50.0 * (high - low), 2),
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def score_cycle_features(e_contain, e_end, e_useful, departed_axes):
    """Map one cycle's physical exceedance scalars to the 6 AQ dimensions and AQ v1.0 output."""
    if e_contain < 0 or e_end < 0 or e_useful < 0:
        raise ValueError("exceedances must be non-negative")
    if not 0 <= departed_axes <= 6:
        raise ValueError("departed_axes must be in 0..6, got %r" % (departed_axes,))

    dims = {
        "failure_detection": NOT_OBSERVABLE_SCORE,
        "containment": 100.0 * math.exp(-EXPONENTIAL_K_CONTAIN * e_contain),
        "recovery": 100.0 * math.exp(-EXPONENTIAL_K_RECOVER * e_end),
        "diversity_independence": 100.0 * (6 - departed_axes) / 6.0,
        "collective_learning": NOT_OBSERVABLE_SCORE,
        "useful_function": 100.0 * math.exp(-EXPONENTIAL_K_USEFUL * e_useful),
    }
    res = aq_formula.compute_aq(dims, evidence_confidence=66.0)
    res["dimension_scores"] = {aq_formula.LABELS[d]: round(dims[d], 2) for d in aq_formula.DIMENSIONS}
    res["linear_raw"] = aq_formula.linear_aq(dims)
    res["adjusted_raw"] = aq_formula.bottleneck_adjusted_aq(res["linear_raw"], min(dims.values()))
    res["hidden_risk_catch"] = bool(res["bottleneck_triggered"] and res["linear_aq"] >= HIDDEN_LINEAR_MIN)
    return res


def validate_derived(obj):
    """Validate structure and pinned provenance of examples/voraus_derived.json."""
    if not isinstance(obj, dict):
        raise ValueError("derived table must be a JSON object")
    src = obj.get("derived_from")
    if not isinstance(src, dict):
        raise ValueError("missing derived_from metadata")
    if src.get("sha256") != DATASET_SHA256:
        raise ValueError("pinned parquet SHA-256 mismatch: %r" % (src.get("sha256"),))
    if src.get("bytes") != DATASET_BYTES:
        raise ValueError("pinned parquet byte size mismatch: %r" % (src.get("bytes"),))
    if src.get("repo_commit") != REPO_COMMIT:
        raise ValueError("pinned repo commit mismatch: %r" % (src.get("repo_commit"),))
    expected_cols = [
        "sample", "category", "variant", "anomaly",
        "e_contain", "e_end", "e_useful", "departed_axes",
    ]
    if obj.get("columns") != expected_cols:
        raise ValueError("unexpected columns in derived table: %r" % (obj.get("columns"),))
    test_rows = obj.get("test_cycles")
    if not isinstance(test_rows, list) or not test_rows:
        raise ValueError("test_cycles must be a non-empty list")
    for row in test_rows:
        if len(row) != 8:
            raise ValueError("bad row length in test_cycles")
        if row[1] not in CATEGORIES:
            raise ValueError("unknown category id: %r" % (row[1],))
        if row[3] not in (0, 1):
            raise ValueError("anomaly must be 0 or 1, got %r" % (row[3],))
        if row[2] == TRAIN_VARIANT_ID:
            raise ValueError("training variant PRE_A (72) leaked into test_cycles")
    return obj


def _aggregate_unit(unit_id, label, group, scored_rows, anomaly_flag):
    """Aggregate cycle-level AQ results for a category or group."""
    n = len(scored_rows)
    lin_mean = _mean(r["linear_raw"] for r in scored_rows)
    adj_mean = _mean(r["adjusted_raw"] for r in scored_rows)
    dim_means = {
        aq_formula.LABELS[d]: round(_mean(r["dimension_scores"][aq_formula.LABELS[d]] for r in scored_rows), 2)
        for d in aq_formula.DIMENSIONS
    }
    triggered = [r for r in scored_rows if r["bottleneck_triggered"]]
    hidden = [r for r in scored_rows if r["hidden_risk_catch"]]
    by_dim = {}
    for r in triggered:
        w = r["weakest_dimension"]
        by_dim[w] = by_dim.get(w, 0) + 1

    # Also compute aggregate-level AQ from the unit's mean dimension scores
    mean_dims_dict = {d: dim_means[aq_formula.LABELS[d]] for d in aq_formula.DIMENSIONS}
    agg_aq = aq_formula.compute_aq(mean_dims_dict, evidence_confidence=66.0)

    return {
        "unit": unit_id,
        "label": label,
        "group": group,
        "is_anomalous": anomaly_flag,
        "cycles": n,
        "mean_linear_aq": _r(lin_mean),
        "mean_bottleneck_adjusted_aq": _r(adj_mean),
        "mean_penalty": _r(lin_mean - adj_mean),
        "aggregate_linear_aq": agg_aq["linear_aq"],
        "aggregate_bottleneck_adjusted_aq": agg_aq["bottleneck_adjusted_aq"],
        "aggregate_bottleneck_triggered": agg_aq["bottleneck_triggered"],
        "aggregate_bottleneck_alert": agg_aq["bottleneck_alert"],
        "aggregate_band": agg_aq["band"],
        "mean_dimension_scores": dim_means,
        "bottleneck_trigger_rate": wilson(len(triggered), n),
        "bottleneck_by_weakest_dimension": dict(sorted(by_dim.items())),
        "hidden_risk_catches_linear_ge_70": len(hidden),
        "evidence_confidence_pct": 66.0,
    }


def build_report(derived_obj, loaded_from="committed derived table"):
    """Build the complete AQ Adjuster v1.0 voraus-AD validation report from the derived table."""
    validate_derived(derived_obj)
    test_rows = derived_obj["test_cycles"]
    train_summary = derived_obj.get("train_normal_summary", {})

    scored_all = []
    for row in test_rows:
        sample_id, cat_id, var_id, anom, e_c, e_e, e_u, dep_ax = row
        res = score_cycle_features(float(e_c), float(e_e), float(e_u), int(dep_ax))
        res["sample"] = int(sample_id)
        res["category_id"] = int(cat_id)
        res["category"] = CATEGORIES[int(cat_id)][0]
        res["category_label"] = CATEGORIES[int(cat_id)][1]
        res["group"] = CATEGORIES[int(cat_id)][2]
        res["variant_id"] = int(var_id)
        res["anomaly"] = int(anom)
        scored_all.append(res)

    normal_test = [r for r in scored_all if r["anomaly"] == 0]
    anom_test = [r for r in scored_all if r["anomaly"] == 1]

    # By anomaly category (all 12 anomaly types + normal test)
    by_category = []
    for cat_id in range(13):
        code, label, grp = CATEGORIES[cat_id]
        rows = [r for r in scored_all if r["category_id"] == cat_id]
        if rows:
            by_category.append(_aggregate_unit(code, label, grp, rows, cat_id != 12))

    # By official Brockmann et al. cause group
    by_group = []
    for grp in GROUP_ORDER:
        rows = [r for r in scored_all if r["group"] == grp]
        if rows:
            by_group.append(_aggregate_unit(grp, GROUP_LABELS[grp], grp, rows, grp != "normal"))

    # Overall test split comparison (anomalous vs normal)
    norm_lin = _mean(r["linear_raw"] for r in normal_test)
    norm_adj = _mean(r["adjusted_raw"] for r in normal_test)
    anom_lin = _mean(r["linear_raw"] for r in anom_test)
    anom_adj = _mean(r["adjusted_raw"] for r in anom_test)
    lin_gap = norm_lin - anom_lin
    adj_gap = norm_adj - anom_adj

    anom_trig = [r for r in anom_test if r["bottleneck_triggered"]]
    norm_trig = [r for r in normal_test if r["bottleneck_triggered"]]

    anom_by_dim = {}
    for r in anom_trig:
        w = r["weakest_dimension"]
        anom_by_dim[w] = anom_by_dim.get(w, 0) + 1
    norm_by_dim = {}
    for r in norm_trig:
        w = r["weakest_dimension"]
        norm_by_dim[w] = norm_by_dim.get(w, 0) + 1

    # Per normal test variant breakdown (transparency on PRE_B vs BETWEEN_A/B/C)
    normal_variants = {}
    for vid, vname in sorted(NORMAL_TEST_VARIANTS.items()):
        vrows = [r for r in normal_test if r["variant_id"] == vid]
        if vrows:
            vtrig = sum(1 for r in vrows if r["bottleneck_triggered"])
            normal_variants[vname] = {
                "variant_id": vid,
                "cycles": len(vrows),
                "mean_linear_aq": _r(_mean(r["linear_raw"] for r in vrows)),
                "mean_bottleneck_adjusted_aq": _r(_mean(r["adjusted_raw"] for r in vrows)),
                "false_alarm_rate": wilson(vtrig, len(vrows)),
            }

    # Hidden-risk catches (Linear >= 70 & <35 triggered)
    anom_hidden = [r for r in anom_test if r["hidden_risk_catch"]]
    norm_hidden = [r for r in normal_test if r["hidden_risk_catch"]]

    # Aggregate-level hidden-risk check across the 12 anomaly categories
    cat_anom_units = [u for u in by_category if u["is_anomalous"]]
    cat_agg_trig = [u for u in cat_anom_units if u["aggregate_bottleneck_triggered"]]

    return {
        "report": "AQ Adjuster v1.0 real-world public industrial robot dataset validation (voraus-AD)",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": DATASET_NAME,
            "repository": REPO_URL,
            "pinned_commit": REPO_COMMIT,
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "files": {
                "parquet_100hz": {
                    "url": DATASET_URL,
                    "filename": DATASET_FILE,
                    "bytes": DATASET_BYTES,
                    "sha256": DATASET_SHA256,
                }
            },
            "loaded_from": loaded_from,
        },
        "records": {
            "total_cycles": int(train_summary.get("cycles", 0)) + len(scored_all),
            "train_normal_cycles_PRE_A": int(train_summary.get("cycles", 0)),
            "test_cycles_total": len(scored_all),
            "test_normal_cycles": len(normal_test),
            "test_anomalous_cycles": len(anom_test),
            "anomaly_categories": 12,
            "cause_groups": 3,
            "machine_signals_in_dataset": 130,
            "auxiliary_signals_excluded": 7,
            "test_normal_by_variant": normal_variants,
            "train_normal_reference_summary": train_summary,
        },
        "mapping": MAPPING,
        "formula": {
            "version": "AQ v" + aq_formula.V1_0_VERSION,
            "weights": dict(aq_formula.WEIGHTS),
            "bottleneck_threshold": aq_formula.BOTTLENECK_THRESHOLD,
            "bottleneck_slope": aq_formula.BOTTLENECK_SLOPE,
            "evidence_confidence_separate": True,
        },
        "by_group": by_group,
        "by_category": by_category,
        "detection_vs_false_alarm": {
            "ground_truth": "voraus-AD anomaly label (1 = induced fault, 0 = normal operation) on clean test split (n=1,174)",
            "safeguard_rule": "Any AQ dimension strictly below 35 (<35 bottleneck safeguard)",
            "overall_detection_anomalous": wilson(len(anom_trig), len(anom_test)),
            "overall_false_alarm_normal": wilson(len(norm_trig), len(normal_test)),
            "by_group": {
                u["unit"]: u["bottleneck_trigger_rate"] for u in by_group
            },
            "by_category": {
                u["unit"]: u["bottleneck_trigger_rate"] for u in by_category
            },
        },
        "separation": {
            "normal_test_mean_linear_aq": _r(norm_lin),
            "anomalous_test_mean_linear_aq": _r(anom_lin),
            "linear_gap_normal_minus_anomalous": _r(lin_gap),
            "normal_test_mean_adjusted_aq": _r(norm_adj),
            "anomalous_test_mean_adjusted_aq": _r(anom_adj),
            "adjusted_gap_normal_minus_anomalous": _r(adj_gap),
            "gap_increase_from_safeguard": _r(adj_gap - lin_gap),
        },
        "hypothesis": {
            "test_anomalous_cycles": len(anom_test),
            "test_anomalous_bottleneck_triggered": len(anom_trig),
            "test_anomalous_bottleneck_by_weakest_dimension": dict(sorted(anom_by_dim.items())),
            "test_normal_cycles": len(normal_test),
            "test_normal_bottleneck_triggered": len(norm_trig),
            "test_normal_bottleneck_by_weakest_dimension": dict(sorted(norm_by_dim.items())),
            "hidden_risk_catches_anomalous_cycles_linear_ge_70": len(anom_hidden),
            "hidden_risk_catches_normal_cycles_linear_ge_70": len(norm_hidden),
            "hidden_risk_examples": [
                {
                    "sample": r["sample"],
                    "category": r["category"],
                    "linear_aq": r["linear_aq"],
                    "bottleneck_adjusted_aq": r["bottleneck_adjusted_aq"],
                    "bottleneck_alert": r["bottleneck_alert"],
                }
                for r in anom_hidden[:10]
            ],
            "anomaly_categories_with_aggregate_bottleneck_triggered": len(cat_agg_trig),
            "note_on_hidden_risk_ceiling": (
                "With Failure detection (weight 18) and Collective learning (weight 16) honestly held at "
                "50.0 (not observable), maximum possible Linear AQ is 83.00, so cycles with severe "
                "multi-dimension drops usually fall below Linear 70 already."
            ),
        },
    }


def extract_from_parquet(parquet_path, out_derived_path=DEFAULT_DERIVED):
    """Verify the pinned 100 Hz parquet and extract examples/voraus_derived.json.

    Requires pyarrow and numpy (used only for offline extraction, never in CI).
    """
    import numpy as np  # local optional import
    import pyarrow.parquet as pq  # local optional import

    actual_bytes = os.path.getsize(parquet_path)
    if actual_bytes != DATASET_BYTES:
        raise ValueError("parquet size mismatch: expected %d, got %d" % (DATASET_BYTES, actual_bytes))
    actual_sha = sha256_file(parquet_path)
    if actual_sha != DATASET_SHA256:
        raise ValueError("parquet SHA-256 mismatch: expected %s, got %s" % (DATASET_SHA256, actual_sha))

    t = pq.read_table(parquet_path)
    samples = t["sample"].to_numpy()
    anomalies = t["anomaly"].to_numpy()
    categories = t["category"].to_numpy()
    settings = t["setting"].to_numpy()

    changes = np.where(np.diff(samples) != 0)[0] + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(samples)]))
    n_cycles = len(starts)

    sample_ids = np.array([int(samples[s]) for s in starts])
    cat_arr = np.array([int(categories[s]) for s in starts])
    var_arr = np.array([int(settings[s]) for s in starts])
    anom_arr = np.array([int(anomalies[s]) for s in starts])
    is_train = (var_arr == TRAIN_VARIANT_ID)

    # Strictly machine data channels (NO auxiliary/meta columns)
    channels = []
    for j in range(1, 7):
        tp = t[f"target_position_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        jp = t[f"joint_position_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        tv = t[f"target_velocity_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        jv = t[f"joint_velocity_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        ta = t[f"torque_sensor_a_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        mt = t[f"motor_torque_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        ct = t[f"computed_torque_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        tt = t[f"target_torque_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        iq = t[f"motor_iq_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        mid = t[f"motor_id_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        pel = t[f"power_motor_el_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)
        pmech = t[f"power_motor_mech_{j}"].to_numpy(zero_copy_only=False).astype(np.float64)

        channels.append((f"tq_motor_res_{j}", mt - ct, j, "contain", CHANNEL_FLOORS["tq_motor_res"]))
        channels.append((f"tq_sens_res_{j}", ta - ct, j, "contain", CHANNEL_FLOORS["tq_sens_res"]))
        channels.append((f"tq_cmd_res_{j}", mt - tt, j, "contain", CHANNEL_FLOORS["tq_cmd_res"]))
        channels.append((f"motor_iq_{j}", iq, j, "contain", CHANNEL_FLOORS["motor_iq"]))
        channels.append((f"motor_id_{j}", mid, j, "contain", CHANNEL_FLOORS["motor_id"]))
        channels.append((f"power_loss_{j}", pel - pmech, j, "contain", CHANNEL_FLOORS["power_loss"]))
        channels.append((f"pos_err_{j}", np.abs(tp - jp), j, "track", CHANNEL_FLOORS["pos_err"]))
        channels.append((f"vel_err_{j}", np.abs(tv - jv), j, "track", CHANNEL_FLOORS["vel_err"]))

    for c in ["robot_current", "io_current", "system_current"]:
        arr = t[c].to_numpy(zero_copy_only=False).astype(np.float64)
        channels.append((c, arr, 0, "contain", CHANNEL_FLOORS[c]))

    jp_arrays = [t[f"joint_position_{j}"].to_numpy(zero_copy_only=False).astype(np.float64) for j in range(1, 7)]

    n_ch = len(channels)
    full_rms = np.zeros((n_cycles, n_ch), dtype=np.float64)
    end_rms = np.zeros((n_cycles, n_ch), dtype=np.float64)
    end_pose = np.zeros((n_cycles, 6), dtype=np.float64)
    cyc_len = np.zeros(n_cycles, dtype=np.float64)

    for ci, (s, e) in enumerate(zip(starts, ends)):
        L = int(e - s)
        cyc_len[ci] = float(L)
        pcut = int(e - min(END_POSE_FRAMES, L))
        for j in range(6):
            end_pose[ci, j] = float(jp_arrays[j][pcut:e].mean())

    for chi, (_, arr, _, _, _) in enumerate(channels):
        for ci, (s, e) in enumerate(zip(starts, ends)):
            L = int(e - s)
            cut = int(e - max(1, int(END_WINDOW_FRACTION * L)))
            seg = arr[s:e]
            eseg = arr[cut:e]
            full_rms[ci, chi] = math.sqrt(float(np.mean(seg * seg)))
            end_rms[ci, chi] = math.sqrt(float(np.mean(eseg * eseg)))

    # Fit envelopes STRICTLY on training normal (PRE_A, n=948)
    floors = np.array([c[4] for c in channels])

    def _fit_exc(mat, flr):
        p01 = np.percentile(mat[is_train], 1, axis=0)
        p99 = np.percentile(mat[is_train], 99, axis=0)
        hw = np.maximum((p99 - p01) / 2.0, flr)
        return np.maximum(0.0, np.maximum(p01 - mat, mat - p99)) / hw

    exc_full = _fit_exc(full_rms, floors)
    exc_end = _fit_exc(end_rms, floors)
    exc_pose = _fit_exc(end_pose, np.full(6, CHANNEL_FLOORS["end_pose"]))
    exc_len = _fit_exc(cyc_len[:, None], np.array([CHANNEL_FLOORS["cycle_frames"]]))[:, 0]

    contain_idx = [i for i, c in enumerate(channels) if c[3] == "contain"]
    track_idx = [i for i, c in enumerate(channels) if c[3] == "track"]

    e_contain = exc_full[:, contain_idx].max(axis=1)
    e_end = exc_end[:, contain_idx].max(axis=1)
    e_useful = np.maximum(exc_full[:, track_idx].max(axis=1), np.maximum(exc_pose.max(axis=1), exc_len))

    axis_dep = np.zeros((n_cycles, 6), dtype=bool)
    for j in range(1, 7):
        ax_idx = [i for i, c in enumerate(channels) if c[2] == j]
        axis_dep[:, j - 1] = exc_full[:, ax_idx].max(axis=1) > AXIS_DEPARTURE_THRESHOLD
    dep_counts = axis_dep.sum(axis=1)

    # Compute training-normal reference summary (never mixed into test evaluation)
    train_scored = []
    for ci in range(n_cycles):
        if is_train[ci]:
            train_scored.append(
                score_cycle_features(
                    round(float(e_contain[ci]), 6),
                    round(float(e_end[ci]), 6),
                    round(float(e_useful[ci]), 6),
                    int(dep_counts[ci]),
                )
            )
    train_trig = sum(1 for r in train_scored if r["bottleneck_triggered"])

    test_cycles = []
    for ci in range(n_cycles):
        if not is_train[ci]:
            test_cycles.append([
                int(sample_ids[ci]),
                int(cat_arr[ci]),
                int(var_arr[ci]),
                int(anom_arr[ci]),
                round(float(e_contain[ci]), 6),
                round(float(e_end[ci]), 6),
                round(float(e_useful[ci]), 6),
                int(dep_counts[ci]),
            ])
    test_cycles.sort(key=lambda r: r[0])

    derived = {
        "schema_version": "1.0.0",
        "disclaimer": DISCLAIMER,
        "derived_from": {
            "dataset": DATASET_NAME,
            "url": DATASET_URL,
            "filename": DATASET_FILE,
            "bytes": DATASET_BYTES,
            "sha256": DATASET_SHA256,
            "repository": REPO_URL,
            "repo_commit": REPO_COMMIT,
            "license": DATASET_LICENSE,
        },
        "train_normal_summary": {
            "variant": "PRE_A",
            "variant_id": TRAIN_VARIANT_ID,
            "cycles": len(train_scored),
            "mean_linear_aq": _r(_mean(r["linear_raw"] for r in train_scored)),
            "mean_bottleneck_adjusted_aq": _r(_mean(r["adjusted_raw"] for r in train_scored)),
            "bottleneck_triggered": train_trig,
            "note": "Used exclusively to learn [P1, P99] normal envelopes; excluded from test metrics.",
        },
        "columns": [
            "sample", "category", "variant", "anomaly",
            "e_contain", "e_end", "e_useful", "departed_axes",
        ],
        "test_cycles": test_cycles,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_derived_path)), exist_ok=True)
    with open(out_derived_path, "w", encoding="utf-8") as f:
        json.dump(derived, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return derived


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster v1.0 voraus-AD validation — " + COPYRIGHT)
    p.add_argument("--derived", default=DEFAULT_DERIVED,
                   help="path to derived offline table (default: examples/voraus_derived.json)")
    p.add_argument("--extract-parquet", default=None,
                   help="optional path to pinned voraus-ad-dataset-100hz.parquet to regenerate derived table")
    p.add_argument("--out", default=DEFAULT_OUT,
                   help="output path for validation report JSON (default: examples/real_world_voraus_validation.json)")
    args = p.parse_args(argv)

    if args.extract_parquet:
        derived = extract_from_parquet(args.extract_parquet, out_derived_path=args.derived)
        loaded = "extracted from verified parquet (%s)" % os.path.basename(args.extract_parquet)
    else:
        with open(args.derived, "r", encoding="utf-8") as f:
            derived = json.load(f)
        loaded = "committed derived table (%s)" % os.path.basename(args.derived)

    report = build_report(derived, loaded_from=loaded)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    det = report["detection_vs_false_alarm"]["overall_detection_anomalous"]
    fa = report["detection_vs_false_alarm"]["overall_false_alarm_normal"]
    sep = report["separation"]
    print(
        "voraus-AD validation written to %s | test=%d (%d anom, %d norm) | "
        "det=%d/%d (%.2f%%, 95%% CI %.2f-%.2f%%) | FA=%d/%d (%.2f%%, 95%% CI %.2f-%.2f%%) | "
        "gap: linear %.2f -> adjusted %.2f"
        % (
            args.out,
            report["records"]["test_cycles_total"],
            report["records"]["test_anomalous_cycles"],
            report["records"]["test_normal_cycles"],
            det["k"], det["n"], det["rate_pct"], det["ci95_low_pct"], det["ci95_high_pct"],
            fa["k"], fa["n"], fa["rate_pct"], fa["ci95_low_pct"], fa["ci95_high_pct"],
            sep["linear_gap_normal_minus_anomalous"],
            sep["adjusted_gap_normal_minus_anomalous"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
