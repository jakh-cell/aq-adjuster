#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on real public
DROID (Distributed Robot Interaction Dataset) Franka Panda episode metadata.

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: DROID (Khazatsky et al., RSS 2024, raw 1.0.1), via pinned
metadata-only LeRobot v3.0 Parquet episode tables on Hugging Face:
  - jnogga/droid_success (commit 1fac60878954ad6f6e0652b9c11a50660660c220, CC-BY-4.0)
  - jnogga/droid_failure (commit 4231e59ca9b9fa89b873cfd41d55924a300383ca, CC-BY-4.0)
No videos (MP4/SVO) or trajectory HDF5 files are downloaded or used.

This script runs fully offline from the committed derived aggregate table
examples/droid_derived.json (built from the SHA-256-verified Parquet files).
Standard library only. Python 3.9+. All float totals use math.fsum so output
is bit-identical across Python 3.10, 3.11 and 3.12.

    python3 aq_droid_validation.py --out examples/real_world_droid_validation.json

DISCLAIMER: Exploratory retrospective mapping of public data, not a safety or
certification result.
"""
import argparse
import collections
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

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "droid")
DEFAULT_DERIVED = os.path.join(ROOT, "examples", "droid_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_droid_validation.json")

SUCCESS_REPO = "jnogga/droid_success"
SUCCESS_REVISION = "1fac60878954ad6f6e0652b9c11a50660660c220"
SUCCESS_FILE = "jnogga_droid_success_episodes.parquet"
SUCCESS_URL = (
    "https://huggingface.co/datasets/jnogga/droid_success/resolve/"
    + SUCCESS_REVISION
    + "/meta/episodes/chunk-000/file_000.parquet"
)
SUCCESS_BYTES = 7694840
SUCCESS_SHA256 = "21c100d4a717bb25a3c006e09259623e301b7a399747fcbd0947701d4824a7f2"

FAILURE_REPO = "jnogga/droid_failure"
FAILURE_REVISION = "4231e59ca9b9fa89b873cfd41d55924a300383ca"
FAILURE_FILE = "jnogga_droid_failure_episodes.parquet"
FAILURE_URL = (
    "https://huggingface.co/datasets/jnogga/droid_failure/resolve/"
    + FAILURE_REVISION
    + "/meta/episodes/chunk-000/file_000.parquet"
)
FAILURE_BYTES = 1047508
FAILURE_SHA256 = "bb4aea4325339dce5f2117dd367f361526e8c987bbe696e23e226733da259442"

Z_95 = 1.959963984540054
NEUTRAL_NOT_OBSERVABLE = 50.0
MIN_LAB_MONTH_EPISODES = 30
HIGH_FAILURE_THRESHOLD_PCT = 30.0
LOW_FAILURE_THRESHOLD_PCT = 10.0

DISCLAIMER = (
    "Exploratory retrospective mapping of public data, not a safety or certification result. "
    "Maps DROID (Khazatsky et al., RSS 2024) Franka Panda robot-arm episode metadata to the "
    "six AQ Adjuster v1.0 dimensions; not a formal safety rating, certification, or judgement "
    "of any robotics lab, collector, or hardware platform."
)

MAPPING = {
    "failure_detection": {
        "weight": 18,
        "observable": False,
        "proxy": (
            "NOT DIRECTLY OBSERVABLE in DROID episode metadata. The metadata logs episode outcome, "
            "frame length, timestamps, and camera serials, but no onboard fault-detector alert or "
            "detection latency. Held at an honest neutral default of 50.0 so it never fabricates "
            "strength or falsely trips the <35 bottleneck safeguard."
        ),
        "formula": "50.0 (neutral not-observable default)",
    },
    "containment": {
        "weight": 12,
        "observable": True,
        "proxy": (
            "Failure-duration containment: share of failed episodes that end within the pooled "
            "75th-percentile successful trajectory length (327 frames = 21.8 s at 15 fps), rather "
            "than running long as an uncontained failure overrun."
        ),
        "formula": "100.0 if failures == 0 else 100.0 * (1.0 - fail_overruns_gt_p75 / failures)",
    },
    "recovery": {
        "weight": 22,
        "observable": True,
        "proxy": (
            "Immediate post-failure recovery within active collection sessions: among failed episodes "
            "followed within 10 minutes (600 s) by another episode from the same collector, the share "
            "whose next attempt succeeds."
        ),
        "formula": (
            "50.0 (neutral) if post_fail_transitions == 0 else "
            "100.0 * post_fail_recoveries / post_fail_transitions"
        ),
    },
    "diversity_independence": {
        "weight": 18,
        "observable": True,
        "proxy": (
            "Operational spread across independent human collectors and collection days, using "
            "effective counts exp(H) from Shannon entropy (scaled so >= 4 balanced collectors and "
            ">= 10 balanced days each score 100). Camera/robot rig count is not penalized because "
            "9 of 13 DROID labs operated a single Franka Panda station."
        ),
        "formula": (
            "0.5 * 100 * min(1, ln(eff_collectors) / ln(4)) + "
            "0.5 * 100 * min(1, ln(eff_days) / ln(10))"
        ),
    },
    "collective_learning": {
        "weight": 16,
        "observable": True,
        "proxy": (
            "Chronological success-rate trajectory within the unit: second-half success rate minus "
            "first-half success rate across time-ordered episodes. 50.0 = unchanged."
        ),
        "formula": "clamp(50.0 + 100.0 * (success_rate_second_half - success_rate_first_half))",
    },
    "useful_function": {
        "weight": 14,
        "observable": True,
        "proxy": "Ground-truth episode success rate across all unambiguously labeled episodes in the unit.",
        "formula": "100.0 * successes / episodes",
    },
    "notes": [
        "Only metadata Parquet tables (8.74 MB total) are used; videos (MP4/SVO) and HDF5 trajectories (~1.3+ TiB) are skipped.",
        "36 UUIDs appear in both jnogga/droid_success and jnogga/droid_failure with conflicting labels and are excluded, leaving 66,957 clean episodes (53,246 successes, 13,711 failures).",
        "jnogga/droid_success retains ~89% of raw DROID 1.0.1 successes (those with language instructions and consistent camera resolutions), and jnogga/droid_failure retains ~91% of raw failures; this slight upstream filtering difference is inherited from the source splits.",
        "Two aggregation levels are scored: all 13 labs (1,208 to 18,990 episodes each) and 76 lab-months with at least 30 episodes (1 lab-month, IRIS+2023-10 with 25 episodes, is excluded).",
        "Because Failure detection (weight 18) is held at neutral 50.0, Linear AQ is compressed away from 100; units with strong observed dimensions can still sit below 70 Linear AQ.",
        "Evidence Confidence is reported separately (combining episode exposure up to 500 episodes and 5/6 directly observed dimensions) and is never multiplied into AQ.",
    ],
}


def clamp(x):
    return max(0.0, min(100.0, float(x)))


def sha256_file(path):
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def wilson_95_ci(k, n):
    """Wilson score 95% confidence interval for a binomial proportion k / n."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "low_95": None, "high_95": None}
    p = k / float(n)
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(p, 4),
        "low_95": round(max(0.0, center - half), 4),
        "high_95": round(min(1.0, center + half), 4),
    }


def pearson_r(xs, ys):
    """Pearson product-moment correlation using math.fsum."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    num = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(math.fsum((x - mx) * (x - mx) for x in xs))
    dy = math.sqrt(math.fsum((y - my) * (y - my) for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return round(num / (dx * dy), 4)


def _ranks(vals):
    indexed = sorted(enumerate(vals), key=lambda pair: pair[1])
    out = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_rank
        i = j + 1
    return out


def spearman_rho(xs, ys):
    """Spearman rank correlation using average tie ranks and math.fsum."""
    if len(xs) < 2 or len(ys) != len(xs):
        return None
    return pearson_r(_ranks(xs), _ranks(ys))


def validate_derived(derived):
    """Validate pinned source hashes and schema of examples/droid_derived.json."""
    if not isinstance(derived, dict):
        raise ValueError("derived table must be a JSON object")
    files = derived.get("derived_from", {}).get("files", {})
    s = files.get("success", {})
    f = files.get("failure", {})
    if s.get("sha256") != SUCCESS_SHA256 or s.get("bytes") != SUCCESS_BYTES:
        raise ValueError("pinned success parquet hash/size mismatch in derived table")
    if f.get("sha256") != FAILURE_SHA256 or f.get("bytes") != FAILURE_BYTES:
        raise ValueError("pinned failure parquet hash/size mismatch in derived table")
    if s.get("revision") != SUCCESS_REVISION or f.get("revision") != FAILURE_REVISION:
        raise ValueError("pinned revision mismatch in derived table")
    for req in ("constants", "counts", "labs", "lab_months", "pooled"):
        if req not in derived:
            raise ValueError("missing key in derived table: " + req)
    return derived


def load_derived(derived_path=DEFAULT_DERIVED):
    if not os.path.isfile(derived_path):
        raise FileNotFoundError("missing derived table: " + derived_path)
    with open(derived_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return validate_derived(obj)


def dimension_scores_for_row(row):
    """Compute the 6 AQ dimension scores (0-100) from an aggregate row."""
    episodes = int(row["episodes"])
    successes = int(row["successes"])
    failures = int(row["failures"])
    if episodes <= 0 or successes + failures != episodes:
        raise ValueError("invalid episode counts for unit: " + str(row.get("unit")))

    # 1. Failure detection: not directly observable
    fd = NEUTRAL_NOT_OBSERVABLE

    # 2. Containment: failed episodes contained within pooled p75 successful duration
    if failures == 0:
        containment = 100.0
    else:
        overruns = int(row["fail_overruns_gt_p75"])
        if not 0 <= overruns <= failures:
            raise ValueError("invalid fail_overruns_gt_p75 for unit: " + str(row.get("unit")))
        containment = 100.0 * (1.0 - overruns / float(failures))

    # 3. Recovery: immediate post-failure recovery within 10 min (same collector)
    pf_tot = int(row["post_fail_transitions"])
    pf_rec = int(row["post_fail_recoveries"])
    if pf_tot == 0:
        recovery = NEUTRAL_NOT_OBSERVABLE
    else:
        if not 0 <= pf_rec <= pf_tot:
            raise ValueError("invalid post_fail_recoveries for unit: " + str(row.get("unit")))
        recovery = 100.0 * (pf_rec / float(pf_tot))

    # 4. Diversity & independence: spread across collectors and collection days
    eff_u = max(1.0, float(row["effective_collectors"]))
    eff_d = max(1.0, float(row["effective_days"]))
    div_u = 100.0 * min(1.0, math.log(eff_u) / math.log(4.0))
    div_d = 100.0 * min(1.0, math.log(eff_d) / math.log(10.0))
    diversity = math.fsum([0.5 * div_u, 0.5 * div_d])

    # 5. Collective learning: chronological second-half vs first-half success rate
    h1_n = int(row["first_half_episodes"])
    h1_s = int(row["first_half_successes"])
    h2_n = int(row["second_half_episodes"])
    h2_s = int(row["second_half_successes"])
    if h1_n <= 0 or h2_n <= 0:
        learning = NEUTRAL_NOT_OBSERVABLE
    else:
        delta = (h2_s / float(h2_n)) - (h1_s / float(h1_n))
        learning = clamp(50.0 + 100.0 * delta)

    # 6. Useful function: episode success rate
    useful = 100.0 * (successes / float(episodes))

    return {
        "failure_detection": round(fd, 2),
        "containment": round(containment, 2),
        "recovery": round(recovery, 2),
        "diversity_independence": round(diversity, 2),
        "collective_learning": round(learning, 2),
        "useful_function": round(useful, 2),
    }


def evidence_confidence_for_row(row):
    """Separate exposure + observability confidence (0-100), never multiplied into AQ."""
    episodes = int(row["episodes"])
    exposure_term = min(1.0, episodes / 500.0)
    observability_term = 5.0 / 6.0  # 5 of 6 dimensions directly observed
    return round(100.0 * math.fsum([0.6 * exposure_term, 0.4 * observability_term]), 2)


def score_unit(row):
    dims = dimension_scores_for_row(row)
    ec = evidence_confidence_for_row(row)
    res = aq_formula.compute_aq(dims, evidence_confidence=ec)
    lin = res["linear_aq"]
    adj = res["bottleneck_adjusted_aq"]
    bn = res["bottleneck_triggered"]
    episodes = int(row["episodes"])
    failures = int(row["failures"])
    successes = int(row["successes"])
    fail_rate_pct = round(100.0 * failures / float(episodes), 2)
    succ_rate_pct = round(100.0 * successes / float(episodes), 2)

    below_35 = [
        aq_formula.LABELS[d]
        for d in aq_formula.DIMENSIONS
        if dims[d] < aq_formula.BOTTLENECK_THRESHOLD
    ]
    out = {
        "unit": row["unit"],
        "episodes": episodes,
        "successes": successes,
        "failures": failures,
        "success_rate_pct": succ_rate_pct,
        "failure_rate_pct": fail_rate_pct,
        "unique_collectors": int(row["unique_collectors"]),
        "unique_days": int(row["unique_days"]),
        "unique_rigs": int(row["unique_rigs"]),
        "post_fail_transitions": int(row["post_fail_transitions"]),
        "dimension_scores": {aq_formula.LABELS[d]: dims[d] for d in aq_formula.DIMENSIONS},
        "linear_aq": lin,
        "bottleneck_adjusted_aq": adj,
        "bottleneck_triggered": bn,
        "bottleneck_alert": res["bottleneck_alert"],
        "weakest_dimension": res["weakest_dimension"],
        "dimensions_below_35": below_35,
        "band_from_linear_only": aq_formula.band_for(lin, lin, False),
        "band_from_adjusted": res["band"],
        "evidence_confidence_pct": res["evidence_confidence_pct"],
    }
    if "lab" in row:
        out["lab"] = row["lab"]
    if "month" in row:
        out["month"] = row["month"]
    return out


def summarize_group(units):
    n = len(units)
    bn_units = [u for u in units if u["bottleneck_triggered"]]
    lin70 = [u for u in units if u["linear_aq"] >= 70.0]
    hidden = [u for u in units if u["linear_aq"] >= 70.0 and u["bottleneck_triggered"]]
    wk = collections.Counter(u["weakest_dimension"] for u in bn_units)
    return {
        "units": n,
        "mean_linear_aq": round(math.fsum(u["linear_aq"] for u in units) / n, 2) if n else None,
        "mean_bottleneck_adjusted_aq": round(
            math.fsum(u["bottleneck_adjusted_aq"] for u in units) / n, 2
        )
        if n
        else None,
        "bottleneck_triggered": len(bn_units),
        "bottleneck_rate": round(len(bn_units) / float(n), 4) if n else None,
        "linear_aq_at_least_70": len(lin70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_blind_spot_units": [u["unit"] for u in hidden],
        "bottleneck_by_weakest_dimension": dict(sorted(wk.items())),
    }


def ground_truth_analysis(labs, lab_months):
    def corr_block(units):
        fr = [u["failure_rate_pct"] for u in units]
        lin = [u["linear_aq"] for u in units]
        adj = [u["bottleneck_adjusted_aq"] for u in units]
        return {
            "units": len(units),
            "pearson_r_failure_rate_vs_linear_aq": pearson_r(fr, lin),
            "pearson_r_failure_rate_vs_adjusted_aq": pearson_r(fr, adj),
            "spearman_rho_failure_rate_vs_linear_aq": spearman_rho(fr, lin),
            "spearman_rho_failure_rate_vs_adjusted_aq": spearman_rho(fr, adj),
        }

    hi = [u for u in lab_months if u["failure_rate_pct"] >= HIGH_FAILURE_THRESHOLD_PCT]
    lo = [u for u in lab_months if u["failure_rate_pct"] < LOW_FAILURE_THRESHOLD_PCT]

    hi_bn = sum(1 for u in hi if u["bottleneck_triggered"])
    lo_bn = sum(1 for u in lo if u["bottleneck_triggered"])

    perf_dims = {"Containment", "Recovery", "Collective learning", "Useful function"}
    hi_perf_bn = sum(1 for u in hi if any(d in perf_dims for d in u["dimensions_below_35"]))
    lo_perf_bn = sum(1 for u in lo if any(d in perf_dims for d in u["dimensions_below_35"]))

    mean_lin_hi = round(math.fsum(u["linear_aq"] for u in hi) / len(hi), 2)
    mean_lin_lo = round(math.fsum(u["linear_aq"] for u in lo) / len(lo), 2)
    mean_adj_hi = round(math.fsum(u["bottleneck_adjusted_aq"] for u in hi) / len(hi), 2)
    mean_adj_lo = round(math.fsum(u["bottleneck_adjusted_aq"] for u in lo) / len(lo), 2)

    return {
        "correlations": {
            "labs": corr_block(labs),
            "lab_months": corr_block(lab_months),
        },
        "lab_month_high_vs_low_failure": {
            "high_failure_definition": "failure_rate_pct >= %.1f%%" % HIGH_FAILURE_THRESHOLD_PCT,
            "low_failure_definition": "failure_rate_pct < %.1f%%" % LOW_FAILURE_THRESHOLD_PCT,
            "high_failure_units": len(hi),
            "low_failure_units": len(lo),
            "all_dimensions_bottleneck": {
                "high_failure_detection": wilson_95_ci(hi_bn, len(hi)),
                "low_failure_false_alarm": wilson_95_ci(lo_bn, len(lo)),
            },
            "performance_dimensions_only_bottleneck": {
                "dimensions_included": sorted(perf_dims),
                "note": (
                    "Excludes Diversity & independence so readers can see how much of the "
                    "low-failure trigger rate comes from single-collector monthly concentration "
                    "versus operational failure behaviour."
                ),
                "high_failure_detection": wilson_95_ci(hi_perf_bn, len(hi)),
                "low_failure_false_alarm": wilson_95_ci(lo_perf_bn, len(lo)),
            },
            "mean_scores": {
                "high_failure_mean_linear_aq": mean_lin_hi,
                "low_failure_mean_linear_aq": mean_lin_lo,
                "linear_aq_gap_low_minus_high": round(mean_lin_lo - mean_lin_hi, 2),
                "high_failure_mean_adjusted_aq": mean_adj_hi,
                "low_failure_mean_adjusted_aq": mean_adj_lo,
                "adjusted_aq_gap_low_minus_high": round(mean_adj_lo - mean_adj_hi, 2),
            },
        },
    }


def build_report(derived, loaded_from="examples/droid_derived.json (committed derived table)"):
    validate_derived(derived)
    labs = [score_unit(r) for r in derived["labs"]]
    lab_months = [score_unit(r) for r in derived["lab_months"]]
    pooled = score_unit(derived["pooled"])

    return {
        "report": "AQ Adjuster v1.0 real-world public robotics dataset validation (DROID)",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset (raw 1.0.1 metadata)",
            "paper_url": "https://www.roboticsproceedings.org/rss20/p120.pdf",
            "code_repository": "https://github.com/droid-dataset/droid",
            "raw_release_bucket": "gs://gresearch/robotics/droid_raw/1.0.1/",
            "metadata_sources": {
                "success": {
                    "repo": SUCCESS_REPO,
                    "revision": SUCCESS_REVISION,
                    "path": "meta/episodes/chunk-000/file_000.parquet",
                    "url": SUCCESS_URL,
                    "bytes": SUCCESS_BYTES,
                    "sha256": SUCCESS_SHA256,
                },
                "failure": {
                    "repo": FAILURE_REPO,
                    "revision": FAILURE_REVISION,
                    "path": "meta/episodes/chunk-000/file_000.parquet",
                    "url": FAILURE_URL,
                    "bytes": FAILURE_BYTES,
                    "sha256": FAILURE_SHA256,
                },
            },
            "license": "CC-BY-4.0 (per Hugging Face dataset cards for jnogga/droid_success and jnogga/droid_failure)",
            "citation": (
                "Khazatsky, A., Pertsch, K., Nair, S., Balakrishna, A., Dasari, S., Karamcheti, S., "
                "Nasiriany, S., Srirama, M. K., Chen, L. Y., Ellis, K., et al. (2024). "
                "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset. "
                "Robotics: Science and Systems (RSS) 2024. arXiv:2403.12945."
            ),
            "skipped_data": (
                "All RGB/stereo video files (MP4/SVO) and HDF5 trajectory files (~1.3+ TiB) were "
                "skipped; only the 8.74 MB episode metadata Parquet tables were downloaded."
            ),
            "loaded_from": loaded_from,
        },
        "records": {
            "constants": derived["constants"],
            "counts": derived["counts"],
            "excluded_lab_months": derived["excluded_lab_months"],
        },
        "mapping": MAPPING,
        "formula": (
            "AQ Adjuster v1.0 (aq_formula.py): Linear AQ = weighted sum [18,12,22,18,16,14]; "
            "if min dimension < 35, Adjusted AQ = max(0, Linear AQ - (35 - min) * 0.55)."
        ),
        "labs": labs,
        "lab_months": lab_months,
        "pooled": pooled,
        "ground_truth_analysis": ground_truth_analysis(labs, lab_months),
        "hypothesis": {
            "labs": summarize_group(labs),
            "lab_months": summarize_group(lab_months),
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster v1.0 DROID metadata validation")
    p.add_argument("--derived", default=DEFAULT_DERIVED, help="path to droid_derived.json")
    p.add_argument("--out", default=DEFAULT_OUT, help="output report JSON path")
    args = p.parse_args(argv)

    derived = load_derived(args.derived)
    rep = build_report(derived)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
        f.write("\n")

    h_labs = rep["hypothesis"]["labs"]
    h_lm = rep["hypothesis"]["lab_months"]
    gt = rep["ground_truth_analysis"]["lab_month_high_vs_low_failure"]
    print("Wrote", args.out)
    print(
        "Labs (%d): mean Linear %.2f, mean Adjusted %.2f, <35 alerts %d/%d (%s)"
        % (
            h_labs["units"],
            h_labs["mean_linear_aq"],
            h_labs["mean_bottleneck_adjusted_aq"],
            h_labs["bottleneck_triggered"],
            h_labs["units"],
            h_labs["bottleneck_by_weakest_dimension"],
        )
    )
    print(
        "Lab-months (%d): mean Linear %.2f, mean Adjusted %.2f, <35 alerts %d/%d (%s)"
        % (
            h_lm["units"],
            h_lm["mean_linear_aq"],
            h_lm["mean_bottleneck_adjusted_aq"],
            h_lm["bottleneck_triggered"],
            h_lm["units"],
            h_lm["bottleneck_by_weakest_dimension"],
        )
    )
    print(
        "High-vs-low failure lab-months: Linear gap %.2f, Adjusted gap %.2f"
        % (
            gt["mean_scores"]["linear_aq_gap_low_minus_high"],
            gt["mean_scores"]["adjusted_aq_gap_low_minus_high"],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
