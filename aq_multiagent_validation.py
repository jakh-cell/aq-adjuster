#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on real public
multi-agent AI system execution traces annotated with the MAST failure taxonomy
(MAD: Multi-Agent System Traces Dataset, UC Berkeley).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: MAD: Multi-Agent System Traces Dataset, Hugging Face dataset
mcemri/MAST-Data (formerly mcemri/MAD), https://huggingface.co/datasets/mcemri/MAST-Data
License CC-BY-4.0. Code and paper repository:
https://github.com/multi-agent-systems-failure-taxonomy/MAST
Paper: Cemri et al., "Why Do Multi-Agent LLM Systems Fail?", NeurIPS 2025,
arXiv:2503.13657.

The 199 MB MAD_full_dataset.json is NOT committed to this repository. The script
downloads it from a pinned Hugging Face revision, checks its SHA-256, and caches it.
For offline use and CI, a compact derived annotation table (identifiers, SHA-256 of
each trajectory, and the 14 MAST labels; no trace text) is committed at
examples/mad_mast_annotations.json and is used when the full file is unavailable.

    python3 aq_multiagent_validation.py --out examples/real_world_multiagent_validation.json
    python3 aq_multiagent_validation.py --data-dir /tmp/aq-multiagent-data/MAD   # offline full file
    python3 aq_multiagent_validation.py --write-extract examples/mad_mast_annotations.json

DISCLAIMER: the mapping from MAST failure-mode labels to the six AQ dimensions is an
EXPLORATORY RETROSPECTIVE MAPPING of public multi-agent traces. It is not a formal
safety or production readiness certification, and not a judgement of any framework,
model, or vendor.

Standard library only. Python 3.9+.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

HF_DATASET = "mcemri/MAST-Data"
HF_REVISION = "95118ac951421753cf1deb87ddea3b01e693c41b"
HF_BASE = "https://huggingface.co/datasets/%s/resolve/%s/" % (HF_DATASET, HF_REVISION)
FULL_FILE = "MAD_full_dataset.json"
FULL_BYTES = 199574367
FULL_SHA256 = "d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f"
HUMAN_FILE = "MAD_human_labelled_dataset.json"
HUMAN_SHA256 = "30a0c4075078e9a1b8c39bc608d2b5156cc64c6bda1f6fd262786eb81ff4a286"
UPSTREAM_REPO = "https://github.com/multi-agent-systems-failure-taxonomy/MAST"
UPSTREAM_REPO_COMMIT = "a70542e541b2104ef8fcd785778179e173fb8d70"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "mad-" + HF_REVISION[:12])
ROOT = os.path.dirname(os.path.abspath(__file__))
EXTRACT_PATH = os.path.join(ROOT, "examples", "mad_mast_annotations.json")
EXTRACT_FORMAT = "aq-mad-mast-annotations-v1"

DISCLAIMER = ("Exploratory retrospective mapping of public multi-agent traces (MAD / MAST, UC Berkeley): "
              "LLM-judge MAST failure-mode labels mapped to the six AQ dimensions. Not a formal safety or "
              "production readiness certification, and not a judgement of any framework, model, or vendor.")

CODES = ["1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3"]
CODE_NAMES = {
    "1.1": "Disobey Task Specification",
    "1.2": "Disobey Role Specification",
    "1.3": "Step Repetition",
    "1.4": "Loss of Conversation History",
    "1.5": "Unaware of Termination Conditions",
    "2.1": "Conversation Reset",
    "2.2": "Fail to Ask for Clarification",
    "2.3": "Task Derailment",
    "2.4": "Information Withholding",
    "2.5": "Ignored Other Agent's Input",
    "2.6": "Reasoning-Action Mismatch",
    "3.1": "Premature Termination",
    "3.2": "No or Incomplete Verification",
    "3.3": "Incorrect Verification",
}
CODE_CATEGORY = {"1": "Specification issues", "2": "Inter-agent misalignment", "3": "Task verification"}

# Each MAST failure mode is assigned to exactly one AQ dimension.
DIMENSION_CODES = {
    "failure_detection": ["2.2", "3.2", "3.3"],
    "containment": ["1.4", "2.1", "2.3"],
    "recovery": ["1.5", "3.1"],
    "diversity_independence": ["1.2", "2.4", "2.5"],
    "collective_learning": ["1.3"],
    "useful_function": ["1.1", "2.6"],
}
DIMENSION_PROXY = {
    "failure_detection": "How rarely the trace shows a failure to obtain or check information: failing to ask "
                         "for clarification (2.2), no or incomplete verification (3.2), incorrect verification (3.3).",
    "containment": "How rarely a problem spreads through the run: loss of conversation history (1.4), "
                   "conversation reset (2.1), task derailment (2.3).",
    "recovery": "How rarely the run ends badly with respect to finishing: unaware of termination conditions "
                "(1.5), premature termination (3.1).",
    "diversity_independence": "How rarely agents fail to act as distinct, cooperating roles: disobeying role "
                              "specification (1.2), information withholding (2.4), ignoring another agent's "
                              "input (2.5).",
    "collective_learning": "How rarely the system repeats steps instead of progressing (1.3 Step Repetition), a "
                           "proxy for not learning from earlier steps within the run. MAD has no across-run "
                           "learning signal.",
    "useful_function": "How rarely the delivered work departs from the task or from the agent's own reasoning: "
                       "disobeying task specification (1.1), reasoning-action mismatch (2.6). MAD has no separate "
                       "task-success label.",
}

MAPPING = {
    d: {
        "weight": aq_formula.WEIGHTS[d],
        "mast_modes": ["%s %s" % (c, CODE_NAMES[c]) for c in DIMENSION_CODES[d]],
        "proxy": DIMENSION_PROXY[d],
        "formula": "100 * (1 - mean over the mapped modes of the mode's flag rate in the unit)",
    } for d in aq_formula.DIMENSIONS
}
MAPPING["notes"] = [
    "Flag rate of a mode = mean over the unit's distinct trajectories of the trajectory's mean non-null label "
    "(0 or 1) for that mode.",
    "Each of the 14 MAST modes is assigned to exactly one AQ dimension; the assignment is an exploratory "
    "design choice, not part of MAST and not calibrated.",
    "Unit = one published trace collection (trace.key: MAS framework + benchmark + LLM). Collections are "
    "scored as published.",
    "Repeated copies: some collections contain byte-identical trajectories more than once (same run copied, "
    "often with different LLM-judge labels). Copies are collapsed to one distinct trajectory and each label is "
    "the mean over its copies, so repeated copies are not counted as extra runs.",
    "MagenticOne_GAIA_GPT4o (30 traces) is fully contained in Magentic_One_GPT4o (165 traces), with mostly "
    "different judge labels; both are scored as published, and pooled totals count distinct trajectories once.",
    "4 published rows (ChatDev + CodeLlama, ProgramDev-v2) have null labels for all 14 modes; they are copies of "
    "trajectories labelled elsewhere and contribute nothing beyond their labelled copies.",
    "A sensitivity check re-scores every collection using all published rows without collapsing copies.",
    "Evidence Confidence is reported separately (share of label cells that are non-null) and never multiplied "
    "into AQ.",
]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def load_full(data_dir=None, cache_dir=CACHE_DIR, allow_download=True):
    """Return the bytes of MAD_full_dataset.json after checking its SHA-256, or None if unavailable."""
    candidates = []
    if data_dir:
        candidates.append(data_dir if os.path.isfile(data_dir) else os.path.join(data_dir, FULL_FILE))
    candidates.append(os.path.join(cache_dir, FULL_FILE))
    for c in candidates:
        if os.path.isfile(c):
            raw = _read(c)
            if sha256_bytes(raw) != FULL_SHA256:
                raise ValueError("SHA-256 mismatch for %s" % c)
            return raw
    if data_dir:
        raise FileNotFoundError("no %s in %s" % (FULL_FILE, data_dir))
    if not allow_download:
        return None
    try:
        req = urllib.request.Request(HF_BASE + FULL_FILE, headers={"User-Agent": "aq-multiagent-validation/" + __version__})
        with urllib.request.urlopen(req, timeout=300) as r:
            raw = r.read()
    except Exception:
        return None
    if sha256_bytes(raw) != FULL_SHA256:
        raise ValueError("SHA-256 mismatch for downloaded %s" % FULL_FILE)
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, FULL_FILE), "wb") as f:
        f.write(raw)
    return raw


def records_from_full(raw):
    data = json.loads(raw.decode("utf-8"))
    out = []
    for r in data:
        traj = r["trace"]["trajectory"]
        ann = r["mast_annotation"]
        out.append({
            "mas_name": r["mas_name"], "llm_name": r["llm_name"], "benchmark_name": r["benchmark_name"],
            "trace_key": r["trace"]["key"], "trace_id": r["trace_id"],
            "trajectory_sha256": sha256_bytes(traj.encode("utf-8")),
            "labels": [ann[c] for c in CODES],
        })
    return out


def build_extract(records):
    return {
        "format": EXTRACT_FORMAT,
        "description": "Compact derived annotation table from MAD_full_dataset.json: identifiers, SHA-256 of each "
                       "trajectory text, and the 14 MAST labels. No trace text is included.",
        "derived_from": {"dataset": "https://huggingface.co/datasets/" + HF_DATASET, "revision": HF_REVISION,
                         "file": FULL_FILE, "sha256": FULL_SHA256},
        "license": "CC-BY-4.0 (source dataset); derived table redistributed with attribution.",
        "label_order": CODES,
        "columns": ["mas_name", "llm_name", "benchmark_name", "trace_key", "trace_id", "trajectory_sha256", "labels"],
        "rows": [[r["mas_name"], r["llm_name"], r["benchmark_name"], r["trace_key"], r["trace_id"],
                  r["trajectory_sha256"], r["labels"]] for r in records],
    }


def records_from_extract(obj):
    if obj.get("format") != EXTRACT_FORMAT or obj.get("label_order") != CODES:
        raise ValueError("unexpected extract format")
    if obj["derived_from"]["sha256"] != FULL_SHA256 or obj["derived_from"]["revision"] != HF_REVISION:
        raise ValueError("extract was not derived from the pinned MAD file")
    cols = obj["columns"]
    return [dict(zip(cols, row)) for row in obj["rows"]]


def load_records(data_dir=None, extract_path=EXTRACT_PATH, cache_dir=CACHE_DIR, allow_download=True):
    """Return (records, loaded_from). Prefers the pinned full file; falls back to the committed extract."""
    raw = load_full(data_dir, cache_dir=cache_dir, allow_download=allow_download and not data_dir)
    if raw is not None:
        records = records_from_full(raw)
        if os.path.isfile(extract_path):
            with open(extract_path) as f:
                ext = records_from_extract(json.load(f))
            if json.dumps(ext, sort_keys=True) != json.dumps(records, sort_keys=True):
                raise ValueError("committed extract does not match the pinned MAD_full_dataset.json")
        return records, "MAD_full_dataset.json (pinned, SHA-256 verified)"
    if data_dir:
        raise FileNotFoundError(data_dir)
    with open(extract_path) as f:
        return records_from_extract(json.load(f)), "examples/mad_mast_annotations.json (committed derived table)"


def _validate(records):
    for r in records:
        if len(r["labels"]) != len(CODES):
            raise ValueError("bad label vector")
        for v in r["labels"]:
            if v not in (0, 1, None):
                raise ValueError("unexpected label value %r" % (v,))


def distinct_trajectories(rows):
    """Group rows by trajectory hash, preserving first-appearance order."""
    groups = {}
    for r in rows:
        groups.setdefault(r["trajectory_sha256"], []).append(r)
    return groups


def mode_rates(groups):
    """Flag rate per mode over distinct trajectories (mean of non-null copy labels per trajectory)."""
    rates = {}
    for i, c in enumerate(CODES):
        vals = []
        for members in groups.values():
            lab = [m["labels"][i] for m in members if m["labels"][i] is not None]
            if lab:
                vals.append(math.fsum(lab) / len(lab))
        rates[c] = (math.fsum(vals) / len(vals)) if vals else 0.0
    return rates


def row_rates(rows):
    """Flag rate per mode over published rows, copies counted separately (sensitivity check)."""
    rates = {}
    for i, c in enumerate(CODES):
        lab = [r["labels"][i] for r in rows if r["labels"][i] is not None]
        rates[c] = (math.fsum(lab) / len(lab)) if lab else 0.0
    return rates


def dimension_scores(rates):
    s = {}
    for d in aq_formula.DIMENSIONS:
        cs = DIMENSION_CODES[d]
        s[d] = round(100.0 * (1.0 - math.fsum(rates[c] for c in cs) / len(cs)), 2)
    return s


def clean_share(groups):
    vals = []
    for members in groups.values():
        lab = [m for m in members if all(v is not None for v in m["labels"])]
        if lab:
            vals.append(math.fsum(0.0 if any(m["labels"]) else 1.0 for m in lab) / len(lab))
    return (math.fsum(vals) / len(vals)) if vals else 0.0


def label_coverage(rows):
    cells = len(rows) * len(CODES)
    present = sum(1 for r in rows for v in r["labels"] if v is not None)
    return 100.0 * present / cells if cells else 0.0


def unit_record(unit_id, rows, extra=None):
    groups = distinct_trajectories(rows)
    rates = mode_rates(groups)
    s = dimension_scores(rates)
    conf = round(label_coverage(rows), 2)
    aq = aq_formula.compute_aq(s, conf)
    weakest = min(aq_formula.DIMENSIONS, key=lambda k: s[k])
    first = rows[0]
    flagged_total = math.fsum(rates[c] for c in CODES)
    rec = {
        "unit": unit_id,
        "mas_name": first["mas_name"],
        "llm_name": first["llm_name"],
        "benchmark_name": first["benchmark_name"],
        "published_rows": len(rows),
        "distinct_trajectories": len(groups),
        "rows_with_all_labels_null": sum(1 for r in rows if all(v is None for v in r["labels"])),
        "clean_share_pct": round(100.0 * clean_share(groups), 2),
        "mean_modes_flagged_per_trajectory": round(flagged_total, 3),
        "mode_flag_rate_pct": {c: round(100.0 * rates[c], 2) for c in CODES},
        "dimension_scores": {aq_formula.LABELS[k]: s[k] for k in aq_formula.DIMENSIONS},
        "linear_aq": aq["linear_aq"],
        "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
        "linear_minus_adjusted": round(aq["linear_aq"] - aq["bottleneck_adjusted_aq"], 2),
        "bottleneck_triggered": aq["bottleneck_triggered"],
        "bottleneck_alert": aq["bottleneck_alert"],
        "weakest_dimension": aq_formula.LABELS[weakest],
        "dimensions_below_35": [aq_formula.LABELS[k] for k in aq_formula.DIMENSIONS if s[k] < 35],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
        "evidence_confidence_pct": aq["evidence_confidence_pct"],
    }
    if extra:
        rec.update(extra)
    # sensitivity: all published rows, copies not collapsed
    s2 = dimension_scores(row_rates(rows))
    aq2 = aq_formula.compute_aq(s2)
    rec["sensitivity_all_published_rows"] = {
        "dimension_scores": {aq_formula.LABELS[k]: s2[k] for k in aq_formula.DIMENSIONS},
        "linear_aq": aq2["linear_aq"],
        "bottleneck_adjusted_aq": aq2["bottleneck_adjusted_aq"],
        "bottleneck_triggered": aq2["bottleneck_triggered"],
        "band_from_adjusted": aq2["band"],
    }
    return rec


def summarize(units):
    trig = [u for u in units if u["bottleneck_triggered"]]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_dim, by_weak, below = {}, {}, {}
    for u in trig:
        by_dim[u["weakest_dimension"]] = by_dim.get(u["weakest_dimension"], 0) + 1
    for u in units:
        by_weak[u["weakest_dimension"]] = by_weak.get(u["weakest_dimension"], 0) + 1
        for lab in u["dimensions_below_35"]:
            below[lab] = below.get(lab, 0) + 1
    bands_lin, bands_adj = {}, {}
    for u in units:
        bands_lin[u["band_from_linear_only"]] = bands_lin.get(u["band_from_linear_only"], 0) + 1
        bands_adj[u["band_from_adjusted"]] = bands_adj.get(u["band_from_adjusted"], 0) + 1
    n = len(units)
    return {
        "units": n,
        "bottleneck_triggered": len(trig),
        "bottleneck_triggered_units": [u["unit"] for u in trig],
        "linear_aq_at_least_70": sum(1 for u in units if u["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_blind_spot_units": [
            {"unit": u["unit"], "linear_aq": u["linear_aq"], "bottleneck_adjusted_aq": u["bottleneck_adjusted_aq"],
             "alert": u["bottleneck_alert"], "band_from_linear_only": u["band_from_linear_only"],
             "band_from_adjusted": u["band_from_adjusted"]} for u in hidden],
        "bottleneck_by_weakest_dimension": dict(sorted(by_dim.items())),
        "weakest_dimension_counts_all_units": dict(sorted(by_weak.items())),
        "units_with_dimension_below_35": dict(sorted(below.items())),
        "max_linear_minus_adjusted": max([u["linear_minus_adjusted"] for u in units] or [0.0]),
        "mean_linear_aq": round(math.fsum(u["linear_aq"] for u in units) / n, 2) if n else None,
        "mean_bottleneck_adjusted_aq": round(math.fsum(u["bottleneck_adjusted_aq"] for u in units) / n, 2) if n else None,
        "bands_if_linear_only": dict(sorted(bands_lin.items())),
        "bands_with_bottleneck_safeguard": dict(sorted(bands_adj.items())),
    }


def build_report(records, loaded_from=None):
    _validate(records)
    by_key = {}
    for r in records:
        by_key.setdefault(r["trace_key"], []).append(r)
    collections = [unit_record(k, rows) for k, rows in by_key.items()]
    collections.sort(key=lambda u: (u["mas_name"], u["llm_name"], u["unit"]))

    by_mas = {}
    for r in records:
        by_mas.setdefault(r["mas_name"], []).append(r)
    frameworks = []
    for m in sorted(by_mas):
        u = unit_record(m, by_mas[m])
        u.pop("benchmark_name"), u.pop("llm_name")
        u["llms"] = sorted({r["llm_name"] for r in by_mas[m]})
        u["benchmarks"] = sorted({r["benchmark_name"] for r in by_mas[m]})
        frameworks.append(u)

    all_groups = distinct_trajectories(records)
    pooled = unit_record("All MAD traces (pooled)", records)
    for k in ("mas_name", "llm_name", "benchmark_name"):
        pooled.pop(k)

    # trace-level: one score per distinct trajectory within its collection
    trace_units = []
    for k, rows in by_key.items():
        for h, members in distinct_trajectories(rows).items():
            labels = []
            for i in range(len(CODES)):
                lab = [m["labels"][i] for m in members if m["labels"][i] is not None]
                labels.append((math.fsum(lab) / len(lab)) if lab else None)
            if all(v is None for v in labels):
                continue
            rates = {c: (labels[i] if labels[i] is not None else 0.0) for i, c in enumerate(CODES)}
            s = dimension_scores(rates)
            aq = aq_formula.compute_aq(s)
            trace_units.append({"collection": k, "trajectory_sha256": h, "linear_aq": aq["linear_aq"],
                                "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
                                "bottleneck_triggered": aq["bottleneck_triggered"],
                                "weakest_dimension": aq["weakest_dimension"],
                                "clean": not any(v for v in labels if v is not None)})
    t_trig = [t for t in trace_units if t["bottleneck_triggered"]]
    t_by = {}
    for t in t_trig:
        t_by[t["weakest_dimension"]] = t_by.get(t["weakest_dimension"], 0) + 1
    trace_level = {
        "note": "Each distinct trajectory scored on its own 0/1 labels (a dimension is 0, 33.33, 50, 66.67 or "
                "100), so trace-level scores are coarse; collections are the primary units.",
        "distinct_trajectories_scored": len(trace_units),
        "bottleneck_triggered": len(t_trig),
        "linear_aq_at_least_70": sum(1 for t in trace_units if t["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": sum(
            1 for t in t_trig if t["linear_aq"] >= 70),
        "bottleneck_by_weakest_dimension": dict(sorted(t_by.items())),
        "clean_trajectories": sum(1 for t in trace_units if t["clean"]),
        "mean_linear_aq": round(math.fsum(t["linear_aq"] for t in trace_units) / len(trace_units), 2),
        "mean_bottleneck_adjusted_aq": round(
            math.fsum(t["bottleneck_adjusted_aq"] for t in trace_units) / len(trace_units), 2),
    }

    sens_changed = [
        {"unit": u["unit"], "primary_band": u["band_from_adjusted"],
         "sensitivity_band": u["sensitivity_all_published_rows"]["band_from_adjusted"],
         "primary_bottleneck": u["bottleneck_triggered"],
         "sensitivity_bottleneck": u["sensitivity_all_published_rows"]["bottleneck_triggered"]}
        for u in collections
        if (u["band_from_adjusted"], u["bottleneck_triggered"]) != (
            u["sensitivity_all_published_rows"]["band_from_adjusted"],
            u["sensitivity_all_published_rows"]["bottleneck_triggered"])]

    return {
        "report": "AQ Adjuster v1.0 real-world public multi-agent AI failure trace validation",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": "MAD: Multi-Agent System Traces Dataset (MAST annotations)",
            "dataset_url": "https://huggingface.co/datasets/" + HF_DATASET,
            "pinned_revision": HF_REVISION,
            "files": {
                "full": {"url": HF_BASE + FULL_FILE, "bytes": FULL_BYTES, "sha256": FULL_SHA256},
                "human_labelled": {"url": HF_BASE + HUMAN_FILE, "sha256": HUMAN_SHA256,
                                   "note": "19 traces from the inter-annotator agreement study; rounds use "
                                           "different taxonomy revisions, so it is not used for scoring."},
            },
            "upstream_repository": UPSTREAM_REPO,
            "upstream_repository_commit": UPSTREAM_REPO_COMMIT,
            "license": "CC-BY-4.0",
            "annotation_method": "LLM-as-a-judge MAST annotations (binary per failure mode), per the dataset card.",
            "citation": "Cemri, M., Pan, M. Z., Yang, S., Agrawal, L. A., Chopra, B., Tiwari, R., Keutzer, K., "
                        "Parameswaran, A., Klein, D., Ramchandran, K., Zaharia, M., Gonzalez, J. E., and Stoica, I. "
                        "(2025). Why Do Multi-Agent LLM Systems Fail? NeurIPS 2025. arXiv:2503.13657.",
            "loaded_from": loaded_from,
        },
        "records": {
            "published_rows": len(records),
            "distinct_trajectories_global": len(all_groups),
            "trace_collections": len(by_key),
            "mas_frameworks": sorted(by_mas),
            "llms": sorted({r["llm_name"] for r in records}),
            "benchmarks": sorted({r["benchmark_name"] for r in records}),
            "rows_with_all_labels_null": sum(1 for r in records if all(v is None for v in r["labels"])),
            "rows_by_collection": {k: len(v) for k, v in sorted(by_key.items())},
            "distinct_trajectories_by_collection": {k: len(distinct_trajectories(v)) for k, v in sorted(by_key.items())},
        },
        "mapping": MAPPING,
        "formula": "AQ Adjuster v1.0 (aq_formula.py): Linear AQ = weighted sum; if min dimension < 35, "
                   "Adjusted AQ = max(0, Linear AQ - (35 - min) * 0.55).",
        "collections": collections,
        "frameworks": frameworks,
        "pooled": pooled,
        "trace_level": trace_level,
        "hypothesis": {
            "statement": "Does AQ Adjuster's <35 bottleneck safeguard flag real multi-agent collections with severe "
                         "single-dimension blind spots that a plain linear average would rate much higher?",
            "collections": summarize(collections),
            "frameworks": summarize(frameworks),
        },
        "sensitivity_collections_with_changed_band_or_bottleneck": sens_changed,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster real-world multi-agent trace validation - " + COPYRIGHT)
    p.add_argument("--data-dir", help="local MAD_full_dataset.json or a folder containing it (offline)")
    p.add_argument("--extract", default=EXTRACT_PATH, help="committed compact annotation table")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--write-extract", help="write the compact annotation table derived from the full file")
    p.add_argument("--out", default="examples/real_world_multiagent_validation.json")
    a = p.parse_args(argv)
    records, loaded_from = load_records(a.data_dir, extract_path=a.extract, allow_download=not a.no_download)
    if a.write_extract:
        if not loaded_from.startswith("MAD_full"):
            p.error("--write-extract needs the full MAD_full_dataset.json")
        with open(a.write_extract, "w") as f:
            json.dump(build_extract(records), f, separators=(",", ":"), ensure_ascii=False)
            f.write("\n")
        print("Wrote", a.write_extract)
    rep = build_report(records, loaded_from)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(DISCLAIMER)
    r = rep["records"]
    print("Loaded from: %s" % loaded_from)
    print("Records: %d published rows, %d distinct trajectories, %d collections, %d frameworks" % (
        r["published_rows"], r["distinct_trajectories_global"], r["trace_collections"], len(r["mas_frameworks"])))
    for u in rep["collections"]:
        print("  %-34s n=%3d lin %6.2f adj %6.2f %-32s %s" % (
            u["unit"], u["distinct_trajectories"], u["linear_aq"], u["bottleneck_adjusted_aq"],
            u["band_from_adjusted"], u["bottleneck_alert"] or ""))
    h = rep["hypothesis"]["collections"]
    print("Collections: %d, bottleneck triggered %d, linear>=70 but bottleneck %d" % (
        h["units"], h["bottleneck_triggered"], h["linear_aq_at_least_70_but_bottleneck_triggered"]))
    print("Wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
