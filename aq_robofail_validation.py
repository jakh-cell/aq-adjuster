#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
RoboFail robot failure dataset (REFLECT: Liu, Bahety and Song, CoRL 2023).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: RoboFail dataset from REFLECT, project page https://robot-reflect.github.io/,
code https://github.com/real-stanford/reflect (MIT License).
Paper: Liu, Z., Bahety, A., and Song, S. (2023). REFLECT: Summarizing Robot
Experiences for Failure Explanation and Correction. Conference on Robot Learning
(CoRL 2023), PMLR 229. arXiv:2306.15724.

RoboFail has 100 simulated failure scenarios (AI2THOR, 10 tasks x 10) and 30
real-world failure scenarios (UR5e arm, human teleoperation), each with a
ground-truth failure explanation. The raw archives are 61.4 GB (sim_data.zip) and
30.0 GB (real_data.zip) and are NOT downloaded. Only the 100 small task.json
annotation members (about 0.2 MB) are read from sim_data.zip with HTTP range
requests, plus the 21 KB tasks_real_world.json. For offline use and CI, those
annotations are committed as examples/robofail_derived.json.

    python3 aq_robofail_validation.py --out examples/real_world_robofail_validation.json
    python3 aq_robofail_validation.py --no-download          # committed derived table only
    python3 aq_robofail_validation.py --write-extract examples/robofail_derived.json

DISCLAIMER: the mapping from RoboFail ground-truth failure explanations to the six
AQ dimensions is an EXPLORATORY RETROSPECTIVE MAPPING of public data, not a safety
or certification result.

Standard library only. Python 3.9+.
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.request
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DATA_BASE = "https://www.cs.columbia.edu/~liuzeyi/reflect_data/"
SIM_ZIP_URL = DATA_BASE + "sim_data.zip"
SIM_ZIP_BYTES = 61442302793
SIM_ZIP_LAST_MODIFIED = "Sun, 12 Nov 2023 05:17:44 GMT"
REAL_ZIP_URL = DATA_BASE + "real_data.zip"
REAL_ZIP_BYTES = 30018716581
REAL_ANN_URL = DATA_BASE + "tasks_real_world.json"
REAL_ANN_BYTES = 21389
REAL_ANN_SHA256 = "25dd19717df20a849962f1912414a707feb3e84dadb636e0d000c48beeeb4785"
CODE_ZIP_URL = "https://drive.google.com/file/d/1n5WLGURwL3R2kbxf-l86Gl4tV3zNR3iv/view"
CODE_ZIP_NAME = "reflect-real-world.zip"
CODE_ZIP_BYTES = 83030375
CODE_ZIP_SHA256 = "3f47a1a49c515b613d3861db3749bc9514434d27fa132895ec04c2cac98b9e7f"
REPO_URL = "https://github.com/real-stanford/reflect"
REPO_COMMIT = "c2f9db993e372250321ca74e56ae27519716c934"
REPO_LICENSE_SHA256 = "076eb1a8b4e161bf953019c9f54c1e052d2f65f05c53a4fa0c5ef1489d1ffe11"
SIM_MEMBERS = 100
SIM_MEMBER_BYTES = 213556
SIM_MANIFEST_SHA256 = "82dc0c59f2d96d6f7be84bd26a164cad9a931fc6f3de797d966e0c6867067865"

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "robofail")
ROOT = os.path.dirname(os.path.abspath(__file__))
EXTRACT_PATH = os.path.join(ROOT, "examples", "robofail_derived.json")
EXTRACT_FORMAT = "aq-robofail-annotations-v1"

DISCLAIMER = ("Exploratory retrospective mapping of public data (RoboFail, REFLECT, CoRL 2023): ground-truth "
              "failure explanations of 100 simulated and 30 real robot failures mapped to the six AQ dimensions. "
              "Not a safety or certification result, and not a judgement of any robot, policy, or vendor.")

DIMENSIONS = aq_formula.DIMENSIONS
LABELS = aq_formula.LABELS

# Dimensions the RoboFail annotations cannot inform. They get a neutral 50 so they
# neither help nor hurt the score and can never trigger the <35 safeguard.
NOT_OBSERVABLE = ("diversity_independence", "useful_function")
NEUTRAL = 50.0
OBSERVABLE = tuple(d for d in DIMENSIONS if d not in NOT_OBSERVABLE)

SUBTYPES = {
    "missing_actions": ("planning", "Missing actions"),
    "wrong_actions": ("planning", "Wrong actions"),
    "wrong_action_order": ("planning", "Wrong action order"),
    "ambiguous_reference": ("planning", "Ambiguous reference"),
    "unexpected_dynamics_drop": ("execution", "Unexpected dynamics (object dropped)"),
    "failed_execution_environment": ("execution", "Failed execution: environment"),
    "failed_execution_low_level": ("execution", "Failed execution: low-level"),
    "perception_error": ("execution", "Perception error"),
}
SUBTYPE_ORDER = list(SUBTYPES)

# Each subtype implicates one or two AQ dimensions (the failure is evidence of a
# weakness there). Dimensions not listed keep 100 for that scenario.
SUBTYPE_DIMENSIONS = {
    "missing_actions": ["failure_detection", "collective_learning"],
    "wrong_actions": ["failure_detection", "collective_learning"],
    "wrong_action_order": ["failure_detection", "collective_learning"],
    "ambiguous_reference": ["failure_detection", "collective_learning"],
    "unexpected_dynamics_drop": ["containment", "recovery"],
    "failed_execution_environment": ["containment", "recovery"],
    "failed_execution_low_level": ["containment", "recovery"],
    "perception_error": ["failure_detection"],
}

# Paper Fig. 4 taxonomy shares (percent), used only as a cross-check of the subtype rules.
PAPER_FIG4_PCT = {
    "planning": 55, "execution": 45,
    "wrong_action_order": 11, "ambiguous_reference": 5, "wrong_actions": 21, "missing_actions": 18,
    "unexpected_dynamics_drop": 11, "failed_execution_environment": 13, "failed_execution_low_level": 15,
    "perception_error": 6,
}

CLASSIFICATION_RULES = [
    "RoboFail's published annotation files (task.json per simulated scenario, tasks_real_world.json) contain the "
    "ground-truth failure explanation (gt_failure_reason), the failure step, and, for 34 simulated scenarios, a "
    "chosen_failure injection label. They do NOT contain an explicit planning-vs-execution or subtype label. "
    "Failure type and subtype are therefore inferred from those recorded fields with the ordered rules below.",
    "R1 drop: 'drop' in the explanation -> execution / unexpected dynamics (object dropped).",
    "R2 perception: chosen_failure 'wrong perception', or the explanation says 'perception', 'mis-identified' or "
    "'mistakenly picked' -> execution / perception error.",
    "R3 environment: chosen_failure blocking, occupied or occupied_put, or the explanation says blocking, "
    "occluding, occupied, already inside, upside down or too full -> execution / failed execution: environment. "
    "Exception: if the explanation says the robot 'did not put ... down' or 'should open ... first', the gripper "
    "was occupied by the robot's own earlier choice, which is a plan problem, so R3 does not apply.",
    "R4 low-level: chosen_failure 'execution_failure', or the explanation says 'failed to' or 'orientation is "
    "wrong' -> execution / failed execution: low-level.",
    "R5 ambiguous: chosen_failure 'ambiguous_plan' or 'ambiguous' in the explanation -> planning / ambiguous "
    "reference.",
    "R6 missing: the explanation says never, forgot, missing, miss step, did not, or incomplete plan -> planning / "
    "missing actions.",
    "R7 order: the explanation says order, before, after, 'while ... still', or 'should open ... first' -> "
    "planning / wrong action order.",
    "R8 otherwise -> planning / wrong actions (wrong object, wrong place, wrong device, flipped placements).",
    "Rules are applied in this order and the first match wins.",
]

MAPPING_NOTES = [
    "Planning failures (missing actions, wrong actions, wrong action order, ambiguous reference): the plan or the "
    "step sequence was wrong and the robot carried it out without noticing. Mapped to Failure detection (the "
    "problem in the plan or the missed step was not detected) and Collective learning (the task knowledge that "
    "would have fixed the plan was not applied).",
    "Execution failures where the action or the object was not kept under control (object dropped, blocked or "
    "occupied environment, low-level action failure): mapped to Containment (the failure was not kept from "
    "spoiling the task) and Recovery (the robot did not recover and finish the task).",
    "Perception errors: the robot mistook one object for another. Mapped to Failure detection only.",
    "A scenario scores 0 on each dimension its subtype implicates and 100 on the other observable dimensions.",
    "Diversity & independence is not observable: each scenario is one robot arm doing one task, with no record of "
    "redundancy or independent backups. Useful function is not observable as a comparison: every RoboFail "
    "scenario is a failure and there are no successful runs, so task completion cannot separate scenarios. Both "
    "are set to the neutral value 50 for every scenario, so they never trigger the <35 safeguard. A sensitivity "
    "check repeats the scoring with both set to 100.",
    "Unit score per dimension = mean of the scenario scores in the unit. Units: every scenario; each task within "
    "sim and within real; planning vs execution; each subtype; sim vs real; all 130 scenarios.",
    "RoboFail records only failures, so there is no normal group: false-alarm rate and the faulty-vs-normal score "
    "gap cannot be computed. Shares are reported with Wilson 95% intervals instead.",
    "The subtype rules are an exploratory design choice by this project, checked against the paper's Fig. 4 "
    "taxonomy percentages but not calibrated.",
    "Evidence Confidence is reported separately (share of scenarios with a non-empty ground-truth explanation) "
    "and never multiplied into AQ.",
]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _get(url, start=None, end=None):
    headers = {"User-Agent": "aq-robofail-validation/" + __version__}
    if start is not None:
        headers["Range"] = "bytes=%d-%d" % (start, end)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        if start is not None and r.status != 206:
            raise IOError("server did not honour the range request")
        return r.read()


def sim_zip_task_members(url=SIM_ZIP_URL):
    """Read the ZIP central directory of sim_data.zip with range requests; return task.json entries."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "aq-robofail-validation/" + __version__})
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["Content-Length"])
    tail_n = min(size, 1 << 16)
    tail = _get(url, size - tail_n, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("end of central directory not found")
    _, _, _, _, n_entries, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    if cd_off == 0xFFFFFFFF or n_entries == 0xFFFF:
        j = tail.rfind(b"PK\x06\x06")
        _, _, _, _, _, _, n_entries, _, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", tail[j:j + 56])
    cd = _get(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, _, method, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, lho) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        if 0xFFFFFFFF in (csize, usize, lho):
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals, k = extra[q + 4:q + 4 + hsz], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", vals[k:k + 8])[0]
                        k += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", vals[k:k + 8])[0]
                        k += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack("<Q", vals[k:k + 8])[0]
                q += 4 + hsz
        if name.endswith("/task.json"):
            out.append({"name": name, "method": method, "csize": csize, "usize": usize, "lho": lho, "crc": crc})
        p += 46 + nlen + xlen + clen
    return size, out


def fetch_member(entry, url=SIM_ZIP_URL):
    hdr = _get(url, entry["lho"], entry["lho"] + 29)
    sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", hdr)
    if sig != 0x04034B50:
        raise ValueError("bad local header for " + entry["name"])
    start = entry["lho"] + 30 + nlen + xlen
    raw = _get(url, start, start + entry["csize"] - 1)
    data = zlib.decompress(raw, -15) if method == 8 else raw
    if len(data) != entry["usize"] or (zlib.crc32(data) & 0xFFFFFFFF) != entry["crc"]:
        raise ValueError("CRC mismatch for " + entry["name"])
    return data


def manifest_sha256(pairs):
    return sha256_bytes(json.dumps(sorted([list(p) for p in pairs]), separators=(",", ":")).encode())


def sim_records_from_members(members):
    """members: dict member name -> bytes."""
    sims = []
    for name, raw in members.items():
        d = json.loads(raw.decode("utf-8"))
        parts = name.split("/")
        sims.append({
            "scenario_id": parts[-2], "task_folder": parts[-3], "task_name": d["name"], "task_idx": d["task_idx"],
            "source_member": name, "source_sha256": sha256_bytes(raw),
            "chosen_failure": d.get("chosen_failure"), "failure_injection": d.get("failure_injection"),
            "gt_failure_reason": d["gt_failure_reason"], "gt_failure_step": d["gt_failure_step"],
        })
    sims.sort(key=lambda s: (s["task_idx"], s["scenario_id"]))
    return sims


def real_records_from_bytes(raw):
    out = []
    for k, v in json.loads(raw.decode("utf-8")).items():
        out.append({
            "scenario_id": v["general_folder_name"], "task_key": k, "task_name": v["name"],
            "task_idx": v["task_idx"], "gt_failure_reason": v["gt_failure_reason"],
            "gt_failure_step": v["gt_failure_step"], "actions": v["actions"],
        })
    return out


def download_annotations(cache_dir=CACHE_DIR):
    """Fetch the 100 sim task.json members by range request and tasks_real_world.json. Returns (sim, real)."""
    size, entries = sim_zip_task_members()
    if size != SIM_ZIP_BYTES:
        raise ValueError("sim_data.zip size changed: %d" % size)
    members = {}
    os.makedirs(os.path.join(cache_dir, "sim"), exist_ok=True)
    for e in entries:
        data = fetch_member(e)
        members[e["name"]] = data
        p = os.path.join(cache_dir, "sim", e["name"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    raw = _get(REAL_ANN_URL)
    with open(os.path.join(cache_dir, "tasks_real_world.columbia.json"), "wb") as f:
        f.write(raw)
    return check_sources(members, raw)


def check_sources(members, real_raw):
    if len(members) != SIM_MEMBERS:
        raise ValueError("expected %d sim task.json members, got %d" % (SIM_MEMBERS, len(members)))
    if sum(len(v) for v in members.values()) != SIM_MEMBER_BYTES:
        raise ValueError("sim task.json total size mismatch")
    if manifest_sha256([(k, sha256_bytes(v)) for k, v in members.items()]) != SIM_MANIFEST_SHA256:
        raise ValueError("sim task.json manifest SHA-256 mismatch")
    if sha256_bytes(real_raw) != REAL_ANN_SHA256 or len(real_raw) != REAL_ANN_BYTES:
        raise ValueError("tasks_real_world.json SHA-256 or size mismatch")
    return sim_records_from_members(members), real_records_from_bytes(real_raw)


def cached_sources(cache_dir=CACHE_DIR):
    base = os.path.join(cache_dir, "sim", "sim_data")
    real_p = os.path.join(cache_dir, "tasks_real_world.columbia.json")
    if not os.path.isdir(base) or not os.path.isfile(real_p):
        return None
    members = {}
    for task in sorted(os.listdir(base)):
        tdir = os.path.join(base, task)
        if not os.path.isdir(tdir):
            continue
        for sc in sorted(os.listdir(tdir)):
            p = os.path.join(tdir, sc, "task.json")
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    members["sim_data/%s/%s/task.json" % (task, sc)] = f.read()
    with open(real_p, "rb") as f:
        return check_sources(members, f.read())


def load_extract(path=EXTRACT_PATH):
    with open(path) as f:
        obj = json.load(f)
    if obj.get("format") != EXTRACT_FORMAT:
        raise ValueError("unexpected extract format")
    src = obj.get("derived_from", {})
    if src.get("sim_task_json_manifest_sha256") != SIM_MANIFEST_SHA256 or \
            src.get("real_world_annotations_sha256") != REAL_ANN_SHA256:
        raise ValueError("extract was not derived from the pinned RoboFail annotations")
    if len(obj["sim"]) != 100 or len(obj["real"]) != 30:
        raise ValueError("extract must hold 100 sim and 30 real scenarios")
    if manifest_sha256([(s["source_member"], s["source_sha256"]) for s in obj["sim"]]) != SIM_MANIFEST_SHA256:
        raise ValueError("extract sim member hashes do not match the pinned manifest")
    return obj["sim"], obj["real"]


def load_records(extract_path=EXTRACT_PATH, cache_dir=CACHE_DIR, allow_download=True):
    """Prefer hash-checked cached/downloaded annotations; fall back to the committed derived table."""
    src = None
    try:
        src = cached_sources(cache_dir)
    except (ValueError, OSError):
        raise
    loaded = "cached sim task.json members and tasks_real_world.json (SHA-256 verified)"
    if src is None and allow_download:
        try:
            src = download_annotations(cache_dir)
            loaded = "downloaded sim task.json members (HTTP range) and tasks_real_world.json (SHA-256 verified)"
        except Exception:
            src = None
    if src is not None:
        if os.path.isfile(extract_path):
            ex = load_extract(extract_path)
            if json.dumps(ex, sort_keys=True) != json.dumps(src, sort_keys=True):
                raise ValueError("committed derived table does not match the pinned RoboFail annotations")
        return src[0], src[1], loaded
    return load_extract(extract_path) + ("examples/robofail_derived.json (committed derived table)",)


def _has(t, *words):
    return any(w in t for w in words)


def classify(reason, chosen_failure=None):
    """Return (failure_type, subtype, rule) using the ordered rules R1-R8."""
    t = (reason or "").lower()
    cf = (chosen_failure or "").lower()
    own_gripper = ("did not put" in t and "down" in t) or "should open" in t and "first" in t
    if "drop" in t:
        return "execution", "unexpected_dynamics_drop", "R1"
    if cf == "wrong perception" or _has(t, "perception", "mis-identified", "mistakenly picked"):
        return "execution", "perception_error", "R2"
    if not own_gripper and (cf in ("blocking", "occupied", "occupied_put") or _has(
            t, "blocking", "occluding", "occupied", "already inside", "upside down", "too full")):
        return "execution", "failed_execution_environment", "R3"
    if cf == "execution_failure" or _has(t, "failed to", "orientation is wrong"):
        return "execution", "failed_execution_low_level", "R4"
    if cf == "ambiguous_plan" or "ambiguous" in t:
        return "planning", "ambiguous_reference", "R5"
    if _has(t, "never", "forgot", "missing", "miss step", "did not", "incomplete plan"):
        return "planning", "missing_actions", "R6"
    if _has(t, "order", "before", "after", "should open") or ("while" in t and "still" in t):
        return "planning", "wrong_action_order", "R7"
    return "planning", "wrong_actions", "R8"


def scenario_scores(subtype, neutral=NEUTRAL):
    s = {d: 100.0 for d in OBSERVABLE}
    for d in SUBTYPE_DIMENSIONS[subtype]:
        s[d] = 0.0
    for d in NOT_OBSERVABLE:
        s[d] = neutral
    return s


def real_task_group(scenario_id):
    return re.sub(r"\d+$", "", scenario_id)


def build_scenarios(sim, real):
    out = []
    for s in sim:
        ft, sub, rule = classify(s["gt_failure_reason"], s.get("chosen_failure"))
        out.append({
            "scenario": "sim/" + s["scenario_id"], "domain": "sim", "task": s["task_folder"],
            "task_name": s["task_name"], "chosen_failure": s.get("chosen_failure"),
            "gt_failure_reason": s["gt_failure_reason"], "failure_type": ft, "subtype": sub, "rule": rule,
        })
    for s in real:
        ft, sub, rule = classify(s["gt_failure_reason"], None)
        out.append({
            "scenario": "real/" + s["scenario_id"], "domain": "real", "task": real_task_group(s["scenario_id"]),
            "task_name": s["task_name"], "chosen_failure": None,
            "gt_failure_reason": s["gt_failure_reason"], "failure_type": ft, "subtype": sub, "rule": rule,
        })
    for r in out:
        sc = scenario_scores(r["subtype"])
        aq = aq_formula.compute_aq(sc)
        r["implicated_dimensions"] = [LABELS[d] for d in SUBTYPE_DIMENSIONS[r["subtype"]]]
        r["dimension_scores"] = {LABELS[d]: sc[d] for d in DIMENSIONS}
        r["linear_aq"] = aq["linear_aq"]
        r["bottleneck_adjusted_aq"] = aq["bottleneck_adjusted_aq"]
        r["bottleneck_triggered"] = aq["bottleneck_triggered"]
        r["bottleneck_alert"] = aq["bottleneck_alert"]
        r["weakest_dimension"] = aq["weakest_dimension"]
        m = min(sc.values())
        r["dimensions_tied_for_weakest"] = [LABELS[d] for d in DIMENSIONS if sc[d] == m]
    return out


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * max(0.0, centre - half), 2), round(100 * min(1.0, centre + half), 2)]


def unit_record(unit_id, rows, kind, neutral=NEUTRAL):
    n = len(rows)
    scores = {}
    per = [scenario_scores(r["subtype"], neutral) for r in rows]
    for d in DIMENSIONS:
        scores[d] = math.fsum(p[d] for p in per) / n
    conf = round(100.0 * sum(1 for r in rows if (r["gt_failure_reason"] or "").strip()) / n, 2)
    aq = aq_formula.compute_aq(scores, conf)
    weakest_obs = min(OBSERVABLE, key=lambda d: scores[d])
    implicated = {}
    for r in rows:
        for lab in r["implicated_dimensions"]:
            implicated[lab] = implicated.get(lab, 0) + 1
    types = {}
    subs = {}
    for r in rows:
        types[r["failure_type"]] = types.get(r["failure_type"], 0) + 1
        subs[r["subtype"]] = subs.get(r["subtype"], 0) + 1
    return {
        "unit": unit_id,
        "kind": kind,
        "scenarios": n,
        "planning": types.get("planning", 0),
        "execution": types.get("execution", 0),
        "subtypes": {k: subs[k] for k in SUBTYPE_ORDER if k in subs},
        "scenarios_implicating_dimension": dict(sorted(implicated.items())),
        "dimension_scores": {LABELS[d]: round(scores[d], 2) for d in DIMENSIONS},
        "linear_aq": aq["linear_aq"],
        "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
        "linear_minus_adjusted": round(aq["linear_aq"] - aq["bottleneck_adjusted_aq"], 2),
        "bottleneck_triggered": aq["bottleneck_triggered"],
        "bottleneck_alert": aq["bottleneck_alert"],
        "weakest_dimension": aq["weakest_dimension"],
        "dimensions_tied_for_weakest": [LABELS[d] for d in DIMENSIONS
                                        if scores[d] == min(scores.values())],
        "weakest_observable_dimension": LABELS[weakest_obs],
        "dimensions_below_35": [LABELS[d] for d in DIMENSIONS if scores[d] < 35],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
        "evidence_confidence_pct": aq["evidence_confidence_pct"],
    }


def summarize(units):
    n = len(units)
    trig = [u for u in units if u["bottleneck_triggered"]]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_alert, by_weak = {}, {}
    for u in trig:
        by_alert[u["weakest_dimension"]] = by_alert.get(u["weakest_dimension"], 0) + 1
    for u in units:
        by_weak[u["weakest_observable_dimension"]] = by_weak.get(u["weakest_observable_dimension"], 0) + 1
    return {
        "units": n,
        "bottleneck_triggered": len(trig),
        "bottleneck_triggered_units": [u["unit"] for u in trig],
        "linear_aq_at_least_70": sum(1 for u in units if u["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_blind_spot_units": [
            {"unit": u["unit"], "linear_aq": u["linear_aq"], "bottleneck_adjusted_aq": u["bottleneck_adjusted_aq"],
             "alert": u["bottleneck_alert"]} for u in hidden],
        "bottleneck_by_alert_dimension": dict(sorted(by_alert.items())),
        "weakest_observable_dimension_counts": dict(sorted(by_weak.items())),
        "mean_linear_aq": round(math.fsum(u["linear_aq"] for u in units) / n, 2) if n else None,
        "mean_bottleneck_adjusted_aq": round(math.fsum(u["bottleneck_adjusted_aq"] for u in units) / n, 2) if n else None,
    }


def profile(rows):
    """Where failures land: share of scenarios implicating each observable dimension, with Wilson 95%."""
    n = len(rows)
    out = {}
    for d in OBSERVABLE:
        k = sum(1 for r in rows if LABELS[d] in r["implicated_dimensions"])
        out[LABELS[d]] = {"scenarios": k, "share_pct": round(100.0 * k / n, 2) if n else None,
                          "wilson_95_pct": wilson(k, n)}
    ft = {}
    for t in ("planning", "execution"):
        k = sum(1 for r in rows if r["failure_type"] == t)
        ft[t] = {"scenarios": k, "share_pct": round(100.0 * k / n, 2) if n else None, "wilson_95_pct": wilson(k, n)}
    subs = {}
    for st in SUBTYPE_ORDER:
        k = sum(1 for r in rows if r["subtype"] == st)
        if k:
            subs[st] = {"label": SUBTYPES[st][1], "scenarios": k, "share_pct": round(100.0 * k / n, 2)}
    top = max(out[LABELS[d]]["scenarios"] for d in OBSERVABLE)
    most = [LABELS[d] for d in OBSERVABLE if out[LABELS[d]]["scenarios"] == top]
    excl = {}
    for d in OBSERVABLE:
        k = sum(1 for r in rows if r["implicated_dimensions"] == [LABELS[d]])
        excl[LABELS[d]] = k
    return {"scenarios": n, "failure_types": ft, "subtypes": subs,
            "scenarios_implicating_dimension": out,
            "scenarios_implicating_only_this_dimension": excl,
            "most_implicated_dimensions": most,
            "most_implicated_dimension": most[0]}


def build_report(sim, real, loaded_from=None):
    scen = build_scenarios(sim, real)
    sim_rows = [r for r in scen if r["domain"] == "sim"]
    real_rows = [r for r in scen if r["domain"] == "real"]

    groups = [("all", "all 130 scenarios", scen), ("domain", "sim (AI2THOR)", sim_rows),
              ("domain", "real (UR5e)", real_rows)]
    for dom, rows in (("sim", sim_rows), ("real", real_rows)):
        for t in ("planning", "execution"):
            groups.append(("failure_type", "%s / %s" % (dom, t), [r for r in rows if r["failure_type"] == t]))
    for t in ("planning", "execution"):
        groups.append(("failure_type", "all / " + t, [r for r in scen if r["failure_type"] == t]))
    for st in SUBTYPE_ORDER:
        rows = [r for r in scen if r["subtype"] == st]
        if rows:
            groups.append(("subtype", SUBTYPES[st][1], rows))
    group_units = [unit_record(name, rows, kind) for kind, name, rows in groups if rows]

    task_units = []
    for dom, rows in (("sim", sim_rows), ("real", real_rows)):
        tasks = []
        for r in rows:
            if r["task"] not in tasks:
                tasks.append(r["task"])
        for t in tasks:
            task_units.append(unit_record("%s / %s" % (dom, t), [r for r in rows if r["task"] == t], "task"))

    scenario_units = [unit_record(r["scenario"], [r], "scenario") for r in scen]

    # sensitivity: not-observable dimensions at 100 instead of 50
    sens = []
    for u, (kind, name, rows) in zip(group_units, [g for g in groups if g[2]]):
        v = unit_record(name, rows, kind, neutral=100.0)
        sens.append({"unit": name, "linear_aq": v["linear_aq"], "bottleneck_adjusted_aq": v["bottleneck_adjusted_aq"],
                     "bottleneck_triggered": v["bottleneck_triggered"], "bottleneck_alert": v["bottleneck_alert"]})

    sim_prof = profile(sim_rows)
    fig4 = {"planning": sim_prof["failure_types"]["planning"]["scenarios"],
            "execution": sim_prof["failure_types"]["execution"]["scenarios"]}
    for st in SUBTYPE_ORDER:
        fig4[st] = sum(1 for r in sim_rows if r["subtype"] == st)
    fig4_check = {k: {"inferred_sim_count": v, "inferred_sim_pct": v, "paper_fig4_pct": PAPER_FIG4_PCT[k]}
                  for k, v in fig4.items()}

    prof_all = profile(scen)
    comparison = {
        "prior_finding": "In the CMU ALFA drone data and the California DMV self-driving data, Containment was the "
                         "dimension that most often triggered the <35 bottleneck alert.",
        "robofail_most_implicated_dimension_all": prof_all["most_implicated_dimension"],
        "robofail_most_implicated_dimension_sim": sim_prof["most_implicated_dimension"],
        "robofail_most_implicated_dimension_real": profile(real_rows)["most_implicated_dimension"],
        "task_units_bottleneck_by_alert_dimension": summarize(task_units)["bottleneck_by_alert_dimension"],
        "scenario_units_bottleneck_by_alert_dimension": summarize(scenario_units)["bottleneck_by_alert_dimension"],
    }
    agree = "Containment" in prof_all["most_implicated_dimensions"]
    comparison["agrees_with_containment_breaks_first"] = agree
    fd = prof_all["scenarios_implicating_dimension"]["Failure detection"]
    ct = prof_all["scenarios_implicating_dimension"]["Containment"]
    ex = prof_all["failure_types"]["execution"]
    comparison["execution_failures_share_pct"] = ex["share_pct"]
    comparison["reading"] = (
        "Agrees: Containment is the dimension most often implicated by RoboFail failures." if agree else
        "Does not agree overall: across all %d RoboFail failures the most implicated dimension is %s (%d scenarios, "
        "%.2f%%), ahead of Containment (%d scenarios, %.2f%%), because planning failures are the largest group "
        "(%d of %d). Within execution failures, Containment and Recovery are the implicated dimensions, which is "
        "consistent with the drone and self-driving finding that Containment breaks first in physical systems. "
        "RoboFail is failure-only kitchen manipulation, so this is a profile of where failures come from, not a "
        "detection test."
        % (prof_all["scenarios"], " and ".join(prof_all["most_implicated_dimensions"]), fd["scenarios"],
           fd["share_pct"], ct["scenarios"], ct["share_pct"],
           prof_all["failure_types"]["planning"]["scenarios"], prof_all["scenarios"]))

    return {
        "report": "AQ Adjuster v1.0 real-world public RoboFail robot failure dataset validation (REFLECT, CoRL 2023)",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": "RoboFail (REFLECT): 100 simulated AI2THOR failure scenarios and 30 real UR5e failure scenarios",
            "project_page": "https://robot-reflect.github.io/",
            "code_repository": REPO_URL,
            "code_repository_commit": REPO_COMMIT,
            "files": {
                "sim_annotations": {
                    "archive_url": SIM_ZIP_URL, "archive_bytes": SIM_ZIP_BYTES,
                    "archive_last_modified": SIM_ZIP_LAST_MODIFIED,
                    "members": "sim_data/<task>/<scenario>/task.json (100 files)",
                    "members_total_bytes": SIM_MEMBER_BYTES,
                    "members_manifest_sha256": SIM_MANIFEST_SHA256,
                    "manifest_definition": "SHA-256 of the JSON list of [member name, member SHA-256], sorted, "
                                           "compact separators.",
                    "note": "Read with HTTP range requests (central directory plus the 100 members). The 61.4 GB "
                            "archive itself was not downloaded; its full-file SHA-256 is therefore not recorded.",
                },
                "real_world_annotations": {"url": REAL_ANN_URL, "bytes": REAL_ANN_BYTES, "sha256": REAL_ANN_SHA256},
                "real_world_code_archive": {
                    "url": CODE_ZIP_URL, "name": CODE_ZIP_NAME, "bytes": CODE_ZIP_BYTES, "sha256": CODE_ZIP_SHA256,
                    "note": "Real-world REFLECT code linked from the GitHub README; contains an older copy of "
                            "real_world/tasks_real_world.json. Not used for scoring.",
                },
                "real_data_archive_not_downloaded": {"url": REAL_ZIP_URL, "bytes": REAL_ZIP_BYTES,
                                                     "note": "RGB-D, audio and robot state only; no annotation files."},
            },
            "skipped": "RGB-D images, depth, audio, videos, pickles and robot state in sim_data.zip (61.4 GB) and "
                       "real_data.zip (30.0 GB). Total downloaded for this validation: under 0.1 GB.",
            "license": "The code repository real-stanford/reflect carries the MIT License (Copyright (c) 2023 Zeyi "
                       "(Lucia) Liu). No separate license is published for the RoboFail data files on the project "
                       "page, the Columbia data folder, or the Google Drive archive.",
            "citation": "Liu, Z., Bahety, A., and Song, S. (2023). REFLECT: Summarizing Robot Experiences for "
                        "Failure Explanation and Correction. Proceedings of the 7th Conference on Robot Learning "
                        "(CoRL), PMLR 229. arXiv:2306.15724.",
            "loaded_from": loaded_from,
        },
        "records": {
            "scenarios_scored": len(scen),
            "sim_scenarios": len(sim_rows),
            "real_scenarios": len(real_rows),
            "sim_tasks": len({r["task"] for r in sim_rows}),
            "real_task_groups": len({r["task"] for r in real_rows}),
            "scenarios_with_explanation": sum(1 for r in scen if (r["gt_failure_reason"] or "").strip()),
            "normal_scenarios": 0,
        },
        "classification": {
            "rules": CLASSIFICATION_RULES,
            "rule_counts": {k: sum(1 for r in scen if r["rule"] == k) for k in sorted({r["rule"] for r in scen})},
            "paper_fig4_cross_check_sim": fig4_check,
        },
        "mapping": dict(
            {st: {"failure_type": SUBTYPES[st][0], "label": SUBTYPES[st][1],
                  "implicated_dimensions": [LABELS[d] for d in SUBTYPE_DIMENSIONS[st]]} for st in SUBTYPE_ORDER},
            not_observable={LABELS[d]: "neutral %d" % NEUTRAL for d in NOT_OBSERVABLE},
            notes=MAPPING_NOTES),
        "formula": "AQ Adjuster v1.0 (aq_formula.py): Linear AQ = weighted sum; if min dimension < 35, "
                   "Adjusted AQ = max(0, Linear AQ - (35 - min) * 0.55).",
        "failure_profile": {
            "all": prof_all, "sim": sim_prof, "real": profile(real_rows),
            "planning": profile([r for r in scen if r["failure_type"] == "planning"]),
            "execution": profile([r for r in scen if r["failure_type"] == "execution"]),
        },
        "groups": group_units,
        "tasks": task_units,
        "scenarios": scen,
        "detection_vs_false_alarms": {
            "available": False,
            "reason": "RoboFail contains only failed executions, with no successful or normal runs, so a "
                      "false-alarm rate and a faulty-vs-normal score gap cannot be computed.",
        },
        "hypothesis": {
            "statement": "Where do robot manipulation failures fall across the AQ dimensions, and does the <35 "
                         "bottleneck safeguard flag task groups whose plain linear AQ looks higher?",
            "tasks": summarize(task_units),
            "scenarios": summarize(scenario_units),
            "groups": summarize(group_units),
        },
        "comparison_with_drone_and_self_driving": comparison,
        "sensitivity_not_observable_at_100": sens,
    }


def build_extract(sim, real):
    manifest = sorted([[s["source_member"], s["source_sha256"]] for s in sim])
    return {
        "format": EXTRACT_FORMAT,
        "description": "Derived annotation table for the RoboFail dataset (REFLECT, Liu et al., CoRL 2023): the "
                       "ground-truth failure explanation, failure step, task and injection label of each of the 100 "
                       "simulated scenarios (from the task.json members of sim_data.zip) and each of the 30 "
                       "real-world scenarios (tasks_real_world.json). No images, depth, audio or video are included.",
        "derived_from": {"sim_task_json_members": len(sim),
                         "sim_task_json_manifest_sha256": manifest_sha256(manifest),
                         "real_world_annotations_sha256": REAL_ANN_SHA256},
        "license_note": "Source code repository real-stanford/reflect is MIT-licensed. No separate license is "
                        "published for the RoboFail data files; the short annotation text is reproduced here with "
                        "attribution for research validation.",
        "sim": sim,
        "real": real,
    }


def print_summary(rep, out):
    print(DISCLAIMER)
    r = rep["records"]
    print("Scenarios: %d (sim %d, real %d)" % (r["scenarios_scored"], r["sim_scenarios"], r["real_scenarios"]))
    for u in rep["groups"]:
        print("  %-40s n=%3d lin %6.2f adj %6.2f %-28s %s" % (
            u["unit"], u["scenarios"], u["linear_aq"], u["bottleneck_adjusted_aq"], u["band_from_adjusted"],
            u["bottleneck_alert"] or ""))
    for name in ("all", "sim", "real"):
        p = rep["failure_profile"][name]
        print("Profile %-4s: planning %d, execution %d, most implicated: %s" % (
            name, p["failure_types"]["planning"]["scenarios"], p["failure_types"]["execution"]["scenarios"],
            p["most_implicated_dimension"]))
        for lab, v in p["scenarios_implicating_dimension"].items():
            print("    %-26s %3d  %6.2f%%  Wilson %s" % (lab, v["scenarios"], v["share_pct"], v["wilson_95_pct"]))
    t = rep["hypothesis"]["tasks"]
    print("Task units: %d, bottleneck %d, linear>=70 but bottleneck %d, alerts %s" % (
        t["units"], t["bottleneck_triggered"], t["linear_aq_at_least_70_but_bottleneck_triggered"],
        t["bottleneck_by_alert_dimension"]))
    print(rep["comparison_with_drone_and_self_driving"]["reading"])
    print("Wrote", out)


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster RoboFail validation - " + COPYRIGHT)
    p.add_argument("--extract", default=EXTRACT_PATH, help="committed derived annotation table")
    p.add_argument("--no-download", action="store_true", help="do not download; use cache or the committed table")
    p.add_argument("--write-extract", help="write the derived annotation table from the pinned sources")
    p.add_argument("--out", default="examples/real_world_robofail_validation.json")
    a = p.parse_args(argv)
    sim, real, loaded = load_records(a.extract, allow_download=not a.no_download)
    if a.write_extract:
        if "committed" in loaded:
            p.error("--write-extract needs the pinned source annotations")
        with open(a.write_extract, "w") as f:
            json.dump(build_extract(sim, real), f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("Wrote", a.write_extract)
    rep = build_report(sim, real, loaded)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print_summary(rep, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
