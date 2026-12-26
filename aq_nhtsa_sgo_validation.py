#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the public NHTSA
Standing General Order (SGO) 2021-01 ADS incident (crash) reports.

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: U.S. Department of Transportation, National Highway Traffic Safety
Administration (NHTSA), Standing General Order 2021-01, ADS incident reports.
  current: https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Incident_Reports_ADS.csv
  archive: https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADS.csv
  data dictionary (Dec 15, 2026): https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Data_Element_Definitions.pdf
U.S. Government public data.

The raw CSVs are NOT committed. The script downloads them, checks their SHA-256
against the pinned values, and caches them under ~/.cache/aq-adjuster/nhtsa_sgo/.
For offline use and CI, a compact derived incident table (no VINs, no narratives,
no locations) is committed as examples/nhtsa_sgo_derived.json.

    python3 aq_nhtsa_sgo_validation.py --out examples/real_world_nhtsa_sgo_validation.json
    python3 aq_nhtsa_sgo_validation.py --data-dir /path/to/csvs          # offline copy
    python3 aq_nhtsa_sgo_validation.py --write-derived examples/nhtsa_sgo_derived.json

DISCLAIMER: exploratory retrospective mapping of public data, not a safety or
certification result. NHTSA states that SGO reports may be incomplete or
unverified, that the same crash may have multiple reports, and that the data are
not normalized (no miles driven). Scores are within-dataset relative measures.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"
ROOT = os.path.dirname(os.path.abspath(__file__))

BASE = "https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/"
FILES = {
    "current": ("SGO-2021-01_Incident_Reports_ADS.csv", BASE + "SGO-2021-01_Incident_Reports_ADS.csv"),
    "archive": ("Archive-2021-2025_SGO-2021-01_Incident_Reports_ADS.csv",
                BASE + "Archive-2021-2025/SGO-2021-01_Incident_Reports_ADS.csv"),
}
SHA256 = {
    "current": "0256261c37ca9149325205cd73afe8e84d9569a6b2d0c735736d082c6688c8f5",
    "archive": "cb2b38a21e2ce5c2337dfa0cffe8d6fce5e422cf93fe4c78942eec5cf72f41ba",
}
SIZES = {"current": 3514546, "archive": 3943732}
DICTIONARY = {
    "url": BASE + "SGO-2021-01_Data_Element_Definitions.pdf",
    "sha256": "26a810752bc811b2be1f2413e5f917199dc54bc5b7263eb4ad80b0a036eb866a",
    "bytes": 531914,
    "dated": "December 15, 2026 (data release of reports received through November 16, 2026)",
}
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "nhtsa_sgo")
DERIVED_PATH = os.path.join(ROOT, "examples", "nhtsa_sgo_derived.json")
DERIVED_FORMAT = "aq-nhtsa-sgo-derived-v1"
AV_REPORT = os.path.join(ROOT, "examples", "real_world_av_validation.json")

MIN_INCIDENTS = 10          # units with fewer deduplicated incidents are listed but not scored
NEUTRAL = 50.0              # default for dimensions the data cannot inform
JEFFREYS = 0.5

DISCLAIMER = ("Exploratory retrospective mapping of public data, not a safety or certification result. "
              "Source: NHTSA Standing General Order 2021-01 ADS incident reports. NHTSA states that reports "
              "may be incomplete or unverified, that the same crash may have multiple reports, and that the "
              "data are not normalized by miles driven. Scores are within-dataset relative measures and are "
              "not a judgement of any company.")

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}

# Operating-entity spellings -> operator name (normalized: lowercase, punctuation removed).
OPERATOR_ALIASES = {
    "waymo llc": "Waymo", "waymo lllc": "Waymo", "5th generation ads": "Waymo",
    "zoox": "Zoox", "zoox inc": "Zoox",
    "cruise llc": "Cruise", "cruise": "Cruise",
    "tesla inc": "Tesla",
    "avride": "Avride", "avride inc": "Avride",
    "may mobility": "May Mobility", "may mobility inc": "May Mobility",
    "motional": "Motional", "motional ad inc": "Motional",
    "aurora operations inc": "Aurora",
    "argo ai": "Argo AI",
    "beep": "Beep", "beep inc": "Beep",
    "weride": "WeRide", "weride corp": "WeRide",
    "nuro": "Nuro", "nuro inc": "Nuro",
    "ponyai": "Pony.ai", "ponyai inc": "Pony.ai",
    "kodiak robotics inc": "Kodiak Robotics", "kodiak-robotics inc": "Kodiak Robotics",
    "admt- vwgoa": "VW ADMT", "admt - vwgoa": "VW ADMT", "vwgoa- admt": "VW ADMT",
    "torc robotics inc": "Torc Robotics",
    "gatik ai inc": "Gatik",
    "stack av co": "Stack AV", "stack av": "Stack AV",
    "nvidia": "NVIDIA", "nvidia corporation": "NVIDIA",
    "waabi": "Waabi", "waabi logistics inc": "Waabi",
    "plusai inc": "PlusAI",
}
REPORTING_FALLBACK = {
    "waymo llc": "Waymo", "vinfast auto llc": "VinFast", "lucid usa inc": "Lucid",
    "kia america inc": "Kia", "robotic research": "Robotic Research", "navistar inc": "Navistar",
    "chrysler (fca us llc)": "Chrysler (FCA US)", "navya inc": "NAVYA", "ford motor company": "Ford",
}
GENERIC_OPERATING = {"", "internal employee", "llc"}

SEVERITY = {
    "no injuries reported": 0, "property damage no injured reported": 0, "no injured reported": 0,
    "minor": 1, "minor w/o hospitalization": 1, "minor w/ hospitalization": 1,
    "moderate": 2, "moderate w/o hospitalization": 2, "moderate w/ hospitalization": 2,
    "serious": 3, "serious w/o hospitalization": 3, "serious w/ hospitalization": 3,
    "fatality": 4,
}
SEVERITY_LABEL = {0: "no injury reported", 1: "minor", 2: "moderate", 3: "serious", 4: "fatality"}

MAPPING = {
    "failure_detection": {
        "weight": 18, "observable": False,
        "proxy": "Not observable. Crash reports do not record whether the ADS detected the hazard, and there "
                 "are no disengagement records in this file.",
        "formula": "50 (neutral default)",
    },
    "containment": {
        "weight": 12, "observable": True,
        "proxy": "Mean harmonized 'Highest Injury Severity Alleged' of the unit's incidents (0 = no injury, "
                 "1 = minor, 2 = moderate, 3 = serious, 4 = fatality), compared with the era-matched cohort mean (each incident is compared with the mean of its own source file, "
                 "archive or current). Unknown severity is left out of the mean.",
        "formula": "clamp(100 * (1 - unit_mean_severity / (2 * era_matched_cohort_mean_severity))); matched cohort = 50",
    },
    "recovery": {
        "weight": 22, "observable": True,
        "proxy": "Share of the unit's incidents in which the subject vehicle was towed ('SV Was Vehicle Towed?' "
                 "in the archive; subject-vehicle part of 'Was Any Vehicle Towed?' in the current file), among "
                 "incidents with a known tow status, compared with the era-matched cohort share (each incident is compared "
                 "with the share of its own source file, because towing is recorded about twice as often in the "
                 "current file).",
        "formula": "clamp(100 * (1 - unit_tow_share / (2 * era_matched_cohort_tow_share))); matched cohort = 50",
    },
    "diversity_independence": {
        "weight": 18, "observable": True,
        "proxy": "How evenly the unit's incidents are spread across 'Crash With' categories (normalized Shannon "
                 "entropy, divided by ln of the number of categories in the pooled data). Blank/Unknown left out.",
        "formula": "100 * H / ln(K), H = -sum(p_c * ln(p_c)), K = crash-with categories in pooled data",
    },
    "collective_learning": {
        "weight": 16, "observable": True,
        "proxy": "Change in mean harmonized injury severity from an earlier to a later period. Operator unit: first "
                 "half vs second half of its incidents in date order. Operator half-year: that half-year vs the "
                 "operator's previous scored half-year. 50 = unchanged. Injury severity is used instead of towing "
                 "because the subject-vehicle tow share differs strongly between the archive and current files. "
                 "This is a change in reported outcomes, not proof of learning.",
        "formula": "clamp(50 + 50 * (severity_earlier - severity_later) / max(severity_earlier, severity_later)); "
                   "50 if no earlier period or both are 0",
    },
    "useful_function": {
        "weight": 14, "observable": False,
        "proxy": "Not observable. The files contain no miles, trips or mission-completion records, so continued "
                 "useful operation cannot be measured.",
        "formula": "50 (neutral default)",
    },
    "notes": [
        "All scores are within-dataset relative measures built only from recorded fields. No rates per mile "
        "are computed because the SGO files contain no mileage.",
        "Failure detection and Useful function are set to the neutral value 50 for every unit. They never "
        "trigger the <35 safeguard and never become the weakest observed dimension, but they pull Linear AQ "
        "toward 50.",
        "Descriptive only (not scored): 'SV Pre-Crash Movement', 'CP Pre-Crash Movement', 'Automation System "
        "Engaged?' / 'Engagement Status', 'Driver / Operator Type' and 'Within ODD?'. Being stopped or struck "
        "by another road user does not show whether the ADS detected anything, operator type describes the "
        "operating mode, and 'Within ODD?' is often redacted or unknown (especially for Cruise).",
        "Units with fewer than %d deduplicated incidents are listed with their counts but not scored, because "
        "shares from a handful of incidents are too noisy." % MIN_INCIDENTS,
        "Evidence Confidence is reported separately (incident count and share of known injury values) and is "
        "never multiplied into AQ.",
    ],
}


def clamp(x):
    return max(0.0, min(100.0, x))


def r2(x):
    return None if x is None else round(x, 2)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def norm(s):
    s = (s or "").strip().lower().replace(".", "").replace(",", "")
    return " ".join(s.split())


# ---------------------------------------------------------------- loading
def _fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "aq-nhtsa-sgo-validation/" + __version__})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def load_raw(data_dir=None, cache_dir=CACHE_DIR, allow_download=True):
    """Return {key: bytes} for both CSVs, verifying size and SHA-256."""
    out = {}
    for key, (fname, url) in FILES.items():
        raw = None
        for base in ([data_dir] if data_dir else []) + [cache_dir]:
            p = os.path.join(base, fname)
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    raw = f.read()
                break
        if raw is None:
            if not allow_download:
                raise FileNotFoundError("missing %s and downloading disabled" % fname)
            raw = _fetch(url)
            os.makedirs(cache_dir, exist_ok=True)
            with open(os.path.join(cache_dir, fname), "wb") as f:
                f.write(raw)
        if sha256_bytes(raw) != SHA256[key] or len(raw) != SIZES[key]:
            raise ValueError("pinned hash/size mismatch for %s (NHTSA may have published a newer release)" % fname)
        out[key] = raw
    return out


def parse_csv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


# ---------------------------------------------------------------- dedupe
def _ym(s):
    s = (s or "").strip()
    if not s or "-" not in s:
        return None
    m, y = s.split("-", 1)
    if m not in MONTHS:
        return None
    return [int(y), MONTHS[m]]


def severity_of(label):
    k = norm(label).replace("  ", " ")
    return SEVERITY.get(k)


def tow_of(row, src):
    if src == "archive":
        v = (row.get("SV Was Vehicle Towed?") or "").strip()
        return {"Yes": "yes", "No": "no"}.get(v, "unknown")
    v = (row.get("Was Any Vehicle Towed?") or "").strip()
    if v.startswith("Yes Subject Vehicle"):
        return "yes"
    if "No Subject Vehicle" in v:
        return "no"
    return "unknown"


def airbag_of(row, src):
    if src == "archive":
        v = (row.get("SV Any Air Bags Deployed?") or "").strip()
        return {"Yes": "yes", "No": "no"}.get(v, "unknown")
    v = (row.get("Any Air Bags Deployed?") or "").strip()
    if v.startswith("Yes Subject Vehicle"):
        return "yes"
    if v.startswith("No Subject Vehicle"):
        return "no"
    return "unknown"


def canonical_operator(operating, reporting):
    o = norm(operating)
    if o not in GENERIC_OPERATING:
        if o == "llc":
            pass
        return OPERATOR_ALIASES.get(o, (operating or "").strip())
    rp = norm(reporting)
    return REPORTING_FALLBACK.get(rp, (reporting or "").strip())


def dedupe(tables):
    """Collapse report versions and multiple reports of the same crash into incidents.

    Steps (documented in the report):
      1. Pool the archive and current files (they share no Report ID and no Same Incident ID).
      2. Link rows that share a Report ID (versions of one filing) or a non-blank Same Incident ID
         (NHTSA's identifier for reports about the same incident, including filings by different entities).
      3. In each linked group keep only the highest Report Version of each Report ID.
      4. Drop 'No New or Updated Incident Reports' placeholder rows.
      5. Represent each incident by one report: prefer a filing by the operator itself, then the highest
         version, then the latest submission month, then the lowest Report ID.
    """
    rows = []
    for src in ("archive", "current"):
        for r in tables[src]:
            rows.append((src, r))
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, (src, r) in enumerate(rows):
        find(("r", i))
        union(("r", i), ("id", r["Report ID"].strip()))
        sid = r["Same Incident ID"].strip()
        if sid:
            union(("r", i), ("sid", sid))
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(("r", i)), []).append(row)

    stats = {
        "rows_archive": len(tables["archive"]),
        "rows_current": len(tables["current"]),
        "rows_total": len(rows),
        "report_ids_in_both_files": len({r["Report ID"] for r in tables["archive"]}
                                        & {r["Report ID"] for r in tables["current"]}),
        "same_incident_ids_in_both_files": len({r["Same Incident ID"].strip() for r in tables["archive"]}
                                               & {r["Same Incident ID"].strip() for r in tables["current"]} - {""}),
        "rows_blank_same_incident_id": sum(1 for _, r in rows if not r["Same Incident ID"].strip()),
        "placeholder_rows_dropped": 0,
        "older_versions_dropped": 0,
        "linked_groups": len(groups),
    }
    incidents = []
    multi_entity = 0
    disagree = {"injury": 0, "crash_with": 0, "tow": 0}
    for key in sorted(groups):
        g = groups[key]
        latest = {}
        for src, r in g:
            rid = r["Report ID"].strip()
            v = int(r["Report Version"])
            if rid not in latest or v > int(latest[rid][1]["Report Version"]):
                latest[rid] = (src, r)
        stats["older_versions_dropped"] += len(g) - len(latest)
        kept = []
        for rid in sorted(latest):
            src, r = latest[rid]
            if r["Report Type"].strip().startswith("No New"):
                stats["placeholder_rows_dropped"] += 1
                continue
            kept.append((src, r))
        if not kept:
            continue
        ops = [canonical_operator(r.get("Operating Entity"), r.get("Reporting Entity")) for _, r in kept]
        operator = sorted(ops, key=lambda o: (-ops.count(o), o))[0]
        if len({r["Reporting Entity"].strip() for _, r in kept}) > 1:
            multi_entity += 1

        def rank(item):
            src, r = item
            own = norm(r["Reporting Entity"]) == norm(operator) or canonical_operator(
                r.get("Operating Entity"), r.get("Reporting Entity")) == operator and \
                OPERATOR_ALIASES.get(norm(r["Reporting Entity"]), r["Reporting Entity"].strip()) == operator
            sub = _ym(r["Report Submission Date"]) or [0, 0]
            return (0 if own else 1, -int(r["Report Version"]), -sub[0], -sub[1], r["Report ID"])

        src, rep = sorted(kept, key=rank)[0]
        if len(kept) > 1:
            if len({severity_of(r["Highest Injury Severity Alleged"]) for _, r in kept}) > 1:
                disagree["injury"] += 1
            if len({r["Crash With"].strip() for _, r in kept}) > 1:
                disagree["crash_with"] += 1
            if len({tow_of(r, s) for s, r in kept}) > 1:
                disagree["tow"] += 1
        ym = _ym(rep["Incident Date"])
        date_from = "incident_date"
        if ym is None:
            ym = _ym(rep["Report Submission Date"])
            date_from = "submission_date"
        eng = rep["Automation System Engaged?"].strip()
        status = (rep.get("Engagement Status") or "").strip()
        incidents.append({
            "operator": operator,
            "year": ym[0] if ym else None,
            "month": ym[1] if ym else None,
            "date_from": date_from,
            "source": src,
            "reports_in_incident": len(kept),
            "reporting_entities": sorted({r["Reporting Entity"].strip() for _, r in kept}),
            "severity": severity_of(rep["Highest Injury Severity Alleged"]),
            "severity_label": rep["Highest Injury Severity Alleged"].strip() or "(blank)",
            "crash_with": rep["Crash With"].strip() or "(blank)",
            "sv_movement": rep["SV Pre-Crash Movement"].strip() or "(blank)",
            "cp_movement": rep["CP Pre-Crash Movement"].strip() or "(blank)",
            "automation": eng + (" / " + status if status else ""),
            "operator_type": rep["Driver / Operator Type"].strip() or "(blank)",
            "within_odd": rep["Within ODD?"].strip() or "(blank)",
            "sv_towed": tow_of(rep, src),
            "sv_airbag": airbag_of(rep, src),
        })
    incidents.sort(key=lambda d: (d["operator"], d["year"] or 0, d["month"] or 0, d["crash_with"],
                                  d["severity_label"], d["sv_movement"], d["source"]))
    stats["incidents"] = len(incidents)
    stats["incidents_with_reports_from_more_than_one_entity"] = multi_entity
    stats["multi_report_incidents_disagreeing"] = disagree
    stats["incidents_dated_by_submission_date"] = sum(1 for d in incidents if d["date_from"] != "incident_date")
    return incidents, stats


def build_derived(tables):
    incidents, stats = dedupe(tables)
    return {
        "format": DERIVED_FORMAT,
        "description": "One record per deduplicated crash incident from the pinned NHTSA SGO 2021-01 ADS files. "
                       "Only scoring fields are kept: no VINs, no Same Vehicle IDs, no narratives, no locations.",
        "derived_from": {k: {"url": FILES[k][1], "sha256": SHA256[k], "bytes": SIZES[k]} for k in FILES},
        "license": "U.S. Government public data (NHTSA).",
        "dedupe": stats,
        "incidents": incidents,
    }


def incidents_from_derived(obj):
    if obj.get("format") != DERIVED_FORMAT:
        raise ValueError("unexpected derived table format")
    for k in FILES:
        if obj["derived_from"][k]["sha256"] != SHA256[k]:
            raise ValueError("derived table was not built from the pinned NHTSA files")
    return obj["incidents"], obj["dedupe"]


def load_incidents(data_dir=None, derived_path=DERIVED_PATH, allow_download=True):
    try:
        raw = load_raw(data_dir, allow_download=allow_download)
        tables = {k: parse_csv(v) for k, v in raw.items()}
        inc, stats = dedupe(tables)
        return inc, stats, "pinned NHTSA CSV files", tables
    except (FileNotFoundError, OSError) as e:
        if data_dir:
            raise
        if not os.path.isfile(derived_path):
            raise FileNotFoundError("raw NHTSA files unavailable (%s) and no derived table" % e)
        with open(derived_path) as f:
            inc, stats = incidents_from_derived(json.load(f))
        return inc, stats, "examples/nhtsa_sgo_derived.json (committed derived table)", None


# ---------------------------------------------------------------- scoring
def half_of(d):
    if d["year"] is None:
        return None
    return "%d-H%d" % (d["year"], 1 if d["month"] <= 6 else 2)


def half_index(h):
    y, hh = h.split("-H")
    return int(y) * 2 + int(hh) - 1


def mean_severity(rows):
    vals = [d["severity"] for d in rows if d["severity"] is not None]
    return (math.fsum(vals) / len(vals)) if vals else None, len(vals)


def tow_share(rows):
    known = [d for d in rows if d["sv_towed"] in ("yes", "no")]
    if not known:
        return None, 0
    return sum(1 for d in known if d["sv_towed"] == "yes") / len(known), len(known)


def bad_share(rows):
    """Share of incidents with any injury alleged or the subject vehicle towed (known values only)."""
    flags = []
    for d in rows:
        inj = None if d["severity"] is None else d["severity"] >= 1
        tow = None if d["sv_towed"] not in ("yes", "no") else d["sv_towed"] == "yes"
        if inj is None and tow is None:
            continue
        flags.append(1.0 if (inj or tow) else 0.0)
    return (math.fsum(flags) / len(flags)) if flags else None, len(flags)


def relative_bad(unit, cohort):
    if unit is None or cohort is None:
        return NEUTRAL
    if cohort == 0:
        return 100.0 if unit == 0 else 0.0
    return clamp(100.0 * (1.0 - unit / (2.0 * cohort)))


def diversity(rows, k_cohort):
    cats = {}
    for d in rows:
        c = d["crash_with"]
        if c in ("(blank)", "Unknown"):
            continue
        cats[c] = cats.get(c, 0) + 1
    n = sum(cats.values())
    if n == 0 or k_cohort < 2:
        return NEUTRAL, len(cats)
    h = -math.fsum((v / n) * math.log(v / n) for v in cats.values())
    return clamp(100.0 * h / math.log(k_cohort)), len(cats)


def change_score(earlier, later):
    if earlier is None or later is None:
        return NEUTRAL
    m = max(earlier, later)
    if m == 0:
        return NEUTRAL
    return clamp(50.0 + 50.0 * (earlier - later) / m)


def date_key(d):
    return (d["year"] or 0, d["month"] or 0)


def cohort_constants(incidents):
    """Pooled constants plus per-file constants (archive vs current reporting regimes)."""
    ms, n_sev = mean_severity(incidents)
    ts, n_tow = tow_share(incidents)
    cats = sorted({d["crash_with"] for d in incidents if d["crash_with"] not in ("(blank)", "Unknown")})
    by_src = {}
    for src in ("archive", "current"):
        rows = [d for d in incidents if d["source"] == src]
        s_ms, s_ns = mean_severity(rows)
        s_ts, s_nt = tow_share(rows)
        by_src[src] = {"incidents": len(rows), "mean_severity": s_ms, "incidents_with_known_severity": s_ns,
                       "subject_vehicle_tow_share": s_ts, "incidents_with_known_tow_status": s_nt}
    return {
        "mean_severity": ms, "incidents_with_known_severity": n_sev,
        "subject_vehicle_tow_share": ts, "incidents_with_known_tow_status": n_tow,
        "crash_with_categories": len(cats), "crash_with_category_list": cats,
        "by_source_file": by_src,
    }


def expected_cohort(rows, coh, key, known):
    """Era-matched cohort value: average of the per-file cohort values over the unit's incidents with a known value.

    The archive and current files come from different reporting regimes (for example the subject-vehicle tow
    share is much higher in the current file), so each incident is compared with the cohort of its own file.
    """
    vals = [coh["by_source_file"][d["source"]][key] for d in rows if known(d)]
    vals = [v for v in vals if v is not None]
    return (math.fsum(vals) / len(vals)) if vals else None


def evidence_confidence(rows):
    n = len(rows)
    known = sum(1 for d in rows if d["severity"] is not None) / n if n else 0.0
    size = min(1.0, math.log(1 + n) / math.log(1 + 200.0))
    return round(100.0 * (0.5 * size + 0.5 * known), 2)


def counts(rows, field):
    c = {}
    for d in rows:
        k = d[field] if not isinstance(d[field], int) else SEVERITY_LABEL[d[field]]
        c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def score_unit(unit, operator, period, rows, coh, learning, learning_note):
    ms, n_sev = mean_severity(rows)
    ts, n_tow = tow_share(rows)
    dv, n_cats = diversity(rows, coh["crash_with_categories"])
    s = {
        "failure_detection": NEUTRAL,
        "containment": relative_bad(ms, expected_cohort(rows, coh, "mean_severity", lambda d: d["severity"] is not None)),
        "recovery": relative_bad(ts, expected_cohort(rows, coh, "subject_vehicle_tow_share",
                                                     lambda d: d["sv_towed"] in ("yes", "no"))),
        "diversity_independence": dv,
        "collective_learning": learning,
        "useful_function": NEUTRAL,
    }
    s = {k: round(v, 2) for k, v in s.items()}  # score the rounded dimension values, as the other validations do
    aq = aq_formula.compute_aq(s)
    observed = [d for d in aq_formula.DIMENSIONS if MAPPING[d]["observable"]]
    weakest_obs = min(observed, key=lambda d: (s[d], aq_formula.DIMENSIONS.index(d)))
    below = [aq_formula.LABELS[d] for d in aq_formula.DIMENSIONS if s[d] < aq_formula.BOTTLENECK_THRESHOLD]
    dates = sorted(date_key(d) for d in rows if d["year"] is not None)
    return {
        "unit": unit,
        "operator": operator,
        "period": period,
        "incidents": len(rows),
        "first_month": "%04d-%02d" % dates[0] if dates else None,
        "last_month": "%04d-%02d" % dates[-1] if dates else None,
        "source_files": counts(rows, "source"),
        "raw": {
            "mean_severity": r2(ms),
            "incidents_with_known_severity": n_sev,
            "severity_counts": counts([d for d in rows if d["severity"] is not None], "severity"),
            "unknown_severity": sum(1 for d in rows if d["severity"] is None),
            "subject_vehicle_tow_share": r2(ts),
            "incidents_with_known_tow_status": n_tow,
            "crash_with_categories_seen": n_cats,
            "crash_with_counts": counts(rows, "crash_with"),
            "collective_learning_basis": learning_note,
        },
        "descriptive_not_scored": {
            "sv_pre_crash_movement": counts(rows, "sv_movement"),
            "automation_engaged": counts(rows, "automation"),
            "operator_type": counts(rows, "operator_type"),
            "within_odd": counts(rows, "within_odd"),
        },
        "dimension_scores": {aq_formula.LABELS[d]: r2(s[d]) for d in aq_formula.DIMENSIONS},
        "linear_aq": r2(aq["linear_aq"]),
        "bottleneck_adjusted_aq": r2(aq["bottleneck_adjusted_aq"]),
        "linear_minus_adjusted": r2(aq["linear_aq"] - aq["bottleneck_adjusted_aq"]),
        "bottleneck_triggered": bool(aq["bottleneck_triggered"]),
        "bottleneck_alert": aq.get("bottleneck_alert"),
        "dimensions_below_35": below,
        "weakest_dimension": aq_formula.LABELS[min(aq_formula.DIMENSIONS, key=lambda d: (s[d], aq_formula.DIMENSIONS.index(d)))],
        "weakest_observed_dimension": aq_formula.LABELS[weakest_obs],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
        "evidence_confidence_pct": evidence_confidence(rows),
    }


def summarize(units):
    trig = [u for u in units if u["bottleneck_triggered"]]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_dim = {}
    for u in trig:
        for lab in u["dimensions_below_35"]:
            by_dim[lab] = by_dim.get(lab, 0) + 1
    weakest = {}
    for u in units:
        weakest[u["weakest_observed_dimension"]] = weakest.get(u["weakest_observed_dimension"], 0) + 1
    return {
        "units": len(units),
        "bottleneck_triggered": len(trig),
        "bottleneck_triggered_units": [{"unit": u["unit"], "linear_aq": u["linear_aq"],
                                        "bottleneck_adjusted_aq": u["bottleneck_adjusted_aq"],
                                        "below_35": u["dimensions_below_35"]} for u in trig],
        "linear_aq_at_least_70": sum(1 for u in units if u["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_blind_spot_units": [u["unit"] for u in hidden],
        "dimensions_below_35_counts": dict(sorted(by_dim.items())),
        "weakest_observed_dimension_counts": dict(sorted(weakest.items())),
        "max_linear_minus_adjusted": max([u["linear_minus_adjusted"] for u in units] or [0.0]),
    }


def severity_split(incidents):
    """Outcome contrast (not a fault label): incidents with any injury alleged vs no injury reported."""
    inj = [d for d in incidents if d["severity"] is not None and d["severity"] >= 1]
    non = [d for d in incidents if d["severity"] == 0]
    tow = [d for d in incidents if d["sv_towed"] == "yes"]
    notow = [d for d in incidents if d["sv_towed"] == "no"]

    def share(rows, pred):
        return r2(sum(1 for d in rows if pred(d)) / len(rows)) if rows else None

    return {
        "note": "NHTSA SGO data has no ground-truth label saying whether the ADS was at fault, so detection and "
                "false-alarm rates are not applicable. This block only contrasts outcomes: incidents with any "
                "injury alleged versus none, and subject vehicle towed versus not.",
        "injury_alleged_incidents": len(inj),
        "no_injury_reported_incidents": len(non),
        "unknown_severity_incidents": len(incidents) - len(inj) - len(non),
        "tow_share_when_injury_alleged": share(inj, lambda d: d["sv_towed"] == "yes"),
        "tow_share_when_no_injury": share(non, lambda d: d["sv_towed"] == "yes"),
        "injury_share_when_towed": share(tow, lambda d: d["severity"] is not None and d["severity"] >= 1),
        "injury_share_when_not_towed": share(notow, lambda d: d["severity"] is not None and d["severity"] >= 1),
    }


def compare_with_california(operators, av_path=AV_REPORT):
    if not os.path.isfile(av_path):
        return {"note": "California DMV validation report not found", "entities": []}
    with open(av_path) as f:
        av = json.load(f)
    names = {"Cruise": "Cruise", "PonyAI": "Pony.ai", "Waymo": "Waymo", "Zoox": "Zoox"}
    by_op = {u["operator"]: u for u in operators}
    out = []
    for fl in av["fleets"]:
        op = names.get(fl["manufacturer"], fl["manufacturer"])
        u = by_op.get(op)
        row = {
            "california_dmv_fleet": fl["manufacturer"],
            "california_dmv_period": fl["period"],
            "california_weakest_dimension": fl["weakest_dimension"],
            "california_linear_aq": fl["linear_aq"],
            "california_adjusted_aq": fl["bottleneck_adjusted_aq"],
            "california_bottleneck_triggered": fl["bottleneck_triggered"],
        }
        if u is None:
            row["nhtsa_scored"] = False
        else:
            row.update({
                "nhtsa_scored": True,
                "nhtsa_incidents": u["incidents"],
                "nhtsa_period": "%s to %s" % (u["first_month"], u["last_month"]),
                "nhtsa_weakest_dimension": u["weakest_dimension"],
                "nhtsa_weakest_observed_dimension": u["weakest_observed_dimension"],
                "nhtsa_linear_aq": u["linear_aq"],
                "nhtsa_adjusted_aq": u["bottleneck_adjusted_aq"],
                "nhtsa_bottleneck_triggered": u["bottleneck_triggered"],
                "nhtsa_dimensions_below_35": u["dimensions_below_35"],
                "weakest_observed_agrees": u["weakest_observed_dimension"] == fl["weakest_dimension"],
                "weakest_overall_agrees": u["weakest_dimension"] == fl["weakest_dimension"],
            })
        out.append(row)
    scored = [r for r in out if r.get("nhtsa_scored")]
    return {
        "note": "The California DMV data cover Nov 2017 - Nov 2019 and use miles driven; the NHTSA SGO data "
                "start in Jul 2021 and have no miles. The mappings differ, so agreement of the weakest "
                "dimension is a descriptive cross-check, not a replication.",
        "entities_in_both": len(scored),
        "weakest_observed_agrees": sum(1 for r in scored if r["weakest_observed_agrees"]),
        "entities": out,
    }


def build_report(incidents, stats, loaded_from, av_path=AV_REPORT):
    coh = cohort_constants(incidents)
    by_op = {}
    for d in incidents:
        by_op.setdefault(d["operator"], []).append(d)

    operators, excluded_ops = [], []
    halves, excluded_halves = [], []
    for op in sorted(by_op, key=lambda o: (-len(by_op[o]), o)):
        rows = sorted(by_op[op], key=date_key)
        # half-year units
        groups = {}
        for d in rows:
            groups.setdefault(half_of(d), []).append(d)
        scored_halves = sorted([h for h in groups if h and len(groups[h]) >= MIN_INCIDENTS], key=half_index)
        prev_bad = None
        prev_label = None
        for h in sorted([h for h in groups if h], key=half_index):
            hrs = groups[h]
            if len(hrs) < MIN_INCIDENTS:
                excluded_halves.append({"unit": "%s %s" % (op, h), "incidents": len(hrs)})
                continue
            cur_sev, _ = mean_severity(hrs)
            if prev_bad is None:
                learn, note = NEUTRAL, "no earlier scored half-year"
            else:
                learn = change_score(prev_bad, cur_sev)
                note = "mean injury severity %s -> %s (from %s)" % (r2(prev_bad), r2(cur_sev), prev_label)
            halves.append(score_unit("%s %s" % (op, h), op, h, hrs, coh, learn, note))
            prev_bad, prev_label = cur_sev, h
        if None in groups:
            excluded_halves.append({"unit": "%s undated" % op, "incidents": len(groups[None])})
        if len(rows) < MIN_INCIDENTS:
            excluded_ops.append({"operator": op, "incidents": len(rows)})
            continue
        k = len(rows) // 2
        early, later = rows[:k], rows[k:]
        be, _ = mean_severity(early)
        bl, _ = mean_severity(later)
        learn = change_score(be, bl)
        note = "first %d vs last %d incidents in date order: mean injury severity %s -> %s" % (
            len(early), len(later), r2(be), r2(bl))
        operators.append(score_unit(op, op, "all", rows, coh, learn, note))

    def rnd(v):
        if isinstance(v, float):
            return r2(v)
        if isinstance(v, dict):
            return {k: rnd(x) for k, x in v.items()}
        return v
    coh_out = rnd(coh)
    return {
        "report": "AQ Adjuster v1.0 - NHTSA SGO 2021-01 ADS incident report validation",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": "NHTSA Standing General Order 2021-01, ADS incident reports",
            "landing_page": "https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting",
            "files": {k: {"url": FILES[k][1], "sha256": SHA256[k], "bytes": SIZES[k]} for k in FILES},
            "data_dictionary": DICTIONARY,
            "loaded_from": loaded_from,
            "license": "U.S. Government public data; NHTSA asks users to read the SGO and its limitations.",
            "citation": "National Highway Traffic Safety Administration. Standing General Order 2021-01 Incident "
                        "Reports for Automated Driving Systems, current and 2021-2025 archive CSV files, data "
                        "dictionary dated December 15, 2026. U.S. Department of Transportation.",
            "nhtsa_caveats": [
                "Incident report data may be incomplete or unverified.",
                "The same crash may have multiple reports.",
                "Summary incident report data are not normalized (no miles driven), so no rates are computed.",
                "Fields differ between the archive (reports under earlier amendments) and the current file "
                "(third amendment): injury labels, tow and airbag fields, and engagement fields are harmonized.",
                "Reporting thresholds and access to crash data differ by entity, so incident counts are not "
                "comparable exposure measures.",
            ],
        },
        "dedupe": dict(stats, method=[
            "Pool archive and current rows.",
            "Link rows sharing a Report ID (report versions) or a non-blank Same Incident ID (same crash, "
            "possibly reported by several entities).",
            "Keep only the highest Report Version of each Report ID.",
            "Drop 'No New or Updated Incident Reports' placeholder rows.",
            "Represent each incident by one report: the operator's own filing if present, then highest version, "
            "then latest submission month, then lowest Report ID.",
            "Rows with a blank Same Incident ID stay linked through their Report ID; otherwise they count as "
            "their own incident.",
        ]),
        "records": {
            "deduplicated_incidents": len(incidents),
            "operators": len(by_op),
            "incidents_by_operator": {op: len(v) for op, v in sorted(by_op.items(), key=lambda kv: (-len(kv[1]), kv[0]))},
        },
        "cohort_constants": coh_out,
        "mapping": MAPPING,
        "formula": {
            "weights": {aq_formula.LABELS[d]: aq_formula.WEIGHTS[d] for d in aq_formula.DIMENSIONS},
            "bottleneck_threshold": aq_formula.BOTTLENECK_THRESHOLD,
            "bottleneck_slope": aq_formula.BOTTLENECK_SLOPE,
            "min_incidents_per_scored_unit": MIN_INCIDENTS,
        },
        "operators": operators,
        "excluded_operators": excluded_ops,
        "operator_half_years": halves,
        "excluded_operator_half_years": excluded_halves,
        "hypothesis": {
            "statement": "Does AQ Adjuster's <35 bottleneck safeguard flag operators or half-years whose reported "
                         "crash outcomes hide a weak dimension that a plain linear average would rate higher?",
            "operators": summarize(operators),
            "operator_half_years": summarize(halves),
        },
        "outcome_contrast": severity_split(incidents),
        "california_dmv_cross_check": compare_with_california(operators, av_path),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster NHTSA SGO ADS validation - " + COPYRIGHT)
    p.add_argument("--data-dir", help="folder with the two pinned NHTSA CSV files (offline)")
    p.add_argument("--derived", default=DERIVED_PATH, help="committed derived incident table")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--write-derived", help="write the derived incident table (needs the raw CSVs)")
    p.add_argument("--out", default="examples/real_world_nhtsa_sgo_validation.json")
    a = p.parse_args(argv)
    inc, stats, loaded_from, tables = load_incidents(a.data_dir, a.derived, allow_download=not a.no_download)
    if a.write_derived:
        if tables is None:
            p.error("--write-derived needs the raw NHTSA CSV files")
        with open(a.write_derived, "w") as f:
            json.dump(build_derived(tables), f, separators=(",", ":"), ensure_ascii=False)
            f.write("\n")
        print("Wrote", a.write_derived)
    rep = build_report(inc, stats, "pinned NHTSA SGO 2021-01 ADS CSV files (current + 2021-2025 archive), or the committed derived table built from them")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(DISCLAIMER)
    print("Loaded from:", loaded_from)
    print("Deduplicated incidents:", len(inc))
    for scope in ("operators", "operator_half_years"):
        s = rep["hypothesis"][scope]
        print("%s: %d scored, bottleneck triggered %d, linear>=70 but bottleneck %d" % (
            scope, s["units"], s["bottleneck_triggered"], s["linear_aq_at_least_70_but_bottleneck_triggered"]))
    for u in rep["operators"]:
        print("  %-14s n=%4d lin %6.2f adj %6.2f weakest(obs) %-26s %s" % (
            u["unit"], u["incidents"], u["linear_aq"], u["bottleneck_adjusted_aq"],
            u["weakest_observed_dimension"], ", ".join(u["dimensions_below_35"])))
    print("Wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
