#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on real public
California DMV autonomous-vehicle disengagement and collision data.

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: DR-AIR (Data Repository for Artificial Intelligence Reliability),
https://github.com/yili-hong/DR-AIR (GPL-3.0 repository), folders
California-DMV-Disengagement-Data and California-DMV-Collision-Data.
Original records: California DMV disengagement and collision reports,
cleaned by Min, Hong, King and Meeker (2022), JRSS-C 71, 987-1013.

The raw CSVs are NOT committed to this repository. The script downloads them
from a pinned DR-AIR commit, checks their SHA-256, and caches them locally.

    python3 aq_av_dataset_validation.py --out examples/real_world_av_validation.json
    python3 aq_av_dataset_validation.py --data-dir /path/to/DR-AIR   # offline copy

DISCLAIMER: the mapping from regulatory filings to the six AQ dimensions is an
EXPLORATORY RETROSPECTIVE MAPPING. It is not an official safety rating,
not a certification, and not a judgement of any manufacturer.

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
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DR_AIR_COMMIT = "2eb743870da07bed713d7357d853590f1522cc34"
RAW_BASE = "https://raw.githubusercontent.com/yili-hong/DR-AIR/" + DR_AIR_COMMIT + "/"
FILES = {
    "disengagements": "California-DMV-Disengagement-Data/disengagement.event.dat.csv",
    "miles": "California-DMV-Disengagement-Data/mile.dat.csv",
    "months": "California-DMV-Disengagement-Data/time.int.tab.csv",
    "collisions": "California-DMV-Collision-Data/collision.event.dat.csv",
}
SHA256 = {
    "disengagements": "6d3c94eacf9cd67bbb4de366cc57326062cde8e6aa948fd2ee2cc8a47b877f60",
    "miles": "2a033338cc154948ee74c02174666266ad162792e262f1d88aedd2c57cf00368",
    "months": "5ded2ad74fca86ae8d6b39214117a378a3500f40fb3c78b54382b533d26ea1b9",
    "collisions": "54ee505bf4a0a1a80ebbabbc9adf6d66771785cb39a265a099a31468ba95a59f",
}
MONTH_IDS = ["T%d" % i for i in range(1, 25)]
MIN_FLEET_MONTH_MILES = 1000.0
JEFFREYS = 0.5
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "dr-air-" + DR_AIR_COMMIT[:12])

DISCLAIMER = ("Exploratory retrospective mapping from public regulatory filings (California DMV "
              "disengagement and collision reports, as cleaned and published in DR-AIR). "
              "Not an official safety rating, certification, or judgement of any manufacturer.")

MAPPING = {
    "failure_detection": {
        "weight": 18,
        "proxy": "Share of recorded adverse events (disengagements + collisions) that were disengagements, "
                 "i.e. where a human or the system took over before a crash was recorded.",
        "formula": "100 * (D + 0.5) / (D + C + 0.5)",
    },
    "containment": {
        "weight": 12,
        "proxy": "Collisions per 100,000 autonomous miles, compared with the pooled cohort rate.",
        "formula": "100 * exp(-(collisions_per_100k_miles) / cohort_collisions_per_100k_miles)",
    },
    "recovery": {
        "weight": 22,
        "proxy": "Change in miles between disengagements versus the previous month (fleet-month), or the mean "
                 "of those month-to-month changes (fleet). 50 = unchanged.",
        "formula": "clamp(50 + 50 * ln(MPD_now / MPD_prev) / ln(4)); 50 if no previous month",
    },
    "diversity_independence": {
        "weight": 18,
        "proxy": "How evenly disengagements are spread across the fleet's vehicles (normalised Shannon entropy "
                 "of disengagement counts per VIN). Concentration on one vehicle scores low.",
        "formula": "100 * H / ln(D), H = -sum(p_v * ln(p_v)); 100 if D < 2",
    },
    "collective_learning": {
        "weight": 16,
        "proxy": "Change in miles between disengagements: second 12 months vs first 12 months (fleet), or this "
                 "month vs up to 3 preceding months (fleet-month). 50 = unchanged.",
        "formula": "clamp(50 + 50 * ln(MPD_later / MPD_earlier) / ln(4)); 50 if no earlier period",
    },
    "useful_function": {
        "weight": 14,
        "proxy": "Miles between disengagements (Jeffreys-smoothed), log-scaled so that twice the pooled cohort "
                 "miles-per-disengagement scores 100.",
        "formula": "clamp(100 * ln(1 + MPD) / ln(1 + 2 * cohort_MPD)), MPD = miles / (D + 0.5)",
    },
    "notes": [
        "D = disengagement events, C = collision events, MPD = miles per disengagement.",
        "Cohort constants are computed from the pooled data of all four manufacturers over all 24 months.",
        "Identical rows (same manufacturer, VIN and date) are kept as separate events, as published.",
        "The cleaned DR-AIR disengagement file has no cause/initiator fields, so perception-vs-control "
        "failure causes cannot be mapped from it; only counts, vehicles, months, collisions and miles are used.",
        "Disengagements are ambiguous: a takeover can be the safety driver catching a problem (good detection) "
        "or the system failing. They are treated as recorded adverse events, following the source literature.",
        "Fleet-months with fewer than %d autonomous miles are excluded as too little exposure." % int(MIN_FLEET_MONTH_MILES),
        "Evidence Confidence is reported separately (exposure-based) and never multiplied into AQ.",
    ],
}


def clamp(x):
    return max(0.0, min(100.0, x))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_files(data_dir=None, cache_dir=CACHE_DIR, allow_download=True):
    """Return {key: text} for the four CSVs, verifying SHA-256 of each."""
    out = {}
    for key, rel in FILES.items():
        raw = None
        candidates = []
        if data_dir:
            candidates.append(os.path.join(data_dir, rel))
        candidates.append(os.path.join(cache_dir, rel))
        for c in candidates:
            if os.path.isfile(c):
                with open(c, "rb") as f:
                    raw = f.read()
                break
        if raw is None:
            if not allow_download:
                raise FileNotFoundError("missing %s and downloading disabled" % rel)
            req = urllib.request.Request(RAW_BASE + rel, headers={"User-Agent": "aq-av-dataset-validation/" + __version__})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            dest = os.path.join(cache_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:
                f.write(raw)
        digest = sha256_bytes(raw)
        if digest != SHA256[key]:
            raise ValueError("SHA-256 mismatch for %s: got %s" % (rel, digest))
        out[key] = raw.decode("utf-8-sig")
    return out


def parse(texts):
    rows = {k: list(csv.DictReader(io.StringIO(v))) for k, v in texts.items()}
    months = {r["MonthID"]: {"start": r["start.time"], "end": r["end.time"]} for r in rows["months"]}
    return rows, months


class Dataset:
    def __init__(self, rows):
        self.miles = rows["miles"]
        self.dis = rows["disengagements"]
        self.col = rows["collisions"]
        self.manufacturers = sorted(set(r["Manufacturer"] for r in self.miles))

    def agg(self, m, ts):
        ts = set(ts)
        miles = math.fsum(float(r[t] or 0) for r in self.miles if r["Manufacturer"] == m for t in ts)
        d = sum(1 for r in self.dis if r["Manufacturer"] == m and r["MonthID"] in ts)
        c = sum(1 for r in self.col if r["Manufacturer"] == m and r["MonthID"] in ts)
        return miles, d, c

    def vin_counts(self, m, ts):
        ts = set(ts)
        counts = {}
        for r in self.dis:
            if r["Manufacturer"] == m and r["MonthID"] in ts:
                counts[r["VIN"]] = counts.get(r["VIN"], 0) + 1
        return counts

    def cohort(self):
        tm = td = tc = 0
        for m in self.manufacturers:
            a, b, c = self.agg(m, MONTH_IDS)
            tm += a
            td += b
            tc += c
        return {"miles": tm, "disengagements": td, "collisions": tc,
                "miles_per_disengagement": tm / td, "collisions_per_100k_miles": 1e5 * tc / tm}


def mpd(miles, d):
    return miles / (d + JEFFREYS)


def change_score(later, earlier):
    if later is None or earlier is None or later <= 0 or earlier <= 0:
        return 50.0
    return clamp(50.0 + 50.0 * math.log(later / earlier) / math.log(4.0))


def diversity_score(counts, d):
    if d < 2:
        return 100.0
    h = -math.fsum((v / d) * math.log(v / d) for v in counts.values())
    return clamp(100.0 * h / math.log(d))


def evidence_confidence(miles, vins_active):
    """Separate exposure-based confidence: grows with miles and active vehicles, never enters AQ."""
    mile_part = min(1.0, math.log(1 + miles) / math.log(1 + 100000.0))
    vin_part = min(1.0, vins_active / 10.0)
    return round(100.0 * (0.7 * mile_part + 0.3 * vin_part), 2)


def active_vins(ds, m, ts):
    return sum(1 for r in ds.miles if r["Manufacturer"] == m and any(float(r[t] or 0) > 0 for t in ts))


def score_unit(ds, coh, m, ts, prev_ts, earlier_ts):
    miles, d, c = ds.agg(m, ts)
    cur = mpd(miles, d)
    s = {}
    s["failure_detection"] = 100.0 * (d + JEFFREYS) / (d + c + JEFFREYS)
    s["containment"] = clamp(100.0 * math.exp(-(1e5 * c / miles) / coh["collisions_per_100k_miles"]))
    if prev_ts and ds.agg(m, prev_ts)[0] > 0:
        pm, pd_, _ = ds.agg(m, prev_ts)
        s["recovery"] = change_score(cur, mpd(pm, pd_))
    else:
        s["recovery"] = 50.0
    s["diversity_independence"] = diversity_score(ds.vin_counts(m, ts), d)
    if earlier_ts and ds.agg(m, earlier_ts)[0] > 0:
        em, ed, _ = ds.agg(m, earlier_ts)
        s["collective_learning"] = change_score(cur, mpd(em, ed))
    else:
        s["collective_learning"] = 50.0
    s["useful_function"] = clamp(100.0 * math.log(1 + cur) / math.log(1 + 2 * coh["miles_per_disengagement"]))
    s = {k: round(v, 2) for k, v in s.items()}
    conf = evidence_confidence(miles, active_vins(ds, m, ts))
    aq = aq_formula.compute_aq(s, conf)
    raw = {
        "miles": round(miles, 1),
        "disengagements": d,
        "collisions": c,
        "miles_per_disengagement": round(miles / d, 1) if d else None,
        "disengagements_per_100k_miles": round(1e5 * d / miles, 3),
        "collisions_per_100k_miles": round(1e5 * c / miles, 3),
        "vehicles_with_disengagements": len(ds.vin_counts(m, ts)),
    }
    return raw, s, aq


def unit_record(unit_id, manufacturer, period, raw, s, aq):
    weakest = min(aq_formula.DIMENSIONS, key=lambda k: s[k])
    return {
        "unit": unit_id,
        "manufacturer": manufacturer,
        "period": period,
        "raw": raw,
        "dimension_scores": {aq_formula.LABELS[k]: s[k] for k in aq_formula.DIMENSIONS},
        "linear_aq": aq["linear_aq"],
        "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
        "linear_minus_adjusted": round(aq["linear_aq"] - aq["bottleneck_adjusted_aq"], 2),
        "bottleneck_triggered": aq["bottleneck_triggered"],
        "bottleneck_alert": aq["bottleneck_alert"],
        "weakest_dimension": aq_formula.LABELS[weakest],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
        "evidence_confidence_pct": aq["evidence_confidence_pct"],
    }


def summarize(units):
    trig = [u for u in units if u["bottleneck_triggered"]]
    lin70 = [u for u in units if u["linear_aq"] >= 70]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_dim = {}
    for u in trig:
        by_dim[u["weakest_dimension"]] = by_dim.get(u["weakest_dimension"], 0) + 1
    bands_lin = {}
    bands_adj = {}
    for u in units:
        bands_lin[u["band_from_linear_only"]] = bands_lin.get(u["band_from_linear_only"], 0) + 1
        bands_adj[u["band_from_adjusted"]] = bands_adj.get(u["band_from_adjusted"], 0) + 1
    return {
        "units": len(units),
        "bottleneck_triggered": len(trig),
        "bottleneck_triggered_units": [u["unit"] for u in trig],
        "linear_aq_at_least_70": len(lin70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_blind_spot_units": [
            {"unit": u["unit"], "linear_aq": u["linear_aq"], "bottleneck_adjusted_aq": u["bottleneck_adjusted_aq"],
             "alert": u["bottleneck_alert"], "band_from_linear_only": u["band_from_linear_only"],
             "band_from_adjusted": u["band_from_adjusted"]} for u in hidden],
        "bottleneck_by_weakest_dimension": dict(sorted(by_dim.items())),
        "max_linear_minus_adjusted": max([u["linear_minus_adjusted"] for u in units] or [0.0]),
        "bands_if_linear_only": dict(sorted(bands_lin.items())),
        "bands_with_bottleneck_safeguard": dict(sorted(bands_adj.items())),
    }


def build_report(texts):
    rows, months = parse(texts)
    ds = Dataset(rows)
    coh = ds.cohort()

    fleets = []
    for m in ds.manufacturers:
        raw, s, aq = score_unit(ds, coh, m, MONTH_IDS, MONTH_IDS[:12], MONTH_IDS[:12])
        # fleet recovery / learning: second year vs first year
        y1 = ds.agg(m, MONTH_IDS[:12])
        y2 = ds.agg(m, MONTH_IDS[12:])
        s["recovery"] = round(change_score(mpd(y2[0], y2[1]), mpd(y1[0], y1[1])), 2)
        s["collective_learning"] = s["recovery"]
        conf = evidence_confidence(raw["miles"], active_vins(ds, m, MONTH_IDS))
        aq = aq_formula.compute_aq(s, conf)
        raw["year1"] = {"miles": round(y1[0], 1), "disengagements": y1[1], "collisions": y1[2]}
        raw["year2"] = {"miles": round(y2[0], 1), "disengagements": y2[1], "collisions": y2[2]}
        fleets.append(unit_record(m, m, "T1-T24", raw, s, aq))

    fleet_months = []
    excluded = []
    for m in ds.manufacturers:
        for i, t in enumerate(MONTH_IDS):
            miles, d, c = ds.agg(m, [t])
            if miles < MIN_FLEET_MONTH_MILES:
                excluded.append({"unit": "%s %s" % (m, t), "miles": round(miles, 1),
                                 "disengagements": d, "collisions": c})
                continue
            prev = [MONTH_IDS[i - 1]] if i > 0 else None
            earlier = MONTH_IDS[max(0, i - 3):i] if i > 0 else None
            raw, s, aq = score_unit(ds, coh, m, [t], prev, earlier)
            period = "%s to %s" % (months[t]["start"], months[t]["end"])
            fleet_months.append(unit_record("%s %s" % (m, t), m, period, raw, s, aq))

    identical = len(ds.dis) - len(set(tuple(r.values()) for r in ds.dis))
    return {
        "report": "AQ Adjuster v1.0 real-world public AV dataset validation",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "repository": "https://github.com/yili-hong/DR-AIR",
            "pinned_commit": DR_AIR_COMMIT,
            "files": {k: {"url": RAW_BASE + v, "sha256": SHA256[k]} for k, v in FILES.items()},
            "original_source": "California Department of Motor Vehicles AV disengagement reports (OL 311R) and "
                               "AV collision reports (OL 316), cleaned by Min, Hong, King and Meeker (2022).",
            "citation": "Zheng, S., J. M. Clark, F. Salboukh, P. Silva, K. da Mata, F. Pan, J. Min, J. Lian, "
                        "C. B. King, L. Fiondella, et al. (2025). Bridging the data gap in AI reliability research "
                        "and establishing DR-AIR. arXiv:2502.12386. Cleaning: Min, J., Y. Hong, C. B. King, and "
                        "W. Q. Meeker (2022). JRSS Series C 71, 987-1013.",
            "repository_license": "GPL-3.0 (raw CSVs are downloaded, not redistributed in this repository)",
        },
        "records": {
            "disengagement_events": len(ds.dis),
            "collision_events": len(ds.col),
            "vehicle_mileage_rows": len(ds.miles),
            "month_intervals": len(months),
            "identical_disengagement_rows_kept": identical,
            "manufacturers": ds.manufacturers,
            "period": "%s to %s" % (months["T1"]["start"], months["T24"]["end"]),
            "total_events_analyzed": len(ds.dis) + len(ds.col),
        },
        "cohort_constants": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in coh.items()},
        "mapping": MAPPING,
        "formula": "AQ Adjuster v1.0 (aq_formula.py): Linear AQ = weighted sum; if min dimension < 35, "
                   "Adjusted AQ = max(0, Linear AQ - (35 - min) * 0.55).",
        "fleets": fleets,
        "fleet_months": fleet_months,
        "excluded_fleet_months": excluded,
        "hypothesis": {
            "statement": "Does AQ Adjuster's <35 bottleneck safeguard flag real fleets/periods with severe "
                         "single-dimension blind spots that a plain linear average would rate much higher?",
            "fleets": summarize(fleets),
            "fleet_months": summarize(fleet_months),
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster real-world AV dataset validation - " + COPYRIGHT)
    p.add_argument("--data-dir", help="local DR-AIR checkout (offline); otherwise cached/downloaded")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--out", default="examples/real_world_av_validation.json")
    a = p.parse_args(argv)
    texts = load_files(a.data_dir, allow_download=not a.no_download)
    rep = build_report(texts)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
        f.write("\n")
    h = rep["hypothesis"]
    print(DISCLAIMER)
    print("Records: %d disengagements, %d collisions, %d vehicle mileage rows" % (
        rep["records"]["disengagement_events"], rep["records"]["collision_events"], rep["records"]["vehicle_mileage_rows"]))
    for scope in ("fleets", "fleet_months"):
        s = h[scope]
        print("%s: %d units, bottleneck triggered %d, linear>=70 but bottleneck %d" % (
            scope, s["units"], s["bottleneck_triggered"], s["linear_aq_at_least_70_but_bottleneck_triggered"]))
    for u in rep["fleets"]:
        print("  %-8s lin %6.2f adj %6.2f %-32s %s" % (u["unit"], u["linear_aq"], u["bottleneck_adjusted_aq"],
                                                     u["band_from_adjusted"], u["bottleneck_alert"] or ""))
    print("Wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
