#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
CMU AirLab ALFA UAV fault dataset (processed CSV telemetry).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: Keipour, A., Mousaei, M., and Scherer, S. (2020). ALFA: A Dataset for
UAV Fault and Anomaly Detection. Carnegie Mellon University. Dataset.
https://doi.org/10.1184/R1/12707963.v1  (CMU KiltHub / Figshare)
Paper: Keipour, Mousaei, Scherer, "ALFA: A dataset for UAV fault and anomaly
detection", The International Journal of Robotics Research, 2021 (online 2020),
doi:10.1177/0278364920966642.

The processed archive (processed.zip, 271,996,798 bytes) is NOT committed to this
repository. The script downloads it from the official Figshare file URL, checks
its SHA-256 and MD5, caches it locally, and reads only the CSV topics it needs
straight from the zip. An extracted copy can be used offline with --data-dir.

    python3 aq_alfa_uav_validation.py --out examples/real_world_uav_validation.json
    python3 aq_alfa_uav_validation.py --data-dir /path/to/processed.zip   # offline
    python3 aq_alfa_uav_validation.py --data-dir /path/to/processed       # extracted

DISCLAIMER: the mapping from flight telemetry to the six AQ dimensions is an
EXPLORATORY RETROSPECTIVE TELEMETRY MAPPING. It is not an airworthiness or
safety certification and not a judgement of any aircraft or autopilot.

Standard library only. Python 3.9+.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics as st
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

FIGSHARE_FILE_ID = 24095870
ARCHIVE_URL = "https://ndownloader.figshare.com/files/%d" % FIGSHARE_FILE_ID
ARCHIVE_NAME = "processed.zip"
ARCHIVE_BYTES = 271996798
ARCHIVE_SHA256 = "02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9"
ARCHIVE_MD5 = "792c36aef2fd1fd19a91a53e3b3dcfdf"  # published by Figshare/KiltHub
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "alfa")

DISCLAIMER = ("Exploratory retrospective telemetry mapping from the CMU AirLab ALFA UAV dataset "
              "(not an airworthiness or safety certification).")

# CSV topics used (suffix after the sequence name)
TOPICS = {
    "roll": "-mavros-nav_info-roll.csv",
    "pitch": "-mavros-nav_info-pitch.csv",
    "alt": "-mavros-global_position-rel_alt.csv",
    "vel": "-mavros-local_position-velocity.csv",
}
FAILURE_MARK = "-failure_status-"

BASELINE_S = 30.0
LANDING_DROP_M = 5.0
CHANNELS = ("roll", "pitch", "altitude", "speed")
FLOOR = {"roll": 5.0, "pitch": 5.0, "altitude": 3.0, "speed": 2.0}  # deg, deg, m, m/s
CONTAINMENT_SCALE = 0.25
SUSTAIN_S = 2.0

CATEGORY_ORDER = ["engine_failure", "aileron", "rudder", "elevator", "rudder_and_aileron",
                  "control_surface_all", "no_fault"]
CATEGORY_LABELS = {
    "engine_failure": "Engine failure (full power loss)",
    "aileron": "Aileron fault",
    "rudder": "Rudder fault",
    "elevator": "Elevator fault",
    "rudder_and_aileron": "Rudder + left aileron fault",
    "control_surface_all": "All control-surface faults",
    "no_fault": "No fault (nominal)",
}

MAPPING = {
    "channels": {
        "roll": "|commanded - measured| roll (mavros/nav_info/roll), degrees",
        "pitch": "|commanded - measured| pitch (mavros/nav_info/pitch), degrees",
        "altitude": "|relative altitude - baseline median altitude| (global_position/rel_alt), metres",
        "speed": "|horizontal ground speed - baseline median ground speed| (local_position/velocity), m/s",
    },
    "windows": {
        "fault_flights": "baseline = the %.0f s before fault onset (onset = first sample of any "
                         "failure_status CSV); evaluation = fault onset to the end of the recording"
                         % BASELINE_S,
        "nominal_flights": "the flight is split into two equal windows at its end (each at most %.0f s): "
                           "baseline then evaluation. If the recording ends in a descent (final altitude more "
                           "than %.0f m below the mid-flight median), the descending tail is trimmed first so "
                           "that a normal landing is not scored as a loss of containment."
                           % (BASELINE_S, LANDING_DROP_M),
    },
    "channel_departure": "A channel has 'departed' in the evaluation window when its mean deviation exceeds "
                         "thr = max(baseline 95th percentile, baseline median + floor/2, floor). "
                         "Departure latency = seconds from the start of the evaluation window until a 1 s "
                         "moving average first exceeds thr and stays above it for 2 s (brief spikes do not count). Exceedance = mean over the evaluation window of "
                         "max(0, deviation - thr) / max(baseline mean deviation, floor).",
    "failure_detection": {
        "weight": 18,
        "proxy": "Fault flights: how quickly the induced fault becomes visible in the aircraft's own "
                 "telemetry (earliest departure latency across the four channels), as a share of the "
                 "post-fault recording. ALFA logs no onboard detector output, so this is a telemetry "
                 "observability proxy, not measured detector performance. Nominal flights: absence of "
                 "unexplained departures.",
        "formula": "fault: 0 if no channel departs, else 100 * (1 - earliest_latency / evaluation_duration); "
                   "nominal: 100 * exp(-sum of channel exceedances)",
    },
    "containment": {
        "weight": 12,
        "proxy": "Loss of altitude containment: how far the minimum altitude in the evaluation window falls "
                 "below the baseline 5th-percentile altitude, as a fraction of the baseline median altitude.",
        "formula": "100 * exp(-altitude_loss_fraction / 0.25); loss = max(0, baseline_p05_alt - min_eval_alt) / baseline_median_alt",
    },
    "recovery": {
        "weight": 22,
        "proxy": "Whether deviations shrink or keep growing: mean normalised deviation of the four channels "
                 "in the first half vs the second half of the evaluation window.",
        "formula": "100 * min(1, max(h1, 0.25) / max(h2, 0.25)), h = mean over channels of (mean deviation / scale)",
    },
    "diversity_independence": {
        "weight": 18,
        "proxy": "How far the fault spreads across independent flight channels (roll, pitch, altitude, speed). "
                 "A fault contained to one axis leaves the others intact.",
        "formula": "100 * (channels that did not depart) / 4",
    },
    "collective_learning": {
        "weight": 16,
        "proxy": "How well the autopilot's existing control keeps the aircraft inside its own pre-fault "
                 "envelope after the fault (mean channel exceedance). ALFA has no cross-flight learning, so "
                 "this is an envelope-retention proxy.",
        "formula": "100 * exp(-mean channel exceedance)",
    },
    "useful_function": {
        "weight": 14,
        "proxy": "Preservation of useful flight: altitude retained and horizontal ground speed retained.",
        "formula": "100 * sqrt(max(0, 1 - altitude_loss_fraction) * min(1, median_eval_speed / median_baseline_speed))",
    },
    "notes": [
        "Airspeed from the pitot tube reads 0.0 for every flight from 2018-09-11 onward, so ground speed "
        "derived from local velocity is used instead of airspeed.",
        "nav_info altitude error is not used because several flights show large offsets before any fault.",
        "The sequence carbonZ_2018-07-18-12-10-11_no_ground_truth is listed by ALFA as a full power loss "
        "but has no failure_status ground truth, so it is inventoried and not scored.",
        "Sequences named *_with_emr_traj had an emergency trajectory activated when the failure happened; "
        "they are scored like the others and flagged in the per-flight records.",
        "Evidence Confidence is reported separately (share of expected telemetry samples present and "
        "length of the evaluation window) and never multiplied into AQ.",
    ],
}


def clamp(x):
    return max(0.0, min(100.0, x))


def percentile(vals, p):
    v = sorted(vals)
    if not v:
        raise ValueError("percentile of empty list")
    k = (len(v) - 1) * p
    i = int(k)
    j = min(i + 1, len(v) - 1)
    return v[i] + (v[j] - v[i]) * (k - i)


def _hashes(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def download_archive(cache_dir=CACHE_DIR):
    dest = os.path.join(cache_dir, ARCHIVE_NAME)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "aq-alfa-uav-validation/" + __version__})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


def locate_data(data_dir=None, cache_dir=CACHE_DIR, allow_download=True):
    """Return ('zip', path) or ('dir', path). Verifies the archive hash when a zip is used."""
    candidates = []
    if data_dir:
        if os.path.isfile(data_dir):
            candidates.append(("zip", data_dir))
        else:
            for sub in ("", ARCHIVE_NAME, "processed"):
                p = os.path.join(data_dir, sub) if sub else data_dir
                if os.path.isfile(p) and p.endswith(".zip"):
                    candidates.append(("zip", p))
                elif os.path.isdir(p) and _looks_like_sequences(p):
                    candidates.append(("dir", p))
        if not candidates:
            raise FileNotFoundError("no ALFA processed.zip or extracted processed/ sequences in " + data_dir)
    else:
        cached = os.path.join(cache_dir, ARCHIVE_NAME)
        if os.path.isfile(cached):
            candidates.append(("zip", cached))
        elif allow_download:
            candidates.append(("zip", download_archive(cache_dir)))
        else:
            raise FileNotFoundError("ALFA archive not cached and downloads disabled")
    kind, path = candidates[0]
    if kind == "zip":
        sha, md5 = _hashes(path)
        if sha != ARCHIVE_SHA256 or md5 != ARCHIVE_MD5:
            raise ValueError("ALFA archive hash mismatch for %s: sha256 %s md5 %s" % (path, sha, md5))
    return kind, path


def _looks_like_sequences(p):
    try:
        names = os.listdir(p)
    except OSError:
        return False
    if "processed" in names and os.path.isdir(os.path.join(p, "processed")):
        return False
    return any(n.startswith("carbonZ_") for n in names)


class Source:
    """Uniform access to sequence CSVs from the zip archive or an extracted directory."""

    def __init__(self, kind, path):
        self.kind = kind
        self.path = path
        self.zf = zipfile.ZipFile(path) if kind == "zip" else None
        if self.zf:
            names = self.zf.namelist()
        else:
            root = path
            if os.path.isdir(os.path.join(root, "processed")):
                root = os.path.join(root, "processed")
            self.root = root
            names = [os.path.join(root, d, f) for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))
                     for f in sorted(os.listdir(os.path.join(root, d)))]
        self.files = {}
        for n in names:
            parts = n.replace("\\", "/").split("/")
            if len(parts) < 2 or not parts[-1].endswith(".csv"):
                continue
            seq = parts[-2]
            if seq.startswith("carbonZ_"):
                self.files.setdefault(seq, []).append(n)

    def sequences(self):
        return sorted(self.files)

    def read(self, member):
        if self.zf:
            raw = self.zf.read(member)
        else:
            with open(member, "rb") as f:
                raw = f.read()
        return raw

    def topic(self, seq, suffix):
        for n in self.files.get(seq, []):
            if n.endswith(seq + suffix) or n.replace("\\", "/").endswith(suffix) and seq in n:
                return n
        return None

    def failure_files(self, seq):
        return sorted(n for n in self.files.get(seq, []) if FAILURE_MARK in n)


def _rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def category_of(seq):
    if "no_ground_truth" in seq:
        return "no_ground_truth"
    if seq.endswith("_no_failure"):
        return "no_fault"
    if "engine_failure" in seq:
        return "engine_failure"
    if "elevator" in seq:
        return "elevator"
    if "rudder" in seq and "aileron" in seq:
        return "rudder_and_aileron"
    if "rudder" in seq:
        return "rudder"
    if "aileron" in seq:
        return "aileron"
    return "unknown"


def parse_sequence(src, seq):
    """Parse one flight into time series (seconds from the first roll sample)."""
    used = {}
    series = {}
    for key, suffix in TOPICS.items():
        m = src.topic(seq, suffix)
        if m is None:
            raise ValueError("%s: missing %s" % (seq, suffix))
        raw = src.read(m)
        used[m.replace("\\", "/").split("/")[-1]] = hashlib.sha256(raw).hexdigest()
        series[key] = _rows(raw)
    if not series["roll"]:
        raise ValueError("%s: empty roll topic" % seq)
    t0 = int(series["roll"][0]["%time"]) / 1e9

    def ts(r):
        return int(r["%time"]) / 1e9 - t0

    roll = [(ts(r), _num(r["field.commanded"]), _num(r["field.measured"])) for r in series["roll"]]
    pitch = [(ts(r), _num(r["field.commanded"]), _num(r["field.measured"])) for r in series["pitch"]]
    alt = [(ts(r), _num(r["field.data"])) for r in series["alt"]]
    vel = [(ts(r), _num(r["field.twist.linear.x"]), _num(r["field.twist.linear.y"])) for r in series["vel"]]
    roll = [x for x in roll if None not in x]
    pitch = [x for x in pitch if None not in x]
    alt = [x for x in alt if None not in x]
    gs = [(t, math.hypot(x, y)) for t, x, y in vel if None not in (x, y)]
    for name, s in (("roll", roll), ("pitch", pitch), ("altitude", alt), ("velocity", gs)):
        if len(s) < 2:
            raise ValueError("%s: too few samples in %s" % (seq, name))

    faults = []
    for m in src.failure_files(seq):
        raw = src.read(m)
        used[m.replace("\\", "/").split("/")[-1]] = hashlib.sha256(raw).hexdigest()
        rows = _rows(raw)
        if rows:
            surf = m.replace("\\", "/").split(FAILURE_MARK)[-1][:-4]
            faults.append({"surface": surf, "onset_s": ts(rows[0]), "code": rows[0].get("field.data")})
    onset = min(f["onset_s"] for f in faults) if faults else None
    end = min(roll[-1][0], alt[-1][0], gs[-1][0])
    return {
        "sequence": seq,
        "category": category_of(seq),
        "emergency_trajectory": "with_emr_traj" in seq,
        "onset_s": onset,
        "fault_status": faults,
        "end_s": end,
        "roll": roll,
        "pitch": pitch,
        "alt": alt,
        "gs": gs,
        "files_sha256": dict(sorted(used.items())),
    }


def choose_windows(flight):
    """Return (baseline, evaluation, trimmed_tail_s)."""
    end = flight["end_s"]
    if flight["onset_s"] is not None:
        onset = flight["onset_s"]
        return (max(0.0, onset - BASELINE_S), onset), (onset, end + 1e-6), 0.0
    alt = flight["alt"]
    cut = end
    cruise = [a for t, a in alt if 0.3 * end <= t <= 0.7 * end]
    level = st.median(cruise)
    if alt[-1][1] < level - LANDING_DROP_M:
        cut = max(t for t, a in alt if a >= level - LANDING_DROP_M)
    L = min(BASELINE_S, cut / 2.0)
    return (cut - 2 * L, cut - L), (cut - L, cut + 1e-6), end - cut


def _in(series, win):
    return [x for x in series if win[0] <= x[0] < win[1]]


def channel_stats(flight, base, ev):
    alt_ref = st.median([x[1] for x in _in(flight["alt"], base)])
    gs_ref = st.median([x[1] for x in _in(flight["gs"], base)])
    defs = {
        "roll": (flight["roll"], lambda x: abs(x[1] - x[2])),
        "pitch": (flight["pitch"], lambda x: abs(x[1] - x[2])),
        "altitude": (flight["alt"], lambda x: abs(x[1] - alt_ref)),
        "speed": (flight["gs"], lambda x: abs(x[1] - gs_ref)),
    }
    out = {}
    for ch in CHANNELS:
        s, fn = defs[ch]
        b = [fn(x) for x in _in(s, base)]
        e = [(x[0], fn(x)) for x in _in(s, ev)]
        if not b or not e:
            raise ValueError("%s: empty window for %s" % (flight["sequence"], ch))
        floor = FLOOR[ch]
        thr = max(percentile(b, 0.95), st.median(b) + floor / 2.0, floor)
        scale = max(st.mean(b), floor)
        exc = st.mean([max(0.0, v - thr) for _, v in e]) / scale
        # Sustained departure: the 1 s moving average stays above thr at this sample
        # and at every sample during the following SUSTAIN_S seconds.
        lat = None
        mov = []
        for t, _ in e:
            win = [v for tt, v in e if t <= tt < t + 1.0]
            mov.append((t, st.mean(win) if win else None))
        for i, (t, m) in enumerate(mov):
            if m is None or m <= thr:
                continue
            follow = [mm for tt, mm in mov[i:] if tt < t + SUSTAIN_S]
            if follow and all(mm is not None and mm > thr for mm in follow) and (e[-1][0] - t) >= min(SUSTAIN_S, 1.0):
                lat = t - ev[0]
                break
        mid = (ev[0] + ev[1]) / 2.0
        h1 = [v for t, v in e if t < mid]
        h2 = [v for t, v in e if t >= mid]
        out[ch] = {
            "baseline_mean": st.mean(b),
            "threshold": thr,
            "evaluation_mean": st.mean([v for _, v in e]),
            "exceedance": exc,
            "departure_latency_s": lat,
            "departed": st.mean([v for _, v in e]) > thr,
            "h1": (st.mean(h1) if h1 else st.mean([v for _, v in e])) / scale,
            "h2": (st.mean(h2) if h2 else st.mean([v for _, v in e])) / scale,
            "baseline_samples": len(b),
            "evaluation_samples": len(e),
        }
    alt_b = [x[1] for x in _in(flight["alt"], base)]
    alt_e = [x[1] for x in _in(flight["alt"], ev)]
    loss = max(0.0, (percentile(alt_b, 0.05) - min(alt_e)) / alt_ref) if alt_ref > 0 else 0.0
    gs_e = st.median([x[1] for x in _in(flight["gs"], ev)])
    extra = {
        "baseline_median_altitude_m": alt_ref,
        "min_evaluation_altitude_m": min(alt_e),
        "altitude_loss_fraction": loss,
        "baseline_median_ground_speed_mps": gs_ref,
        "evaluation_median_ground_speed_mps": gs_e,
        "ground_speed_retention": gs_e / gs_ref if gs_ref > 0 else 0.0,
        "evaluation_duration_s": ev[1] - ev[0],
    }
    return out, extra


def dimension_scores(flight, ch, extra):
    fault = flight["onset_s"] is not None
    exc = [ch[c]["exceedance"] for c in CHANNELS]
    lats = [ch[c]["departure_latency_s"] for c in CHANNELS if ch[c]["departure_latency_s"] is not None]
    dur = extra["evaluation_duration_s"]
    if fault:
        det = 0.0 if not lats else 100.0 * (1.0 - min(lats) / dur)
    else:
        det = 100.0 * math.exp(-math.fsum(exc))
    cont = 100.0 * math.exp(-extra["altitude_loss_fraction"] / CONTAINMENT_SCALE)
    h1 = st.mean([ch[c]["h1"] for c in CHANNELS])
    h2 = st.mean([ch[c]["h2"] for c in CHANNELS])
    rec = 100.0 * min(1.0, max(h1, 0.25) / max(h2, 0.25))
    ndep = sum(1 for c in CHANNELS if ch[c]["departed"])
    div = 100.0 * (len(CHANNELS) - ndep) / len(CHANNELS)
    learn = 100.0 * math.exp(-st.mean(exc))
    useful = 100.0 * math.sqrt(max(0.0, 1.0 - extra["altitude_loss_fraction"])
                               * min(1.0, extra["ground_speed_retention"]))
    s = {"failure_detection": det, "containment": cont, "recovery": rec,
         "diversity_independence": div, "collective_learning": learn, "useful_function": useful}
    return {k: round(clamp(v), 2) for k, v in s.items()}


def evidence_confidence(ch, extra):
    samples = min(ch[c]["evaluation_samples"] for c in CHANNELS)
    dur_part = min(1.0, extra["evaluation_duration_s"] / 10.0)
    sample_part = min(1.0, samples / 20.0)
    return round(100.0 * (0.5 * dur_part + 0.5 * sample_part), 2)


def score_flight(flight):
    base, ev, trim = choose_windows(flight)
    ch, extra = channel_stats(flight, base, ev)
    s = dimension_scores(flight, ch, extra)
    conf = evidence_confidence(ch, extra)
    aq = aq_formula.compute_aq(s, conf)
    weakest = min(aq_formula.DIMENSIONS, key=lambda k: s[k])
    below = [aq_formula.LABELS[k] for k in aq_formula.DIMENSIONS if s[k] < aq_formula.BOTTLENECK_THRESHOLD]
    r4 = lambda v: None if v is None else round(v, 4)
    return {
        "sequence": flight["sequence"],
        "category": flight["category"],
        "emergency_trajectory": flight["emergency_trajectory"],
        "fault_onset_s": r4(flight["onset_s"]),
        "fault_status": [{"surface": f["surface"], "onset_s": r4(f["onset_s"]), "code": f["code"]}
                         for f in flight["fault_status"]],
        "recording_end_s": r4(flight["end_s"]),
        "post_fault_duration_s": r4(flight["end_s"] - flight["onset_s"]) if flight["onset_s"] is not None else None,
        "baseline_window_s": [r4(base[0]), r4(base[1])],
        "evaluation_window_s": [r4(ev[0]), r4(ev[1])],
        "nominal_landing_tail_trimmed_s": r4(trim),
        "telemetry": {
            "baseline_median_altitude_m": r4(extra["baseline_median_altitude_m"]),
            "min_evaluation_altitude_m": r4(extra["min_evaluation_altitude_m"]),
            "altitude_loss_fraction": r4(extra["altitude_loss_fraction"]),
            "ground_speed_retention": r4(extra["ground_speed_retention"]),
            "channels": {c: {
                "baseline_mean_deviation": r4(ch[c]["baseline_mean"]),
                "evaluation_mean_deviation": r4(ch[c]["evaluation_mean"]),
                "departure_threshold": r4(ch[c]["threshold"]),
                "exceedance": r4(ch[c]["exceedance"]),
                "departure_latency_s": r4(ch[c]["departure_latency_s"]),
                "departed": ch[c]["departed"],
            } for c in CHANNELS},
        },
        "dimension_scores": {aq_formula.LABELS[k]: s[k] for k in aq_formula.DIMENSIONS},
        "dimensions_below_35": below,
        "linear_aq": aq["linear_aq"],
        "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
        "linear_minus_adjusted": round(aq["linear_aq"] - aq["bottleneck_adjusted_aq"], 2),
        "bottleneck_triggered": aq["bottleneck_triggered"],
        "bottleneck_alert": aq["bottleneck_alert"],
        "weakest_dimension": aq_formula.LABELS[weakest],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
        "evidence_confidence_pct": aq["evidence_confidence_pct"],
        "files_sha256": flight["files_sha256"],
    }


def _bands(units, key):
    out = {}
    for u in units:
        out[u[key]] = out.get(u[key], 0) + 1
    return dict(sorted(out.items()))


def summarize(units):
    if not units:
        return {"flights": 0}
    trig = [u for u in units if u["bottleneck_triggered"]]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_dim = {}
    for u in units:
        for d in u["dimensions_below_35"]:
            by_dim[d] = by_dim.get(d, 0) + 1
    dims = {}
    for k in aq_formula.DIMENSIONS:
        lab = aq_formula.LABELS[k]
        dims[lab] = round(st.mean([u["dimension_scores"][lab] for u in units]), 2)
    return {
        "flights": len(units),
        "mean_linear_aq": round(st.mean([u["linear_aq"] for u in units]), 2),
        "mean_bottleneck_adjusted_aq": round(st.mean([u["bottleneck_adjusted_aq"] for u in units]), 2),
        "bottleneck_triggered": len(trig),
        "bottleneck_rate": round(len(trig) / len(units), 4),
        "linear_aq_at_least_70": sum(1 for u in units if u["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_blind_spot_flights": [
            {"sequence": u["sequence"], "linear_aq": u["linear_aq"],
             "bottleneck_adjusted_aq": u["bottleneck_adjusted_aq"], "alert": u["bottleneck_alert"],
             "band_from_linear_only": u["band_from_linear_only"], "band_from_adjusted": u["band_from_adjusted"]}
            for u in hidden],
        "flights_with_dimension_below_35": dict(sorted(by_dim.items())),
        "mean_dimension_scores": dims,
        "bands_if_linear_only": _bands(units, "band_from_linear_only"),
        "bands_with_bottleneck_safeguard": _bands(units, "band_from_adjusted"),
        "mean_evidence_confidence_pct": round(st.mean([u["evidence_confidence_pct"] for u in units]), 2),
    }


def build_report(kind, path):
    src = Source(kind, path)
    seqs = src.sequences()
    flights = []
    excluded = []
    inventory = {}
    for seq in seqs:
        fl = parse_sequence(src, seq)
        inventory[fl["category"]] = inventory.get(fl["category"], 0) + 1
        if fl["category"] in ("no_ground_truth", "unknown"):
            excluded.append({"sequence": seq, "category": fl["category"],
                             "reason": "no failure_status ground truth in the dataset"
                             if fl["category"] == "no_ground_truth" else "unrecognised sequence name"})
            continue
        flights.append(score_flight(fl))

    groups = {}
    for u in flights:
        groups.setdefault(u["category"], []).append(u)
    cs = [u for u in flights if u["category"] in ("aileron", "rudder", "elevator", "rudder_and_aileron")]
    groups["control_surface_all"] = cs
    summary = {c: summarize(groups.get(c, [])) for c in CATEGORY_ORDER}

    eng = summary["engine_failure"]
    ctl = summary["control_surface_all"]
    nom = summary["no_fault"]

    def rate_below(units, label):
        return round(sum(1 for u in units if label in u["dimensions_below_35"]) / len(units), 4) if units else None

    per_dim = {}
    for k in aq_formula.DIMENSIONS:
        lab = aq_formula.LABELS[k]
        per_dim[lab] = {
            "engine_failure": rate_below(groups.get("engine_failure", []), lab),
            "control_surface_all": rate_below(cs, lab),
            "no_fault": rate_below(groups.get("no_fault", []), lab),
        }
    more_often = (eng.get("bottleneck_rate", 0) > ctl.get("bottleneck_rate", 0)
                  and eng.get("bottleneck_rate", 0) > nom.get("bottleneck_rate", 0))
    lowest_engine_dims = sorted(per_dim, key=lambda l: (eng["mean_dimension_scores"][l], l))[:2]
    hidden_all = [h for c in CATEGORY_ORDER if c != "control_surface_all"
                  for h in summary[c].get("hidden_blind_spot_flights", [])]
    return {
        "report": "AQ Adjuster v1.0 real-world public UAV fault dataset validation (CMU AirLab ALFA)",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": "ALFA: A Dataset for UAV Fault and Anomaly Detection (CMU AirLab)",
            "dataset_page": "https://theairlab.org/alfa-dataset",
            "repository_record": "https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963",
            "doi": "10.1184/R1/12707963.v1",
            "archive": ARCHIVE_NAME,
            "archive_url": ARCHIVE_URL,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "archive_md5_published": ARCHIVE_MD5,
            "loaded_from": {"kind": kind, "path_basename": os.path.basename(path.rstrip("/"))},
            "license": "CC BY 4.0 (KiltHub record metadata); the dataset README.txt states CC0",
            "citation": "Keipour, A., Mousaei, M., and Scherer, S. ALFA: A dataset for UAV fault and anomaly "
                        "detection. The International Journal of Robotics Research, 2021. "
                        "doi:10.1177/0278364920966642. Dataset: Keipour, Mousaei, Scherer (2020), "
                        "Carnegie Mellon University, doi:10.1184/R1/12707963.v1.",
            "note": "Raw data are downloaded and hash-checked, not redistributed in this repository.",
        },
        "records": {
            "sequences_in_archive": len(seqs),
            "flights_scored": len(flights),
            "excluded": excluded,
            "sequences_by_category": dict(sorted(inventory.items())),
            "fault_types_scored": sorted(set(u["category"] for u in flights if u["category"] != "no_fault")),
        },
        "mapping": MAPPING,
        "formula": "AQ Adjuster v1.0 (aq_formula.py): Linear AQ = weighted sum; if min dimension < 35, "
                   "Adjusted AQ = max(0, Linear AQ - (35 - min) * 0.55).",
        "category_summary": summary,
        "flights": flights,
        "prediction": {
            "statement": "Engine-failure flights trigger <35 bottleneck caps (especially on Recovery / "
                         "Preservation of Useful Function) more often than control-surface faults or nominal "
                         "flights; and some flights with Linear AQ >= 70 are caught by the <35 safeguard.",
            "engine_vs_control_surface_vs_nominal_bottleneck_rate": {
                "engine_failure": eng.get("bottleneck_rate"),
                "control_surface_all": ctl.get("bottleneck_rate"),
                "no_fault": nom.get("bottleneck_rate"),
            },
            "engine_bottleneck_more_frequent": more_often,
            "share_of_flights_below_35_by_dimension": per_dim,
            "engine_lowest_mean_dimensions": lowest_engine_dims,
            "engine_mean_dimension_scores": eng["mean_dimension_scores"],
            "engine_flights_without_bottleneck": [u["sequence"] for u in groups.get("engine_failure", [])
                                                  if not u["bottleneck_triggered"]],
            "linear_aq_at_least_70_but_bottleneck_triggered": hidden_all,
        },
    }


def print_summary(rep, out):
    print(DISCLAIMER)
    r = rep["records"]
    print("Sequences in archive: %d, scored: %d, excluded: %d" % (
        r["sequences_in_archive"], r["flights_scored"], len(r["excluded"])))
    print("%-34s %3s %8s %8s %5s %s" % ("category", "n", "linear", "adjusted", "bn", "bands (safeguard)"))
    for c in CATEGORY_ORDER:
        s = rep["category_summary"][c]
        if not s.get("flights"):
            continue
        print("%-34s %3d %8.2f %8.2f %5d %s" % (CATEGORY_LABELS[c], s["flights"], s["mean_linear_aq"],
                                              s["mean_bottleneck_adjusted_aq"], s["bottleneck_triggered"],
                                              s["bands_with_bottleneck_safeguard"]))
    p = rep["prediction"]
    print("Engine bottleneck more frequent than control-surface and nominal:", p["engine_bottleneck_more_frequent"])
    print("Linear >= 70 but bottleneck triggered:", len(p["linear_aq_at_least_70_but_bottleneck_triggered"]))
    print("Wrote", out)


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster ALFA UAV dataset validation - " + COPYRIGHT)
    p.add_argument("--data-dir", help="offline processed.zip, or a directory holding processed.zip or the "
                                      "extracted processed/ sequence folders")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading if not cached")
    p.add_argument("--out", default="examples/real_world_uav_validation.json")
    a = p.parse_args(argv)
    kind, path = locate_data(a.data_dir, allow_download=not a.no_download)
    rep = build_report(kind, path)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print_summary(rep, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
