#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public NASA
SMAP satellite and MSL (Curiosity rover) telemetry anomaly dataset
(Hundman et al., KDD 2018, arXiv:1802.04431; telemanom).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: the telemanom repository (https://github.com/khundman/telemanom,
commit 2e6c5b6c3558e7835601519b7bdef37c649bdbdc) ships labeled_anomalies.csv and
its README links the raw data on Kaggle:
https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl
The Kaggle archive is downloaded, hash-checked and cached locally. It is NOT
committed to this repository. For offline use and CI, a compact derived table
(examples/nasa_telemanom_derived.json) holds the per-channel envelope and
per-window statistics computed from the raw telemetry.

    python3 aq_nasa_telemanom_validation.py --out examples/real_world_nasa_telemanom_validation.json
    python3 aq_nasa_telemanom_validation.py --data-dir /path/to/archive.zip      # offline
    python3 aq_nasa_telemanom_validation.py --data-dir /path/to/extracted        # offline
    python3 aq_nasa_telemanom_validation.py --derived examples/nasa_telemanom_derived.json
    python3 aq_nasa_telemanom_validation.py --write-derived examples/nasa_telemanom_derived.json

DISCLAIMER: this is an exploratory retrospective mapping of public SENSOR-LEVEL
telemetry, not whole-system behaviour, and not a safety or certification result.

Standard library only. Python 3.9+.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import statistics as st
import struct
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aq_formula  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

REPO_COMMIT = "2e6c5b6c3558e7835601519b7bdef37c649bdbdc"
ARCHIVE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
               "patrickfleith/nasa-anomaly-detection-dataset-smap-msl")
ARCHIVE_NAME = "nasa-anomaly-detection-dataset-smap-msl.zip"
ARCHIVE_BYTES = 86004011
ARCHIVE_SHA256 = "6084d3ee3906381f2c98aa3773b6b2d77c82413503faa78f962196582e873733"
LABELS_NAME = "labeled_anomalies.csv"
LABELS_BYTES = 3956
LABELS_SHA256 = "057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "nasa_telemanom")
DERIVED_PATH = os.path.join("examples", "nasa_telemanom_derived.json")

DISCLAIMER = ("Exploratory retrospective mapping of public data, not a safety or certification result. "
              "NASA SMAP/MSL telemetry is sensor-level telemetry, not whole-system behaviour.")

SCALE_FLOOR = 0.05
NOT_OBSERVABLE_DEFAULT = 50.0
OBSERVED = ("failure_detection", "containment", "recovery", "useful_function")
NOT_OBSERVABLE = ("diversity_independence", "collective_learning")

MAPPING = {
    "scope": "Sensor-level telemetry. Each channel is one anonymised telemetry stream (column 0 of its .npy "
             "file; the other columns are one-hot command encodings and are not used). Nothing in the dataset "
             "records whole-spacecraft behaviour, operator actions or repairs.",
    "envelope": "For each channel the normal envelope is [min, max] of the TRAIN split telemetry (column 0). "
                "A TEST sample is outside the envelope when it is below the train minimum or above the train "
                "maximum. Normalised excess of a sample = distance outside the envelope / scale, "
                "scale = max(train max - train min, %.2f). The floor keeps the scale defined for channels "
                "whose train split is constant." % SCALE_FLOOR,
    "units": {
        "channel": "One labeled telemetry channel. Its labeled anomaly windows in the TEST split are the "
                   "ground truth. Channel P-2 appears in two label rows with overlapping windows; both rows "
                   "are kept as separate windows and the channel is scored once.",
        "window": "One labeled anomaly window (inclusive start and end indices, as used by telemanom), paired "
                  "with a matched normal window.",
        "matched_normal_window": "The earliest TEST segment of the same channel and the same length that "
                                 "contains no labeled anomaly sample. If no unlabeled segment is that long "
                                 "(M-1 and M-2), the longest unlabeled run is used and flagged as shortened.",
        "aggregates": "Per spacecraft (SMAP, MSL) and per channel type (first letter of the channel id). "
                      "Aggregates summarise the channel units; they are not re-scored as systems.",
    },
    "failure_detection": {
        "weight": 18,
        "status": "observed (sensor-level proxy)",
        "proxy": "How well the evaluated segment stays consistent with the train envelope. The departure "
                 "clarity requested by the brief (how clearly the segment leaves the envelope) is the "
                 "complement: clarity = 100 - Failure detection. The same rule is applied to anomaly and "
                 "normal windows, so the label never changes how a window is scored.",
        "formula": "100 * (1 - fraction of samples outside the train envelope). Channel: mean over its "
                   "labeled anomaly windows.",
    },
    "containment": {
        "weight": 12,
        "status": "observed (sensor-level proxy)",
        "proxy": "How long and how far the excursion outside the train envelope runs.",
        "formula": "100 * exp(-(outside_fraction + mean normalised excess)). Channel: mean over its labeled "
                   "anomaly windows.",
    },
    "recovery": {
        "weight": 22,
        "status": "observed (sensor-level proxy)",
        "proxy": "Whether values return to the train envelope after the window.",
        "formula": "100 * (fraction of post-window samples inside the envelope). The post-window starts right "
                   "after the window and lasts up to one window length, stopping before the next labeled "
                   "anomaly or the end of the stream. If no post-window sample exists (the anomaly runs to "
                   "the end of the stream), recovery is not observable and the neutral default %.0f is used "
                   "and flagged. Channel: mean over its anomaly windows that have a post-window."
                   % NOT_OBSERVABLE_DEFAULT,
    },
    "diversity_independence": {
        "weight": 18,
        "status": "not observable",
        "proxy": "A single telemetry channel has no record of redundant or independent components.",
        "formula": "Neutral default %.0f (above the 35 threshold, so it cannot trigger the safeguard and does "
                   "not claim the dimension is healthy)." % NOT_OBSERVABLE_DEFAULT,
    },
    "collective_learning": {
        "weight": 16,
        "status": "not observable",
        "proxy": "The telemetry has no record of learning from earlier anomalies across time or channels.",
        "formula": "Neutral default %.0f (above the 35 threshold, so it cannot trigger the safeguard and does "
                   "not claim the dimension is healthy)." % NOT_OBSERVABLE_DEFAULT,
    },
    "useful_function": {
        "weight": 14,
        "status": "observed (sensor-level proxy)",
        "proxy": "Channel: fraction of the whole TEST stream inside the train envelope. Window: fraction of "
                 "that window inside the train envelope (so for windows it equals Failure detection).",
        "formula": "100 * (fraction of samples inside the train envelope)",
    },
    "notes": [
        "Contextual anomalies are defined by the dataset authors as anomalies that need temporal context; "
        "many stay inside the train value range, so a value envelope is expected to miss most of them. "
        "This is reported, not corrected with a tuned detector.",
        "Some TEST values lie outside (-1, 1) (for example M-6 reaches about 258); they are used as recorded.",
        "T-10 (MSL) has telemetry files but no row in labeled_anomalies.csv, so it has no ground truth and "
        "is inventoried, not scored.",
        "Evidence Confidence is reported separately and never multiplied into AQ.",
    ],
}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_npy_first_column(raw):
    """Read column 0 of a 2-D C-order float64 .npy array (format v1-v3)."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy file")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        start = 10
    elif major in (2, 3):
        hlen = struct.unpack("<I", raw[8:12])[0]
        start = 12
    else:
        raise ValueError("unsupported .npy version %d" % major)
    header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
    if header["descr"] not in ("<f8", "|f8", "=f8") and not (header["descr"] == "f8"):
        raise ValueError("expected little-endian float64, got %r" % header["descr"])
    if header["fortran_order"]:
        raise ValueError("fortran-order arrays are not supported")
    shape = tuple(header["shape"])
    if len(shape) != 2:
        raise ValueError("expected a 2-D array, got shape %r" % (shape,))
    rows, cols = shape
    body = raw[start + hlen:]
    if len(body) != rows * cols * 8:
        raise ValueError("unexpected .npy data length")
    vals = struct.unpack("<%dd" % (rows * cols), body)
    out = [vals[i * cols] for i in range(rows)]
    for v in out:
        if not math.isfinite(v):
            raise ValueError("non-finite telemetry value")
    return out


def parse_classes(text):
    t = text.strip()
    if not (t.startswith("[") and t.endswith("]")):
        raise ValueError("bad class field %r" % text)
    return [x.strip() for x in t[1:-1].split(",") if x.strip()]


def parse_labels(text):
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        seqs = json.loads(r["anomaly_sequences"])
        cls = parse_classes(r["class"])
        if len(seqs) != len(cls):
            raise ValueError("sequence/class mismatch for " + r["chan_id"])
        rows.append({"chan_id": r["chan_id"], "spacecraft": r["spacecraft"],
                     "windows": [[int(s), int(e)] for s, e in seqs], "classes": cls,
                     "num_values": int(r["num_values"])})
    return rows


# ---------------------------------------------------------------- data access

def download_archive(cache_dir=CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, ARCHIVE_NAME)
    tmp = dest + ".part"
    req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "aq-nasa-telemanom-validation/" + __version__})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


class RawSource:
    """Reads labels and .npy telemetry from the Kaggle zip or an extracted copy."""

    def __init__(self, kind, path):
        self.kind = kind
        self.path = path
        self.zf = zipfile.ZipFile(path) if kind == "zip" else None
        if self.zf:
            self.names = self.zf.namelist()
        else:
            self.names = []
            for root, _, files in os.walk(path):
                for f in files:
                    self.names.append(os.path.relpath(os.path.join(root, f), path).replace(os.sep, "/"))

    def read(self, name):
        if self.zf:
            return self.zf.read(name)
        with open(os.path.join(self.path, name), "rb") as f:
            return f.read()

    def find(self, suffix):
        hits = sorted(n for n in self.names if n == suffix or n.endswith("/" + suffix))
        return hits

    def labels(self):
        hits = self.find(LABELS_NAME)
        if not hits:
            raise FileNotFoundError("labeled_anomalies.csv not found")
        raw = self.read(hits[0])
        if sha256_bytes(raw) != LABELS_SHA256:
            raise ValueError("labeled_anomalies.csv hash mismatch")
        return raw

    def channel_files(self, split):
        out = {}
        for n in self.names:
            parts = n.split("/")
            if len(parts) >= 2 and parts[-2] == split and parts[-1].endswith(".npy") and "data/data/" in n:
                out[parts[-1][:-4]] = n
        return out


def locate_raw(data_dir=None, cache_dir=CACHE_DIR, allow_download=True):
    if data_dir:
        if os.path.isfile(data_dir):
            return "zip", data_dir
        if os.path.isdir(data_dir):
            z = os.path.join(data_dir, ARCHIVE_NAME)
            if os.path.isfile(z):
                return "zip", z
            return "dir", data_dir
        raise FileNotFoundError("no NASA telemetry archive or folder at " + data_dir)
    cached = os.path.join(cache_dir, ARCHIVE_NAME)
    if os.path.isfile(cached):
        return "zip", cached
    if allow_download:
        return "zip", download_archive(cache_dir)
    raise FileNotFoundError("NASA telemetry archive not cached and downloads disabled")


def check_archive(kind, path):
    # Only the official archive name is pinned by archive hash; the labels file inside
    # every zip or folder is always hash-checked.
    if kind == "zip" and os.path.basename(path) == ARCHIVE_NAME:
        sha = sha256_file(path)
        if sha != ARCHIVE_SHA256 or os.path.getsize(path) != ARCHIVE_BYTES:
            raise ValueError("NASA telemetry archive hash or size mismatch for %s: %s" % (path, sha))


# ---------------------------------------------------------------- features

def envelope(train):
    lo, hi = min(train), max(train)
    return lo, hi, max(hi - lo, SCALE_FLOOR)


def segment_stats(seg, lo, hi, scale):
    if not seg:
        raise ValueError("empty segment")
    outside = 0
    excess = []
    for x in seg:
        d = max(0.0, lo - x, x - hi)
        if d > 0:
            outside += 1
        excess.append(d / scale)
    return {"n": len(seg), "outside_fraction": outside / len(seg),
            "mean_normalized_excess": math.fsum(excess) / len(seg),
            "max_normalized_excess": max(excess)}


def longest_unlabeled_run(lab):
    best = (0, 0)
    cur = None
    for i in range(len(lab) + 1):
        if i < len(lab) and not lab[i]:
            if cur is None:
                cur = i
        else:
            if cur is not None and i - cur > best[1]:
                best = (cur, i - cur)
            cur = None
    return best


def match_normal(lab, length):
    n = len(lab)
    for s in range(0, n - length + 1):
        if not any(lab[s:s + length]):
            return s, length, False
    s, ln = longest_unlabeled_run(lab)
    if ln <= 0:
        raise ValueError("no unlabeled samples to match")
    return s, ln, True


def post_segment(series, lab, end_exclusive, length):
    """Samples after a window, up to `length`, stopping before the next labeled anomaly."""
    out = []
    i = end_exclusive
    while i < len(series) and len(out) < length and not lab[i]:
        out.append(series[i])
        i += 1
    return out


def r6(v):
    return None if v is None else round(v, 6)


def derive_from_raw(kind, path):
    check_archive(kind, path)
    src = RawSource(kind, path)
    labels_raw = src.labels()
    rows = parse_labels(labels_raw.decode("utf-8"))
    train_files = src.channel_files("train")
    test_files = src.channel_files("test")
    file_hashes = {LABELS_NAME: sha256_bytes(labels_raw)}
    series = {}
    for split, files in (("train", train_files), ("test", test_files)):
        for ch in sorted(files):
            raw = src.read(files[ch])
            file_hashes["data/data/%s/%s.npy" % (split, ch)] = sha256_bytes(raw)
            series[(split, ch)] = read_npy_first_column(raw)

    by_channel = {}
    for idx, r in enumerate(rows):
        by_channel.setdefault(r["chan_id"], []).append((idx, r))

    channels = []
    for ch in sorted(set(train_files) | set(test_files)):
        train = series[("train", ch)]
        test = series[("test", ch)]
        lo, hi, scale = envelope(train)
        labeled_rows = by_channel.get(ch, [])
        rec = {
            "channel": ch,
            "spacecraft": labeled_rows[0][1]["spacecraft"] if labeled_rows else None,
            "channel_type": ch[0],
            "labeled": bool(labeled_rows),
            "label_rows": [i for i, _ in labeled_rows],
            "train_samples": len(train),
            "test_samples": len(test),
            "train_min": r6(lo),
            "train_max": r6(hi),
            "scale": r6(scale),
            "train_distinct_values": len(set(train)),
        }
        if labeled_rows:
            spacecraft = set(r["spacecraft"] for _, r in labeled_rows)
            if len(spacecraft) != 1:
                raise ValueError("channel %s listed for several spacecraft" % ch)
            for _, r in labeled_rows:
                if r["num_values"] != len(test):
                    raise ValueError("num_values mismatch for " + ch)
            wins = []
            for row_i, r in labeled_rows:
                for (s, e), c in zip(r["windows"], r["classes"]):
                    if not (0 <= s <= e < len(test)):
                        raise ValueError("window out of range for " + ch)
                    wins.append({"label_row": row_i, "start": s, "end": e, "class": c})
            wins.sort(key=lambda w: (w["start"], w["end"], w["label_row"]))
            lab = [False] * len(test)
            for w in wins:
                for i in range(w["start"], w["end"] + 1):
                    lab[i] = True
            whole = segment_stats(test, lo, hi, scale)
            rec["test_outside_fraction"] = r6(whole["outside_fraction"])
            rec["labeled_anomaly_samples"] = sum(1 for v in lab if v)
            out_w = []
            for w in wins:
                L = w["end"] - w["start"] + 1
                a = segment_stats(test[w["start"]:w["end"] + 1], lo, hi, scale)
                apost = post_segment(test, lab, w["end"] + 1, L)
                ms, ml, short = match_normal(lab, L)
                nseg = segment_stats(test[ms:ms + ml], lo, hi, scale)
                npost = post_segment(test, lab, ms + ml, ml)
                item = dict(w)
                item.update({
                    "length": L,
                    "outside_fraction": r6(a["outside_fraction"]),
                    "mean_normalized_excess": r6(a["mean_normalized_excess"]),
                    "max_normalized_excess": r6(a["max_normalized_excess"]),
                    "post_samples": len(apost),
                    "post_outside_fraction": r6(segment_stats(apost, lo, hi, scale)["outside_fraction"]) if apost else None,
                    "matched_normal": {
                        "start": ms,
                        "length": ml,
                        "shortened": short,
                        "outside_fraction": r6(nseg["outside_fraction"]),
                        "mean_normalized_excess": r6(nseg["mean_normalized_excess"]),
                        "max_normalized_excess": r6(nseg["max_normalized_excess"]),
                        "post_samples": len(npost),
                        "post_outside_fraction": r6(segment_stats(npost, lo, hi, scale)["outside_fraction"]) if npost else None,
                    },
                })
                out_w.append(item)
            rec["anomaly_windows"] = out_w
        else:
            whole = segment_stats(test, lo, hi, scale)
            rec["test_outside_fraction"] = r6(whole["outside_fraction"])
            rec["spacecraft"] = "MSL" if train_files.get(ch, "").endswith(ch + ".npy") and len(train) and \
                _cols_hint(src, train_files[ch]) == 55 else None
        channels.append(rec)

    return {
        "description": "Compact derived table from the NASA SMAP/MSL telemetry archive: per-channel train "
                       "envelopes and per-window TEST statistics. No raw telemetry is redistributed.",
        "derived_from": {
            "archive_url": ARCHIVE_URL,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "labels_sha256": LABELS_SHA256,
            "telemanom_commit": REPO_COMMIT,
        },
        "label_rows": len(rows),
        "files_sha256": dict(sorted(file_hashes.items())),
        "channels": channels,
    }


def _cols_hint(src, name):
    raw = src.read(name)
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        start = 10
    else:
        hlen = struct.unpack("<I", raw[8:12])[0]
        start = 12
    header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
    return tuple(header["shape"])[1]


# ---------------------------------------------------------------- scoring

def clamp(x):
    return max(0.0, min(100.0, x))


def window_scores(outside_fraction, mean_excess, post_outside_fraction):
    det = 100.0 * (1.0 - outside_fraction)
    cont = 100.0 * math.exp(-(outside_fraction + mean_excess))
    rec = NOT_OBSERVABLE_DEFAULT if post_outside_fraction is None else 100.0 * (1.0 - post_outside_fraction)
    useful = 100.0 * (1.0 - outside_fraction)
    s = {"failure_detection": det, "containment": cont, "recovery": rec,
         "diversity_independence": NOT_OBSERVABLE_DEFAULT, "collective_learning": NOT_OBSERVABLE_DEFAULT,
         "useful_function": useful}
    return {k: round(clamp(v), 2) for k, v in s.items()}


def aq_record(scores):
    aq = aq_formula.compute_aq(scores)
    below = [aq_formula.LABELS[k] for k in aq_formula.DIMENSIONS if scores[k] < aq_formula.BOTTLENECK_THRESHOLD]
    observed_weakest = min(OBSERVED, key=lambda k: scores[k])
    return {
        "dimension_scores": {aq_formula.LABELS[k]: scores[k] for k in aq_formula.DIMENSIONS},
        "dimensions_below_35": below,
        "linear_aq": aq["linear_aq"],
        "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
        "linear_minus_adjusted": round(aq["linear_aq"] - aq["bottleneck_adjusted_aq"], 2),
        "bottleneck_triggered": aq["bottleneck_triggered"],
        "bottleneck_alert": aq["bottleneck_alert"],
        "weakest_observed_dimension": aq_formula.LABELS[observed_weakest],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
    }


def score_window(w, normal=False):
    src = w["matched_normal"] if normal else w
    s = window_scores(src["outside_fraction"], src["mean_normalized_excess"], src["post_outside_fraction"])
    rec = {
        "outside_fraction": src["outside_fraction"],
        "mean_normalized_excess": src["mean_normalized_excess"],
        "max_normalized_excess": src["max_normalized_excess"],
        "departure_clarity": round(100.0 * (1.0 - math.exp(-(src["outside_fraction"] + src["mean_normalized_excess"]))), 2),
        "post_samples": src["post_samples"],
        "post_outside_fraction": src["post_outside_fraction"],
        "recovery_observable": src["post_outside_fraction"] is not None,
    }
    if normal:
        rec.update({"start": src["start"], "length": src["length"], "shortened": src["shortened"]})
    else:
        rec.update({"start": w["start"], "end": w["end"], "length": w["length"]})
    out = {"telemetry": rec}
    out.update(aq_record(s))
    return out


def score_channel(ch):
    wins = ch["anomaly_windows"]
    scored = [score_window(w) for w in wins]
    det = math.fsum(u["dimension_scores"]["Failure detection"] for u in scored) / len(scored)
    cont = math.fsum(u["dimension_scores"]["Containment"] for u in scored) / len(scored)
    recs = [u["dimension_scores"]["Recovery"] for u in scored if u["telemetry"]["recovery_observable"]]
    rec = math.fsum(recs) / len(recs) if recs else NOT_OBSERVABLE_DEFAULT
    useful = 100.0 * (1.0 - ch["test_outside_fraction"])
    s = {"failure_detection": det, "containment": cont, "recovery": rec,
         "diversity_independence": NOT_OBSERVABLE_DEFAULT, "collective_learning": NOT_OBSERVABLE_DEFAULT,
         "useful_function": useful}
    s = {k: round(clamp(v), 2) for k, v in s.items()}
    classes = sorted(set(w["class"] for w in wins))
    observed_dims = 4 if recs else 3
    out = {
        "channel": ch["channel"],
        "spacecraft": ch["spacecraft"],
        "channel_type": ch["channel_type"],
        "anomaly_classes": classes,
        "class_group": "+".join(classes),
        "anomaly_windows": len(wins),
        "train_samples": ch["train_samples"],
        "test_samples": ch["test_samples"],
        "train_envelope": [ch["train_min"], ch["train_max"]],
        "train_distinct_values": ch["train_distinct_values"],
        "test_outside_fraction": ch["test_outside_fraction"],
        "labeled_anomaly_fraction": round(ch["labeled_anomaly_samples"] / ch["test_samples"], 6),
        "recovery_windows_observable": len(recs),
    }
    out.update(aq_record(s))
    out["evidence_confidence_pct"] = round(100.0 * observed_dims / 6.0, 2)
    out["windows"] = scored
    return out


def mean(vals):
    vals = list(vals)
    return math.fsum(vals) / len(vals) if vals else None


def summarize(units):
    if not units:
        return {"units": 0}
    trig = [u for u in units if u["bottleneck_triggered"]]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_dim = {}
    for u in units:
        for d in u["dimensions_below_35"]:
            by_dim[d] = by_dim.get(d, 0) + 1
    weakest = {}
    for u in trig:
        weakest[u["bottleneck_alert"].split(" (")[0]] = weakest.get(u["bottleneck_alert"].split(" (")[0], 0) + 1
    bands_adj, bands_lin = {}, {}
    for u in units:
        bands_adj[u["band_from_adjusted"]] = bands_adj.get(u["band_from_adjusted"], 0) + 1
        bands_lin[u["band_from_linear_only"]] = bands_lin.get(u["band_from_linear_only"], 0) + 1
    return {
        "units": len(units),
        "mean_linear_aq": round(mean(u["linear_aq"] for u in units), 2),
        "mean_bottleneck_adjusted_aq": round(mean(u["bottleneck_adjusted_aq"] for u in units), 2),
        "bottleneck_triggered": len(trig),
        "bottleneck_rate": round(len(trig) / len(units), 4),
        "linear_aq_at_least_70": sum(1 for u in units if u["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_risk_units": [u.get("channel", u.get("window_id")) for u in hidden],
        "units_with_dimension_below_35": dict(sorted(by_dim.items())),
        "safeguard_trigger_dimension": dict(sorted(weakest.items())),
        "mean_dimension_scores": {aq_formula.LABELS[k]: round(mean(u["dimension_scores"][aq_formula.LABELS[k]]
                                                                  for u in units), 2)
                                  for k in aq_formula.DIMENSIONS},
        "bands_if_linear_only": dict(sorted(bands_lin.items())),
        "bands_with_bottleneck_safeguard": dict(sorted(bands_adj.items())),
    }


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rate_block(k, n):
    if n <= 0:
        return {"count": k, "total": n}
    p, lo, hi = wilson(k, n)
    return {"count": k, "total": n, "rate_pct": round(100.0 * p, 2),
            "wilson_95_low_pct": round(100.0 * lo, 2), "wilson_95_high_pct": round(100.0 * hi, 2),
            "wilson_95_half_width_points": round(100.0 * (hi - lo) / 2.0, 2)}


def detection_block(pairs):
    if not pairs:
        return {"pairs": 0}
    det = sum(1 for a, _ in pairs if a["bottleneck_triggered"])
    fa = sum(1 for _, n in pairs if n["bottleneck_triggered"])
    n = len(pairs)
    adj_gap = mean(x["bottleneck_adjusted_aq"] for _, x in pairs) - mean(a["bottleneck_adjusted_aq"] for a, _ in pairs)
    lin_gap = mean(x["linear_aq"] for _, x in pairs) - mean(a["linear_aq"] for a, _ in pairs)
    return {
        "pairs": n,
        "detection_safeguard_on_anomaly_windows": rate_block(det, n),
        "false_alarms_safeguard_on_matched_normal_windows": rate_block(fa, n),
        "anomaly_windows_with_any_sample_outside_envelope": rate_block(
            sum(1 for a, _ in pairs if a["telemetry"]["outside_fraction"] > 0), n),
        "matched_normal_windows_with_any_sample_outside_envelope": rate_block(
            sum(1 for _, x in pairs if x["telemetry"]["outside_fraction"] > 0), n),
        "mean_linear_aq_anomaly": round(mean(a["linear_aq"] for a, _ in pairs), 2),
        "mean_linear_aq_normal": round(mean(x["linear_aq"] for _, x in pairs), 2),
        "mean_adjusted_aq_anomaly": round(mean(a["bottleneck_adjusted_aq"] for a, _ in pairs), 2),
        "mean_adjusted_aq_normal": round(mean(x["bottleneck_adjusted_aq"] for _, x in pairs), 2),
        "gap_normal_minus_anomaly_adjusted": round(adj_gap, 2),
        "gap_normal_minus_anomaly_linear": round(lin_gap, 2),
        "adjusted_gap_minus_linear_gap": round(adj_gap - lin_gap, 2),
        "hidden_risk_anomaly_windows": sum(1 for a, _ in pairs if a["linear_aq"] >= 70 and a["bottleneck_triggered"]),
        "hidden_risk_normal_windows": sum(1 for _, x in pairs if x["linear_aq"] >= 70 and x["bottleneck_triggered"]),
    }


def build_report(derived, loaded_from):
    chans = derived["channels"]
    labeled = [c for c in chans if c["labeled"]]
    unlabeled = [c for c in chans if not c["labeled"]]
    channels = [score_channel(c) for c in labeled]

    windows = []
    for c in channels:
        raw = next(x for x in labeled if x["channel"] == c["channel"])
        for w, sw in zip(raw["anomaly_windows"], c["windows"]):
            nw = score_window(w, normal=True)
            windows.append({
                "window_id": "%s:%d-%d" % (c["channel"], w["start"], w["end"]),
                "channel": c["channel"],
                "spacecraft": c["spacecraft"],
                "channel_type": c["channel_type"],
                "class": w["class"],
                "label_row": w["label_row"],
                "anomaly_window": sw,
                "matched_normal_window": nw,
            })
    windows.sort(key=lambda w: (w["channel"], w["anomaly_window"]["telemetry"]["start"], w["label_row"]))

    pairs = [(w["anomaly_window"], w["matched_normal_window"]) for w in windows]
    det = {"all": detection_block(pairs)}
    for k in ("point", "contextual"):
        det[k] = detection_block([(w["anomaly_window"], w["matched_normal_window"]) for w in windows if w["class"] == k])
    for sp in ("SMAP", "MSL"):
        det[sp] = detection_block([(w["anomaly_window"], w["matched_normal_window"]) for w in windows if w["spacecraft"] == sp])
        for k in ("point", "contextual"):
            det[sp + "_" + k] = detection_block([(w["anomaly_window"], w["matched_normal_window"])
                                                for w in windows if w["spacecraft"] == sp and w["class"] == k])

    by_sp = {}
    for c in channels:
        by_sp.setdefault(c["spacecraft"], []).append(c)
    by_type = {}
    for c in channels:
        by_type.setdefault(c["channel_type"], []).append(c)
    by_cls = {}
    for c in channels:
        by_cls.setdefault(c["class_group"], []).append(c)

    label_rows = derived["label_rows"]
    n_windows = len(windows)
    cls_counts = {}
    for w in windows:
        key = w["spacecraft"] + "_" + w["class"]
        cls_counts[key] = cls_counts.get(key, 0) + 1

    hidden = [{"channel": c["channel"], "linear_aq": c["linear_aq"],
               "bottleneck_adjusted_aq": c["bottleneck_adjusted_aq"], "alert": c["bottleneck_alert"]}
              for c in channels if c["linear_aq"] >= 70 and c["bottleneck_triggered"]]

    # sensitivity: unobservable dimensions set to 100 instead of the neutral 50
    sens = sensitivity_unobservable_100(channels, windows)

    return {
        "report": "AQ Adjuster v1.0 real-world public NASA SMAP/MSL spacecraft telemetry validation",
        "script_version": __version__,
        "copyright": COPYRIGHT,
        "disclaimer": DISCLAIMER,
        "source": {
            "dataset": "NASA SMAP satellite and MSL Curiosity rover telemetry with expert-labeled anomalies",
            "repository": "https://github.com/khundman/telemanom",
            "repository_commit": REPO_COMMIT,
            "archive_url": ARCHIVE_URL,
            "archive_name": ARCHIVE_NAME,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "labels_file": LABELS_NAME,
            "labels_bytes": LABELS_BYTES,
            "labels_sha256": LABELS_SHA256,
            "labels_note": "labeled_anomalies.csv in the Kaggle archive is byte-identical to the file in the "
                           "telemanom repository at the pinned commit.",
            "files_sha256": derived["files_sha256"],
            "loaded_from": loaded_from,
            "license": "telemanom repository: BSD 3-Clause style license, Copyright (c) 2018 California Institute "
                       "of Technology (Caltech), U.S. Government sponsorship acknowledged. Kaggle lists the data "
                       "files as 'Data files (c) Original Authors' without a separate data license.",
            "citation": "Hundman, K., Constantinou, V., Laporte, C., Colwell, I., and Soderstrom, T. Detecting "
                        "Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. KDD 2018. "
                        "arXiv:1802.04431.",
            "download_note": "Downloaded archive is about 86 MB. Pre-trained models, predictions and smoothed "
                             "errors inside it were not used. Raw data are hash-checked, not redistributed.",
        },
        "records": {
            "channel_files": len(chans),
            "label_rows": label_rows,
            "labeled_channels_scored": len(channels),
            "unlabeled_channels_not_scored": [{"channel": c["channel"], "spacecraft": c["spacecraft"],
                                              "reason": "no row in labeled_anomalies.csv"} for c in unlabeled],
            "anomaly_windows": n_windows,
            "anomaly_windows_by_spacecraft_and_class": dict(sorted(cls_counts.items())),
            "labeled_channels_by_spacecraft": {k: len(v) for k, v in sorted(by_sp.items())},
            "test_samples_labeled_channels": sum(c["test_samples"] for c in labeled),
            "duplicate_label_rows": sorted(ch for ch in set(c["channel"] for c in labeled)
                                          if sum(1 for c in labeled if c["channel"] == ch) < 0 or
                                          len(next(c for c in labeled if c["channel"] == ch)["label_rows"]) > 1),
            "shortened_matched_normal_windows": [w["window_id"] for w in windows
                                                 if w["matched_normal_window"]["telemetry"]["shortened"]],
            "anomaly_windows_without_post_window": [w["window_id"] for w in windows
                                                    if not w["anomaly_window"]["telemetry"]["recovery_observable"]],
        },
        "mapping": MAPPING,
        "formula": "AQ Adjuster v1.0 (aq_formula.py): Linear AQ = weighted sum with weights [18, 12, 22, 18, 16, 14]; "
                   "if min dimension < 35, Adjusted AQ = max(0, Linear AQ - (35 - min) * 0.55).",
        "channel_summary": summarize(channels),
        "spacecraft_summary": {k: summarize(v) for k, v in sorted(by_sp.items())},
        "channel_type_summary": {k: summarize(v) for k, v in sorted(by_type.items())},
        "channel_class_summary": {k: summarize(v) for k, v in sorted(by_cls.items())},
        "hidden_risk_channels": hidden,
        "window_detection_vs_false_alarms": det,
        "sensitivity_unobservable_dimensions_set_to_100": sens,
        "channels": channels,
        "windows": windows,
    }


def _rescore(unit, value):
    s = {k: unit["dimension_scores"][aq_formula.LABELS[k]] for k in aq_formula.DIMENSIONS}
    for k in NOT_OBSERVABLE:
        s[k] = value
    return aq_formula.compute_aq(s)


def sensitivity_unobservable_100(channels, windows):
    ch = [_rescore(c, 100.0) for c in channels]
    an = [_rescore(w["anomaly_window"], 100.0) for w in windows]
    no = [_rescore(w["matched_normal_window"], 100.0) for w in windows]
    return {
        "note": "Same observed scores, but Diversity & independence and Collective learning set to 100 instead "
                "of the neutral 50. Shows how much the neutral default moves Linear AQ and hidden-risk counts. "
                "The safeguard trigger itself does not change, because 50 and 100 are both >= 35.",
        "channels": {
            "mean_linear_aq": round(mean(x["linear_aq"] for x in ch), 2),
            "bottleneck_triggered": sum(1 for x in ch if x["bottleneck_triggered"]),
            "linear_aq_at_least_70_but_bottleneck_triggered": sum(
                1 for x in ch if x["linear_aq"] >= 70 and x["bottleneck_triggered"]),
        },
        "anomaly_windows": {
            "safeguard_fired": sum(1 for x in an if x["bottleneck_triggered"]),
            "linear_aq_at_least_70_but_bottleneck_triggered": sum(
                1 for x in an if x["linear_aq"] >= 70 and x["bottleneck_triggered"]),
        },
        "matched_normal_windows": {
            "safeguard_fired": sum(1 for x in no if x["bottleneck_triggered"]),
        },
    }


def load_derived(path):
    with open(path) as f:
        d = json.load(f)
    if d["derived_from"]["archive_sha256"] != ARCHIVE_SHA256 or d["derived_from"]["labels_sha256"] != LABELS_SHA256:
        raise ValueError("derived table was not built from the pinned NASA telemetry files")
    return d


def dumps(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def print_summary(rep, out):
    print(DISCLAIMER)
    r = rep["records"]
    print("Channel files: %d, labeled channels scored: %d, anomaly windows: %d" % (
        r["channel_files"], r["labeled_channels_scored"], r["anomaly_windows"]))
    s = rep["channel_summary"]
    print("Channels: mean linear %.2f, mean adjusted %.2f, safeguard %d, hidden risk %d" % (
        s["mean_linear_aq"], s["mean_bottleneck_adjusted_aq"], s["bottleneck_triggered"],
        s["linear_aq_at_least_70_but_bottleneck_triggered"]))
    for k, v in rep["window_detection_vs_false_alarms"].items():
        if not v.get("pairs"):
            print("%-16s no windows" % k)
            continue
        d = v["detection_safeguard_on_anomaly_windows"]
        f = v["false_alarms_safeguard_on_matched_normal_windows"]
        print("%-16s detection %d/%d (%.1f%%)  false alarms %d/%d (%.1f%%)" % (
            k, d["count"], d["total"], d["rate_pct"], f["count"], f["total"], f["rate_pct"]))
    print("Wrote", out)


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster NASA SMAP/MSL telemetry validation - " + COPYRIGHT)
    p.add_argument("--data-dir", help="offline Kaggle zip, or a folder holding the zip or the extracted files")
    p.add_argument("--derived", help="committed derived table (used when the raw archive is not available)")
    p.add_argument("--write-derived", help="write the derived table built from the raw archive")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading if not cached")
    p.add_argument("--out", default="examples/real_world_nasa_telemanom_validation.json")
    a = p.parse_args(argv)

    derived = None
    loaded = None
    if a.derived:
        derived = load_derived(a.derived)
        loaded = {"kind": "derived", "path_basename": os.path.basename(a.derived)}
    else:
        try:
            kind, path = locate_raw(a.data_dir, allow_download=not a.no_download)
            derived = derive_from_raw(kind, path)
            loaded = {"kind": kind, "path_basename": os.path.basename(path.rstrip("/\\"))}
        except FileNotFoundError:
            if a.data_dir or not os.path.exists(DERIVED_PATH):
                raise
            derived = load_derived(DERIVED_PATH)
            loaded = {"kind": "derived", "path_basename": os.path.basename(DERIVED_PATH)}
    if a.write_derived:
        if loaded["kind"] == "derived":
            raise SystemExit("--write-derived needs the raw archive")
        with open(a.write_derived, "w") as f:
            f.write(dumps(derived))
    rep = build_report(derived, loaded)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(dumps(rep))
    print_summary(rep, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
