#!/usr/bin/env python3
"""
AQ Adjuster v1.0 — open resilience scoring formula
Copyright (c) 2026 Jackson Korakianitis — MIT License

AQ measures how well an AI or autonomous system holds up under disruption
(outages, corrupted data, shared dependencies), rather than how well it
performs on a good day.

    Linear AQ = sum over i of (S_i / 100) * W_i

    Dimensions and v1.0 weights (provisional, sum to 100):
        Failure detection          18
        Containment                12
        Recovery                   22
        Diversity & independence   18
        Collective learning        16
        Useful function            14

    Bottleneck safeguard: if any dimension S_i is strictly below 35,
        Adjusted AQ = max(0, Linear AQ - (35 - min(S_i)) * 0.55)
    otherwise Adjusted AQ = Linear AQ. A dimension of exactly 35 does not trigger.

    Evidence Confidence is tracked and reported separately and is never
    multiplied into AQ.

Standard library only. Python 3.9+.

Examples:
    python3 aq_formula.py 52 52 52 52 52 52 --confidence 60
    python3 aq_formula.py 100 96 100 0 100 100 --confidence 80 --json
"""
import argparse
import json
import math
import sys

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis — MIT License"

DIMENSIONS = [
    "failure_detection",
    "containment",
    "recovery",
    "diversity_independence",
    "collective_learning",
    "useful_function",
]
LABELS = {
    "failure_detection": "Failure detection",
    "containment": "Containment",
    "recovery": "Recovery",
    "diversity_independence": "Diversity & independence",
    "collective_learning": "Collective learning",
    "useful_function": "Useful function",
}
WEIGHTS = {
    "failure_detection": 18,
    "containment": 12,
    "recovery": 22,
    "diversity_independence": 18,
    "collective_learning": 16,
    "useful_function": 14,
}
BOTTLENECK_THRESHOLD = 35.0
BOTTLENECK_SLOPE = 0.55


def _normalize(scores):
    """Accept a dict keyed by dimension id, or a sequence of 6 scores in DIMENSIONS order."""
    if isinstance(scores, dict):
        out = {}
        for d in DIMENSIONS:
            if d not in scores:
                raise ValueError("missing dimension: " + d)
            out[d] = scores[d]
    else:
        vals = list(scores)
        if len(vals) != len(DIMENSIONS):
            raise ValueError("expected %d dimension scores, got %d" % (len(DIMENSIONS), len(vals)))
        out = dict(zip(DIMENSIONS, vals))
    for d, v in out.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("score must be a number for " + d)
        if not 0 <= v <= 100:
            raise ValueError("score out of range (0-100) for %s: %r" % (d, v))
    return out


def linear_aq(scores):
    """Weighted linear AQ on a 0-100 scale."""
    s = _normalize(scores)
    return math.fsum((s[d] / 100.0) * WEIGHTS[d] for d in DIMENSIONS)


def bottleneck_adjusted_aq(linear, min_dimension):
    """Apply the <35 bottleneck safeguard to a linear AQ."""
    if min_dimension < BOTTLENECK_THRESHOLD:
        return max(0.0, linear - (BOTTLENECK_THRESHOLD - min_dimension) * BOTTLENECK_SLOPE)
    return linear


def band_for(linear, adjusted, bottleneck):
    """Resilience band, matching aq_live_benchmark.py."""
    if adjusted < 40:
        return "Low resilience"
    if bottleneck and linear >= 70:
        return "Developing (Bottleneck Capped)"
    if adjusted >= 70:
        return "Higher resilience"
    return "Developing resilience"


def compute_aq(scores, evidence_confidence=None):
    """Return linear AQ, bottleneck-adjusted AQ, band, alert and separate evidence confidence.

    scores: dict keyed by dimension id, or a sequence of 6 values in DIMENSIONS order.
    evidence_confidence: optional 0-100 percentage, reported separately from AQ.
    """
    s = _normalize(scores)
    if evidence_confidence is not None and not 0 <= evidence_confidence <= 100:
        raise ValueError("evidence confidence out of range (0-100)")
    lin = linear_aq(s)
    weakest = min(DIMENSIONS, key=lambda d: s[d])
    m = s[weakest]
    bottleneck = m < BOTTLENECK_THRESHOLD
    adj = bottleneck_adjusted_aq(lin, m)
    return {
        "version": "AQ v" + __version__,
        "linear_aq": round(lin, 2),
        "bottleneck_adjusted_aq": round(adj, 2),
        "bottleneck_triggered": bottleneck,
        "bottleneck_alert": "%s (%s/100)" % (LABELS[weakest], round(m, 2)) if bottleneck else None,
        "weakest_dimension": LABELS[weakest],
        "band": band_for(lin, adj, bottleneck),
        "evidence_confidence_pct": None if evidence_confidence is None else round(evidence_confidence, 2),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster v1.0 formula — " + COPYRIGHT)
    p.add_argument("scores", nargs=6, type=float,
                   metavar=("DETECT", "CONTAIN", "RECOVER", "DIVERSITY", "LEARN", "USEFUL"),
                   help="six dimension scores (0-100) in the order: " + ", ".join(LABELS[d] for d in DIMENSIONS))
    p.add_argument("--confidence", type=float, default=None, help="Evidence Confidence %% (0-100), reported separately")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args(argv)
    try:
        r = compute_aq(a.scores, a.confidence)
    except ValueError as e:
        p.error(str(e))
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        print(r["version"] + " — " + COPYRIGHT)
        print("Linear AQ: %.2f  |  Bottleneck-Adjusted AQ: %.2f  |  Band: %s"
              % (r["linear_aq"], r["bottleneck_adjusted_aq"], r["band"]))
        print("Bottleneck alert: " + (r["bottleneck_alert"] or "none"))
        ec = r["evidence_confidence_pct"]
        print("Evidence Confidence (separate): " + ("not supplied" if ec is None else "%.2f%%" % ec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
