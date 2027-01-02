#!/usr/bin/env python3
"""
AQ Adjuster v1.1 — open resilience scoring formula (v1.0 scoring is the default)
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

    v1.1 (official since Jan 1, 2027) adds one opt-in rule, the
    Diversity-Setup Exemption. When the caller declares that Diversity &
    independence is driven by the test setup (rigs, sites, operating
    conditions, collectors) rather than by the system's own behaviour,
    Diversity still counts in Linear AQ (weight 18) but cannot trigger the
    <35 bottleneck safeguard. The flag is off by default, so every existing
    call returns exactly the v1.0 result. Do NOT use it when Diversity
    reflects real system behaviour (see docs/V1_1.md).

Standard library only. Python 3.9+.

Examples:
    python3 aq_formula.py 52 52 52 52 52 52 --confidence 60
    python3 aq_formula.py 100 96 100 0 100 100 --confidence 80 --json

    # v1.1 opt-in: Diversity is setup-driven (declared before scoring)
    python3 aq_formula.py 50 95 100 0 50 96 --diversity-setup-driven \
        --setup-category operating_condition_count \
        --setup-reason "Single fixed dynamometer load (1 of 4 test-rig loads)" \
        --declared-by "Benchmark designer" --json
"""
import argparse
import json
import math
import sys

__version__ = "1.1.0"  # package / release version
# The v1.0 formula version. Default results keep reporting "AQ v1.0.0" so every
# published v1.0 output and example JSON reproduces exactly.
V1_0_VERSION = "1.0.0"
V1_1_VERSION = "1.1.0"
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

# v1.1 Diversity-Setup Exemption (opt-in)
DIVERSITY_DIM = "diversity_independence"
SAFEGUARD_DIMS_WHEN_EXEMPT = tuple(d for d in DIMENSIONS if d != DIVERSITY_DIM)
VALID_SETUP_CATEGORIES = (
    "operating_condition_count",
    "collector_or_operator_count",
    "test_rig_or_channel_setup",
    "environment_or_site_count",
)
MIN_REASON_LENGTH = 10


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


def _validate_exemption_audit(diversity_setup_category, diversity_setup_reason, declared_by):
    """Validate the mandatory audit metadata when diversity_setup_driven=True (same rules as the v1.1 candidate)."""
    if not isinstance(diversity_setup_category, str) or diversity_setup_category not in VALID_SETUP_CATEGORIES:
        raise ValueError(
            "diversity_setup_driven=True requires diversity_setup_category to be one of %r (got %r)"
            % (VALID_SETUP_CATEGORIES, diversity_setup_category)
        )
    if not isinstance(diversity_setup_reason, str) or len(diversity_setup_reason.strip()) < MIN_REASON_LENGTH:
        raise ValueError(
            "diversity_setup_driven=True requires a non-empty diversity_setup_reason "
            "of at least %d characters explaining what setup variable Diversity measures" % MIN_REASON_LENGTH
        )
    if not isinstance(declared_by, str) or not declared_by.strip():
        raise ValueError(
            "diversity_setup_driven=True requires a non-empty declared_by naming "
            "the evaluation designer or benchmark owner who made the pre-scoring decision"
        )
    return {
        "category": diversity_setup_category,
        "reason": diversity_setup_reason.strip(),
        "declared_by": declared_by.strip(),
    }


def compute_aq(scores, evidence_confidence=None, *, diversity_setup_driven=False,
               diversity_setup_category=None, diversity_setup_reason=None, declared_by=None):
    """Return linear AQ, bottleneck-adjusted AQ, band, alert and separate evidence confidence.

    scores: dict keyed by dimension id, or a sequence of 6 values in DIMENSIONS order.
    evidence_confidence: optional 0-100 percentage, reported separately from AQ.

    diversity_setup_driven: v1.1 opt-in flag (default False). When False, the result is
        exactly the v1.0 result. When True, the caller declares that Diversity &
        independence is setup-driven; Diversity stays in Linear AQ but cannot trigger
        the <35 safeguard. Requires diversity_setup_category (one of
        VALID_SETUP_CATEGORIES), diversity_setup_reason (>= 10 characters) and
        declared_by. Never use it when Diversity reflects real system behaviour.
    """
    if not isinstance(diversity_setup_driven, bool):
        raise ValueError("diversity_setup_driven must be a boolean")
    if not diversity_setup_driven and any(
        v is not None for v in (diversity_setup_category, diversity_setup_reason, declared_by)
    ):
        raise ValueError("diversity_setup_category, diversity_setup_reason and declared_by "
                         "need diversity_setup_driven=True")
    s = _normalize(scores)
    if evidence_confidence is not None and not 0 <= evidence_confidence <= 100:
        raise ValueError("evidence confidence out of range (0-100)")
    lin = linear_aq(s)
    weakest = min(DIMENSIONS, key=lambda d: s[d])
    if not diversity_setup_driven:
        m = s[weakest]
        bottleneck = m < BOTTLENECK_THRESHOLD
        adj = bottleneck_adjusted_aq(lin, m)
        return {
            "version": "AQ v" + V1_0_VERSION,
            "linear_aq": round(lin, 2),
            "bottleneck_adjusted_aq": round(adj, 2),
            "bottleneck_triggered": bottleneck,
            "bottleneck_alert": "%s (%s/100)" % (LABELS[weakest], round(m, 2)) if bottleneck else None,
            "weakest_dimension": LABELS[weakest],
            "band": band_for(lin, adj, bottleneck),
            "evidence_confidence_pct": None if evidence_confidence is None else round(evidence_confidence, 2),
        }
    audit = _validate_exemption_audit(diversity_setup_category, diversity_setup_reason, declared_by)
    safeguard_weakest = min(SAFEGUARD_DIMS_WHEN_EXEMPT, key=lambda d: s[d])
    m = s[safeguard_weakest]
    bottleneck = m < BOTTLENECK_THRESHOLD
    adj = bottleneck_adjusted_aq(lin, m)
    return {
        "version": "AQ v" + V1_1_VERSION,
        "formula_mode": "v1.1 (diversity_setup_driven)",
        "linear_aq": round(lin, 2),
        "bottleneck_adjusted_aq": round(adj, 2),
        "bottleneck_triggered": bottleneck,
        "bottleneck_alert": "%s (%s/100)" % (LABELS[safeguard_weakest], round(m, 2)) if bottleneck else None,
        "weakest_dimension": LABELS[weakest],
        "safeguard_min_dimension": LABELS[safeguard_weakest],
        "band": band_for(lin, adj, bottleneck),
        "evidence_confidence_pct": None if evidence_confidence is None else round(evidence_confidence, 2),
        "diversity_setup_driven": True,
        "diversity_score_in_linear": True,
        "exempted_diversity_below_threshold": bool(s[DIVERSITY_DIM] < BOTTLENECK_THRESHOLD),
        "diversity_exemption_audit": audit,
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        description="AQ Adjuster v1.1 formula (v1.0 scoring by default) — " + COPYRIGHT,
        epilog="v1.1 option: --diversity-setup-driven declares that Diversity & independence is "
               "setup-driven (rigs, sites, operating conditions, collectors). It then needs "
               "--setup-category, --setup-reason and --declared-by. Do not use it when Diversity "
               "reflects real system behaviour. See docs/V1_1.md.",
    )
    p.add_argument("--version", action="version", version="aq-score (AQ Adjuster) " + __version__)
    p.add_argument("scores", nargs=6, type=float,
                   metavar=("DETECT", "CONTAIN", "RECOVER", "DIVERSITY", "LEARN", "USEFUL"),
                   help="six dimension scores (0-100) in the order: " + ", ".join(LABELS[d] for d in DIMENSIONS))
    p.add_argument("--confidence", type=float, default=None, help="Evidence Confidence %% (0-100), reported separately")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument(
        "--diversity-setup-driven",
        action="store_true",
        help="v1.1: declare that Diversity & independence is setup-driven, so it cannot trigger "
             "the <35 safeguard (needs --setup-category, --setup-reason, --declared-by)",
    )
    p.add_argument("--setup-category", choices=VALID_SETUP_CATEGORIES, default=None,
                   help="setup category behind Diversity (with --diversity-setup-driven)")
    p.add_argument("--setup-reason", type=str, default=None,
                   help="pre-scoring explanation (>= 10 chars) of what setup variable Diversity measures")
    p.add_argument("--declared-by", type=str, default=None,
                   help="evaluation designer / benchmark owner who made the pre-scoring decision")
    a = p.parse_args(argv)
    try:
        r = compute_aq(
            a.scores,
            a.confidence,
            diversity_setup_driven=a.diversity_setup_driven,
            diversity_setup_category=a.setup_category,
            diversity_setup_reason=a.setup_reason,
            declared_by=a.declared_by,
        )
    except ValueError as e:
        p.error(str(e))
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        if r.get("diversity_setup_driven"):
            print(r["version"] + " [" + r["formula_mode"] + "] — " + COPYRIGHT)
        else:
            print(r["version"] + " — " + COPYRIGHT)
        print("Linear AQ: %.2f  |  Bottleneck-Adjusted AQ: %.2f  |  Band: %s"
              % (r["linear_aq"], r["bottleneck_adjusted_aq"], r["band"]))
        print("Bottleneck alert: " + (r["bottleneck_alert"] or "none"))
        if r.get("diversity_setup_driven"):
            print("Diversity exemption: ACTIVE (%s; declared by %s)"
                  % (r["diversity_exemption_audit"]["category"], r["diversity_exemption_audit"]["declared_by"]))
        ec = r["evidence_confidence_pct"]
        print("Evidence Confidence (separate): " + ("not supplied" if ec is None else "%.2f%%" % ec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
