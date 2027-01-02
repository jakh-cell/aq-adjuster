#!/usr/bin/env python3
"""
AQ Adjuster v1.1 (CANDIDATE — NOT YET OFFICIAL)
Copyright (c) 2026 Jackson Korakianitis — MIT License

STATUS: CANDIDATE — NOT YET OFFICIAL.
The published default formula remains AQ Adjuster v1.0 in aq_formula.py.
This module re-exports all v1.0 constants and functions unchanged and adds a
single pre-registered, audit-enforced extension: the Diversity-Setup Exemption
(diversity_setup_exempt).

What stays identical to v1.0:
    - Six dimensions in DIMENSIONS order
    - Weights [18, 12, 22, 18, 16, 14] (equal weights were NOT confirmed in
      pre-registered fresh testing, examples/confirm_fresh.json)
    - Bottleneck threshold 35.0 (strict < 35 triggers; 35.0 does not)
    - Bottleneck slope 0.55
    - Linear AQ formula (all 6 dimensions, including Diversity & independence)
    - Separate Evidence Confidence reporting

What v1.1 candidate adds — the Diversity-Setup Exemption rule:
    When Diversity & independence is strictly a property of the data-collection
    or test-rig setup rather than the evaluated system's behaviour, it still
    counts in Linear AQ (weight 18) but is exempt from triggering the <35
    bottleneck safeguard.

    To prevent post-hoc gaming or silent suppression of genuine Diversity
    weaknesses, ALL THREE conditions must hold and are enforced in code:
      1. Setup-structural origin: Diversity is computed purely from one of
         VALID_SETUP_CATEGORIES (operating_condition_count,
         collector_or_operator_count, test_rig_or_channel_setup,
         environment_or_site_count) — never from system fault behaviour.
      2. Pre-scoring cohort-wide declaration: Declared BEFORE computing or
         inspecting AQ scores or label-score outcomes, and applied uniformly
         to the entire cohort sharing that mapping (never per-unit).
      3. Accountable decision-maker & audit trail: Decided by the evaluation
         designer / benchmark owner (never the system under test or a post-hoc
         optimizer), with non-empty diversity_setup_category,
         diversity_setup_reason (>= 10 chars), and declared_by recorded in
         every output.

Standard library only. Python 3.9+.

Examples:
    # Default (identical to v1.0):
    python3 aq_formula_v11.py 50 90 95 0 50 92

    # With explicit, audited Diversity-Setup Exemption:
    python3 aq_formula_v11.py 50 90 95 0 50 92 \
        --diversity-setup-exempt \
        --setup-category operating_condition_count \
        --setup-reason "Single fixed dynamometer load (1 of 4 test-rig loads)" \
        --declared-by "Benchmark designer (pre-registered)" --json
"""
import argparse
import json
import math
import sys

import aq_formula

__version__ = "1.1.0-candidate.1"
STATUS = "candidate — NOT YET OFFICIAL (v1.0 in aq_formula.py remains the published default)"
COPYRIGHT = aq_formula.COPYRIGHT

# Re-export v1.0 constants and functions unchanged
V1_0_VERSION = aq_formula.V1_0_VERSION
DIMENSIONS = list(aq_formula.DIMENSIONS)
LABELS = dict(aq_formula.LABELS)
WEIGHTS = dict(aq_formula.WEIGHTS)
BOTTLENECK_THRESHOLD = aq_formula.BOTTLENECK_THRESHOLD
BOTTLENECK_SLOPE = aq_formula.BOTTLENECK_SLOPE

linear_aq = aq_formula.linear_aq
bottleneck_adjusted_aq = aq_formula.bottleneck_adjusted_aq
band_for = aq_formula.band_for
compute_aq_v10 = aq_formula.compute_aq

DIVERSITY_DIM = "diversity_independence"
SAFEGUARD_DIMS_WHEN_EXEMPT = tuple(d for d in DIMENSIONS if d != DIVERSITY_DIM)

VALID_SETUP_CATEGORIES = (
    "operating_condition_count",
    "collector_or_operator_count",
    "test_rig_or_channel_setup",
    "environment_or_site_count",
)

MIN_REASON_LENGTH = 10

DIVERSITY_SETUP_EXEMPT_RULE = {
    "name": "diversity_setup_exempt",
    "status": STATUS,
    "linear_weight_unchanged": True,
    "safeguard_excluded_dimension": DIVERSITY_DIM,
    "valid_setup_categories": list(VALID_SETUP_CATEGORIES),
    "who_decides": (
        "The evaluation designer or benchmark owner ONLY — never the system "
        "under test, an operator cherry-picking individual units, or an "
        "automated post-hoc optimizer."
    ),
    "mandatory_criteria": [
        "Setup-structural origin: Diversity & independence is derived purely "
        "from data-collection or test-rig structure (one of VALID_SETUP_CATEGORIES), "
        "not from the evaluated system's fault handling, redundancy, or failure behaviour.",
        "Pre-scoring cohort-wide declaration: Declared in writing BEFORE "
        "computing or inspecting AQ scores or label-score relationships, and "
        "applied uniformly to every unit in the cohort sharing that mapping.",
        "Auditable justification: Caller must supply diversity_setup_category, "
        "diversity_setup_reason (>= 10 characters), and declared_by; all three "
        "are emitted in the result output alongside whether Diversity was < 35.",
    ],
}


def validate_exemption_audit(
    diversity_setup_category,
    diversity_setup_reason,
    declared_by,
):
    """Validate mandatory anti-gaming audit metadata when diversity_setup_exempt=True."""
    if not isinstance(diversity_setup_category, str) or diversity_setup_category not in VALID_SETUP_CATEGORIES:
        raise ValueError(
            "diversity_setup_exempt=True requires diversity_setup_category to be one of %r (got %r)"
            % (VALID_SETUP_CATEGORIES, diversity_setup_category)
        )
    if not isinstance(diversity_setup_reason, str) or len(diversity_setup_reason.strip()) < MIN_REASON_LENGTH:
        raise ValueError(
            "diversity_setup_exempt=True requires a non-empty diversity_setup_reason "
            "of at least %d characters explaining what setup variable Diversity measures"
            % MIN_REASON_LENGTH
        )
    if not isinstance(declared_by, str) or not declared_by.strip():
        raise ValueError(
            "diversity_setup_exempt=True requires a non-empty declared_by naming "
            "the evaluation designer or benchmark owner who made the pre-scoring decision"
        )
    return {
        "category": diversity_setup_category,
        "reason": diversity_setup_reason.strip(),
        "declared_by": declared_by.strip(),
    }


def adjusted_score_v11(scores, *, diversity_setup_exempt=False):
    """Fast unrounded Adjusted AQ float for benchmark/AUC scripts.

    When diversity_setup_exempt=False (default), returns exact v1.0 Adjusted AQ.
    When diversity_setup_exempt=True, keeps Diversity in Linear AQ (weight 18)
    and computes the <35 safeguard minimum over the other 5 dimensions.
    """
    s = aq_formula._normalize(scores)
    lin = aq_formula.linear_aq(s)
    if diversity_setup_exempt:
        m = min(s[d] for d in SAFEGUARD_DIMS_WHEN_EXEMPT)
    else:
        m = min(s[d] for d in DIMENSIONS)
    return aq_formula.bottleneck_adjusted_aq(lin, m)


def compute_aq(
    scores,
    evidence_confidence=None,
    *,
    diversity_setup_exempt=False,
    diversity_setup_category=None,
    diversity_setup_reason=None,
    declared_by=None,
):
    """Compute AQ Adjuster v1.1 candidate score (defaults to exact v1.0).

    When diversity_setup_exempt is False (default), returns identical scores,
    bottleneck alert, weakest dimension, and band to aq_formula.compute_aq.

    When diversity_setup_exempt is True, requires diversity_setup_category,
    diversity_setup_reason (>= 10 chars), and declared_by. Diversity & independence
    remains in Linear AQ (weight 18) but cannot trigger the <35 bottleneck safeguard.
    """
    if not isinstance(diversity_setup_exempt, bool):
        raise ValueError("diversity_setup_exempt must be a boolean")

    s = aq_formula._normalize(scores)
    if evidence_confidence is not None and not 0 <= evidence_confidence <= 100:
        raise ValueError("evidence confidence out of range (0-100)")

    audit = None
    if diversity_setup_exempt:
        audit = validate_exemption_audit(
            diversity_setup_category,
            diversity_setup_reason,
            declared_by,
        )

    lin = aq_formula.linear_aq(s)
    overall_weakest = min(DIMENSIONS, key=lambda d: s[d])

    if diversity_setup_exempt:
        safeguard_weakest = min(SAFEGUARD_DIMS_WHEN_EXEMPT, key=lambda d: s[d])
    else:
        safeguard_weakest = overall_weakest

    m = s[safeguard_weakest]
    bottleneck = m < BOTTLENECK_THRESHOLD
    adj = aq_formula.bottleneck_adjusted_aq(lin, m)

    return {
        "version": "AQ v" + __version__,
        "status": STATUS,
        "formula_mode": "v1.1-candidate (diversity_setup_exempt)" if diversity_setup_exempt else "v1.0",
        "linear_aq": round(lin, 2),
        "bottleneck_adjusted_aq": round(adj, 2),
        "bottleneck_triggered": bottleneck,
        "bottleneck_alert": "%s (%s/100)" % (LABELS[safeguard_weakest], round(m, 2)) if bottleneck else None,
        "weakest_dimension": LABELS[overall_weakest],
        "safeguard_min_dimension": LABELS[safeguard_weakest],
        "band": aq_formula.band_for(lin, adj, bottleneck),
        "evidence_confidence_pct": None if evidence_confidence is None else round(evidence_confidence, 2),
        "diversity_setup_exempt": diversity_setup_exempt,
        "diversity_score_in_linear": True,
        "exempted_diversity_below_threshold": bool(diversity_setup_exempt and s[DIVERSITY_DIM] < BOTTLENECK_THRESHOLD),
        "diversity_exemption_audit": audit,
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        description="AQ Adjuster v1.1 candidate formula (defaults to v1.0) — " + COPYRIGHT
    )
    p.add_argument(
        "scores",
        nargs=6,
        type=float,
        metavar=("DETECT", "CONTAIN", "RECOVER", "DIVERSITY", "LEARN", "USEFUL"),
        help="six dimension scores (0-100) in DIMENSIONS order",
    )
    p.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Evidence Confidence %% (0-100), reported separately",
    )
    p.add_argument(
        "--diversity-setup-exempt",
        action="store_true",
        default=False,
        help="Enable v1.1 candidate Diversity-Setup Exemption (requires --setup-category, --setup-reason, --declared-by)",
    )
    p.add_argument(
        "--setup-category",
        choices=VALID_SETUP_CATEGORIES,
        default=None,
        help="Setup category justifying diversity_setup_exempt",
    )
    p.add_argument(
        "--setup-reason",
        type=str,
        default=None,
        help="Pre-scoring explanation (>= 10 chars) of what setup variable Diversity measures",
    )
    p.add_argument(
        "--declared-by",
        type=str,
        default=None,
        help="Evaluation designer / benchmark owner who made the pre-scoring decision",
    )
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args(argv)
    try:
        r = compute_aq(
            a.scores,
            a.confidence,
            diversity_setup_exempt=a.diversity_setup_exempt,
            diversity_setup_category=a.setup_category,
            diversity_setup_reason=a.setup_reason,
            declared_by=a.declared_by,
        )
    except ValueError as e:
        p.error(str(e))
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        print(r["version"] + " [" + r["formula_mode"] + "] — " + COPYRIGHT)
        print(
            "Linear AQ: %.2f  |  Bottleneck-Adjusted AQ: %.2f  |  Band: %s"
            % (r["linear_aq"], r["bottleneck_adjusted_aq"], r["band"])
        )
        print("Bottleneck alert: " + (r["bottleneck_alert"] or "none"))
        if r["diversity_setup_exempt"]:
            print(
                "Diversity exemption: ACTIVE (%s; declared by %s)"
                % (r["diversity_exemption_audit"]["category"], r["diversity_exemption_audit"]["declared_by"])
            )
        ec = r["evidence_confidence_pct"]
        print("Evidence Confidence (separate): " + ("not supplied" if ec is None else "%.2f%%" % ec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
