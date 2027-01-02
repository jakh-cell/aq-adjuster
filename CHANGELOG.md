# Changelog

All notable changes to AQ Adjuster. Format: newest first.

## [1.1.0] — 2027-01-01

v1.1 is now official. Approved by Jackson Korakianitis on Jan 1, 2027.

### Added
- One opt-in rule: the Diversity-Setup Exemption (`diversity_setup_driven`).
- When the caller declares that Diversity & independence is setup-driven, Diversity stays in Linear AQ but cannot trigger the `<35` safeguard.
- The flag is off by default. Default results are exactly v1.0, bit-for-bit.
- CLI: `aq-score --diversity-setup-driven` with `--setup-category`, `--setup-reason`, `--declared-by`.
- CLI: `aq-score --version`.
- MCP: `score_aq` accepts `diversity_setup_driven` and the audit fields.
- Docs: `docs/V1_1.md` (replaces `docs/V1_1_CANDIDATE.md`).
- Tests: `tests/test_v11_official.py`.

### Unchanged
- Weights `[18, 12, 22, 18, 16, 14]`, threshold 35, slope 0.55, band names.
- Evidence Confidence stays separate and is never a multiplier.
- The v1.0.0 release and tag are unchanged.

### Not included
- The slow-fault drift check stays a separate candidate.

*Exploratory analysis of public data. Not a safety certificate.*

## [1.0.0] — 2026-12-21

First public release of AQ Adjuster v1.0.
