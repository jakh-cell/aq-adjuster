# AQ Adjuster v1.1 Candidate — Diversity-Setup Exemption

> **STATUS: CANDIDATE — NOT YET OFFICIAL.**  
> AQ Adjuster v1.0 (`aq_formula.py`) remains the published default. No GitHub release, tag, or change to `aq_formula.py` has been made. Jackson Korakianitis will decide whether to promote this candidate to official v1.1 after reviewing the evidence below.

---

## 1. Verdict First

**CONFIRMED across 2 independent pre-registered fresh datasets (plus 1 exploratory dataset). Recommendation: ready to promote to official AQ v1.1 when approved.**

| Study | Role | Units | Healthy False Alarms (v1.0 -> v1.1) | ROC AUC (v1.0 -> v1.1) | Healthy − Faulty Gap (v1.0 -> v1.1) | Pre-Registered Verdict |
|---|---|---:|---:|---:|---:|---|
| **DROID** (robot manipulation) | Exploratory discovery (`examples/calibration_lodo.json`) | 49 binary lab-months (19 healthy, 30 faulty) | **47.37%** (9/19) -> **5.26%** (1/19) | **0.7228** -> **0.8474** (`+0.1246`, 95% CI `[+0.0491, +0.2229]`) | — | Exploratory |
| **NASA C-MAPSS** (turbofan engines) | 1st pre-registered fresh test (`PREREGISTRATION_FRESH.md`, commit `317bee3`) | 707 engines (548 healthy, 159 faulty) | **28.65%** (157/548) -> **0.55%** (3/548) (`-28.10 pp`) | **0.7603** -> **0.8110** (`+0.0507`, 95% CI `[+0.0340, +0.0687]`) | — | **CONFIRMED** |
| **CWRU Bearings** (48 kHz Drive-End) | 2nd pre-registered fresh test (`PREREGISTRATION_V11.md`, commit `ab8a7de`) | 562 held-out windows (70 healthy, 492 faulty) | **100.00%** (70/70) -> **0.00%** (0/70) (`-100.00 pp`) | **1.0000** -> **1.0000** (`0.0000`, 95% CI `[0.0000, 0.0000]`) | **43.66** -> **62.91** (`+19.25` pts) | **CONFIRMED** |

All three datasets use **real-world or physics-based fault data** with pinned sources and offline-reproducible derived tables. On all three, exempting setup-driven Diversity from triggering the `<35` bottleneck safeguard eliminated severe false alarms on healthy units while either raising ROC AUC (DROID, C-MAPSS) or preserving ceiling ROC AUC while widening the healthy-vs-faulty score gap by +19.25 points (CWRU).

---

## 2. What Changes from v1.0 (and What Does NOT Change)

### Unchanged from v1.0
- **Six dimensions:** `failure_detection`, `containment`, `recovery`, `diversity_independence`, `collective_learning`, `useful_function`.
- **Weights:** `[18, 12, 22, 18, 16, 14]` (equal weights were tested in `PREREGISTRATION_FRESH.md` and **NOT confirmed**, so v1.0 weights stay).
- **Safeguard threshold and slope:** `35.0` (strict `< 35` triggers; `35.0` does not) and `0.55`.
- **Linear AQ:** All six dimensions, **including** `diversity_independence` (weight 18), ALWAYS count in Linear AQ.
- **Default behaviour:** `aq_formula_v11.compute_aq(scores)` defaults to `diversity_setup_exempt=False`, producing bit-identical scores, bands, and alerts to `aq_formula.compute_aq(scores)`.

### Added in v1.1 Candidate
- A single opt-in, audit-enforced rule in `aq_formula_v11.py`: **`diversity_setup_exempt`**.
- When validly enabled, `diversity_independence` remains in `Linear AQ` (weight 18) so limited test-setup diversity is still transparently reflected in the overall score, **but it cannot trigger the `<35` bottleneck safeguard penalty or alert**. The safeguard minimum is taken over the remaining 5 behavioural dimensions.

---

## 3. Why This Change Is Needed

In AQ v1.0, any dimension below 35 triggers the bottleneck safeguard penalty `(35 - min_dim) * 0.55` and raises a bottleneck alert. That safeguard works well when low scores reflect **system failure behaviour** (such as poor Containment on self-driving cars or drones).

However, in retrospective benchmarks and single-rig lab tests, `diversity_independence` often measures **how the data was collected** rather than how the system behaved:
- In **DROID**, a month where one researcher collected robot trajectories gets low Diversity even when the robot rarely failed (`47.37%` false alarms on healthy lab-months).
- In **NASA C-MAPSS**, engines tested in the sea-level test cell (FD001/FD003) experience 1 operating regime (`Diversity = 0`), triggering `28.65%` false alarms on healthy engines.
- In **CWRU**, every bearing recording is taken at a single fixed dynamometer load (1 of 4 loads, `Diversity = 0`), triggering `100.0%` false alarms on healthy bearings under v1.0.

Exempting setup-driven Diversity from the `<35` trigger removes these setup-induced false alarms while keeping Diversity's 18% weight in Linear AQ so reviewers can still see that the test covered only one load or collector.

---

## 4. The Exact Rule (Anti-Gaming Specification)

To prevent anyone from turning off Diversity warnings after seeing a bad score, `aq_formula_v11.py` enforces **three mandatory conditions**:

1. **Setup-structural origin (enumerated categories only):** `diversity_independence` must be derived strictly from one of four allowed `VALID_SETUP_CATEGORIES`:
   - `operating_condition_count` — fixed load, speed, or operating regime imposed by a test cell or dynamometer protocol;
   - `collector_or_operator_count` — number of human operators or collectors recording a session;
   - `test_rig_or_channel_setup` — fixed sensor-channel count or single-bench hardware setup;
   - `environment_or_site_count` — single lab or site deployment fixed by study design.
   It must **never** be used when Diversity measures the evaluated system's own redundancy, model diversity, or failure independence (for example, Mochi's single usage pool / single computer is a **real system bottleneck**, NOT setup-driven, and must NOT be exempted).
2. **Pre-scoring cohort-wide declaration:** The exemption must be declared in writing **before** computing or inspecting AQ scores or label-score relationships, and must apply uniformly to every unit in the cohort sharing that mapping (never per-unit cherry-picking).
3. **Accountable decision-maker and enforced audit trail:** **Only the evaluation designer or benchmark owner** decides whether Diversity is setup-driven — never the system under test and never an automated post-hoc optimizer. In `aq_formula_v11.py`, setting `diversity_setup_exempt=True` without supplying a valid `diversity_setup_category`, a non-empty `diversity_setup_reason` (>= 10 characters), and a non-empty `declared_by` raises `ValueError`. Every returned result emits `formula_mode`, `diversity_exemption_audit`, and `exempted_diversity_below_threshold`.

---

## 5. How to Use `aq_formula_v11.py`

### Python API
```python
import aq_formula_v11 as v11

# Default (exact v1.0 behaviour):
r_v10 = v11.compute_aq([50, 95, 100, 0, 50, 96])

# v1.1 candidate with required pre-scoring audit metadata:
r_v11 = v11.compute_aq(
    [50, 95, 100, 0, 50, 96],
    diversity_setup_exempt=True,
    diversity_setup_category="operating_condition_count",
    diversity_setup_reason="Single fixed dynamometer load (1 of 4 test-rig loads)",
    declared_by="Benchmark designer (pre-registered)",
)
```

### Command-Line Interface (defaults to v1.0)
```bash
# Default v1.0 mode:
python3 aq_formula_v11.py 50 95 100 0 50 96 --json

# Audited v1.1 candidate mode:
python3 aq_formula_v11.py 50 95 100 0 50 96 \
    --diversity-setup-exempt \
    --setup-category operating_condition_count \
    --setup-reason "Single fixed dynamometer load (1 of 4 test-rig loads)" \
    --declared-by "Benchmark designer (pre-registered)" --json
```

---

## 6. Evidence Details for the Second Fresh Confirmation (CWRU)

- **Dataset:** Case Western Reserve University Bearing Dataset, 48 kHz Drive-End subset (`srigas/CWRU_Bearing_NumPy`, commit `b1179d28761048530daa4f04a5c1659eff529499`, 56 files, `369,873,360` bytes, manifest SHA-256 `8225def1363f4ad2c5ffd5d2b1572a41d82302403404dc56074026ffeca95670`).
- **Pre-registration:** `calibration/PREREGISTRATION_V11.md` (committed alone in `ab8a7de`, SHA-256 `eec4d11d046da6c044673f60bbfb8ca9437838fef36604d8c733d5b597aeebe2`).
- **Zero-leakage split:** First half of the 4 Normal files (one per motor load: 1730, 1750, 1772, 1797 RPM) used strictly for per-load healthy reference statistics; strictly held-out second half of all 56 files segmented into 562 non-overlapping 0.25 s (12,000-sample) evaluation windows (70 healthy, 492 faulty).
- **Safeguard results:**
  - Healthy false alarms: **100.0% (70/70, 95% CI [94.80%, 100.00%])** under v1.0 -> **0.0% (0/70, 95% CI [0.00%, 5.20%])** under v1.1 (`-100.00 pp`, non-overlapping Wilson CIs).
  - Faulty detection: **100.0% (492/492, 95% CI [99.23%, 100.00%])** under v1.1, triggered strictly by mechanical failure dimensions (**Recovery: 290**, **Containment: 202**).
  - Mean healthy − faulty score gap: **44.80** (Linear AQ), **43.66** (v1.0 Adjusted), **62.91** (v1.1 Exempt Adjusted).
- **Head-to-head ROC AUC (2,000 stratified bootstrap resamples, seed `20261226`):**
  - `v1_1_diversity_setup_exempt`: **1.0000** (95% CI `[1.0000, 1.0000]`)
  - `aq_v1_0`: **1.0000** (95% CI `[1.0000, 1.0000]`); `Delta_AUC = 0.0000` (95% CI `[0.0000, 0.0000]`)
  - `plain_average` (Linear AQ): **1.0000** (95% CI `[1.0000, 1.0000]`)
  - `lowest_skill` (all 6 dims): **0.5000** (95% CI `[0.5000, 0.5000]`); v1.1 wins by `+0.5000`
  - `lowest_skill` (excluding setup Diversity): **1.0000** (95% CI `[1.0000, 1.0000]`)

---

## 7. Honest Limits

1. **CWRU AUC ceiling and uniform Diversity=0:** On CWRU, every recording is at a single fixed motor load (`Diversity = 0` for all 562 units) and 48 kHz bearing faults separate cleanly from normal baselines (`AUC = 1.0000` for both v1.0 and v1.1). Thus CWRU confirms the false-alarm elimination and healthy-vs-faulty gap widening on real physical hardware, while C-MAPSS and DROID confirm the ROC AUC improvement when setup Diversity varies across units.
2. **Two dimensions not observable on CWRU:** `failure_detection` and `collective_learning` are neutral `50.0` because passive accelerometer recordings have no onboard detector or adaptive learning loop.
3. **Human judgment still required for eligibility:** Code enforces that the caller declares a valid category, reason, and accountable designer, but preventing misuse still relies on honest pre-scoring declaration by the benchmark owner.
4. **Exploratory retrospective evidence, not certification:** All results come from retrospective public benchmarks with no independent external evaluator yet.

---

*Exploratory retrospective analysis of public data, not a safety or certification result.*
