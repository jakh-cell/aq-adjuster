# Pre-Registration: AQ Adjuster v1.1 Hints Confirmation on Fresh Datasets

**Status:** Locked BEFORE computing any AQ scores or inspecting any label–score relationships on the three fresh datasets.  
**Date:** December 26, 2026  
**Owner:** Jackson Korakianitis  
**Repository:** `https://github.com/jakh-cell/aq-adjuster`  
**Published baseline:** AQ Adjuster v1.0 in `aq_formula.py` (weights `[18, 12, 22, 18, 16, 14]`, safeguard threshold `35`, slope `0.55`). `aq_formula.py` is NOT modified.

---

## 1. Purpose

The previous pre-registered leave-one-dataset-out (LODO) calibration (`calibration/PREREGISTRATION.md`, commit `928c65a`; results in `examples/calibration_lodo.json`) showed that tuning weights on three datasets overfit the fourth in 3 of 4 rounds, so v1.0 was kept. Two exploratory hints emerged from those already-seen datasets and now require confirmation on **fresh, never-before-used public datasets**:

- **H1 (Equal weights):** Replacing the v1.0 weights `[18, 12, 22, 18, 16, 14]` with equal weights `[100/6] * 6` (keeping the `<35` safeguard and `0.55` slope) separates faulty from healthy units better than AQ v1.0.
- **H2 (Diversity-setup exemption, `diversity_setup_exempt`):** Following the exact rule in `aq_calibration_lodo.py`, keeping `diversity_independence` in the linear weighted sum but excluding it from triggering the `<35` bottleneck safeguard (taking `min_dim` over the other 5 dimensions) on datasets where `diversity_independence` reflects **data-collection setup** rather than system behaviour reduces healthy false alarms without significantly lowering ROC AUC.
- **Replication:** Replicate the head-to-head comparison (`aq_head_to_head.py`) of AQ v1.0 against `plain_average` (v1.0 linear) and `lowest_skill` (`min(S_1..S_6)`) on these fresh datasets.

---

## 2. Fresh Datasets (Pinned & Verified Before Scoring)

All three datasets are public, freshly downloaded, never used in prior AQ Adjuster analyses, and span robotics, industrial machinery, and aerospace turbomachinery.

| Slug | Dataset | Domain | Archive / Commit | Bytes | SHA-256 | License | Evaluated Units |
|---|---|---|---|---:|---|---|---|
| `uci_robot` | UCI Robot Execution Failures (LP1–LP5) | Robotics (6-axis wrist force/torque) | `robot_execution_failures.zip` from UCI ID 138 | 59,365 | `cdfbe0b260f4a21c5249fe0da4b1baf4041959663a9182253885ee1f41a4568e` | CC BY 4.0 | 399 executions (65 healthy held-out, 334 faulty; 64 healthy used only for envelopes) |
| `skab` | Skoltech Anomaly Benchmark (SKAB) | Industrial machinery (water-circulation testbed) | `waico/SKAB` commit `b2c0d46c2971dcbfe71e26087b6d231998bb91c2` (`skab-b2c0d46c.tar.gz`) | 5,391,409 | `94697857befc4481ddb328ad097acc8f7db688fae20870946e6eda37a2cd52b1` | GPL-3.0 | 68 physical segments (34 pre-fault healthy, 34 fault segments; `anomaly-free.csv` used only for envelopes) |
| `cmapss` | NASA C-MAPSS Turbofan Engine Degradation (FD001–FD004) | Aerospace / industrial turbomachinery | `CMAPSSData.zip` from `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` | 12,425,978 | `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` | Public Domain (NASA Open Data) | 707 official test engines (548 healthy `RUL > 30`, 159 near-failure `RUL <= 30`; training early-life cycles used only for envelopes) |

**Pinned source URLs:**
- `uci_robot`: `https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip` (Seabra Lopes & Camarinha-Matos, 1998/1999).
- `skab`: `https://github.com/waico/SKAB/archive/b2c0d46c2971dcbfe71e26087b6d231998bb91c2.tar.gz` (Katser & Kozitsin, 2020).
- `cmapss`: `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` (Saxena et al., PHM 2008).

**Candidates considered and not selected (before pre-registration):**
- *Case Western Reserve University (CWRU) Bearing*: unauthenticated GitHub API rate-limited mirror; SKAB and C-MAPSS already provide richer multi-sensor industrial/rotating-machine telemetry with official pinned sources.
- *UCI Hydraulic Systems*: large multi-rate zip; SKAB already covers physical hydraulic/water-circulation valve & pump faults with explicit anomaly timestamps.
- *MIMII / Tennessee Eastman*: larger download / less standardized single-archive packaging than the three selected datasets.

---

## 3. Exact Pre-Registered Dimension Mappings

All normal reference envelopes are fitted **strictly on calibration/training normal data** that is never scored in evaluation. For any channel `k`, normal envelope `[L_k, U_k] = [P1, P99]` with half-width `w_k = max((U_k - L_k) / 2, floor_k)`, and normalized exceedance `e_k(x) = max(0, L_k - x, x - U_k) / w_k`. Unobservable dimensions are held at the honest neutral default `50.0` (never triggering `<35` and never inflating Linear AQ).

### 3.1 `uci_robot` (UCI Robot Execution Failures)
- **Split hygiene:** Within each of the 5 tasks (`lp1`–`lp5`), the first `floor(N_norm / 2)` healthy (`normal`/`ok`) executions in file order form the calibration normal set (64 executions total, excluded from evaluation). The remaining 65 healthy executions and all 334 faulty executions (399 total) are evaluated.
- **Signals:** 6 wrist force/torque axes (`Fx, Fy, Fz, Tx, Ty, Tz`) over 15 time steps per execution. `floor_k = 1.0`.
- **Dimensions:**
  1. `failure_detection` (18): Not observable -> `50.0`.
  2. `containment` (12): Full-execution per-axis RMS `x_k` vs task calibration-normal `[P1, P99]` envelope; `E_contain = max_k e_k`; `score = 100 * exp(-0.70 * E_contain)`.
  3. `recovery` (22): Final 3 steps (end 20%) per-axis RMS vs task calibration-normal end-window `[P1, P99]` envelope; `E_rec = max_k e_k_end`; `score = 100 * exp(-0.70 * E_rec)`.
  4. `diversity_independence` (18): Physical cross-axis isolation (NOT data-collection setup): `score = 100 * (1 - n_axes_exceeding_1w / 6)`, where `n_axes_exceeding_1w` counts axes with `e_k > 1.0`. **H2 does NOT apply.**
  5. `collective_learning` (16): Not observable -> `50.0`.
  6. `useful_function` (14): Trajectory smoothness — per-axis first-difference RMS `d_k` across the 14 step transitions vs task calibration-normal `[P1, P99]` envelope; `E_func = mean_k e_k_diff`; `score = 100 * exp(-0.70 * E_func)`.

### 3.2 `skab` (Skoltech Anomaly Benchmark)
- **Split hygiene:** Normal sensor envelopes (`[P1, P99]`, `floor_k = 1e-4`) are fitted strictly on `anomaly-free/anomaly-free.csv` (9,405 rows, never evaluated). From each of the 34 fault experiment CSVs (`valve1`: 16, `valve2`: 4, `other`: 14), we extract two non-overlapping physical segments: (a) the pre-fault healthy segment (all rows strictly before the first `anomaly == 1`, `label = 0`) and (b) the fault segment (all `anomaly == 1` rows, `label = 1`), yielding 68 evaluated segments (34 healthy, 34 faulty).
- **Signals:** 8 physical testbed sensors (`Accelerometer1RMS`, `Accelerometer2RMS`, `Current`, `Pressure`, `Temperature`, `Thermocouple`, `Voltage`, `Volume Flow RateRMS`).
- **Dimensions:**
  1. `failure_detection` (18): Not observable -> `50.0`.
  2. `containment` (12): For each sensor `k`, compute the segment 95th-percentile pointwise exceedance `e_k_p95`; `E_contain = max_k e_k_p95`; `score = 100 * exp(-0.50 * E_contain)`.
  3. `recovery` (22): Late-segment settling — mean across the 8 sensors of mean pointwise exceedance over the final 20% of rows in the segment (`E_rec`); `score = 100 * exp(-0.50 * E_rec)`.
  4. `diversity_independence` (18): Physical cross-sensor isolation (NOT data-collection setup): fraction of the 8 sensors whose segment median lies inside `[L_k, U_k]`, `score = 100 * (n_in_bounds / 8)`. **H2 does NOT apply.**
  5. `collective_learning` (16): Not observable -> `50.0`.
  6. `useful_function` (14): Hydraulic delivery stability — mean pointwise exceedance of `Volume Flow RateRMS` and `Pressure` over the segment (`E_hyd`); `score = 100 * exp(-0.50 * E_hyd)`.

### 3.3 `cmapss` (NASA C-MAPSS Turbofan Engine Degradation)
- **Split hygiene:** Normal sensor envelopes are fitted strictly on early-life cycles (`cycle <= 30`) of the 709 training engines (`train_FD001..FD004.txt`, never evaluated), stratified by the 6 exact NASA operating regimes `(round(op1), round(op3))`: `(0,100), (10,100), (20,100), (25,60), (35,100), (42,100)`. In each regime, only informative sensors with training `U_k - L_k > 1e-6` are included (`w_k = (U_k - L_k) / 2`). All 707 official test engines (`test_FD001..FD004.txt`) are evaluated against official `RUL_FD001..FD004.txt`: binary label `1` (near-failure / faulty) if `RUL <= 30` (159 engines), `0` (healthy / nominal) if `RUL > 30` (548 engines).
- **Dimensions:**
  1. `failure_detection` (18): Not observable -> `50.0`.
  2. `containment` (12): Over each test engine's final 10 cycles (or all cycles if `< 10`), compute per-sensor mean regime-conditioned exceedance `e_k_recent`, take the 90th percentile across informative sensors `E_contain = P90_k(e_k_recent)`; `score = 100 * exp(-0.70 * E_contain)`.
  3. `recovery` (22): Degradation growth from early to late cycles of the test engine: `E_early` = mean across informative sensors of mean exceedance over the first 10 cycles, `E_late` = same over the final 10 cycles, `delta = max(0.0, E_late - E_early)`; `score = 100 * exp(-1.0 * delta)`.
  4. `diversity_independence` (18): **DATA-COLLECTION SETUP METRIC — H2 APPLIES.** Normalized Shannon entropy of the 6 operating regimes observed across the test engine's recorded mission cycles: `score = 100 * H / ln(6)`. In `FD001` and `FD003`, the NASA test cell ran engines in a single fixed sea-level condition (`score = 0.0 < 35`), whereas `FD002` and `FD004` span 6 conditions (`score ~ 95-100`).
  5. `collective_learning` (16): Not observable -> `50.0`.
  6. `useful_function` (14): Overall sensor-fleet nominality over the final 10 cycles: `E_func = mean_k(e_k_recent)`; `score = 100 * exp(-0.70 * E_func)`.

---

## 4. Hypotheses, Metrics, and Pre-Registered Decision Rules

### 4.1 Metrics and Statistical Conventions
- **ROC AUC (lower score = riskier):** Exact Mann-Whitney U with mid-rank tie handling (`0.5` credit when `|a - b| <= 1e-12`), identical to `aq_head_to_head.py`.
- **Paired bootstrap CIs:** `B = 2,000` stratified resamples (preserving exact faulty and healthy class counts), deterministic seed `20261240 + dataset_index` (`0: uci_robot`, `1: skab`, `2: cmapss`). Pooled macro-average `Delta_AUC` averages the 3 per-dataset bootstrap draws at each resample `b = 1..2000`.
- **Win / loss / tie:** `Delta_AUC > 1e-12` is a win, `< -1e-12` is a loss, otherwise tie.
- **Safeguard rates:** `<35` faulty detection rate and healthy false-alarm rate with 95% Wilson score intervals (`z = 1.959963984540054`).
- **Hidden-risk catches:** Units with `Linear AQ >= 70` that are capped by `min(dims) < 35`.
- **Neutral-50 handling:** Unobservable dimensions stay at `50.0` in all formulas, identically across all competitors (v1.0, equal weights, plain average, lowest skill).

### 4.2 H1 — Equal Weights vs AQ v1.0
- **Comparison:** `equal_weight_adjusted` (`[100/6]*6`, `<35` safeguard, `0.55` slope) vs `aq_v1_0` (`[18,12,22,18,16,14]`, `<35` safeguard, `0.55` slope) across the 3 fresh datasets (`uci_robot`, `skab`, `cmapss`).
- **Decision rule:** H1 is **CONFIRMED** if and only if:
  1. `equal_weight_adjusted` beats `aq_v1_0` (`Delta_AUC > 1e-12`) on a strict majority of the 3 fresh datasets (at least 2 of 3), **AND**
  2. The pooled macro-average `Delta_AUC` 95% bootstrap CI lies strictly above 0 (`ci95_low > 0`).
  Otherwise H1 is **NOT CONFIRMED** (keep v1.0 weights).
- **Secondary sensitivity check (reported separately):** Also evaluate H1 on `cmapss` under `diversity_setup_exempt`, to check whether any H1 difference is driven by the C-MAPSS Diversity setup confounder.

### 4.3 H2 — Diversity-Setup Exemption (`diversity_setup_exempt`)
- **Applicability:** Pre-registered as applicable ONLY to `cmapss` (the one fresh dataset where `diversity_independence` reflects test-cell data-collection setup).
- **Comparison:** `v1_0_diversity_setup_exempt` (same v1.0 linear weights, `min_dim` over the other 5 dimensions excluding `diversity_independence`) vs standard `aq_v1_0` on `cmapss` (707 test engines).
- **Decision rule:** H2 is **CONFIRMED** if and only if:
  1. `v1_0_diversity_setup_exempt` lowers the healthy `<35` false-alarm rate by at least 5.0 percentage points relative to standard `aq_v1_0` (with non-overlapping 95% Wilson CIs), **AND**
  2. It does not significantly lower ROC AUC: paired bootstrap `Delta_AUC = AUC(exempt) - AUC(v1_0)` has `ci95_low >= -0.02`.
- **Secondary continuous metric on `cmapss`:** Spearman `rho` vs `-RUL` across all 707 test engines with 2,000-resample bootstrap 95% CI.

### 4.4 Replication of Head-to-Head Baselines
On all 3 fresh datasets, report paired comparisons of `aq_v1_0` against `plain_average` (v1.0 linear) and `lowest_skill` (`min(S_1..S_6)`), plus `equal_weight_average`, checking whether the prior pattern holds:
- AQ v1.0 beats `lowest_skill` on a majority of datasets;
- AQ v1.0 vs `plain_average` is close / mixed on ranking while adding explicit per-dimension bottleneck diagnosis.

---

*Exploratory retrospective analysis of public datasets, not a safety or certification result.*
