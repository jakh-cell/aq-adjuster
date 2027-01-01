# Pre-Registration: Slow-Fault Drift Check (Candidate) — Fresh Confirmation on UCR Time Series Anomaly Archive (KDD Cup 2021)

**Status:** Locked BEFORE computing any signal statistics, AQ scores, or inspecting any label-score relationships on the confirmation dataset.  
**Date:** January 1, 2027  
**Owner:** Jackson Korakianitis  
**Repository:** `https://github.com/jakh-cell/aq-adjuster`  
**Published baseline:** AQ Adjuster v1.0 in `aq_formula.py` (weights `[18, 12, 22, 18, 16, 14]`, safeguard threshold `35.0`, slope `0.55`). `aq_formula.py` is NOT modified and v1.0 remains the published default.  
**Candidate under test:** Slow-fault drift check (`raw_drift_stat`, `fit_drift_baseline_nasa`, `S_drift = 100 * exp(-0.70 * e_drift)`, `S_det_cand = min(S_det_v1, S_drift)`), reused **UNCHANGED** by direct import from `aq_slowfault_validation.py` (locked in `calibration/PREREGISTRATION_SLOWFAULT.md`, commit `cbf863b`).

---

## 1. Purpose and Prior Evidence

- **Round-3 slow-fault test (`examples/slowfault_confirmation.json`, commit `39694bc`):**
  - On NASA SMAP/MSL contextual anomalies (known weakness, S2), the drift check raised `<35` detection from `1/43` (`2.33%`) to `11/43` (`25.58%`) with `0/43` matched-normal false alarms and raised contextual ROC AUC from `0.5357` to `0.7528` (`+0.2171`, 95% CI `[+0.1112, +0.3249]`).
  - On the two fresh bearing run-to-failure datasets (NASA IMS and FEMTO-ST/PRONOSTIA, S1), v1.0's value-envelope check already caught most late-life wear (AUC `0.9963` on IMS and `0.8768` on FEMTO), so adding drift yielded `Delta_AUC = +0.0005` (pooled CI `[-0.0029, +0.0040]`) and S1 was **NOT CONFIRMED**.
- **This pre-registration (Round 4, Test 2)** tests the exact same **unchanged** drift statistic on a fresh public benchmark specifically curated to contain diverse non-trivial, slow, contextual, and in-range time-series anomalies: the **UCR Time Series Anomaly Archive (KDD Cup 2021)**.

---

## 2. Dataset Selection and Pinned Source

### 2.1 Selected Dataset: UCR Time Series Anomaly Archive (KDD Cup 2021; Wu & Keogh 2021)
- **Domain:** 250 independent univariate real-world and benchmark time series spanning biomedical (ECG, respiration, gait, arterial blood pressure), environmental (air temperature), power demand, and mechanical/industrial telemetry.
- **Source URL:** `https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip`
- **Pinned archive size & SHA-256:**
  - `UCR_TimeSeriesAnomalyDatasets2021.zip`: `184,066,400` bytes, SHA-256 `ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4`
- **Files included:** All `250` plain-text univariate series in `AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData/*.txt`, every filename matching `<idx>_UCR_Anomaly_<name>_<train_end>_<anom_start>_<anom_end>.txt` (2 non-standard demo files under `introducingMERLIN/` are excluded).
- **License & Citation:** Public academic benchmark released by the University of California, Riverside (Wu, R., & Keogh, E. J., 2021, "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress," *IEEE Transactions on Knowledge and Data Engineering*, 35(3), 2421–2429; KDD Cup 2021 Multi-Dataset Time Series Anomaly Detection Competition).

### 2.2 Candidate Datasets Checked and Rejected
- **Yahoo S5 Webscope:** Gated / requires institutional license approval (skipped).
- **Numenta Anomaly Benchmark (NAB):** Downloaded cleanly (46 MB), but contains only 47 real-world series without benchmark-defined train/test splits, whereas UCR KDD Cup 2021 provides 250 independent series with explicit zero-leakage `train_end` and exact `[anom_start, anom_end]` intervals built into every file.
- **Exathlon Benchmark:** Accessible on GitHub, but UCR Archive provides broader cross-domain coverage (250 series) in clean plain-text format.

---

## 3. Zero-Leakage Reference Split and Matched-Normal Evaluation Units

For each of the `250` series `x[0..N-1]` with benchmark-defined 1-based indices `(train_end, anom_start, anom_end)`:

- **Calibration-normal prefix (never evaluated):** `train = x[0 : train_end]`.
  - Envelope: `[L_env, U_env] = [P1(train), P99(train)]` with half-width `w = max((U_env - L_env) / 2.0, 1e-6)`.
  - Drift baseline `(mu, sigma, tau)`: computed strictly on `train` for window length `L` using `aq_slowfault_validation.fit_drift_baseline_nasa(train, L)` **UNCHANGED** (`CUSUM_ALLOWANCE = 0.5`, `TAU_FLOOR = 0.5`, `SIGMA_FLOOR = 1e-6`, `P99` over reference windows of length `W_ref = min(L, max(10, len(train) // 5))`).
- **Labeled anomaly window (`label = 1`):**
  - 0-based slice `[a0, a1)` starting from `a0 = max(train_end, anom_start - 1)` and `a1 = min(N, anom_end)`.
  - If `a1 - a0 < 20`, expand symmetrically around the midpoint `(a0 + a1) // 2` to minimum window length `L = 20` (clamped within `[train_end, N]`) so within-window variance and first-half/second-half trend are always well-defined. Otherwise `L = a1 - a0`.
- **Deterministic matched normal window (`label = 0`) of exact length `L` from the test region `[train_end : N]`:**
  - Candidate normal regions strictly disjoint from `[a0, a1)` with a safety buffer `buf = min(L, 50)` samples:
    - Left region: `[train_end, a0 - buf)`
    - Right region: `[a1 + buf, N)`
  - Pick the longer of the two regions (ties broken in favor of left), and take the centered slice of exact length `L`. If neither buffered region has length `>= L`, drop the buffer (`buf = 0`) and take the centered slice of length `L` from the longer of `[train_end, a0)` or `[a1, N)`.
- **Total evaluation units:** **500 windows** (250 anomalous + 250 matched normal, one pair per UCR series).

---

## 4. Locked Mapping to the 6 AQ Dimensions

For each evaluated window `x_{1..L}`, let `e_t = max(0.0, L_env - x_t, x_t - U_env) / w` be the pointwise normalized exceedance beyond `[P1(train), P99(train)]`:

1. **`failure_detection` (weight 18):**
   - **v1.0:** `S_det_v1 = 100.0 * (1.0 - outside_fraction)`, where `outside_fraction` is the fraction of samples in `x_{1..L}` strictly outside `[L_env, U_env]`.
   - **Candidate:** `e_drift = max(0.0, (raw_drift_stat(z) - tau) / max(tau, 0.5))` using `aq_slowfault_validation.raw_drift_stat` **UNCHANGED**; `S_drift = 100.0 * exp(-0.70 * e_drift)`; `S_det_cand = min(S_det_v1, S_drift)`, rounded to 2 decimal places.
2. **`containment` (weight 12):** `E_contain = P95_t(e_t)`; `score = 100.0 * exp(-0.50 * E_contain)`.
3. **`recovery` (weight 22):** Late-window settling — mean exceedance `E_rec` over the final 20% of the window (`max(1, L // 5)` samples); `score = 100.0 * exp(-0.50 * E_rec)`.
4. **`diversity_independence` (weight 18):** `50.0` — *Not observable* (univariate sensor stream).
5. **`collective_learning` (weight 16):** `50.0` — *Not observable* (passive sensor telemetry with no adaptive loop).
6. **`useful_function` (weight 14):** `E_func = mean_t(e_t)`; `score = 100.0 * exp(-0.50 * E_func)`.

All 6 dimensions are combined with `aq_formula.compute_aq` (v1.0 weights `[18, 12, 22, 18, 16, 14]`, threshold `35.0`, slope `0.55`) unchanged.

---

## 5. Pre-Registered Hypothesis and Decision Criteria

Mirroring S2 of `calibration/PREREGISTRATION_SLOWFAULT.md` plus a strict ROC AUC improvement gate:

- **Statistical conventions:** Exact Mann-Whitney U ROC AUC (lower score = riskier, mid-rank tie handling `1e-12`) via `aq_head_to_head.py`; paired stratified bootstrap `B = 2,000` resamples with fixed seed `20270102`; 95% Wilson score intervals (`z = 1.959963984540054`).
- **Decision rule:** The slow-fault drift check (candidate) is **`CONFIRMED`** on UCR Anomaly Archive if and only if **all three** hold across all 500 windows (250 anomalous + 250 matched normal):
  1. `<35` bottleneck detection on the 250 anomaly windows improves strictly over v1.0 (`detected_cand > detected_v1`); **AND**
  2. Healthy `<35` false-alarm rate on the 250 matched normal windows is `<= 10.0%` (`FAR_cand <= 0.10`); **AND**
  3. Pooled paired bootstrap `Delta_AUC = AUC(slowfault_drift_adjusted) - AUC(aq_v1_0)` has 95% CI strictly above 0 (`ci95_low > 0.0`).
- Otherwise the verdict is **`NOT_CONFIRMED`**.
- **Secondary reporting (diagnostic, does not alter verdict):** Report the same metrics on the subset of **in-range / slow-contextual anomalies** (defined strictly by v1.0's envelope: anomalies with `outside_fraction < 0.05`), plus head-to-head baselines (`plain_average` and `lowest_skill`) via `aq_head_to_head.py`.

---

*Exploratory retrospective mapping of public data, not a safety or certification result.*
