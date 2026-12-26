# Pre-Registration: Slow-Fault Drift Check (Candidate) for AQ Adjuster

**Status:** Locked BEFORE computing any AQ scores, drift statistics, or label-score relationships on the fresh bearing datasets or NASA SMAP/MSL contextual anomalies.
**Date:** December 26, 2026
**Owner:** Jackson Korakianitis
**Repository:** `https://github.com/jakh-cell/aq-adjuster`
**Published baseline:** AQ Adjuster v1.0 in `aq_formula.py` (weights `[18, 12, 22, 18, 16, 14]`, bottleneck safeguard threshold `35.0`, slope `0.55`). `aq_formula.py` is NOT modified.

---

## 1. Problem & Purpose

AQ Adjuster v1.0 scores sensor-level dimensions from whether instantaneous values fall outside a training-normal value envelope. On prior validations, this caught sudden point anomalies well (e.g., 22/23 ALFA UAV engine failures, 31/62 NASA SMAP/MSL point anomalies, 81% of voraus-AD worn-joint faults) but missed slow/contextual faults that stay inside the normal value envelope (only 1/43 NASA SMAP/MSL contextual anomalies in `examples/real_world_nasa_telemanom_validation.json`).

This pre-registration locks a simple, transparent, stdlib-only **slow-fault drift check (candidate)** that modifies **only** the `failure_detection` dimension-scoring input while keeping the v1.0 AQ formula, weights, `35.0` threshold, and `0.55` slope completely unchanged.

---

## 2. Datasets (Pinned & Verified Before Scoring)

### 2.1 Fresh Bearing Run-to-Failure Datasets (Primary Fresh-Data Test)

Neither dataset has been used in any prior AQ Adjuster analysis.

| Slug | Dataset | Domain | Source Archive / Pin | Bytes | SHA-256 | License |
|---|---|---|---|---:|---|---|
| `ims_bearing` | NASA IMS Bearing Run-to-Failure Dataset (Sets 1–3; Qiu et al., *J. Sound & Vibration* 2006) | Industrial rotating machinery (roller bearings) | `IMS.zip` from `https://data.nasa.gov/docs/legacy/IMS.zip` (contains `1st_test.rar`, `2nd_test.rar`, `3rd_test.rar`) | 1,061,902,801 | `6cb42c263b0281c725abf99f4b9fcf49915c949f31dbd2333877dc2e06ce9ec2` | Public Domain (US Government Works, `https://www.usa.gov/government-works`) |
| `femto_bearing` | FEMTO-ST / PRONOSTIA Bearing Dataset (IEEE PHM 2012 Challenge; Nectoux et al., 2012) | Industrial rotating machinery (accelerated bearing degradation) | `wkzs111/phm-ieee-2012-data-challenge-dataset` commit `577c77f1d8d284e2eadc8e17fe49d58907d7ad01` (`femto-phm2012-577c77f1.tar.gz`) | 748,473,591 | `11ab0a59ad1ddd1cb09c91ec92755723175611555c9b23e8f400837f2ba7dab4` | Public academic challenge dataset (no formal SPDX license in mirror; citation required) |

Inner IMS archive hashes (verified before scoring):
- `1st_test.rar`: `c25241571583948462a3916d97dc11c984a839f38a0da0907fff18c958c0a484` (2,156 files, 8 channels)
- `2nd_test.rar`: `b154d5ba1ae5f7f01cdd4f1bde5b08cfdc2f3134d51ad2f6614b1270a86ab632` (984 files, 4 channels)
- `3rd_test.rar`: `01e9ec83c6c55adc0300a20003a261f9a2ac2b714aae4984050325e589252bc8` (6,324 files in `4th_test/txt`, 4 channels)
- `Readme Document for IMS Bearing Data.pdf`: `cf46d37c21f7f292c11bbbdd4695d876c417ed1d6425e3d87c962ae2182ae6ed`

### 2.2 Replication Dataset (Not Fresh — Known Weakness Check)

| Slug | Dataset | Pin | Status |
|---|---|---|---|
| `nasa_telemanom` | NASA SMAP/MSL Spacecraft Telemetry (Hundman et al., 2018) | `nasa-anomaly-detection-dataset-smap-msl.zip` (86,004,011 bytes, SHA-256 `6084d3ee3906381f2c98aa3773b6b2d77c82413503faa78f962196582e873733`), `labeled_anomalies.csv` (SHA-256 `057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539`), `khundman/telemanom` commit `2e6c5b6c3558e7835601519b7bdef37c649bdbdc` | **Replication on a known weakness** (kept strictly separate from the fresh-data verdict) |

---

## 3. Slow-Fault Drift Check (Candidate) — Exact Locked Specification

For any evaluation unit consisting of `C >= 1` time-ordered feature series `{x_{c,1}, ..., x_{c,T}}` of length `T` and a training-normal baseline for each feature `c` fitted **strictly on training/calibration-normal data**:

1. **Standardization:** Compute training-normal mean `mu_c` and population standard deviation `sigma_c = max(std_train(c), 1e-6)`. Standardize each point in the evaluated window:
   `z_{c,t} = (x_{c,t} - mu_c) / sigma_c`.
2. **Raw drift statistic `d_raw(c)` on `z_{c,1..T}`:**
   - **Two-sided standardized Page's CUSUM (sustained mean shift, allowance `k = 0.5`):**
     `S^+_0 = 0`, `S^+_t = max(0.0, S^+_{t-1} + z_{c,t} - 0.5)`
     `S^-_0 = 0`, `S^-_t = max(0.0, S^-_{t-1} - z_{c,t} - 0.5)`
     `c_mean = max_{1 <= t <= T} max(S^+_t, S^-_t) / sqrt(T)`
   - **Log-spread shift (captures both amplitude growth and signal flatlining):**
     `s_win = sqrt(mean((z_{c,t} - mean(z_c))^2))`
     `d_var = abs(ln((s_win + 0.05) / 1.05))`
   - **Within-window trend (second-half vs first-half mean shift):**
     `m = max(1, T // 2)`
     `d_trend = abs(mean(z_{c, m..T}) - mean(z_{c, 0..m}))`
   - **Combined raw drift:** `d_raw(c) = c_mean + d_var + d_trend`.
3. **Training-normal threshold `tau_c` (fit strictly on training/calibration-normal data):**
   - Partition the training-normal sequence for feature `c` into reference windows of length `W_ref`:
     - On bearings (`ims_bearing`, `femto_bearing`): `W_ref = W = 20`. If the calibration-normal segment has `N_cal >= 5 * W`, use non-overlapping windows of length `W`; otherwise use all stride-1 overlapping windows of length `W` (or up to 20 evenly spaced windows if `N_cal - W + 1 > 20`).
     - On NASA SMAP/MSL (`nasa_telemanom`): for an evaluated window of length `L`, set `W_ref = min(L, max(10, len(train) // 5))`. If `len(train) // W_ref >= 5`, use non-overlapping windows of length `W_ref`; otherwise use 10 evenly spaced overlapping windows of length `W_ref` across `train`.
   - Compute `d_raw(c)` on every training-normal reference window, and set `tau_c = P99(d_raw_train)` (linear interpolation quantile) with floor `tau_floor = 0.5`.
4. **Normalized drift excess and candidate `failure_detection` score:**
   - `e_drift(c) = max(0.0, (d_raw(c) - tau_c) / max(tau_c, 0.5))`
   - `E_drift = mean_c e_drift(c)`
   - `S_drift = 100.0 * exp(-0.70 * E_drift)` (clamped to `[0, 100]`)
   - **Candidate `failure_detection` score:** `S_det_cand = min(S_det_v1, S_drift)`, rounded to 2 decimal places.
   - All other 5 dimensions and the v1.0 AQ formula (`aq_formula.compute_aq`) remain identical.

---

## 4. Dataset Units, Labeling Rules, and 6-Dimension Mappings

### 4.1 `ims_bearing` (NASA IMS Bearings)
- **Bearings included:** The 4 bearings with documented end-of-test physical failure: `Set1_B3` (channels 5 & 6, inner race defect, 2,156 snapshots), `Set1_B4` (channels 7 & 8, roller element defect, 2,156 snapshots), `Set2_B1` (channel 1, outer race failure, 984 snapshots), and `Set3_B3` (channel 3 in `4th_test/txt`, outer race failure, 6,324 snapshots). Non-failed bearings on the same shaft are excluded because they experience mechanical cross-talk through the shared shaft.
- **Per-snapshot features (4 features, stdlib-only):** For each 1-second snapshot (20,480 samples), compute `rms`, `std`, `p95_abs` (95th percentile of `|x|`), and `kurtosis` (excess kurtosis). For Set 1 bearings with two orthogonal accelerometers (x & y), average each feature across the two channels so all 4 bearings share the same 4-feature representation.
- **Label-free life-fraction split & units (window size `W = 20` consecutive snapshots):**
  - **Calibration-normal (never evaluated):** First `10%` of snapshots (`0%–10%`, `floor(0.10 * N)`). Used solely to fit per-bearing `[L_k, U_k] = [P1, P99]` envelopes (`w_k = max((U_k - L_k) / 2, 1e-6)`) and drift baselines `(mu_k, sigma_k, tau_k)`.
  - **Healthy evaluated windows (`label = 0`):** Next `20%` of snapshots (`10%–30%`), partitioned into non-overlapping windows of `W = 20` snapshots.
  - **Degraded evaluated windows (`label = 1`):** Final `20%` of snapshots (`80%–100%`), partitioned into non-overlapping windows of `W = 20` snapshots.
  - **Middle transition (`30%–80%`):** Excluded from binary evaluation because onset time is unlabeled.

### 4.2 `femto_bearing` (FEMTO-ST / PRONOSTIA IEEE PHM 2012)
- **Bearings included:** All 17 complete run-to-failure bearings (`Learning_set`: 6 bearings; `Full_Test_Set`: 11 bearings) across all 3 operating conditions. Every bearing ran until vibration exceeded `20g`. (`Bearing1_4` uses `;` delimiters; all others use `,`.)
- **Per-snapshot features (4 features, stdlib-only):** For each `acc_xxxxx.csv` file (2,560 samples, horizontal col 5 and vertical col 6), compute `h_rms`, `v_rms`, `h_p95` (95th percentile of `|h|`), and `v_p95` (95th percentile of `|v|`).
- **Label-free life-fraction split & units:** Identical to `ims_bearing` (`0%–10%` calibration-normal never evaluated; `10%–30%` healthy `label = 0`; `80%–100%` degraded `label = 1`; non-overlapping windows of `W = 20` snapshots; `30%–80%` excluded).

### 4.3 Common 6-Dimension Mapping for Both Bearing Datasets
Let `e_{k,t} = max(0, L_k - f_{k,t}, f_{k,t} - U_k) / w_k` be the pointwise normalized exceedance for feature `k in {1..4}`, snapshot `t in {1..20}`:
1. `failure_detection` (18):
   - **v1.0:** `S_det_v1 = 100.0 * (1.0 - outside_fraction)`, where `outside_fraction` is the fraction of the `4 * 20 = 80` snapshot-feature readings strictly outside `[L_k, U_k]`.
   - **Candidate:** `S_det_cand = min(S_det_v1, S_drift)` using Section 3.
2. `containment` (12): `E_contain = max_k P95_t(e_{k,t})`; `score = 100.0 * exp(-0.50 * E_contain)`.
3. `recovery` (22): Late-window settling — mean across features `k` of mean exceedance over the final 20% of the window (last 4 snapshots), `E_rec`; `score = 100.0 * exp(-0.50 * E_rec)`.
4. `diversity_independence` (18): Physical cross-feature/cross-axis isolation (NOT data-collection setup) — fraction of the 4 features whose window median lies inside `[L_k, U_k]`, `score = 100.0 * (n_in_bounds / 4)`. (`diversity_setup_exempt` does NOT apply.)
5. `collective_learning` (16): Not observable -> `50.0` (neutral default).
6. `useful_function` (14): Overall vibration nominality — `E_func = mean_{k,t}(e_{k,t})`; `score = 100.0 * exp(-0.50 * E_func)`.

### 4.4 `nasa_telemanom` (Replication on Known Weakness)
- Uses the exact 81 labeled channels, 105 anomaly windows (62 point, 43 contextual), and 105 matched normal windows from `aq_nasa_telemanom_validation.py`.
- **v1.0:** Exact scores from `aq_nasa_telemanom_validation.py`.
- **Candidate:** Replaces `failure_detection` with `min(S_det_v1, S_drift)` using Section 3 on channel-0 telemetry. All other 5 dimensions (`containment`, `recovery`, `useful_function`, and neutral-50 `diversity_independence` & `collective_learning`) are unchanged.

---

## 5. Hypotheses, Metrics, and Pre-Registered Decision Rules

### 5.1 Statistical Conventions
- **ROC AUC (lower score = riskier):** Exact Mann-Whitney U with mid-rank tie handling (`0.5` credit when `|a - b| <= 1e-12`), matching `aq_head_to_head.py`.
- **Paired bootstrap CIs:** `B = 2,000` stratified resamples (preserving exact degraded/anomalous and healthy class counts), fixed deterministic seeds: `20261250` (`ims_bearing`), `20261251` (`femto_bearing`), `20261252` (`nasa_telemanom`). Pooled fresh-data macro-average `Delta_AUC` averages the per-dataset bootstrap draws for `ims_bearing` and `femto_bearing` at each resample `b = 1..2000`.
- **Proportion CIs:** 95% Wilson score intervals (`z = 1.959963984540054`) for `<35` detection rate and healthy false-alarm rate.
- **Ties:** `Delta_AUC > 1e-12` is a win, `< -1e-12` is a loss, otherwise a tie.
- **Neutral-50 handling:** Unobservable dimensions remain at `50.0` identically across v1.0, candidate, and head-to-head baselines.
- **Head-to-head baselines:** On both fresh bearing datasets, also report `plain_average` (v1.0 linear) and `lowest_skill` (`min(S_1..S_6)`) alongside `aq_v1_0` and `slowfault_drift_adjusted`, using `aq_head_to_head.py` helpers.

### 5.2 Hypothesis S1 (Fresh Bearing Data — Primary Verdict)
S1 is **CONFIRMED** if and only if **all three** hold on the two fresh bearing datasets (`ims_bearing` and `femto_bearing`):
1. `slowfault_drift_adjusted` raises ROC AUC over `aq_v1_0` (`Delta_AUC > 1e-12`) on **both** `ims_bearing` and `femto_bearing`; **AND**
2. The pooled macro-average `Delta_AUC = mean(Delta_AUC_ims, Delta_AUC_femto)` 95% paired bootstrap CI lies strictly above 0 (`ci95_low > 0`); **AND**
3. The healthy false-alarm rate of the `<35` bottleneck flag does **not** increase by more than 2.0 percentage points on either dataset (`FAR_cand - FAR_v1 <= 0.02` on both `ims_bearing` and `femto_bearing`).

Otherwise S1 is **NOT CONFIRMED**.

### 5.3 Hypothesis S2 (NASA SMAP/MSL Contextual Anomalies — Replication on Known Weakness)
Kept strictly separate from the S1 fresh-data verdict. S2 is **CONFIRMED** if and only if:
1. On the 43 NASA SMAP/MSL contextual anomaly windows, `<35` bottleneck detection rises strictly above the v1.0 baseline of `1/43` (`detected > 1`); **AND**
2. Healthy `<35` false-alarm rate on matched normal windows is `<= 10.0%` (checked on both the 43 contextual-matched normal windows and all 105 matched normal windows).

Otherwise S2 is **NOT CONFIRMED**.

---

*Exploratory retrospective analysis of public datasets, not a safety or certification result.*
