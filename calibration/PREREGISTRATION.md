# AQ Adjuster v1.1 Candidate (Experimental) — Pre-Registration

**Status:** Pre-registered protocol (locked before writing or running calibration code)  
**Date:** 2026-12-26  
**Author:** Jackson Korakianitis (executed with Grok Bot)  
**Repository:** `jakh-cell/aq-adjuster`  
**Scope:** Exploratory analysis of public datasets, not a safety or certification result.

> **Hard rule:** `aq_formula.py`, the published v1.0 weights `[18, 12, 22, 18, 16, 14]`, the `< 35` bottleneck threshold, the `0.55` penalty slope, and all existing v1.0 validation reports remain unchanged. Everything under this protocol is labeled **v1.1 candidate (experimental)**.

---

## 1. Hypothesis

**Primary hypothesis:** Calibrated dimension weights (an experimental **AQ v1.1 candidate**) achieve higher held-out ROC AUC (lower score = riskier) than the provisional AQ v1.0 weights `[18, 12, 22, 18, 16, 14]` on independent real-world datasets they were **not** tuned on.

**Null / fallback:** If calibrated weights do not meet the pre-registered success criterion in Section 6, v1.1 candidate is **not supported** and v1.0 stays the published formula.

---

## 2. Datasets (4 Independent Binary-Labeled Datasets)

Exactly the 4 independent binary-labeled datasets from `aq_head_to_head.py`, loaded strictly from committed repository files (zero network calls, zero new external data):

| Fold ID | Dataset | Units (Faulty vs Healthy) | Constant (Neutral-50) Dimensions |
| --- | --- | --- | --- |
| `cmu_alfa_uav` | CMU ALFA UAV (drones) | 46 flights (36 fault vs 10 no-fault) | None (all 6 vary) |
| `voraus_ad` | voraus-AD (industrial robot arm) | 1,174 cycles (755 anomalous vs 419 normal) | Failure detection (50), Collective learning (50) |
| `nasa_smap_msl` | NASA SMAP/MSL (spacecraft telemetry) | 210 windows (105 anomaly vs 105 matched normal) | Diversity & independence (50), Collective learning (50) |
| `droid_lab_months` | DROID (robot manipulation lab-months) | 49 lab-months (30 high-failure >=30% vs 19 low-failure <10%) | Failure detection (50) |

**Excluded dataset:** `mad_mast_multiagent` (MAD/MAST) is explicitly excluded because its six dimension scores are derived directly from the MAST failure labels (circular).

---

## 3. Protocol: Leave-One-Dataset-Out (LODO) Cross-Validation

We run 4 folds, one for each dataset $d$ in the table above:

1. **Train:** Fit candidate parameters using **only** the other 3 datasets ($D \setminus \{d\}$).
2. **Test:** Evaluate the fitted parameters on the held-out dataset $d$, which was never used for fitting or tie-breaking.

---

## 4. Fitting Method (Deterministic, Fixed Seeds, Stdlib Only)

All sums use `math.fsum`. All random draws use Python's `random.Random` Mersenne Twister with explicit portable transforms so results are bit-for-bit deterministic across Python 3.10, 3.11, and 3.12.

### 4.1 Primary Candidate: `v1_1_weights_candidate` (weights only; threshold = 35.0, slope = 0.55)

- **Candidate weight pool** (weights on the 6-simplex summing to `100.0`):
  1. **Structured 5-step simplex grid:** all integer compositions of `100` in steps of `20` (each weight in `{0, 20, 40, 60, 80, 100}`, summing to `100`), giving `C(10, 5) = 252` exact corner, edge, and interior points.
  2. **Seeded Dirichlet search:** `5,000` deterministic Dirichlet(1, 1, 1, 1, 1, 1) vectors generated via `-math.log(1.0 - rng.random())` normalized to sum to `100.0`, with fixed seed `20261227`.
  3. **Reference anchors:** the v1.0 weights `[18, 12, 22, 18, 16, 14]` and equal weights `[100/6] * 6`.
  - Total fixed pool per fold: `5,254` candidate weight vectors.
- **Training objective:** Maximize the unweighted mean ROC AUC (`roc_auc_lower_riskier`) of Adjusted AQ across the 3 training datasets, weighting each training dataset equally (`1/3` each) regardless of unit count so large datasets (`voraus_ad`, n = 1,174) do not overwhelm smaller ones (`cmu_alfa_uav`, n = 46).
- **Tie-breaking:** If two candidates have mean training AUC within `1e-12`, prefer the one with smaller L2 distance to equal weights `[100/6] * 6` (regularization toward simplicity), then earlier index in the fixed candidate list.

### 4.2 Secondary Sensitivity Candidate: `v1_1_joint_candidate` (weights + threshold + slope)

- Take the top `50` weight vectors by training mean AUC from Section 4.1 (plus the v1.0 weights and equal weights, deduplicated), and run a full grid search over:
  - Bottleneck threshold $\tau \in \{25, 30, 35, 40, 45\}$
  - Bottleneck slope $\alpha \in \{0.3, 0.55, 0.8\}$
- Maximize the same equal-dataset-weighted mean training ROC AUC across the 3 training datasets, breaking ties by smaller L2 distance to equal weights, then proximity to v1.0 `(35.0, 0.55)`, then earlier index.
- Reported separately as a sensitivity check; the primary verdict is governed by `v1_1_weights_candidate`.

---

## 5. Neutral-50 Handling

Three of the four datasets hold unobservable dimensions at a constant neutral value of `50.0` (see Section 2 table).

- In a purely linear score, a constant-50 dimension adds a constant `0.5 * w_i` to every unit in that dataset and carries **zero rank information**.
- In Adjusted AQ, a constant-50 dimension never falls below `35` (so it never triggers the bottleneck penalty), **but** assigning weight $w_i$ to a constant-50 dimension shrinks the total weight on the varying dimensions (since $\sum w_i = 100$), which alters the relative scale between the linear score and the fixed-slope bottleneck penalty `(tau - min_dim) * alpha`.
- **Consequence for LODO:** Collective learning is constant-50 in 2 of 4 datasets (`voraus_ad`, `nasa_smap_msl`), and Failure detection is constant-50 in 2 of 4 datasets (`voraus_ad`, `droid_lab_months`). When `cmu_alfa_uav` is held out, each of those two dimensions varies in only 1 training dataset. We do **not** drop or impute neutral-50 dimensions; we fit directly on the committed 6-dimension scores so the test reflects real-world AQ deployment when some dimensions are unobservable.

---

## 6. Primary Metric and Pre-Registered Success Criterion

- **Primary metric:** Held-out ROC AUC difference on each fold $d$:
  $$\Delta\text{AUC}_d = \text{AUC}_d(\text{v1.1 candidate}) - \text{AUC}_d(\text{v1.0})$$
  and the unweighted 4-fold mean:
  $$\overline{\Delta\text{AUC}} = \frac{1}{4} \sum_{d=1}^{4} \Delta\text{AUC}_d$$
- **Uncertainty:** Paired stratified bootstrap with `2,000` resamples per dataset (fixed seeds `20261228 + fold_index`, `fold_index in {1, 2, 3, 4}`), reusing the stratified resampling scheme from `aq_head_to_head.py`. The 95% confidence interval for each fold's $\Delta\text{AUC}_d$ is the `[2.5%, 97.5%]` percentile interval across the `2,000` replicates. The 95% CI for the 4-fold mean $\overline{\Delta\text{AUC}}$ is the `[2.5%, 97.5%]` percentile interval of the per-replicate mean $\frac{1}{4}\sum_{d=1}^{4} \Delta\text{AUC}_{d}^{(b)}$ for $b = 1, \dots, 2000$.
- **Win definition:** A fold is a win if $\Delta\text{AUC}_d > 10^{-12}$, a tie if $|\Delta\text{AUC}_d| \le 10^{-12}$, and a loss if $\Delta\text{AUC}_d < -10^{-12}$.
- **Pre-registered verdict rule (primary `v1_1_weights_candidate`):**
  - **`"v1.1 candidate supported"`** **ONLY IF** BOTH conditions hold:
    1. `v1_1_weights_candidate` wins on **at least 3 of 4** held-out datasets ($\Delta\text{AUC}_d > 10^{-12}$), **AND**
    2. The 4-fold mean $\overline{\Delta\text{AUC}} > 0$ **and** its 95% paired bootstrap CI strictly excludes `0` (`ci95_low > 0`).
  - Otherwise: **`"not supported; keep v1.0"`**.

---

## 7. Secondary Checks

1. **Equal-weight baseline comparison:** Apply the exact same paired bootstrap comparison to `equal_weight_adjusted` (`[100/6] * 6`, threshold `35.0`, slope `0.55`) vs `v1.0` and vs `v1_1_weights_candidate`, and also report `plain_average` (v1.0 linear) and `equal_weight_average`.
2. **False-alarm rate of the `<35` bottleneck flag on healthy units:** Report the trigger rate (with 95% Wilson CI) on healthy units and faulty units for each dataset under v1.0 (`<35`). Note that for `v1_1_weights_candidate`, the `<35` flag depends only on `min(dims) < 35` and is therefore identical to v1.0; for `v1_1_joint_candidate`, report the trigger rate under each fold's fitted threshold $\tau^*$.
3. **Weight stability across folds:** Report the fitted 6-weight vector for every fold, per-dimension mean/min/max/stdev across the 4 folds, and mean pairwise L1 distance and cosine similarity between fold weight vectors.
4. **Separate Pre-Declared Experiment — DROID Diversity Safeguard Rule (`diversity_setup_exempt`):**
   - *Context:* In `aq_head_to_head.py`, AQ v1.0 lost to plain average on `droid_lab_months` (AUC `0.7228` vs `0.8421`) because DROID's `diversity_independence` measures human collector/day spread (data-collection setup) rather than robot fault behaviour, triggering the `<35` safeguard on low-failure single-collector months.
   - *Rule:* Keep `diversity_independence` in the linear weighted sum (so single-collector concentration still lowers Linear AQ), but **exclude `diversity_independence` from triggering the `<35` bottleneck safeguard** when it reflects data-collection setup rather than system behaviour (`min_dim` is taken over the other 5 dimensions).
   - *Evaluation:* Compare `v1_0_diversity_setup_exempt` against standard `aq_v1_0` on:
     - DROID binary lab-months (49 units): ROC AUC, paired $\Delta\text{AUC}$ with 2,000-resample bootstrap 95% CI, healthy false-alarm rate (19 low-failure months), and faulty detection rate (30 high-failure months).
     - DROID continuous Spearman $\rho$ vs `failure_rate_pct` across all 76 lab-months and across all 13 labs (with 2,000-resample bootstrap 95% CIs).
   - *Isolation:* Reported strictly as a separate experiment, never mixed into the 4-fold LODO primary verdict.
