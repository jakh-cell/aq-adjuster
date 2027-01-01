# Pre-Registration: AQ Adjuster v1.1 Candidate (Diversity-Setup Exemption) — Third Fresh Confirmation on Solar PV Plant Fault Dataset

**Status:** Locked BEFORE computing any signal statistics, AQ scores, or inspecting any label-score relationships on the confirmation dataset.  
**Date:** January 1, 2027  
**Owner:** Jackson Korakianitis  
**Repository:** `https://github.com/jakh-cell/aq-adjuster`  
**Published baseline:** AQ Adjuster v1.0 in `aq_formula.py` (weights `[18, 12, 22, 18, 16, 14]`, safeguard threshold `35.0`, slope `0.55`). `aq_formula.py` is NOT modified and v1.0 remains the published default.  
**Candidate under test:** AQ Adjuster v1.1 candidate (`aq_formula_v11.py`) — identical v1.0 weights, threshold, and slope, adding the `diversity_setup_exempt` rule for setup-driven Diversity & independence.

---

## 1. Purpose and Prior Evidence

- **Exploratory discovery (DROID, 49 binary lab-months, `examples/calibration_lodo.json`):** Exempting setup-driven Diversity (collector count) lowered healthy false alarms from `47.37%` (9/19) to `5.26%` (1/19) and raised ROC AUC from `0.7228` to `0.8474` (`+0.1246`, 95% CI `[+0.0491, +0.2229]`).
- **First pre-registered fresh confirmation (NASA C-MAPSS turbofan simulation, 707 engines, `calibration/PREREGISTRATION_FRESH.md` commit `317bee3`):** Lowered healthy false alarms from `28.65%` (157/548) to `0.55%` (3/548) (`-28.10 pp`, non-overlapping 95% Wilson CIs) and raised ROC AUC from `0.7603` to `0.8110` (`+0.0507`, 95% CI `[+0.0340, +0.0687]`).
- **Second pre-registered fresh confirmation (CWRU induction-motor bearings, 562 windows, `calibration/PREREGISTRATION_V11.md` commit `ab8a7de`):** Lowered healthy false alarms from `100.00%` (70/70) to `0.00%` (0/70) (`-100.00 pp`, non-overlapping 95% Wilson CIs) while preserving ROC AUC `1.0000` (`Delta_AUC = 0.0000`, 95% CI `[0.0000, 0.0000]`).
- **This pre-registration (Round 4, Test 1)** tests the exact same rule on a **third fresh, never-before-used physical domain** — a real grid-tie **solar photovoltaic (PV) plant** — exercising a different `VALID_SETUP_CATEGORIES` category (`environment_or_site_count`).

---

## 2. Dataset Selection and Pinned Source

### 2.1 Selected Dataset: Photovoltaic (PV) Plant Online Fault Detection Dataset (Lazzaretti et al., *Sensors* 2020)
- **Domain:** Real physical renewable-energy / power-electronics hardware — a 5 kW grid-tie photovoltaic plant (2 parallel strings × 8 C6SU-330P PV modules each, connected to an NHS Solar 5K-GDM1 inverter), recorded over 16 days of normal and faulted operation.
- **Repository & Pin:** `https://github.com/clayton-h-costa/pv_fault_dataset` pinned at commit `e9ed8ad8072dcb3ffc643b0f3604219798708551`.
- **Archive URL:** `https://github.com/clayton-h-costa/pv_fault_dataset/archive/e9ed8ad8072dcb3ffc643b0f3604219798708551.tar.gz`
- **Pinned file sizes & SHA-256 hashes:**
  - Tarball `pv_fault_e9ed8ad8.tar.gz`: `27,957,978` bytes, SHA-256 `7acdb6435d8e992aa61249f7bd2d3dde32fad5110e0d82c912029d933862b6ff`
  - `dataset_amb.mat`: `9,933,741` bytes, SHA-256 `e4619812a5b6c1331332248f052cb09938f9a43ccac8bcc512796c6e906da7e0` (variables `irr`, `pvt`, `f_nv`, length `1,373,798`)
  - `dataset_elec.mat`: `18,143,444` bytes, SHA-256 `c04ed3fcc0e338703e87d387b1ce6ef51da1848e77b4d491e62afe08934ce494` (variables `vdc1`, `vdc2`, `idc1`, `idc2`, length `1,373,798`)
- **Ground-truth fault labels (`f_nv`):**
  - `0`: Normal operation (1,162,931 samples)
  - `1`: Short-Circuit between 2 modules of a string (5,999 samples)
  - `2`: Degradation — added series resistance between 2 modules (10,371 samples)
  - `3`: Open Circuit — one string disconnected from inverter (6,024 samples)
  - `4`: Shadowing on one or more modules (188,473 samples)
- **License & Citation:** Apache-2.0 License. Lazzaretti, A. E., da Costa, C. H., Rodrigues, M. P., Yamada, G. D., Lexinoski, G., Moritz, G. L., Oroski, E., de Góes, R. E., Linhares, R. R., Stadzisz, P. C., Omori, J. S., & dos Santos, R. B. (2020). "A Monitoring System for Online Fault Detection and Classification in Photovoltaic Plants," *Sensors*, 20(17), 4688. DOI: `10.3390/s20174688`.

### 2.2 Candidate Datasets Checked and Rejected
- **CARE-to-Compare Wind Turbine SCADA (Zenodo 14857470):** Zenodo returned HTTP 403 Forbidden from this network.
- **LBNL FDD HVAC Datasets (Figshare 22338256 / OpenEI 5763):** Figshare API returned blocked/empty response; OpenEI submission page had no direct static archive download links; GitHub repo `IlyaT-03/LBNL_FDD` contained only model training logs rather than raw LBNL CSVs.
- **UCI Condition Monitoring of Hydraulic Systems (#447):** Downloaded cleanly (74 MB), but only 21 of 2,205 cycles are all-4-subsystem optimal healthy (10 stable), leaving too few held-out healthy units for tight Wilson CIs.
- **Paderborn University Bearing Dataset & ToyADMOS:** Previously confirmed unavailable / oversized (HTTP 503/403; ToyADMOS splits 6.8–8.5 GB each).

---

## 3. Zero-Leakage Reference Split and Evaluation Units

- The `1,373,798`-sample time series is split at its exact midpoint `half = 1,373,798 // 2 = 686,899`.
- Both halves are partitioned into non-overlapping `W = 300`-sample windows (~5 minutes at ~1 Hz). Windows with mixed `f_nv` labels are excluded so every window has an unambiguous ground-truth class.
- **Calibration-normal reference envelope (first half `[0 : 686,899]`, never evaluated):**
  - Strictly all `1,862` pure-normal (`f_nv == 0`) windows in the first half (`558,600` samples).
  - For each sample `t`, define 4 physical plant residuals (where `p1 = vdc1 * idc1`, `p2 = vdc2 * idc2`):
    1. `v_diff = |vdc1 - vdc2|` (string-to-string DC voltage imbalance)
    2. `i_diff = |idc1 - idc2|` (string-to-string DC current imbalance)
    3. `p_asym = |p1 - p2| / max(|p1| + |p2|, 1.0)` (relative string power asymmetry)
    4. `yield_ratio = (p1 + p2) / max(irr, 10.0)` (total DC power per unit irradiance)
  - On the calibration-normal samples only, compute the `[P1, P99]` normal envelope `[L_k, U_k]` and half-width `w_k = max((U_k - L_k) / 2.0, 1e-6)` for each channel `k in {v_diff, i_diff, p_asym, yield_ratio}`.
- **Held-out evaluation units (second half `[686,899 : 1,373,798]`, strictly never used for calibration):**
  - **Healthy units (`label = 0`):** All `1,860` pure-normal (`f_nv == 0`) non-overlapping 300-sample windows.
  - **Faulty units (`label = 1`):** All `257` pure-fault non-overlapping 300-sample windows across all 4 fault classes: Short-Circuit (`f_nv = 1`: 9), Degradation (`f_nv = 2`: 23), Open Circuit (`f_nv = 3`: 10), Shadowing (`f_nv = 4`: 215).
  - **Total evaluation units:** **2,117 units** (1,860 healthy, 257 faulty).

---

## 4. Locked Mapping to the 6 AQ Dimensions

For each 300-sample evaluation window `w`, let `e_{k,t} = max(0.0, L_k - x_{k,t}, x_{k,t} - U_k) / w_k` be the normalized exceedance beyond the first-half normal `[P1, P99]` envelope:

1. **`failure_detection` (weight 18):** `50.0` — *Not observable* (passive plant electrical and irradiance recordings have no onboard fault detector or alarm output).
2. **`containment` (weight 12):** Electrical string-balance containment across the 3 imbalance channels `k in {v_diff, i_diff, p_asym}`.
   - `E_contain = max_{k} P95_{t in w}(e_{k,t})`
   - `containment = 100.0 * exp(-0.50 * E_contain)`, clamped to `[0.0, 100.0]`.
3. **`recovery` (weight 22):** Late-window electrical settling over the final 20% of the window (last 60 of 300 samples) across `k in {v_diff, i_diff, p_asym}`.
   - `E_rec = mean_{k} mean_{t in last 60}(e_{k,t})`
   - `recovery = 100.0 * exp(-0.50 * E_rec)`, clamped to `[0.0, 100.0]`.
4. **`diversity_independence` (weight 18) — SETUP-DRIVEN:**
   - All windows are collected at a single physical 5 kW grid-tie PV plant site (`n_sites = 1` out of a 4-site fleet benchmark reference), so site diversity is `100.0 * (1 - 1) / (4 - 1) = 0.0`.
   - **Pre-scoring setup-driven declaration:**
     - `diversity_setup_exempt = True`
     - `diversity_setup_category = "environment_or_site_count"`
     - `diversity_setup_reason = "All PV plant windows are recorded at a single fixed 5 kW grid-tie solar installation (1 physical site); Diversity=0 reflects the single-site data-collection setup rather than PV fault behaviour."`
     - `declared_by = "AQ Adjuster benchmark designer (pre-registered in calibration/PREREGISTRATION_ROUND4_V11.md)"`
5. **`collective_learning` (weight 16):** `50.0` — *Not observable* (passive plant telemetry has no adaptive controller or fleet learning loop).
6. **`useful_function` (weight 14):** Irradiance-normalized power generation efficiency (`yield_ratio`).
   - `E_func = mean_{t in w}(e_{yield_ratio, t})`
   - `useful_function = 100.0 * exp(-0.50 * E_func)`, clamped to `[0.0, 100.0]`.

---

## 5. Pre-Registered Hypothesis and Decision Criteria

- **Comparison:** `v1_1_diversity_setup_exempt` (v1.0 weights `[18, 12, 22, 18, 16, 14]`, threshold `35.0`, slope `0.55`; `diversity_independence` kept in Linear AQ, excluded from triggering `<35`) vs standard `aq_v1_0` on all 2,117 held-out PV Plant windows.
- **Not-testable guard:** If standard `aq_v1_0` never triggers the `<35` safeguard on healthy units (`healthy_fa_k == 0`), the verdict is **`NOT_TESTABLE`**.
- **Decision rule:** The v1.1 `diversity_setup_exempt` rule is **`CONFIRMED`** on PV Plant if and only if:
  1. `v1_1_diversity_setup_exempt` lowers the healthy `<35` false-alarm rate relative to standard `aq_v1_0` with **either** non-overlapping 95% Wilson CIs **or** a `>= 10.0` percentage-point drop, **AND**
  2. It does not significantly lower ROC AUC: paired bootstrap (2,000 stratified resamples, seed `20270101`) `Delta_AUC = AUC(v1_1_exempt) - AUC(v1_0)` has `ci95_low >= -0.02`.
- Otherwise the verdict is **`NOT_CONFIRMED`**.
- **Head-to-head baselines:** Also report ROC AUC (with 2,000-resample bootstrap 95% CIs using `aq_head_to_head.py`) for `aq_v1_0`, `v1_1_diversity_setup_exempt`, `plain_average` (v1.0 Linear AQ), and `lowest_skill` (`min(S_1..S_6)` and `min(other 5)`), plus per-fault-class breakdowns (Short-Circuit, Degradation, Open Circuit, Shadowing).

---

*Exploratory retrospective mapping of public data, not a safety or certification result.*
