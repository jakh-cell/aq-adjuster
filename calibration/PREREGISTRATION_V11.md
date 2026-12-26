# Pre-Registration: AQ Adjuster v1.1 Candidate (Diversity-Setup Exemption) Confirmation on a Second Fresh Dataset

**Status:** Locked BEFORE computing any signal statistics, AQ scores, or inspecting any label-score relationships on the confirmation dataset.  
**Date:** December 26, 2026  
**Owner:** Jackson Korakianitis  
**Repository:** `https://github.com/jakh-cell/aq-adjuster`  
**Published baseline:** AQ Adjuster v1.0 in `aq_formula.py` (weights `[18, 12, 22, 18, 16, 14]`, safeguard threshold `35.0`, slope `0.55`). `aq_formula.py` is NOT modified and v1.0 remains the published default.  
**Candidate under test:** AQ Adjuster v1.1 candidate (`aq_formula_v11.py`) — identical v1.0 weights, threshold, and slope, adding the `diversity_setup_exempt` rule for setup-driven Diversity & independence.

---

## 1. Purpose and Prior Evidence

- **Exploratory discovery (DROID, 49 binary lab-months, `examples/calibration_lodo.json`):** Exempting setup-driven Diversity (collector count) from triggering the `<35` bottleneck safeguard lowered healthy false alarms from `47.37%` (9/19) to `5.26%` (1/19) and raised ROC AUC from `0.7228` to `0.8474` (`+0.1246`, 95% CI `[+0.0491, +0.2229]`).
- **First pre-registered fresh confirmation (NASA C-MAPSS, 707 test engines, `calibration/PREREGISTRATION_FRESH.md` commit `317bee3`, `examples/confirm_fresh.json`):** Exempting setup-driven Diversity (test-cell operating regime count) lowered healthy false alarms from `28.65%` (157/548) to `0.55%` (3/548) (`-28.10 pp`, non-overlapping 95% Wilson CIs) and raised ROC AUC from `0.7603` to `0.8110` (`+0.0507`, 95% CI `[+0.0340, +0.0687]`).
- **This pre-registration** tests the exact same rule on a **second fresh, never-before-used physical hardware dataset** before recommending whether Jackson should make v1.1 official.

---

## 2. Dataset Selection and Pinned Source

### 2.1 Selected Dataset: Case Western Reserve University (CWRU) Bearing Dataset (48 kHz Drive-End Subset)
- **Domain:** Real physical rotating-machinery hardware (2-hp Reliance Electric induction motor test rig with Drive-End and Fan-End accelerometers).
- **Distribution & Pin:** `https://github.com/srigas/CWRU_Bearing_NumPy` (cleaned NumPy `.npz` distribution of the official CWRU Bearing Data Center recordings), pinned at commit `b1179d28761048530daa4f04a5c1659eff529499` (2025-02-04).
- **Subset used:** All 4 Normal baseline recordings (`*_Normal.npz`) and all 52 Drive-End 48 kHz fault recordings (`*_DE48.npz`) across all 4 motor loads (`0 hp / 1797 RPM`, `1 hp / 1772 RPM`, `2 hp / 1750 RPM`, `3 hp / 1730 RPM`), covering 3 fault types (Inner Race, Ball, Outer Race at 3/6/12 o'clock) and 3 fault diameters (`0.007"`, `0.014"`, `0.021"`).
- **Pinned file counts & hashes:** 56 `.npz` files, `369,873,360` bytes total (352.7 MiB), combined manifest SHA-256 `8225def1363f4ad2c5ffd5d2b1572a41d82302403404dc56074026ffeca95670`. Every file contains both `DE` and `FE` float64 (`<f8`) time-series at 48 kHz. Individual file SHA-256 hashes are recorded in the derived table and report JSON.
- **Excluded subsets:** 12 kHz Drive-End (`*_DE12.npz`, 60 files) and 12 kHz Fan-End (`*_FE.npz`, 45 files) are excluded so that sampling rate (48 kHz) and sensor channel availability (`DE` + `FE`) are identical across all healthy and faulty units.
- **License & Citation:** Public academic benchmark from Case Western Reserve University Bearing Data Center (Smith, W. A., & Randall, R. B., 2015, "Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study," *Mechanical Systems and Signal Processing*, 64-65, 100-131); cleaned NumPy package by S. Rigas et al. (`srigas/CWRU_Bearing_NumPy`).

### 2.2 Candidate Datasets Checked and Rejected
- **Paderborn University (PU) Bearing Dataset:** Official Paderborn server (`groups.uni-paderborn.de`) returned HTTP 503 Service Unavailable; Zenodo mirror (record 18709828, 140.6 MB) returned HTTP 403 Forbidden from this network.
- **ToyADMOS (Zenodo 3351307):** Individual 7z splits are 6.8–8.5 GB each (far above the ~3 GB cap), non-commercial license, and Zenodo file downloads returned HTTP 403 Forbidden.
- **Tennessee Eastman Process (TEP):** Harvard Dataverse (Rieth et al. 2017) returned HTTP 403 Forbidden; alternative GitHub single-mode continuous simulation (`anasouzac/new_tep_datasets`) is a single-mode chemical simulation rather than multi-load physical hardware.

---

## 3. Zero-Leakage Reference Split and Evaluation Units

- Every one of the 56 recordings is split at its exact midpoint `half = len(DE) // 2`.
- **Per-load healthy reference envelope (never scored):** For each of the 4 motor loads (`1730, 1750, 1772, 1797 RPM`), the **first half** `[0 : half]` of that load's `*_Normal.npz` recording is segmented into non-overlapping `12,000`-sample (`0.25 s` at 48 kHz, ~7.3 shaft revolutions) baseline windows, each subdivided into 10 contiguous `1,200`-sample (`25 ms`) sub-frames. From these baseline windows only, we compute per-load reference statistics:
  - `mu_de_rms`, `sd_de_rms`: mean and sample std of 1,200-sample DE sub-frame RMS across all baseline sub-frames;
  - `mu_fe_rms`, `sd_fe_rms`: mean and sample std of 1,200-sample FE sub-frame RMS across all baseline sub-frames;
  - `mu_de_peak`: mean of 12,000-sample window peak `max(|DE|)` across all baseline windows.
- **Evaluation units (strictly held-out second half `[half : len(DE)]`):**
  - **Healthy units (`label = 0`):** All complete non-overlapping `12,000`-sample windows in the second half of the 4 Normal files -> **70 healthy units** (20 at 1730 RPM, 20 at 1750 RPM, 20 at 1772 RPM, 10 at 1797 RPM).
  - **Faulty units (`label = 1`):** The first `min(n_complete_windows, 10)` non-overlapping `12,000`-sample windows in the second half of each of the 52 DE48 fault files -> **492 faulty units**.
  - **Total evaluation units:** **562 units** (70 healthy, 492 faulty).

---

## 4. Locked Mapping to the 6 AQ Dimensions

For each 12,000-sample evaluation window `w` (with 10 contiguous 1,200-sample sub-frames `k = 1..10`), using ONLY the matching motor load's reference statistics:

1. **`failure_detection` (weight 18):** `50.0` — *Not observable* (passive accelerometer recordings have no onboard fault detector or alarm output).
2. **`containment` (weight 12):** Vibration amplitude containment within the per-load healthy envelope.
   - Let `z_de = max(0.0, (rms_de(w) - mu_de_rms) / max(sd_de_rms, 1e-9))` and `z_fe = max(0.0, (rms_fe(w) - mu_fe_rms) / max(sd_fe_rms, 1e-9))`.
   - Combined excursion `z = 0.7 * z_de + 0.3 * z_fe`.
   - `containment = 100.0 * exp(-max(0.0, z - 2.0) / 8.0)`, clamped to `[0.0, 100.0]`.
3. **`recovery` (weight 22):** Ability to remain or settle back inside the healthy envelope across the 10 sub-frames.
   - Sub-frame `k` is elevated if `rms_de(k) > mu_de_rms + 3.0 * sd_de_rms` OR `rms_fe(k) > mu_fe_rms + 3.0 * sd_fe_rms`.
   - Let `f_elev` be the fraction of elevated sub-frames in `w`.
   - `recovery = 100.0 * (1.0 - f_elev)`, clamped to `[0.0, 100.0]`.
4. **`diversity_independence` (weight 18) — SETUP-DRIVEN:**
   - Each recording is collected at `n_loads = 1` fixed dynamometer load out of the 4 test-rig load conditions (`0, 1, 2, 3 hp`).
   - Operating-condition diversity: `100.0 * (n_loads - 1) / (4 - 1) = 0.0`.
   - **Pre-scoring setup-driven declaration:**
     - `diversity_setup_exempt = True`
     - `diversity_setup_category = "operating_condition_count"`
     - `diversity_setup_reason = "Each CWRU bearing recording is collected at a single fixed dynamometer load (1 of 4 test-rig loads: 0-3 hp); Diversity=0 reflects the test-rig protocol rather than bearing fault behaviour."`
     - `declared_by = "AQ Adjuster benchmark designer (pre-registered in calibration/PREREGISTRATION_V11.md)"`
5. **`collective_learning` (weight 16):** `50.0` — *Not observable* (passive vibration recordings have no adaptive controller or multi-run learning loop).
6. **`useful_function` (weight 14):** Smooth, impulse-free mechanical operation (absence of bearing impact spikes).
   - Let `p_ratio = max(|DE(w)|) / max(mu_de_peak, 1e-9)`.
   - `useful_function = 100.0 * exp(-max(0.0, p_ratio - 1.5) / 2.5)`, clamped to `[0.0, 100.0]`.

---

## 5. Pre-Registered Hypothesis and Decision Criteria

Matches the exact criteria style of H2 in `calibration/PREREGISTRATION_FRESH.md`:

- **Comparison:** `v1_1_diversity_setup_exempt` (v1.0 weights `[18, 12, 22, 18, 16, 14]`, threshold `35.0`, slope `0.55`; `diversity_independence` kept in Linear AQ, excluded from triggering `<35`) vs standard `aq_v1_0` on all 562 CWRU evaluation units.
- **Not-testable guard:** If standard `aq_v1_0` never triggers the `<35` safeguard on healthy units (`healthy_fa_k == 0`), the verdict is **`NOT_TESTABLE`**.
- **Decision rule:** The v1.1 `diversity_setup_exempt` rule is **`CONFIRMED`** on CWRU if and only if:
  1. `v1_1_diversity_setup_exempt` lowers the healthy `<35` false-alarm rate by at least `5.0` percentage points relative to standard `aq_v1_0` AND their 95% Wilson CIs do not overlap, **AND**
  2. It does not significantly lower ROC AUC: paired bootstrap (2,000 resamples, seed `20261226`) `Delta_AUC = AUC(v1_1_exempt) - AUC(v1_0)` has `ci95_low >= -0.02`.
- Otherwise the verdict is **`NOT_CONFIRMED`**.
- **Head-to-head baselines:** Also report ROC AUC (with 2,000-resample bootstrap 95% CIs using `aq_head_to_head.py`) for `aq_v1_0`, `v1_1_diversity_setup_exempt`, `plain_average` (v1.0 Linear AQ), and `lowest_skill` (`min(S_1..S_6)` and `min(other 5)`), plus per-fault-type and per-load breakdowns.

---

*Exploratory retrospective mapping of public data, not a safety or certification result.*
