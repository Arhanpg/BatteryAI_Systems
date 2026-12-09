# Final Statistical & Reproducibility Audit (Phases 0–6 Consolidated)

**Programme:** BatteryAI Systems — IEEE TTE Offline Research Strengthening Programme  
**Protocol ID:** `TTE_OFFLINE_STRENGTHENING_V1_2026_12_08` (hash verified against [`configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json))  
**Audit Date:** 2026-12-09  
**Audit Status:** **PASS** (100% fold completion, zero outer-test leakage, cell-level bootstrap + Holm–Bonferroni strictly enforced, all exclusions and negative results reconciled)

---

## 1. Sample Sizes, Cohorts, Thresholds & Exclusions (Unpooled)

Every cohort is evaluated strictly independently (`XJTU_NCM` at $h_{\mathrm{crit}} = 0.85$ is never pooled with $0.80$ cohorts). Counts are reconciled from [`outputs_v2/tte_experiments/phase_1_data_audit/data_manifest.json`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_1_data_audit/data_manifest.json), [`outputs_v2/tte_experiments/phase_2_estimator_policy/FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv), and [`outputs_v2/tte_experiments/phase_5_wltp_pack/WLTP_PACK_FEATURES.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_5_wltp_pack/WLTP_PACK_FEATURES.csv).

| Cohort / System | Chemistry / Format | Raw Units | Excluded Units (Explicit Reason) | Retained Units | Decision Epochs | Critical Threshold ($h_{\mathrm{crit}}$) | Outer Folds (Cell-Disjoint) | Incomplete / Failed Folds |
|---|---|---|---|---|---|---|---|---|
| `JU325_JOULE_RPT` | NMC/Gr 18650 (Stanford) | 232 | 52 (`<8` valid `RPT0.2C` checkpoints; 18 jump spikes `>0.04` quarantined) | **180 cells** | 9,306 | `0.80` | 5 | 0 / 5 |
| `MIT_CHARGE_QUICK` | LFP/Gr A123 APR18650M1A | 141 | 0 cells excluded (13 single-cycle spikes `>1.08` SOH & 5,976 `IR==0` records masked) | **141 cells** | 8,052 | `0.80` | 5 | 0 / 5 |
| `NASA_PCOE` | 18650 Li-ion (4/24/43°C) | 34 | 11 (mixed-rate/temp/short cells; 829 aborted `<=0.10 Ah` discharges dropped) | **23 cells** | 1,965 | `0.80` | 5 | 0 / 5 |
| `XJTU_NCM` | 18650 LiNiCoMnO₂ (6 batches) | 55 | 0 cells excluded (Batch-3 rate bridge fit strictly inside train folds) | **55 cells** | 3,618 | **`0.85`** | 5 | 0 / 5 |
| `CALCE_LCO` | LCO Prismatic (`CS2`, `CX2`) | 23 | 5 (`CS2_3`, `CS2_9`, `CX2_3`, `CX2_8` corruption/rate-sweep; `CX2_32` `<10` checks) | **18 cells** | 1,185 | `0.80` | 5 | 0 / 5 |
| **Cell-Benchmark Subtotal** | **Unpooled per cohort** | **485** | **68 excluded cells** | **417 cells** | **24,126** | **Sep. 0.80 & 0.85** | **25 fold fits** | **0** |
| **External Pack (`DATA2395`)** | 3P12S NCR18650B (`1` test-bench pack) | 410 cycles (1,824 semicycles) | 70 incomplete capacity-check events; `P3S11` thermistor (`~650°C`) masked; Cycles `1–124` warm-up excluded from replay | **1 pack** (3 branches, 36 voltage channels) | 410 cycles (`69` valid checks, `57` post-warmup replay) | `0.90` branch (`>=0.04` imbal.) | N/A (1 pack retrospective replay) | N/A |

---

## 2. Primary Matrix Completeness & Missing-Data Verification

- **Phase 2 Primary Matrix (`FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv`):** Exactly **`8,340` cell-level rows** (`417` cells × `4` estimators × `5` primary policies), zero duplicate keys, zero NaN/Inf values in any metric column, **`0`** incomplete outer folds across all `25` `(cohort × fold)` runs.
- **Passive Estimator Audit (`ESTIMATOR_PREDICTION_SUMMARY.csv`):** Exactly **`1,668` cell-level rows** (`417` cells × `4` estimators).
- **Random Comparator Seed Schedule (`RANDOM_BASELINE_SEED_LEVEL.csv`):** Exactly **`50,040` seed-level cell evaluations** = `417` cells × `4` estimators × **`30` independent seeds**, with action probabilities $(\hat{p}_{\mathrm{full}}, \hat{p}_{\mathrm{quick}}, \hat{p}_{\mathrm{res}}, \hat{p}_{\mathrm{defer}})$ learned strictly on inner validation folds inside each outer training fold (zero outer-test inspection).
- **Phase 3 Cost & Pareto (`COST_SENSITIVITY_RESULTS.csv`):** **`976` scenario-aggregate rows** across 13 re-tuned cost configurations (`c_FS in {4,8,12,20,30}`, `m_test in {0.5,1,2}`, `quick_mult in {0.25,2.50}`, plus full `3x3` grid) with policies re-selected via inner training validation per scenario.
- **Phase 4 Calibration & Ablations:** **`93,168`** out-of-fold risk points analyzed in `RISK_CALIBRATION_RESULTS.csv` (`20` cohort × estimator aggregates) and **`36` controlled ablation rows** across A–G / F1–F2 (`3,716` cell-level ablation rows) with 3,000-resample paired cell bootstrap CIs.
- **Phase 6 Stress Tests & Transfer:** **`190` stress-test rows** (`GENERALIZATION_RESULTS.csv`), **`40` cross-cohort zero-shot rows** (`CROSS_COHORT_TRANSFER_RESULTS.csv`), and **`4` CPU-host SIL timing benchmarks** (`COMPUTATIONAL_BENCHMARK_RESULTS.csv`).

---

## 3. Inferential Statistics Methodology & Summary Outcomes (`PAIRED_STATISTICAL_TESTS.csv`, 80 rows)

- **Primary Sampling Unit:** **Individual battery cell** (`N = 180, 141, 23, 55, 18` per cohort; never correlated decision epochs).
- **Confidence Intervals:** Paired cell-level **3,000-resample bootstrap** (fixed deterministic PRNG) for cost difference $\Delta C = C_{\mathrm{MKR}} - C_{\mathrm{comp}}$, false-safe difference $\Delta\mathrm{FS}$, and effort difference $\Delta\mathrm{Effort}$ (hours).
- **Hypothesis Testing & Multiple Comparisons:** Two-sided paired Wilcoxon signed-rank test at cell level, adjusted with **Holm–Bonferroni** across the 4 comparators per `(cohort, estimator)` family (`alpha = 0.05`).

Across all **20 `(cohort × estimator)` cells** (`5` cohorts × `4` estimators) in `PAIRED_STATISTICAL_TESTS.csv`:

| Comparator vs `MK-RCS` | `MK-RCS` Lower Cost Count (`/20`) | Holm-Significant Win (`p_holm < 0.05`) | Holm-Significant Loss (`p_holm < 0.05`) | Where Significant Losses Occurred |
|---|---|---|---|---|
| `random_train_calibrated` (30 seeds) | **20 / 20** | **17 / 20** | **0 / 20** | None (only non-sig wins on tiny `CALCE` GPR/Kalman/GBDT `N=18`) |
| `fixed_time` | **18 / 20** | **12 / 20** | **2 / 20** | `MIT gbdt_oof_conformal` (`p_holm=3.4e-13`), `NASA gbdt_oof_conformal` (`p_holm=0.0029`) |
| `uncertainty_threshold` | **18 / 20** | **13 / 20** | **2 / 20** | `MIT ec_ssm` (`p_holm=9.0e-4`), `MIT gbdt_oof_conformal` (`p_holm=2.0e-12`) |
| `myopic_1step_voi` | **14 / 20** | **9 / 20** | **3 / 20** | `MIT kalman_drift` (`p_holm=3.8e-17`), `XJTU ec_ssm` (`p_holm=4.4e-7`), `MIT gbdt` (`p_holm=0.0005`) |

---

## 4. Inner-Validation Hyperparameter & Leakage Verification

- Every outer fold (`0..4`) tunes `(H, eps)` for `MK-RCS`, uncertainty threshold $\tau_u$, and `random_train_calibrated` action frequencies exclusively via inner split on the `N_train` cells (`80%` / `20%` inner split inside each outer fold, deterministic seed `42`).
- Every estimator's passive and active calibration parameters (EC-SSM empirical Bayes scale + conformal/Platt parameters, Kalman Q/R and temperature-free/ambient parameters, GBDT cell-grouped 5-fold inner OOF conformal residuals, Matérn GPR noise + inner conformal factor, XJTU Batch-3 rate bridge) are fitted strictly within the active outer training fold.
- No held-out test-fold action counts, test SOH trajectories, or post-decision measurements touch any model selection, calibration, or random baseline calculation anywhere in Phases 1–6.
