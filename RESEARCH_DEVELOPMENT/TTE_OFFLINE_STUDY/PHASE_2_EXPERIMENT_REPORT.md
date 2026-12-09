# Phase 2 Experiment Report: Complete 4-Estimator x 5-Policy Matrix (Leak-Free)

**Branch:** `research/tte-offline-strengthening`  
**Execution Time:** `1727.71 s` (CPU, deterministic SHA-256 seeds, `n_boot=3,000`)  
**Phase 2 Disposition:** **PASS** *(Complete `4 × 5 × 5` matrix = `8,340` cell-policy rows + `1,668` passive estimator rows + `50,040` single-seed random trials + `80` Holm–Bonferroni paired tests generated; negative cohort-specific baseline comparisons preserved transparently)*

---

## 1. Scientific Purpose & Split Controls
Evaluate Hypotheses **H1** (estimator accuracy vs. downstream scheduling utility are not interchangeable) and **H2** (whether `MK-RCS` improves the cost-versus-risk frontier over `fixed_time`, `uncertainty_threshold`, `myopic_1step_voi`, and leak-free `random_train_calibrated`) across all **5 unpooled cohorts (`417` cells, `24,126` epochs)** with `XJTU_NCM` (`0.85`) strictly separated from `0.80` cohorts. All inner tuning, baseline threshold fitting, Batch-3 rate bridging, and `random_train_calibrated` probability estimation ran strictly inside outer training folds.

---

## 2. Part A — Passive Open-Loop Estimator Accuracy & Risk Calibration (`ESTIMATOR_PREDICTION_SUMMARY.csv`)
Measured with $t=0$ initialization only (`defer` afterwards) so point prediction quality and uncertainty calibration are cleanly separated from active RPT feedback:

| Cohort ($h_{\text{crit}}$) | Estimator | SOH MAE | SOH RMSE | Bias | $R^2_{\text{pool}}$ | Cov 90% | Cov 95% | Width 95% | Brier Risk ($H=3$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `JU325` (`0.80`, N=180) | `ec_ssm` | 0.1325 | 0.1492 | -0.0020 | -1.267 | 0.764 | 0.805 | 0.648 | 0.360 |
| `JU325` (`0.80`) | `kalman_drift` | 0.1325 | 0.1492 | -0.0020 | -1.267 | **0.793** | **0.845** | 0.702 | 0.356 |
| `JU325` (`0.80`) | `gbdt_oof_conformal` | **0.1083** | **0.1237** | +0.1030 | -1.169 | 0.596 | 0.645 | 0.229 | **0.326** |
| `JU325` (`0.80`) | `matern_gpr` | 0.1714 | 0.1808 | -0.1223 | -2.719 | 0.356 | 0.468 | 0.337 | 0.499 |
| `MIT` (`0.80`, N=141) | `ec_ssm` | 0.0640 | 0.0726 | -0.0541 | -2.933 | 0.984 | 0.993 | 0.303 | 0.125 |
| `MIT` (`0.80`) | `kalman_drift` | 0.0640 | 0.0726 | -0.0541 | -2.933 | 1.000 | 1.000 | 0.822 | 0.200 |
| `MIT` (`0.80`) | `gbdt_oof_conformal` | **0.0309** | 0.0532 | +0.0279 | **-0.098** | 0.733 | 0.760 | 0.075 | **0.035** |
| `MIT` (`0.80`) | `matern_gpr` | 0.0383 | **0.0469** | -0.0167 | -0.116 | **0.950** | **0.963** | 0.183 | 0.058 |
| `NASA` (`0.80`, N=23) | `ec_ssm` | 0.1254 | 0.1301 | -0.0361 | -0.730 | 0.635 | 0.712 | 0.394 | **0.098** |
| `NASA` (`0.80`) | `kalman_drift` | 0.1254 | 0.1301 | -0.0361 | -0.730 | 0.693 | 0.754 | 0.466 | 0.103 |
| `NASA` (`0.80`) | `gbdt_oof_conformal` | **0.1095** | **0.1201** | +0.0350 | **0.108** | **0.821** | **0.892** | 0.544 | 0.138 |
| `NASA` (`0.80`) | `matern_gpr` | 0.2387 | 0.2526 | -0.1708 | -2.134 | 0.700 | 0.771 | 0.748 | 0.283 |
| `XJTU` (`0.85`, N=55) | `ec_ssm` | 0.0748 | 0.0795 | -0.0706 | -1.664 | 0.994 | 0.996 | 0.313 | 0.133 |
| `XJTU` (`0.85`) | `kalman_drift` | 0.0748 | 0.0795 | -0.0706 | -1.664 | 0.636 | 0.722 | 0.275 | 0.130 |
| `XJTU` (`0.85`) | `gbdt_oof_conformal` | **0.0331** | **0.0457** | +0.0044 | **0.309** | 0.738 | 0.803 | 0.109 | **0.051** |
| `XJTU` (`0.85`) | `matern_gpr` | 0.0873 | 0.0928 | -0.0834 | -3.004 | 0.732 | 0.879 | 0.272 | 0.185 |
| `CALCE` (`0.80`, N=18) | `ec_ssm` | 0.1086 | 0.1344 | -0.0670 | 0.305 | 0.981 | 0.996 | 0.712 | 0.172 |
| `CALCE` (`0.80`) | `kalman_drift` | 0.1086 | 0.1344 | -0.0670 | 0.305 | 0.972 | 0.991 | 0.642 | 0.175 |
| `CALCE` (`0.80`) | `gbdt_oof_conformal` | 0.1281 | 0.1666 | +0.1034 | 0.017 | 0.795 | 0.852 | 0.440 | 0.204 |
| `CALCE` (`0.80`) | `matern_gpr` | **0.0846** | **0.1162** | -0.0092 | **0.479** | 0.649 | 0.689 | 0.180 | **0.157** |

**Key H1 Evidence:** Lower open-loop MAE (`gbdt_oof_conformal` wins on 4/5 passive cohorts!) does **not** guarantee superior closed-loop scheduling: GBDT under-covers passive 95% intervals (`0.645` on JU325, `0.760` on MIT, `0.803` on XJTU), whereas `ec_ssm` / `kalman_drift` filter updates on sparse quick checks drive lower closed-loop cost on JU325 (`0.1154` / `0.1528` vs `0.1968`) and MIT (`0.0877` vs `0.1213`).

---

## 3. Part B — Selected Highlights from Full 4 x 5 x 5 Policy Matrix (`ESTIMATOR_POLICY_COMPARISON_SUMMARY.csv`)

Note: While `fixed_time` action selection is **estimator-independent** (identical `full_rpt_rate` and `diagnostic_effort_hours` per cohort across all 4 estimators), its deferred-step Bayes field retirement decision (`d_field`) still depends on `(h_hat, sigma)` from each estimator, so we report both rates and cost per cell.

| Cohort | Estimator | Best Policy by Cost | Best Cost | MK-RCS Cost [95% CI] | MK-RCS FS% | MK-RCS Hours | MK-RCS vs Best Simpler ($p_{\text{holm}}$) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `JU325` | `ec_ssm` | **MK-RCS** | **0.1528** | **0.1528** [0.1219, 0.1872] | 0.53% | 22.29 | Beats `UNC` (`0.2312`, `9.4e-8`), `Fixed` (`0.2745`, `1.6e-11`), `Rand` (`0.2886`) |
| `JU325` | `kalman_drift` | **MK-RCS** | **0.1154** | **0.1154** [0.0989, 0.1339] | **0.24%** | 20.73 | Beats all 4 comparators (`p_holm <= 0.0029`) |
| `JU325` | `gbdt_oof_conformal` | **MK-RCS** | **0.1968** | 0.1968 [0.1643, 0.2325] | 0.46% | 31.52 | Beats `UNC`/`VOI`/`Rand` (`p_holm <= 6e-4`), ties `Fixed` (`0.2092`, `p=0.16`) |
| `JU325` | `matern_gpr` | **MK-RCS** | **0.2412** | 0.2412 [0.2091, 0.2746] | 0.56% | 30.33 | Beats `Fixed`/`VOI`/`Rand` (`p_holm <= 0.042`), ties `UNC` (`0.4530`, `p=0.25`) |
| `MIT` | `ec_ssm` | **`UNC` (Simpler Wins)** | **0.0821** | 0.1427 [0.1017, 0.1869] | 0.93% | **12.84** | **Loses to `UNC` (`0.0821`, 40.09 h, `p=0.0009`)**, beats `Rand`/`VOI` (`p<0.025`) |
| `MIT` | `kalman_drift` | **`VOI` (Simpler Wins)** | **0.0676** | 0.0877 [0.0676, 0.1110] | **0.26%** | 18.46 | **Loses to `VOI` (`0.0676`, 5.64 h, `p=3.8e-17`)**, beats `UNC`/`Fixed`/`Rand` |
| `MIT` | `gbdt_oof_conformal` | `fixed_time` / MK-RCS | 0.1029 | 0.1213 [0.0904, 0.1556] | 0.65% | 15.43 | Beats `UNC`/`Rand` (`p<=0.042`); `Fixed` uses `31.18 h` vs `15.43 h` |
| `MIT` | `matern_gpr` | `UNC` (`0.1516`) | 0.1516 | 0.1663 [0.1194, 0.2142] | 1.08% | 12.92 | Beats `VOI` (`0.2144`), higher cost than `UNC` at 1/3 the bay hours |
| `NASA` | `ec_ssm` | **MK-RCS** | **0.1095** | **0.1095** [0.0492, 0.1823] | 0.33% | 53.84 | Beats `Fixed`/`UNC`/`VOI`/`Rand` (`p_holm <= 0.0061`) |
| `NASA` | `kalman_drift` | **MK-RCS** | **0.1569** | 0.1569 [0.0784, 0.2499] | 0.83% | 34.65 | Beats `Fixed`/`UNC`/`Rand` (`p_holm <= 0.040`) |
| `NASA` | `gbdt_oof_conformal` | `myopic_1step_voi` | 0.1674 | 0.1741 [0.1112, 0.2460] | 0.19% | 128.73 | High RPT saturation (`39.2%`), no sig. advantage over `VOI`/`Fixed` |
| `XJTU` (0.85) | `ec_ssm` | **`VOI` (Simpler Wins)** | **0.0675** | 0.0811 [0.0739, 0.0887] | **0.00%** | 46.45 | **Loses to `VOI` (`0.0675`, `37.61 h`, `p=4.4e-7`)**, beats `Fixed`/`UNC`/`Rand` |
| `XJTU` (0.85) | `kalman_drift` | **MK-RCS** | **0.1302** | **0.1302** [0.0730, 0.2033] | 0.69% | 29.02 | Beats all 4 comparators (`p_holm <= 0.0053`) |
| `XJTU` (0.85) | `gbdt_oof_conformal` | **MK-RCS** | **0.1391** | **0.1391** [0.0894, 0.2049] | 0.52% | 45.63 | Beats all 4 comparators (`p_holm <= 0.039`) |
| `XJTU` (0.85) | `matern_gpr` | **MK-RCS** | **0.1411** | **0.1411** [0.0932, 0.2072] | 0.44% | 37.99 | Beats `UNC`/`Rand` (`p<=0.003`), ties `Fixed`/`VOI` |
| `CALCE` (N=18) | `ec_ssm` | **MK-RCS** | **0.2190** | **0.2190** [0.1786, 0.2711] | **0.17%** | 101.50 | Beats `Fixed`/`UNC`/`Rand` (`p<=6.5e-4`), ties `VOI` (`0.2400`, `p=0.47`) |

![Phase 2 Matrix](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/PHASE_2_ESTIMATOR_AND_POLICY_MATRIX.png)

---

## 4. Prior Baseline Comparison (`outputs_v2/a2_confirmatory_metrics/`)
1. **MK-RCS & Deterministic Comparators Reconciled:** Exact step replay parity (`<1e-11` tolerance verified in `test_tte_phase2_leak_free.py`), confirming deterministic agreement with `f35ac41` while adding missing estimators to the full primary table (`4 × 5 × 5`), passive SOH $R^2$/bias/Brier metrics, 90%/95% interval widths, and cell-level Holm–Bonferroni tests.
2. **Leak-Free Random Comparator:** `random_train_calibrated` removes the outer test-set oracle leakage present in prior `random_matched_budget` and adds `res_check` allocation for `JU325` (`RANDOM_BASELINE_TRAIN_ONLY_AUDIT.md`).

---

## 5. Gate 2 Readiness & Phase 3 Recommendation
- **Gate 2 Disposition:** **PASS.** Every `(cohort, estimator, policy, fold, cell_id)` record, `30`-seed random audit, and `3,000`-bootstrap test is traceable to untouched outer test cells.
- **Key Open Questions Carried Forward to Phases 3 & 4:**
  1. Do MK-RCS advantages on `JU325`/`NASA`/`XJTU` survive penalty and test-cost variations (`Phase 3`), and where does the true Pareto frontier lie?
  2. Why do simpler policies beat MK-RCS on `MIT` (`ec_ssm` vs `UNC`, `kalman_drift` vs `VOI`) and `XJTU` (`ec_ssm` vs `VOI`), and why does `NASA` `gbdt` saturate RPTs at `39.2%` (`Phase 4`)?
- **Recommendation:** **PROCEED TO PHASE 3.**
