# A2 Confirmatory Gate Readiness Decision (Gates A–F Scorecard)

**Assessment Date:** 2026-12-07  
**Supersedes:** 6 December 2026 Hold Decision (`8ece39a`)

## Gate-by-Gate Disposition

| Gate | Scope | Status | Primary Evidence |
| --- | --- | --- | --- |
| **Gate A** | Correlated joint path-crossing $\rho^{\text{joint}}_t(H)$, CVaR shortfall, primal-dual $\lambda_t$, physical fade blind guard, 6 knee models, 4-action support, SHA-256 seeds | **PASS** | `estimators_v2.py`, `risk_constrained_scheduler.py`, `ju325_corrective_sweep.csv` (JU325 cost cut `0.3686 -> 0.1531` on `ec_ssm`, `0.4750 -> 0.1933` on `gbdt`; physical guard `0.1519` vs legacy step `0.2859` vs none `0.3462`) |
| **Gate B** | NASA EIS freshness timestamps (`eis_fresh_at_step`, `eis_age_cycles`, `eis_age_hours`), JU325 3-repeat SDs (`Res_SS`, `RPT_HighC`, `RPT0.2C`), causal fill, cohort stratification | **PASS** | `gate_b_measurement_validation.csv`, `gate_b_repeatability_and_stratification.csv` (`797/1,965` fresh NASA EIS; JU325 repeat SDs `0.00831`, `0.00046`, `0.00123`) |
| **Gate C** | Nested cell-disjoint `(H, eps)` selection, 20-seed matched random, 5-cohort Pareto frontiers, bootstrap CIs & Holm-Bonferroni Wilcoxon | **PASS WITH QUALIFICATION** | `confirmatory_stage2_summary.csv`, `confirmatory_stage2_paired_stats.csv`, `confirmatory_gate_c_nested_selection.csv`. Beats all comparators on `JU325` (all 4 estimators), `NASA` (`ec_ssm`, `kalman_drift`), `XJTU` (`ec_ssm` vs FIX/UNC/RAND), `CALCE` (`ec_ssm`, `n=18`), and `MIT kalman_drift`; on `MIT ec_ssm`, high-budget `uncertainty_threshold` (`21.2%` RPT) retains lower cost (`0.0821` vs `0.1427`) |
| **Gate D** | Out-of-tier / batch / temp / protocol generalization, cross-cohort transfer (unpooled), separated `0.80`/`0.85` thresholds, noise/dropout/bias/exposure/knee sensitivity | **PASS WITH LIMITATIONS** | `confirmatory_gate_d_generalization.csv`, `confirmatory_gate_d_sensitivities.csv`. Strong cross-cohort transfer (`MIT<->XJTU`, `CALCE->XJTU`); `NASA amb_24C` holdout shows sparse-temp extrapolation sensitivity (`13.9%` FS) |
| **Gate E** | Streaming BMS SIL packet controller with physical anchor & dual $\lambda_t$ tracking, missing-IR resilience, safety quarantine; explicit hardware blocker | **SIL PASS / HW BLOCKED** | `confirmatory_sil_benchmark.json`: `961` packets (`307` missing IR), `p99 = 2.204 ms < 5.0 ms`, `safety_interlock_verified = true`. **Blocker:** No 48–72V physical pack/BMS bench exists |
| **Gate F** | Frozen config (`configs_v2/a2_confirmatory_frozen.json`), full end-to-end reproducibility, unit/causality CI (`27 + 6` passing tests) | **PASS** | All CSVs/JSONs/`confirmatory_fig1..4` regenerated; `tests_v2` `27/27` (`30.24s`) and `Gate12RawTests` `6/6` (`0.002s`) passed |

## Decision Recommendation
**READY FOR MANUSCRIPT DRAFTING AS A RIGOROUS SOFTWARE/DATA-VERIFIED STUDY (NO PHYSICAL HARDWARE HIL CLAIM).**  
The central JU325 efficiency-vs-risk failure from 6 December 2026 is resolved (`0.3686 -> 0.1531`, `52.2% -> 10.9%` full RPT rate, `0.53%` FS on `ec_ssm`), all mathematical & NASA freshness critiques are fixed and tested, and remaining dataset nuances (`MIT ec_ssm` vs high-RPT uncertainty threshold, `NASA amb_24C` leave-one-temp-out extrapolation, `XJTU` `0.85` vs `0.80` margin, `CALCE` `n=18` sample size, and **SIL-only** E2W validation without physical 48–72V bench data) are quantified and ready to be reported transparently in any target IEEE TTE submission.
