# Stages 1 & 2 — Regime-Aware Modality-Gated Scheduler (`MK-RCS v2`) & `4 × 7 × 5` Confirmatory Matrix

**Branch:** `research/tte-v2-regime-aware`  
**Status:** **PASS WITH LIMITATIONS** (`11,676 / 11,676` cell-policy outcomes complete; `v1` parity `<1e-15`; major improvements on `MIT`, `NASA ec_ssm/gbdt`, and `XJTU ec_ssm`; `JU325` strength preserved; honest non-wins on `JU325 GPR`, `NASA kalman`, and `XJTU kalman` reported cleanly)  
**Source Modules:** [`src_v2/tte_v2/regime_scheduler.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_v2/regime_scheduler.py), [`src_v2/tte_v2/stage2_matrix_v2.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_v2/stage2_matrix_v2.py)  
**Tests:** [`test_tte_v2_stage1_scheduler.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage1_scheduler.py) (`3/3 OK`), [`test_tte_v2_stage2_matrix.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage2_matrix.py) (`2/2 OK`)  
**Frozen Outputs:** [`outputs_v2/tte_experiments_v2/stage_2_matrix/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_2_matrix)

---

## 1. Stage 1 Architecture: Regime-Aware Modality-Gated Scheduler (`mkr_rcs_v2`)

Rather than assuming one multi-step risk controller dominates every telemetry regime or hard-coding dataset-specific branches (enforced via AST/source unit test banning all cohort strings), **`MK-RCS v2`** evaluates purely causal online diagnostics up to epoch $t$ combined with thresholds calibrated inside each outer fold's **inner cell-disjoint validation split**:

1. **Modality & Freshness Features:** Physical availability (`can_quick`, `can_res`), `ir_available` freshness flag, and elapsed exposure/time anchors (`steps_since_full`, `days_since_full`).
2. **Channel Reliability & Precision Gain:** Outer-training out-of-fold quick-model RMSE (`train_quick_oof_rmse`), Kalman variance-reduction ratio $\mathrm{gain}_{\mathrm{quick},t} = \sigma_{\mathrm{eff},t}^2 / (\sigma_{\mathrm{eff},t}^2 + \sigma_{q,\mathrm{obs},t}^2)$, and whether resistance-check redundancy (`can_res`) exists.
3. **Signed Standardized Innovation Filter:** Before accepting any non-reference update (`quick_test` or `res_check`), computes:
   $$z_{\mathrm{innov},t} = \frac{z_t^{(a)} - \hat{h}_t}{\sqrt{\sigma_{\mathrm{eff},t}^2 + \sigma_{a,t}^2}}$$
   On quick-only proxy channels (`not can_res`), bilateral spikes ($|z_{\mathrm{innov},t}| > z_{\mathrm{crit}}$) trigger state-update rejection and fallback; on 4-action channels (`can_res`), genuine downward capacity warnings ($z_{\mathrm{innov},t} < 0$) are **never discarded**, while anomalous optimistic spikes ($z_{\mathrm{innov},t} > z_{\mathrm{crit}}$) are rejected cleanly.
4. **Telemetry Density & Distribution-Shift (OOD) Guard:** Clusters populated training temperatures via histogram bins (`pop_bins`, never interpolating quantiles across empty bimodal gaps!) and compares $T_t$ distance (`temp_ood_z`) plus step exposure spikes (`dd_ood_ratio`) against training distribution bounds, routing unseen operating gaps conservatively without extrapolation.
5. **Leak-Free Inner-Selected Comparators & Gates:** Inside every outer training fold (`k=0..4`), inner validation independently selects BOTH the single static winner **`val_selected_static`** (from the 5 v1 policies under the `1.5%` false-safe budget) AND the low-dimensional interpretable gate (`passive_fallback_policy`, `unreliable_quick_fallback`, `quick_gain_min`, `quick_oof_rmse_max`, `adapt_guard_mult`), keeping all `100` gate tuples frozen in [`NESTED_GATE_SELECTIONS_V2.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_2_matrix/NESTED_GATE_SELECTIONS_V2.csv).

---

## 2. Stage 2 Complete Matrix Verification (`11,676` Cell-Policy Outcomes)

- **Matrix Completeness:** `417 cells × 4 estimators × 7 policies = 11,676` rows in [`FULL_V2_4_ESTIMATOR_7_POLICY_RESULTS.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_2_matrix/FULL_V2_4_ESTIMATOR_7_POLICY_RESULTS.csv).
- **Exact Preservation of v1:** Across all `8,340` preserved v1 policy rows (`fixed_time`, `uncertainty_threshold`, `myopic_1step_voi`, `random_train_calibrated`, `mkr_rcs`), maximum absolute decision-cost discrepancy vs v1 [`FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv) is **`8.88e-16`**.

### Complete 4 × 7 × 5 Unpooled Results (`ESTIMATOR_POLICY_V2_SUMMARY.csv`)

*(Mean Decision Cost & False-Safe Rate `%`; `XJTU` evaluated separately at $h_{\mathrm{crit}} = 0.85$, all other cohorts at $h_{\mathrm{crit}} = 0.80$.)*

| Cohort ($h_{\mathrm{crit}}$) | Estimator | `Fixed-T` | `Unc-Thr` | `1-Step VOI` | `Rand-Tr` | `Val-Static` | `MK-RCS v1` | **`MK-RCS v2`** |
|---|---|---|---|---|---|---|---|---|
| `JU325` (`0.80`) | `ec_ssm` | 0.2745 (0.24%) | 0.2312 (0.55%) | 0.5245 (4.02%) | 0.289 (0.61%) | 0.1775 (0.58%) | 0.1528 (0.53%) | **0.1513** (0.49%) |
| `JU325` (`0.80`) | `kalman_drift` | 0.3620 (0.32%) | 0.3412 (1.42%) | 0.3435 (2.48%) | 0.327 (0.88%) | 0.1696 (0.52%) | **0.1154** (0.24%) | **0.1168** (0.23%) |
| `JU325` (`0.80`) | `gbdt_oof` | 0.2092 (0.16%) | 0.2820 (0.32%) | 0.5745 (4.32%) | 0.270 (0.41%) | **0.1843** (0.23%) | 0.1968 (0.46%) | **0.1957** (0.46%) |
| `JU325` (`0.80`) | `matern_gpr` | 0.3731 (0.28%) | 0.4530 (2.40%) | 0.5146 (3.25%) | 0.326 (0.67%) | **0.2412** (0.56%) | **0.2412** (0.56%) | 0.2727 (0.56%) |
| `MIT` (`0.80`) | `ec_ssm` | 0.1559 (0.83%) | 0.0821 (0.02%) | 0.2198 (1.81%) | 0.213 (1.12%) | 0.0821 (0.02%) | 0.1427 (0.93%) | **0.0519** (0.09%) |
| `MIT` (`0.80`) | `kalman_drift` | 0.0972 (0.07%) | 0.0995 (0.05%) | 0.0676 (0.36%) | 0.163 (0.71%) | 0.0770 (0.22%) | 0.0877 (0.26%) | **0.0542** (0.00%) |
| `MIT` (`0.80`) | `gbdt_oof` | 0.1029 (0.13%) | 0.1651 (1.16%) | 0.2228 (1.86%) | 0.168 (0.83%) | 0.1254 (0.51%) | 0.1213 (0.65%) | **0.1022** (0.39%) |
| `MIT` (`0.80`) | `matern_gpr` | 0.1612 (0.86%) | 0.1516 (0.71%) | 0.2144 (1.76%) | 0.214 (1.29%) | 0.1619 (0.88%) | 0.1663 (1.08%) | **0.1050** (0.47%) |
| `NASA` (`0.80`) | `ec_ssm` | 0.1937 (0.61%) | 0.2318 (0.80%) | 0.1405 (0.29%) | 0.228 (0.73%) | 0.1203 (0.39%) | 0.1095 (0.33%) | **0.1023** (0.29%) |
| `NASA` (`0.80`) | `kalman_drift` | 0.2145 (1.12%) | 0.2272 (1.13%) | 0.2081 (0.93%) | 0.308 (1.58%) | 0.2092 (1.16%) | **0.1569** (0.83%) | 0.1790 (1.04%) |
| `NASA` (`0.80`) | `gbdt_oof` | 0.2703 (0.16%) | 0.3295 (0.00%) | 0.1674 (0.19%) | 0.255 (0.42%) | 0.2499 (0.16%) | 0.1741 (0.19%) | **0.1529** (0.00%) |
| `NASA` (`0.80`) | `matern_gpr` | 0.7698 (0.00%) | 0.3585 (0.00%) | 0.4292 (1.33%) | 0.800 (0.06%) | 0.4322 (0.03%) | **0.3243** (0.19%) | 0.3376 (0.00%) |
| `XJTU` (`0.85`) | `ec_ssm` | 0.1779 (0.97%) | 0.2006 (1.08%) | **0.0675** (0.00%) | 0.225 (1.27%) | 0.0731 (0.00%) | 0.0811 (0.00%) | **0.0754** (0.00%) |
| `XJTU` (`0.85`) | `kalman_drift` | 0.1891 (1.11%) | 0.2497 (1.47%) | 0.2674 (2.18%) | 0.261 (1.55%) | **0.1302** (0.69%) | **0.1302** (0.69%) | 0.1416 (0.81%) |
| `XJTU` (`0.85`) | `gbdt_oof` | 0.1812 (0.42%) | 0.2318 (1.81%) | 0.2716 (2.26%) | 0.188 (0.91%) | **0.1391** (0.52%) | **0.1391** (0.52%) | 0.1573 (0.73%) |
| `XJTU` (`0.85`) | `matern_gpr` | 0.1703 (0.77%) | 0.1752 (0.61%) | 0.1552 (0.95%) | 0.192 (0.92%) | 0.1773 (0.76%) | **0.1411** (0.44%) | 0.1449 (0.48%) |
| `CALCE` (`0.80`) | `ec_ssm` | 0.4867 (0.36%) | 0.4631 (0.53%) | 0.2400 (0.60%) | 0.429 (0.79%) | 0.2175 (0.17%) | 0.2190 (0.17%) | **0.2166** (0.17%) |
| `CALCE` (`0.80`) | `kalman_drift` | 0.3667 (1.03%) | 0.3506 (1.13%) | 0.2544 (1.37%) | 0.398 (0.98%) | **0.2493** (1.04%) | 0.2623 (0.78%) | 0.2622 (1.10%) |
| `CALCE` (`0.80`) | `gbdt_oof` | 0.4873 (0.45%) | 0.6742 (1.18%) | **0.2622** (0.18%) | 0.435 (0.61%) | 0.2912 (0.27%) | 0.2693 (0.26%) | **0.2622** (0.26%) |
| `CALCE` (`0.80`) | `matern_gpr` | 0.3943 (0.62%) | 0.4239 (0.95%) | **0.3365** (0.78%) | 0.426 (0.81%) | 0.3607 (0.69%) | 0.3820 (0.61%) | 0.3568 (0.62%) |

---

## 3. Summary of Paired Cell-Level Statistical Comparisons (`PAIRED_STATISTICAL_TESTS_V2.csv`)

- **Versus `val_selected_static` (the strongest leak-free single comparator):** **`MK-RCS v2` achieves lower cost in `14 / 20` `(cohort × estimator)` cells**, with **`6 / 20` Holm-significant improvements** (`MIT ec_ssm` `-0.0301, p=1.18e-19`; `MIT gbdt` `-0.0232, p=4.31e-4`; `MIT gpr` `-0.0568, p=3.82e-6`; `JU325 ec_ssm` `-0.0262, p=0.0041`; `JU325 kalman` `-0.0528, p=2.48e-9`; `XJTU gpr` `-0.0324, p=0.0317`) and **only `1 / 20` Holm-significant loss** (`JU325 matern_gpr`, `+0.0315, p=0.0079`).
- **Versus `MK-RCS v1`:** **`MK-RCS v2` lowers cost in `13 / 20` cells** (`4 / 20` Holm-significant: `MIT kalman`, `MIT gbdt`, `XJTU ec_ssm`, `CALCE gpr`), transforming `MIT` from a serious shortfall (`ec_ssm 0.1427`, `kalman 0.0877`) to `#1` overall (`0.0519` at `0.09%` FS and `0.0542` at `0.00%` FS) and moving `MIT` (`17.89h, 0.09%` FS) and `JU325 kalman` (`20.56h, 0.23%` FS) directly onto the cohort effort-risk Pareto frontier ([`STAGE_2_V2_MATRIX_AND_PARETO.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_2_matrix/STAGE_2_V2_MATRIX_AND_PARETO.png)).
- **Documented Limitations:** On `XJTU kalman/gbdt` (`0.1416` vs `0.1302`; `0.1573` vs `0.1391`) and `NASA kalman` (`0.1790` vs `0.1569`), inner validation fallback variance slightly trails `v1` (non-significant, `p_holm >= 0.25`), and on small `CALCE` ($N=18$), confidence intervals span `~0.10–0.20` cost units.
