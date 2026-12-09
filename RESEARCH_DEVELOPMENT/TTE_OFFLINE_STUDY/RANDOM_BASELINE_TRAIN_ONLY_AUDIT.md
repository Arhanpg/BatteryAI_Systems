# Random Baseline Leak-Free Audit (`random_train_calibrated`)

**Module:** `src_v2.tte_experiments.common_eval::calibrate_random_action_probs_train_only`  
**Audit Traces:** [RANDOM_TRAIN_CALIBRATED_PROBS.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/RANDOM_TRAIN_CALIBRATED_PROBS.json), [RANDOM_TRAIN_CALIBRATED_PER_SEED.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/RANDOM_TRAIN_CALIBRATED_PER_SEED.csv), [RANDOM_BASELINE_COMPARISON_VS_PRIOR_LEAKY.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/RANDOM_BASELINE_COMPARISON_VS_PRIOR_LEAKY.csv)  
**Audit Disposition:** **PASS (Zero Outer-Test Leakage Verified)**

---

## 1. Prior Leakage Defect Identified & Eliminated
In `src_v2/scheduling_v2/run_confirmatory_all.py:170–174`, `random_matched_budget` previously computed `mean_full` and `mean_quick` **from `mkr_rcs` evaluated on outer test cells `te_sub`**, leaking held-out test action intensity into the baseline configuration and omitting `res_check` on `JU325_JOULE_RPT`.

In Phase 2:
1. Inside each outer training fold `tr_sub`, cells are split into inner training (~72%) and inner validation (~28%, capped at 18 cells) **before** inspecting `te_sub`.
2. `mkr_rcs` with the inner-selected `(H, eps)` runs exclusively on `inner_val`. Action probabilities are tallied **per step-eligibility stratum** (`res_quick`, `quick_only`, `passive_only`):
   $$\hat p_a^{(s)} = \frac{\#(\text{inner-val decisions in stratum } s \text{ choosing } a)}{\#(\text{inner-val eligible decisions in stratum } s)}$$
3. Those frozen stratum probabilities are applied across **`30` independent SHA-256 seeds (`1001..1030`)** per outer test cell (`50,040` single-seed cell trajectories). Outer test `mkr_rcs` frequencies are never touched.

---

## 2. Quantified Comparison: Prior Leaky Random vs. Leak-Free `random_train_calibrated`

| Cohort | Estimator | New Full Rate | Prior Leaky Full Rate | New Quick Rate | Prior Leaky Quick Rate | New Res Rate | New Cost (30-seed) | Prior Leaky Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `JU325_JOULE_RPT` | `ec_ssm` | 0.1086 | 0.1045 | 0.1535 | 0.2776 | **0.0084** | 0.2886 | 0.2776 |
| `JU325_JOULE_RPT` | `kalman_drift` | 0.1016 | 0.1083 | 0.1810 | 0.2776 | **0.0117** | 0.3268 | 0.2890 |
| `JU325_JOULE_RPT` | `gbdt_oof_conformal` | 0.1335 | 0.1335 | 0.5375 | 0.5676 | **0.0431** | 0.2702 | 0.2665 |
| `JU325_JOULE_RPT` | `matern_gpr` | 0.1333 | 0.1386 | 0.3275 | 0.3957 | **0.0818** | 0.3256 | 0.3121 |
| `MIT_CHARGE_QUICK` | `ec_ssm` | 0.0524 | 0.0568 | 0.1178 | 0.1182 | 0.0000 | 0.2133 | 0.2138 |
| `MIT_CHARGE_QUICK` | `kalman_drift` | 0.0680 | 0.0714 | 0.3181 | 0.3448 | 0.0000 | 0.1633 | 0.1654 |
| `NASA_PCOE` | `ec_ssm` | 0.0993 | 0.1209 | 0.0233 | 0.0062 | 0.0000 | 0.2279 | 0.2002 |
| `NASA_PCOE` | `gbdt_oof_conformal` | **0.2574** | **0.4073** | **0.0907** | **0.0309** | 0.0000 | 0.2546 | 0.2658 |
| `NASA_PCOE` | `matern_gpr` | **0.2772** | **0.4536** | **0.0805** | **0.0301** | 0.0000 | 0.7996 | 0.5878 |
| `XJTU_NCM` | `ec_ssm` | 0.2008 | 0.2115 | 0.0000 | 0.0000 | 0.0000 | 0.2246 | 0.2204 |
| `CALCE_LCO` | `ec_ssm` | 0.4397 | 0.4609 | 0.0000 | 0.0000 | 0.0000 | 0.4295 | 0.4296 |

**Key Finding:** Removing outer-test calibration alters baseline test effort dramatically on high-variance cohorts (e.g., `NASA` `gbdt` full RPT drops from `40.7%` to `25.7%`, `matern_gpr` from `45.4%` to `27.7%`; `JU325` now captures `res_check` allocation faithfully). Across **all 20 `(cohort, estimator)` combinations**, `mkr_rcs` achieves strictly lower combined decision cost than leak-free `random_train_calibrated` (**16/20 significant after Holm–Bonferroni correction** at $p_{\mathrm{holm}} < 0.05$).
