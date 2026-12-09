# MIT Failure & Stress-Batch Analysis (`MIT_CHARGE_QUICK`)

**Data Source:** [MIT_DISSECTION_RESULTS.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/MIT_DISSECTION_RESULTS.csv), [ALGORITHM_ABLATION_RESULTS.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/ALGORITHM_ABLATION_RESULTS.csv)  
**Primary Finding Investigated:** On `MIT_CHARGE_QUICK`, `uncertainty_threshold` (`ec_ssm`) achieves combined cost **`0.0821`** vs. `mkr_rcs` **`0.1427`** (`p_holm = 0.0009`), and `myopic_1step_voi` (`kalman_drift`) achieves **`0.0676`** vs. `mkr_rcs` **`0.0877`**.

---

## 1. Root Cause 1 — Concentration of Failure Inside Batch `2018-02-20`

Batch-level decomposition (`ec_ssm`) proves that `MK-RCS` does **not** lose uniformly across MIT:

| Batch (`MIT_CHARGE_QUICK`) | Policy (`ec_ssm`) | Combined Cost | Test Cost | FS Loss | FA Loss | FS Rate | Full RPT Rate | Quick Test Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2017-05-12` | `mkr_rcs` | **0.0284** | 0.0271 | 0.0000 | 0.0014 | 0.000% | 5.14% | 11.32% |
| `2017-05-12` | `uncertainty_threshold` | 0.0812 | 0.0714 | 0.0000 | 0.0098 | 0.000% | 20.41% | 0.00% |
| `2018-04-03_varcharge` | `mkr_rcs` | **0.0231** | 0.0231 | 0.0000 | 0.0000 | 0.000% | 4.56% | 8.96% |
| `2018-04-03_varcharge` | `uncertainty_threshold` | 0.0725 | 0.0725 | 0.0000 | 0.0000 | 0.000% | 20.70% | 0.00% |
| `2018-04-12` | `mkr_rcs` | **0.0293** | 0.0278 | 0.0000 | 0.0015 | 0.000% | 5.54% | 10.53% |
| `2018-04-12` | `uncertainty_threshold` | 0.0679 | 0.0679 | 0.0000 | 0.0000 | 0.000% | 19.41% | 0.00% |
| **`2018-02-20` (Stress Batch)** | `mkr_rcs` | **0.2333** | 0.0344 | **0.1981** | 0.0007 | **1.651%** | 6.65% | 13.95% |
| **`2018-02-20` (Stress Batch)** | `myopic_1step_voi` | 0.3906 | 0.0029 | **0.3878** | 0.0000 | **3.231%** | 0.23% | 2.58% |
| **`2018-02-20` (Stress Batch)** | **`uncertainty_threshold`** | **0.0893** | 0.0782 | **0.0045** | 0.0067 | **0.038%** | 22.33% | 0.00% |

On **3 of 4 MIT batches** (`2017-05-12`, `2018-04-03`, `2018-04-12`), `mkr_rcs` achieves **0.000% FS** and cuts cost by **`~2.3–3.1x`** vs. `uncertainty_threshold`. Virtually the entire penalty gap arises from **`2018-02-20`** late-life rapid-fade cells (`FS = 1.65% -> 0.1981` FS loss per step).

---

## 2. Root Cause 2 — Early vs. Late Life & Quick-Test Proxy Shift (`Ablation F1`)

1. **Early-Life vs. Late-Life Split (`MIT_DISSECTION_RESULTS.csv`):**
   - In `early_half`, `ec_ssm` `mkr_rcs` incurs **`0.000%` FS** (`0.0219` cost) vs `uncertainty_threshold` (`0.0629`).
   - In `late_half`, rapid knees occur (`MIT:2018-02-20_..._0` drops from `0.95 -> 0.75` over ~2 days, see `CELL_TRAJECTORY_CASE_STUDIES.png`). `mkr_rcs` increases `quick_test_rate` to **`18.30%`** while keeping `full_rpt_rate` at **`6.34%`**, whereas `uncertainty_threshold` fires `full_rpt` at **`24.10%`** (`40.09 h` vs `12.84 h` overall).
2. **Causal Confirmation via `Ablation F1_Remove_Quick_Test`:**
   - When `quick_test` is disabled on `MIT` (`ec_ssm`), `mkr_rcs` reverts cleanly to `full_rpt` (`15.34%`, `29.79 h`), dropping MIT decision cost from **`0.1427` down to `0.0731`** (`ΔCost = -0.0696`, 95% CI `[-0.1116, -0.0307]`, `p = 5.9e-5`) and cutting FS from **`0.93%` -> `0.15%`**!
   - Why? Under `2018-02-20` distribution shift, charge-phase/DCIR quick-test updates partially reset `d_anchor_exp` & `day_anchor` and lag fast capacity collapse just before $h_{\mathrm{crit}}=0.80$.
3. **Why `kalman_drift` `VOI` (`0.0676`) and `MK-RCS` (`0.0877`) Recover on MIT:**
   - `kalman_drift` maintains wider intrinsic late-life uncertainty (`sigma_mean = 0.026` vs `0.017` for `ec_ssm`, and higher empirical `cov95 = 0.968`), preventing premature confidence on noisy `2018-02-20` quick updates (`late_half` FS = `0.37%` vs `1.32%`).
   - Training-only `s_cal` (`G2`) also improves `gbdt_oof_conformal` MK-RCS dramatically on MIT (`0.1213 -> 0.0931`, FS `0.65% -> 0.16%`).
