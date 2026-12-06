# BatteryAI Systems A2 Confirmatory Results — Gates 3, 4 & 5 Evaluation

**Artifact Sources:**
- [`confirmatory_stage2_summary.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_stage2_summary.csv)
- [`confirmatory_stage2_paired_stats.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_stage2_paired_stats.csv)
- [`confirmatory_stage3_pareto_frontiers.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_stage3_pareto_frontiers.csv)
- [`confirmatory_gate4_selection_bias_audit.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_gate4_selection_bias_audit.csv)
- Figures: [`confirmatory_fig1_pareto_frontiers.png`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_figures/confirmatory_fig1_pareto_frontiers.png), [`confirmatory_fig2_fair_baselines_and_matched_random.png`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_figures/confirmatory_fig2_fair_baselines_and_matched_random.png), [`confirmatory_fig3_selection_bias_and_knee_guard.png`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_figures/confirmatory_fig3_selection_bias_and_knee_guard.png)

---

## 1. Gate 3 — Resolution of Myopic 1-Step Failure (`MK-RCS`)

In confirmatory cross-validation (`risk_epsilon = 0.04`, `H = 3`, `max_blind_steps_base = 8.0`), replacing `myopic_1step_voi` with Multi-Step Knee-Aware Risk-Constrained Scheduling (`mkr_rcs`) eliminated the prior catastrophic `myopic_1step_voi` deferral failure on sparse calendar-RPT and operational-telemetry trajectories:

- **`JU325_JOULE_RPT` (`n = 180` cells):**
  - With `ec_ssm`: `myopic_1step_voi` incurred **`9.25%` false-safe miss rate** (`combined cost = 1.1481`, `full_rpt = 2.56%`). `mkr_rcs` cut false-safe rate to **`1.25%`** and reduced combined cost by **`67.9%`** to `0.3686` (`p_holm = 0.0606`, though triggering `52.17%` full RPT + `21.09%` quick test).
  - With `gbdt_oof_conformal`: `myopic_1step_voi` incurred **`4.51%` false-safe rate** (`cost = 0.7560`). `mkr_rcs` reached **`0.00%` false-safe rate** (`cost = 0.4750`, **`-37.2%`**, `p_holm = 1.55e-8`).
  - Gate 4 blind-guard ablation (`JU325_JOULE_RPT`, `63` held-out cells, `ec_ssm`): removing the health-conditioned blind exposure guard (`mkr_rcs_no_blind_guard`) raised false-safe miss rate from `2.87%` to `7.69%` (cost `0.5654 -> 1.1144`), proving both multi-step knee hazard projection and bounded blind-step enforcement are required when RPT spacing spans months.
- **`MIT_CHARGE_QUICK` (`n = 141` cells):**
  - `myopic_1step_voi` collapsed to near-zero testing (`gbdt_oof_conformal`: `0.00%` full/quick -> `1.86%` false-safe, `cost = 0.2228`; `ec_ssm`: `0.02%` full / `2.08%` quick -> `1.83%` false-safe, `cost = 0.2213`).
  - `mkr_rcs` cut false-safe rate to **`0.086%`** (`gbdt_oof_conformal`, `cost = 0.1636`, `-26.6%`) and **`0.574%`** (`ec_ssm`, `cost = 0.1420`, `-35.8%`, `p_holm = 0.0078`).

---

## 2. Gate 5 — Fair Baseline & Exact Matched-Budget Random Results Across All 5 Cohorts

Key headline rows from [`confirmatory_stage2_summary.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_stage2_summary.csv) and [`confirmatory_stage2_paired_stats.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_stage2_paired_stats.csv) (reporting **exact** combined risk+test cost, full/quick rates, and realized false-safe rate):

### 2.1 `ec_ssm` Backbone (Primary Causal Filter)

| Cohort (`n_cells`) | `mkr_rcs` Cost (`FS%`, `Full/Quick%`) | `fixed_time` Cost (`FS%`, `Full%`) | `uncertainty_threshold` Cost (`FS%`, `Full%`) | `capacity_change_trigger` Cost (`FS%`, `Full%`) | `random_matched_budget` Cost (`FS%`) | `mkr_rcs` vs Matched Random `Cost Red%` (`p_holm`) |
| --- | --- | --- | --- | --- | --- | --- |
| `JU325_JOULE_RPT` (`180`) | 0.3686 (`1.25%`, `52.2/21.1`) | **0.2394** (`0.28%`, `14.5`) | **0.2256** (`0.73%`, `13.9`) | 0.4530 (`2.84%`, `22.5`) | **0.2395** (`0.03%`) | **-53.9%** worse (`0.967`) |
| `MIT_CHARGE_QUICK` (`141`) | 0.1420 (`0.57%`, `10.5/43.7`) | 0.1965 (`1.17%`, `15.7`) | **0.0850** (`0.00%`, `23.2`) | 0.1977 (`1.51%`, `4.6`) | 0.2227 (`1.25%`) | **+36.2%** better (`0.0078`) |
| `NASA_PCOE` (`23`) | 0.2522 (`0.16%`, `60.4/12.5`) | 0.2162 (`0.93%`, `15.8`) | 0.2460 (`1.06%`, `19.3`) | 0.2964 (`1.57%`, `6.9`) | 0.2479 (`0.06%`) | `-1.7%` (`1.000`) |
| `XJTU_NCM` (`55`, `0.85`) | **0.1124** (`0.00%`, `30.1/0.0`) | 0.1755 (`0.94%`, `15.8`) | 0.1943 (`1.04%`, `16.8`) | 0.3044 (`2.07%`, `15.9`) | 0.2159 (`0.81%`) | **+47.9%** better (`2.34e-5`) |
| `CALCE_LCO` (`18`) | 0.3396 (`0.09%`, `86.8/0.0`) | 0.4696 (`0.36%`, `16.0`) | 0.4570 (`0.49%`, `18.4`) | 0.3870 (`0.48%`, `21.6`) | 0.3722 (`0.09%`) | `+8.7%` (`0.0729`) |

*(Note: on `CALCE_LCO` with `ec_ssm`, `myopic_1step_voi` achieved `0.2299` combined cost with `0.51%` false-safe and `36.3%` full RPT; `optimised_maintenance` achieved `0.2754` with `0.60%` false-safe.)*

### 2.2 Selected Alternative Backbones (`kalman_drift` & `gbdt_oof_conformal`)
- **`MIT_CHARGE_QUICK` with `kalman_drift`**: `mkr_rcs` achieved `0.0940` combined cost (`0.00%` false-safe, `16.7%` full / `41.8%` quick), significantly outperforming matched-budget random (`0.1666`, **`+43.6%` reduction**, `p_holm = 2.29e-9`, `win_rate = 70.2%`) and `capacity_change_trigger` (`1.0975`, `p_holm = 6.27e-24`).
- **`XJTU_NCM` with `kalman_drift`**: `mkr_rcs` (`0.1146`, `0.40%` false-safe) significantly outperformed every comparator (`fixed_time` `0.1891`, `p_holm = 0.0389`; `fixed_ah_throughput` `0.2023`, `p_holm = 0.0034`; `uncertainty_threshold` `0.2185`, `p_holm = 2.16e-5`; `random_matched_budget` `0.2115`, **`+45.8%`**, `p_holm = 0.0022`).
- **Conservative Over-Testing Under `gbdt_oof_conformal` & Small Cohorts:** Because 5-fold OOF conformal scaling widens predictive intervals (`0.968–0.998` coverage), `mkr_rcs` saturates full-RPT triggers on `JU325` (`70.4%`), `NASA` (`92.5%`), and `CALCE` (`98.6%`), yielding higher combined cost than `fixed_time` (`0.475 vs 0.248` on JU325; `0.971 vs 0.372` on NASA; `0.897 vs 0.575` on CALCE).

### 2.3 Pareto Frontier Analysis (`confirmatory_stage3_pareto_frontiers.csv` & `fig1`)
Sweeping `risk_epsilon in {0.008, 0.02, 0.04, 0.08, 0.16}` against `fixed_time`, `uncertainty_threshold`, and matched `random_sweep` exposes an **unambiguous split**:
1. **`XJTU_NCM` (`ec_ssm`)**: `mkr_rcs` defines a clean **Pareto-optimal zero-miss operating region** (`test cost = 0.112–0.135`, `false_safe = 0.00%`), lying below `fixed_time` (`0.34%` miss at `0.068` test cost), `uncertainty_threshold`, and `random_sweep`.
2. **`MIT_CHARGE_QUICK` (`ec_ssm`)**: `mkr_rcs` dominates `random_sweep` across matched test budgets (`0.067–0.075` test cost, `0.38%–0.67%` false-safe vs random `~1.0%–1.2%`), but **`uncertainty_threshold`** (`sig_mult = 1.1–1.5`) achieves lower total test cost (`0.038–0.067`) at `0.00%–0.20%` false-safe rate without invoking paid quick tests.
3. **`JU325_JOULE_RPT` (`ec_ssm`)**: `mkr_rcs` stays clustered at high test cost (`0.167–0.206`, `1.99%–2.06%` miss across the epsilon sweep), Pareto-dominated by `fixed_time` (`0.065–0.111` test cost, `0.07%–0.36%` miss) and `uncertainty_threshold` (`0.066` test cost, `0.38%` miss), showing that fixed blind-step bounds hurt efficiency when inter-RPT intervals are already coarse calendar blocks.

---

## 3. Gate 4 — Selection-Bias Debiasing Audit (`confirmatory_gate4_selection_bias_audit.csv`)

Evaluated on held-out trajectories (`JU325`: `63` cells; `MIT`: `50` cells) under three conformal feedback variants:

| Cohort | Variant | Full / Quick Rate (%) | Combined Cost | False-Safe (%) | Raw Cov95 | IPW Debiased Cov95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `MIT_CHARGE_QUICK` | `mkr_rcs_ipw_audit_5pct` | `10.0 / 49.4` | 0.0744 | 0.00% | 0.8731 | **0.8028** |
| `MIT_CHARGE_QUICK` | `mkr_rcs_triggered_only_no_audit` | `5.2 / 78.8` | 0.0812 | 0.00% | 0.8326 | **0.5951** |
| `MIT_CHARGE_QUICK` | `mkr_rcs_unweighted_aci_with_audit` | `9.8 / 49.6` | 0.0740 | 0.00% | 0.8711 | **0.7589** |
| `JU325_JOULE_RPT` | `mkr_rcs_ipw_audit_5pct` | `53.9 / 23.4` | 0.5654 | 2.87% | 0.8327 | **0.8630** |
| `JU325_JOULE_RPT` | `mkr_rcs_triggered_only_no_audit` | `50.8 / 32.9` | 0.5894 | 3.10% | 0.8084 | **0.8443** |
| `JU325_JOULE_RPT` | `mkr_rcs_unweighted_aci_with_audit` | `53.7 / 23.7` | 0.5652 | 2.87% | 0.8301 | **0.8570** |
| `JU325_JOULE_RPT` | `mkr_rcs_no_blind_guard` | `49.8 / 4.4` | 1.1144 | 7.69% | 0.7930 | 0.8132 |
| `JU325_JOULE_RPT` | `myopic_1step_voi` | `3.6 / 6.4` | 1.6287 | 13.31% | 0.6183 | 0.6183 |

**Conclusion for Gate 4:** Triggered-only adaptation (`p_audit = 0`) creates severe selection bias in empirical interval calibration (`ipw_debiased_cov95` drops to **`0.5951`** on MIT), and naive unweighted updates under-correct (`0.7589`). A **`5%` independent Bernoulli audit draw + bounded IPW-ACI update** (`mkr_rcs_ipw_audit_5pct`) recovers **`+20.8` percentage points** of debiased coverage on MIT (`0.8028`) while simultaneously cutting triggered quick-test spam (`78.8% -> 49.4%`) and lowering total cost (`0.0812 -> 0.0744`).
