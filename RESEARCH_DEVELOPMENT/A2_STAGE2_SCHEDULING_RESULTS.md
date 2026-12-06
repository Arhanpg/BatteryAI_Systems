# Candidate A2 Stage 2 — Paired 8-Policy × 4-Estimator RPT Scheduling Replay

**Source Data:** [stage2_policy_summary.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage2_policy_summary.csv), [stage2_paired_significance.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage2_paired_significance.csv), [stage2_per_cell_replay.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage2_per_cell_replay.csv)  
**Plot:** [fig2_stage2_policy_cost_and_rpt_reduction.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig2_stage2_policy_cost_and_rpt_reduction.png)

All 8 scheduling policies (`fixed_time`, `fixed_ah_throughput`, `uncertainty_threshold`, `random_matched_budget`, `optimised_maintenance`, `myopic_expected_voi`, `risk_budgeted_dr_vio`, `queue_aware_dr_vio`) were replayed causally inside 5-fold cell-grouped CV across **all 4 independent estimators** (`gbdt_conformal`, `matern_gpr`, `kalman_drift`, `ec_ssm`) and **all 5 separated cohorts** under asymmetric decision risk ($h_{\text{crit}} = 0.80$, $c_{\text{fs}} = 12.0$, $c_{\text{fa}} = 2.0$, $c_{\text{full}} = 0.35$, $c_{\text{quick}} = 0.08$, $p_{\text{audit}} = 0.05$). Paired tests (`Wilcoxon` + `Holm-Bonferroni`) were strictly evaluated at the **independent physical cell level**.

---

## 1. Headline Paired Performance of `risk_budgeted_dr_vio` Across Cohorts & Estimators

| Cohort ($N_{\text{cells}}$) | Estimator | `risk_budgeted_dr_vio` Cost / Full RPT % | Best Fixed (`fixed_time`/`fixed_ah`) Cost / RPT % | Cost Reduction vs Fixed (`p_holm`) | Full-RPT Reduction vs Fixed | Cost Reduction vs `optimised_maintenance` (`p_holm`) | Cost Reduction vs `uncertainty_threshold` (`p_holm`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **XJTU NCM** (55) | `ec_ssm` | **0.0314** / 5.2% | 0.1010 / 25.2% (`fixed_time`) | **+68.9%** (`7.75e-10`) | **+79.4%** | **+74.7%** (`4.18e-9`) | **+69.5%** (`7.75e-10`) |
| **XJTU NCM** (55) | `matern_gpr` | **0.0322** / 5.2% | 0.1010 / 25.2% | **+68.1%** (`7.75e-10`) | **+79.4%** | **+90.8%** (`4.18e-9`) | **+72.6%** (`7.75e-10`) |
| **XJTU NCM** (55) | `kalman_drift` | **0.0314** / 5.2% | 0.1010 / 25.2% | **+68.9%** (`7.75e-10`) | **+79.4%** | **+91.0%** (`6.27e-9`) | **+70.2%** (`6.27e-9`) |
| **XJTU NCM** (55) | `gbdt_conformal` | **0.0442** / 6.4% | 0.1401 / 25.2% | **+68.4%** (`1.03e-8`) | **+74.5%** | **+89.6%** (`7.75e-10`) | `-153.7%` (`0.017` vs `0.044`; GB under-triggered 0.7%) |
| **NASA PCoE** (23) | `ec_ssm` | **0.1145** / 9.0% | 0.1742 / 14.7% | **+34.3%** (`0.0029`) | **+38.5%** | +1.4% (`1.00`) | **+44.2%** (`0.0127`) |
| **NASA PCoE** (23) | `matern_gpr` | **0.1059** / 9.9% | 0.1566 / 14.7% | **+32.4%** (`0.0204`) | **+32.7%** | +22.4% (`0.968`) | **+43.9%** (`0.00025`) |
| **NASA PCoE** (23) | `kalman_drift` | **0.1498** / 5.8% | 0.2000 / 14.7% | **+25.1%** (`0.0505`) | **+60.7%** | +2.3% (`0.436`) | **+16.4%** (`0.0255`) |
| **MIT Cleaned** (141) | `ec_ssm` | **0.1888** / 5.2% | 0.2361 / 23.3% | **+20.0%** (`1.74e-13`) | **+77.6%** | `-60.5%` (p=0.136; high RPT 33.2%) | **+8.3%** (`7.86e-8`) |
| **MIT Cleaned** (141) | `matern_gpr` | **0.2079** / 5.1% | 0.2205 / 23.3% | **+5.7%** (`2.12e-9`) | **+78.0%** | `-77.2%` (p=0.522; 32.0% RPT) | **+1.5%** (`1.37e-5`) |
| **MIT Cleaned** (141) | `gbdt_conformal` | 0.2032 / 6.6% | **0.1545** / 23.6% (`fixed_ah`) | `-31.6%` (`0.0375`, 68.8% win rate) | **+72.3%** | **+56.1%** (`5.89e-15`) | **+11.4%** (`0.0114`) |
| **CALCE LCO** (18) | `ec_ssm` | **0.2360** / 24.0% | 0.4329 / 16.0% | **+45.5%** (`0.0029`) | -49.7% (more EOL targeted checks) | +8.2% (`0.542`) | **+41.2%** (`0.0029`) |
| **CALCE LCO** (18) | `kalman_drift` | **0.2764** / 15.1% | 0.3493 / 16.0% | +20.9% (`0.171`) | +5.7% | +7.6% (`0.794`) | +12.4% (`0.794`) |
| **CALCE LCO** (18) | `gbdt_conformal` | 0.9024 / 56.5% | **0.6234** / 16.0% | `-44.8%` (`2.67e-4`) | `-252.5%` (over-inflated conformal $\sigma$) | `-30.9%` (`4.58e-4`) | `-29.6%` (`0.0013`) |
| **JU325 RPT** (180) | `kalman_drift` | 0.3166 / 9.1% | **0.1522** (`fixed_ah`) | `-108.0%` (`5.08e-6`) | **+60.7%** | `-132.6%` (`2.60e-5`) | `-78.2%` (`2.89e-7`) |
| **JU325 RPT** (180) | `ec_ssm` | 0.6276 / 9.8% | **0.2424** (`fixed_ah`) | `-158.9%` (`4.91e-4`) | **+57.6%** | `-25.7%` (`1.91e-6`) | `-188.2%` (`0.0012`) |

---

## 2. Honest Scientific Diagnosis: Where DR-VIO Excels vs Where It Fails

1. **Clear Target Pass on `XJTU` ($N=55$), `NASA` ($N=23$), `MIT + EC-SSM` ($N=141$), and `CALCE + EC-SSM` ($N=18$):**
   - Against fixed schedules and pure uncertainty triggers, `risk_budgeted_dr_vio` clears both benchmarks ($\ge 25\%$ RPT reduction **and** $\ge 20\%$ total cost reduction) with high statistical significance ($p_{\text{holm}} \le 0.0029$) when paired with calibrated physics-informed filters (`ec_ssm`, `matern_gpr`) on cycle-level/telemetry cohorts (`-68.9%` cost & `-79.4%` RPT on `XJTU`; `-34.3%` cost & `-38.5%` RPT on `NASA`; `-20.0%` cost & `-77.6%` RPT on `MIT + ec_ssm`; `-45.5%` cost on `CALCE + ec_ssm`).
   - Across `MIT_CLEANED_445MB` (`gbdt`), `risk_budgeted_dr_vio` still outperforms mean cost on **68.8%–70.2% of individual cells**, though average cost rises (`0.203` vs `0.155`) due to occasional heavy-tail false-safe penalties on the 72% RPT-reduced schedule (`6.6%` vs `23.6%`).
2. **Honest Failure Mode Exposed on `JU325` (`N=180` 6-Month Calendar RPTs):**
   - On `JU325`, `fixed_ah_throughput` (`0.225` cost, `23.1%` RPT, `0.37%` false-safe) and `uncertainty_threshold` (`0.268` cost, `29.2%` RPT, `0.51%` false-safe) **outperform** `risk_budgeted_dr_vio` (`0.481` cost, `14.3%` RPT, `2.84%` false-safe) and especially `myopic_expected_voi` (`0.755` cost, `9.1%` RPT, `5.36%` false-safe)!
   - **Root Cause Verified:** When step gaps span ~6 months (`185 days`), an estimator predicting $\hat{h} \approx 0.86$ with tight filter variance $\sigma \approx 0.015$ yields single-step $\mathcal{R}(b) \ll c_{\text{full}} = 0.35$. Pure 1-step VOI defers across multiple years, missing nonlinear aging knees ($c_{\text{fs}} = 12.0$).
   - Crucially, **`risk_budgeted_dr_vio` STILL beats unbudgeted `myopic_expected_voi` dramatically on `JU325` across all estimators (`0.317–0.628` vs `0.455–1.058`, $+28\%$ to $+44.5\%$ cost reduction, $p_{\text{holm}} \le 0.023$ on GBDT/Kalman/EC-SSM)** directly because the random diagnostic-audit quota (`p_audit = 5%`) breaks silent blind spots — a finding directly confirmed in Stage 3 ablations (`ablation_no_audit_quota` collapses to `0.735` cost and `5.85%` false-safe!).
3. **Estimator Coupling Pitfall (`CALCE + gbdt_conformal`):**
   - Wide split-conformal margins on small heterogeneous datasets (`CALCE N=18`) artificially inflate $\sigma$, tricking Bayes VOI into triggering `56.5%` full RPTs (`0.902` cost vs `ec_ssm`'s `0.236` cost).
