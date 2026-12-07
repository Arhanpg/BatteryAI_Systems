# A2 Confirmatory Results, Corrective JU325 Remediation, and Pareto Analysis

**Status Date:** 2026-12-07  
**Frozen Config:** [a2_confirmatory_frozen.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/configs_v2/a2_confirmatory_frozen.json)  
**Detailed Gate A–F Report:** [A2_CORRECTIVE_JU325_AND_GATES_A_TO_F.md](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/A2_CORRECTIVE_JU325_AND_GATES_A_TO_F.md)

## 1. Key Remediation vs. 6 December 2026 Audit
The 6 December audit flagged four blockers: (1) MK-RCS failed badly on `JU325_JOULE_RPT` (`0.3686` cost, `52.2%` full RPT rate, `1.25%` false-safe rate vs fixed-time `0.24–0.27`), (2) risk constraint used marginal max + heuristic risk debt $B_t$, (3) blind interval used raw decision step counts (`8` steps) instead of physical fade exposure, and (4) NASA carried stale EIS values forward without freshness flags.

All four issues were corrected and re-evaluated with **Gate C cell-disjoint nested CV** for `(horizon_H, risk_epsilon)` and **20-seed matched-budget random comparators**.

## 2. Five-Cohort Confirmatory Comparison (`confirmatory_stage2_summary.csv` & `confirmatory_stage2_paired_stats.csv`)

### Primary Cost & Risk Results (`ec_ssm`, 5-fold cell-disjoint out-of-sample, Holm-Bonferroni corrected Wilcoxon vs MK-RCS)

| Cohort ($h_{\text{crit}}$) | MK-RCS Cost `[95% CI]` | MK-RCS RPT% | MK-RCS Quick% | MK-RCS FS% | Fixed-Time Cost (FS%) | Uncert.-Thr. Cost (FS%) | 20-Seed Random Cost (FS%) | Assessment vs Stronger Comparator |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `JU325` (`0.80`, $n=180$) | **0.1531** `[0.1223, 0.1876]` | 10.9% | 22.3% (+1.7% res) | 0.53% | 0.2745 (0.24%) | 0.2312 (0.55%) | 0.2523 (0.47%) | **Beats all** (`-33.8%` vs UNC, $p_{\text{holm}}=2.09\times 10^{-7}$; `-44.2%` vs FIX, $p_{\text{holm}}=2.17\times 10^{-11}$) |
| `MIT` (`0.80`, $n=141$) | **0.1427** `[0.1017, 0.1869]` | 5.9% | 11.9% | 0.93% | 0.1559 (0.83%) | **0.0821** (0.02%) | 0.2138 (1.51%) | Beats FIX ($p_{\text{holm}}=3.39\times 10^{-11}$) & RAND ($0.0017$); **worse than UNC** (UNC tests 21.2% full RPTs) |
| `NASA` (`0.80`, $n=23$) | **0.1092** `[0.0490, 0.1818]` | 11.9% | 1.6% | 0.33% | 0.1937 (0.61%) | 0.2318 (0.80%) | 0.2002 (0.68%) | **Beats all** ($-43.6\%$ vs FIX, $p_{\text{holm}}=0.0023$, even with `40.6%` fresh EIS mask) |
| `XJTU` (`0.85`, $n=55$) | **0.0811** `[0.0739, 0.0887]` | 21.2% | 0.0% | **0.00%** | 0.1779 (0.97%) | 0.2006 (1.08%) | 0.2204 (1.14%) | Beats FIX ($p_{\text{holm}}=0.0422$), UNC ($0.0130$), RAND ($3.26\times 10^{-9}$); `myopic_1step_voi` is `0.0675` |
| `CALCE` (`0.80`, $n=18$) | **0.2190** `[0.1786, 0.2711]` | 45.7% | 0.0% | 0.17% | 0.4867 (0.36%) | 0.4631 (0.53%) | 0.4296 (0.37%) | **Beats all** ($p_{\text{holm}} \le 9.79\times 10^{-4}$), but small cohort (`n=18`) |

### Multi-Estimator Performance Highlights (`JU325_JOULE_RPT` & `MIT_CHARGE_QUICK`)
- **`JU325` across ALL 4 estimators:** Every estimator dropped sharply below fixed-time and uncertainty-threshold comparators:
  - `kalman_drift`: **0.1109** (`10.7%` RPT, `0.21%` FS) vs FIX `0.3620` ($p_{\text{holm}}=2.64\times 10^{-20}$) and UNC `0.3412` ($p_{\text{holm}}=2.40\times 10^{-21}$).
  - `ec_ssm`: **0.1531** vs FIX `0.2745` and UNC `0.2312`.
  - `gbdt_oof_conformal`: **0.1933** (`13.3%` RPT, down from `70.4%` RPT / `0.4750` cost!) vs UNC `0.2820` ($p_{\text{holm}}=4.23\times 10^{-4}$) and FIX `0.2092` ($p_{\text{holm}}=0.121$).
  - `matern_gpr`: **0.2473** (`13.7%` RPT) vs FIX `0.3731` ($p_{\text{holm}}=0.0016$).
- **`MIT` across estimators:** `kalman_drift` MK-RCS (`0.0878`, `7.3%` RPT, `0.26%` FS) beats FIX (`0.0972`, $p_{\text{holm}}=6.53\times 10^{-11}$) and UNC (`0.0995`, $p_{\text{holm}}=1.07\times 10^{-12}$); `ec_ssm` beats FIX & RAND (`0.1427` vs `0.1559`/`0.2138`), while `uncertainty_threshold` at `21.2%` RPT rate achieves `0.0821`.

## 3. Pareto Frontiers & Selection-Bias Audit (`confirmatory_stage3_pareto_frontiers.csv`, `confirmatory_gate4_selection_bias_audit.csv`)
- **JU325 Pareto (`ec_ssm`):** MK-RCS reaches combined cost `0.1481–0.1500` at test cost `0.0557–0.0575` (`0.63%` FS), whereas `fixed_time` requires test cost `0.1106–0.1713` for `0.1674–0.2053` combined cost, and `random_sweep` requires `0.1584` test cost for `0.2208` combined cost.
- **Gate 4 Ablation on JU325 (`63` held-out cells):** Removing the physical fade guard (`mkr_rcs_no_blind_guard`) degrades false-safe rate from `0.58%` (`0.1387` cost) to `1.61%` (`0.2569` cost); removing the 5% random audit quota + IPW (`mkr_rcs_triggered_only_no_audit`) degrades false-safe rate to `1.21%` (`0.1958` cost).

## 4. Remaining Limitations Stated Transparently
1. On `MIT_CHARGE_QUICK` with `ec_ssm`, an aggressive `uncertainty_threshold` (`21.2%` full RPT rate) still achieves lower combined cost (`0.0821` vs `0.1427`) because the unmonitored RPT savings on slow/healthy MIT cells do not offset the few late-life `0.93%` misses priced at $c_{\text{fs}}=12.0$ — whereas `kalman_drift` MK-RCS achieves `0.0878` and beats both FIX & UNC cleanly.
2. `NASA_PCOE amb_24C` leave-one-temp-out generalization (`amb_4C + amb_43C -> amb_24C`) exhibits degraded cross-temperature extrapolation (`1.7557` cost, `13.9%` FS) due to sparse training cells (`n=13`) across extreme boundary temperatures.
3. `XJTU_NCM` continues to use `h_crit=0.85` (only `1/55` cell reaches `<= 0.80`), documented explicitly as a capacity-margin sensitivity rather than pooled with `0.80` cohorts.
4. `Gate E` confirms streaming **SIL** latency (`p99 = 2.204 ms < 5.0 ms`) and safety quarantine behavior, but **physical 48–72V hardware bench telemetry does not exist in this repository**.
