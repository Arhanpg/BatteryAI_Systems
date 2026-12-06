# Candidate A2 Stages 3 & 4 — Ablation Matrix, Negative Controls & Distribution-Shift Stress Tests

**Source Data:** [stage3_ablations_and_controls.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage3_ablations_and_controls.csv), [stage4_distribution_shifts.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage4_distribution_shifts.csv)  
**Plot:** [fig3_stage3_4_ablations_and_shifts.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig3_stage3_4_ablations_and_shifts.png)

---

## 1. Stage 3 Systematic Ablations & Negative Controls (`ec_ssm`, Holdout Test Cells)

Evaluated across held-out cells (`30%` cell split: `MIT N=43`, `JU325 N=55`, `XJTU N=17`):

| Variant | `MIT` Cost / RPT% / Cov95 | `JU325` Cost / RPT% / FS% / Cov95 | `XJTU` Cost / RPT% / Cov95 | Interpretation |
|---|---:|---:|---:|---|
| **`full_dr_vio` (Ref)** | 0.1290 / 4.9% / 0.958 | 0.4568 / 10.9% / 3.37% / 0.742 | 0.0191 / 5.4% / 0.817 | Baseline balanced DR-VIO (`p_audit = 5%`). |
| `ablation_no_quick_test` | 0.1570 / 6.3% / 0.957 | 0.4804 / 12.6% / 3.54% / 0.742 | 0.0194 / 5.5% / 0.816 | Removing quick tests increases MIT cost **+21.8%** (`0.129 -> 0.157`) and full RPT use (`+29%`). |
| `ablation_sigma_threshold_only` | 0.2247 / 24.7% / 0.950 | 0.1817 / 30.6% / 0.07% / 0.892 | 0.0809 / 23.1% / 0.945 | Pure $\sigma$ trigger wastes budget on non-critical MIT/XJTU cells (`4–5x` more RPTs) but helps catch long-gap knees on JU325. |
| `ablation_no_aci` | 0.1291 / 4.9% / 0.958 | 0.4746 / 11.0% / 3.51% / 0.736 | 0.0191 / 5.4% / 0.815 | Static intervals increase cost modestly on nonstationary `JU325` (`0.457 -> 0.475`). |
| **`ablation_no_audit_quota`** | 0.0617 / 0.4% / 0.974 | **0.7352** / 5.0% / **5.85%** / **0.662** | 0.0016 / 0.0% / **0.650** | Removing random `p_audit = 5%` creates severe **selection bias**: `JU325` cost surges **+60.9%** (`5.85%` false-safe!), `Cov95` drops on both `JU325` (`0.662`) & `XJTU` (`0.650`). |
| `ablation_symmetric_cost` ($c_{\text{fs}}=c_{\text{fa}}=2$) | 0.0487 / 4.9% (FS=**1.54%**) | 0.1193 / 8.5% (FS=**4.34%**) | 0.0189 / 5.4% | Removing safety asymmetry drives false-safe failures up (`0.92% -> 1.54%` MIT; `3.37% -> 4.34%` JU325). |
| `ablation_no_exposure_d` | 0.1158 / 4.9% / 0.958 | 0.5007 / 10.8% / 3.74% / 0.732 | 0.0191 / 5.4% / 0.815 | Removing $D_{i,t}$ hurts nonstationary `JU325` (`0.457 -> 0.501`, `+9.6%` cost), confirming Stage 1 caveat on uniform `MIT`. |
| `negctrl_shuffled_outcomes` | **0.2257** (`Cov=0.775`) | **1.2910** (`FS=8.10%, Cov=0.406`) | 0.0194 (`Cov=0.764`) | Collapses calibration & spikes cost cleanly on MIT/JU325. |
| `negctrl_reversed_chronology` | **0.2680** (`Cov=0.510`) | 0.4012 (`Cov=0.368`) | **0.0366** (`Cov=0.373`) | Destroys calibration (`Cov95 = 0.37–0.51`) as expected. |
| `negctrl_persistence_const_sigma` | **0.1805** (`Cov=0.779`) | **1.3318** (`FS=10.69%, Cov=0.415`) | (`Cov=0.618`) | Collapses badly (`3x` cost & `10.7%` false-safe on `JU325`). |

---

## 2. Stage 4 Real Distribution-Shift Evaluations (Mean Across `ec_ssm`, `matern_gpr`, `gbdt_conformal`)

When transferring between lab schemas with different feature counts (`MIT` [6 quick features] $\leftrightarrow$ `XJTU` [5 quick features]), cross-chemistry experiments strictly align both sides onto shared causal physical telemetry (`[delta_ah_norm, delta_t_hr, temp_c]`).

| Shift Scenario | $N_{\text{test}}$ | `risk_budgeted_dr_vio` Cost / RPT% / FS% | `fixed_time` Cost / RPT% / FS% | `uncertainty_threshold` Cost / RPT% | `optimised_maintenance` Cost / RPT% | Key Shift Behavior |
|---|---:|---|---|---|---|---|
| **Cross-Chem `MIT (LFP) -> XJTU (NCM)`** | 55 | **0.0429** / 6.1% / 0.11% | 0.1700 / 40.7% | 0.1656 / 38.1% | 0.1900 / 46.3% | **`-74.8%` cost & `-84.9%` RPT** vs `fixed_time` across all 3 estimators. |
| **Cross-Chem `XJTU (NCM) -> MIT (LFP)`** | 70 | 0.2397 / 5.8% / 1.72% | **0.2165** / 13.8% / 1.11% | 0.2370 / 26.4% | 0.3506 / 85.4% | Cut RPTs **58%** (`5.8%` vs `13.8%`); slightly higher mean cost from asymmetric OOD misses. |
| **NASA Thermal `24°C -> 4°C`** | 9 | **0.1629** / 35.2% / **0.33%** | 0.8868 / 15.2% / 6.95% | 0.8107 / 29.1% / 5.91% | 0.2893 / 19.2% / 1.85% | **Massive safety rescue (`-81.6%` cost vs fixed; `gbdt` OOD misses crushed `18.7% -> 0.0%` via ACI escalation!).** |
| **NASA Thermal `24°C -> 43°C`** | 4 | 0.2935 (`ec_ssm`: **0.0202**, `gpr`: **0.0247**, `gbdt`: 0.8356) | **0.0359** / 10.3% | 0.1653 / 47.2% | **0.0060** / 1.7% | `ec_ssm` & `matern_gpr` save cost (`-44%` / `-31%`) & RPTs (`-44%`); `gbdt` over-triggers (`48.7%`) due to OOD variance. |
| **XJTU Protocol `B1–3 -> B4–6 (RW/GEO)`** | 24 | **0.0698** / 7.4% / 0.25% | 0.1725 / 33.8% | 0.1575 / 30.8% | 0.3129 / 80.5% | **`-59.5%` cost & `-78.2%` RPT** under real dynamic random-walk / GEO operational transfer. |
| **Sensor `+5% Ah Bias` (`MIT`)** | 46 | **0.0231** / 4.3% / 0.00% | 0.0861 / 18.6% | 0.0952 / 19.3% | 0.2229 / 55.7% | **`-73.2%` cost & `-77.0%` RPT** with `0.00%` false-safe. |
| **Sensor Quick-Feature Noise (`MIT`)** | 46 | **0.0213** / 4.2% / 0.00% | 0.0860 / 18.6% | 0.0945 / 19.0% | 0.2219 / 55.4% | **`-75.3%` cost** cleanly despite 35% noise injection on quick tests. |
| **Lifecycle Early ($>0.85$) / EOL ($\le 0.82$)** | 2 / 1 | **0.0201** / **0.0117** | 0.0662 / 0.0785 | 0.0564 / 0.0855 | 0.2243 / 0.2040 | Clean adaptation across both regimes (`-69.6%` early, `-85.1%` near-EOL cost). |
