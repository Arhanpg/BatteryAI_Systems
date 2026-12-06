# Candidate A2 Stage 1 — Eq 1 Exposure Ablation & Four-Estimator Probabilistic Benchmark

**Source Outputs:** [stage1_exposure_ablation.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage1_exposure_ablation.csv), [stage1_estimator_benchmark.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage1_estimator_benchmark.csv)  
**Cross-Validation Protocol:** Strictly cell-grouped 5-fold CV evaluated causally (`predict_before_action` prior to revealing `full_rpt` every 4th opportunity, with noisy `quick_test` every 2nd opportunity). Normalized SOH scale ($h_t = Q_t / Q_0$).

---

## 1. Preregistered Eq 1 Exposure Index Test ($D_{i,t}$ vs `Time + Ah` Alone)

The operational exposure index $D_{i,t} = \sum_k \big[\alpha |\Delta \text{Ah}|/Q_{\text{ref}} + \beta \exp(\kappa(T-25))\Delta t + \gamma \text{DoD}\big]$ was tested against a reduced `Time + Ah` only model ($\gamma = \kappa = 0$) across all five cohorts using 5-fold CV and paired cell-level Wilcoxon tests:

| Cohort | $N_{\text{cells}}$ | Eq 1 Full MAE (SOH) | `Time + Ah` Only MAE (SOH) | Diff (`Full - Base`) | Eq 1 Cell Win Rate | Wilcoxon $p$ | Scientific Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **CALCE (`LCO`)** | 18 | **0.0790** | 0.1169 | **-0.0379** | **77.8%** | **0.0023** | **PASSES strongly:** Mixed partial-voltage windows (`CS2_5/6/24/25`) make DoD weighting highly informative. |
| **JU325 (`RPT`)** | 180 | 0.0865 | 0.0865 | +0.0000 | 58.9% | 0.9749 | **NULL:** Fixed RPT cadence with constant nominal temp; $\gamma, \kappa$ reduce cleanly to `Time + Ah`. |
| **NASA (`PCoE`)** | 23 | 0.1968 | 0.1953 | +0.0015 | 34.8% | 0.5009 | **NULL:** Global population scale varies sharply across `4°C/24°C/43°C` cells until conditioned per cell. |
| **XJTU (`NCM`)** | 55 | 0.0562 | **0.0512** | +0.0050 | 20.0% | 6.19e-7 | **FAILS linear fit:** Fixed unregularized Arrhenius+DoD adds variance without cell-level rate state. |
| **MIT (`445MB`)** | 141 | 0.0426 | **0.0391** | +0.0036 | 19.1% | 1.48e-16 | **FAILS linear fit:** Constant `DoD = 1.0` across all cycles renders $\gamma\,\text{DoD}$ redundant with cycle count. |

> [!NOTE]
> Honest finding: Eq 1's thermal/DoD weighting produces large gains ONLY when operational depth-of-discharge varies across cells (`CALCE`: $-3.79\%$ MAE reduction, $p=0.0023$), whereas on homogeneous fixed-DoD lab cycling (`MIT`, `XJTU`, `JU325`) linear `Time + Ah` suffices unless paired with per-cell adaptive rate states.

---

## 2. Four Independent Probabilistic Estimator Comparison (5-Fold Cell CV)

Notice `xgboost`/`lightgbm` are absent in `.venv`; `gbdt_conformal` uses scikit-learn `GradientBoostingRegressor` (median/squared + quantile loss + cell-grouped split conformal). Quick diagnostic noise floors $\hat{\sigma}_{\text{quick}}$ calibrated strictly out-of-fold on training cells: `MIT = 0.0222`, `JU325 = 0.0270`, `XJTU = 0.0405`, `CALCE = 0.0799`, `NASA = 0.0800`.

| Cohort | $N$ | `gbdt_conformal` MAE / NLL / Cov95 | `matern_gpr` MAE / NLL / Cov95 | `kalman_drift` MAE / NLL / Cov95 | `ec_ssm` MAE / NLL / Cov95 |
|---|---:|---|---|---|---|
| **MIT Cleaned (`445MB`)** | 141 | **0.0056** / **-2.997** / **0.995** | 0.0112 / -2.482 / 0.939 | 0.0086 / -2.396 / 0.872 | 0.0150 / -2.354 / 0.949 |
| **JU325 (`RPT`)** | 180 | 0.0126 / -1.884 / **0.999** | 0.0124 / -2.282 / **0.959** | **0.0107** / **-2.294** / 0.880 | 0.0156 / -1.849 / 0.883 |
| **XJTU (`NCM`)** | 55 | **0.0053** / -2.774 / 1.000 | 0.0082 / **-2.854** / **0.969** | 0.0123 / -1.946 / 0.777 | 0.0219 / -2.172 / **0.948** |
| **CALCE (`LCO`)** | 18 | 0.0341 / **-1.407** / **0.985** | 0.0357 / -0.606 / 0.849 | **0.0265** / +1.866 / 0.794 | 0.0350 / -0.810 / 0.846 |
| **NASA (`PCoE`)** | 23 | 0.0426 / -1.123 / **0.999** | 0.0193 / **-1.649** / **0.938** | **0.0166** / +1.326 / 0.847 | 0.0262 / -1.210 / 0.885 |

**Key Pre-Scheduling Takeaways:**
1. Every estimator has distinct failure/strength profiles: `gbdt_conformal` achieves top in-distribution accuracy on large cohorts (`MIT`, `XJTU`) with conservative conformal coverage (`99.4%–100%`), whereas `matern_gpr` and `ec_ssm` remain stronger or better calibrated on sparse multi-year data (`JU325 NLL = -2.282`) and smaller thermal cohorts (`NASA GPR MAE = 0.0193, NLL = -1.649`), while `kalman_drift` yields competitive point accuracy but under-covers (`77.7%–88.0%`) with positive NLL on nonstationary `CALCE`/`NASA`.
2. Therefore Stage 2–4 MUST test the **DR-VIO scheduler across ALL 4 estimators independently** rather than hiding behind a weak baseline or tuning only for `EC-SSM`.
