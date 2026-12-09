# Phase 4 Experiment Report: Calibration Audit, Failure Dissections, & Ablations A–G

**Branch:** `research/tte-offline-strengthening`  
**Execution Time:** `290.87 s` (CPU, 8 workers, `93,168` passive risk steps + `3,716` ablation trajectories)  
**Phase 4 Disposition:** **PASS** *(Calibration reliability/ECE/Brier, train-only conformal & Platt recalibration, MIT `2018-02-20` & XJTU `Batch-1..6` dissections, cross-cohort ablations A–G, and deterministic cell trajectories completely documented)*

---

## 1. Step 4.1 — Uncertainty & Risk Calibration (`UNCERTAINTY_CALIBRATION_RESULTS.csv`, `RISK_CALIBRATION_RESULTS.csv`)

1. **Raw Coverage & Mis-Specification:** Raw passive `95%` intervals under-cover on sparse/shifted cohorts (`JU325` `gbdt`: `57.7%`, `gpr`: `58.6%`; `NASA` `ec_ssm`: `67.8%`, `gpr`: `68.0%`) while dramatically over-covering on `MIT` & `XJTU` (`ec_ssm`: `99.8%` / `100.0%`, `kalman_drift`: `99.99%` on MIT).
2. **Train-Only Conformal Scaling ($s_{\mathrm{cal}}$):** Estimating $s_{\mathrm{cal}}$ on inner validation cells pulls `95%` coverage toward nominal `0.95` across nearly all `(cohort, estimator)` cells (`JU325 ec_ssm`: `0.900 -> 0.950`; `gbdt`: `0.577 -> 0.898`; `NASA ec_ssm`: `0.678 -> 0.922`; `XJTU ec_ssm`: `1.000 -> 0.941` with `23%` narrower width).
3. **Future Threshold-Crossing Risk Calibration (`rho_joint(H=3)`):** Train-only Platt scaling slashes **ECE** (`MIT ec_ssm`: `0.263 -> 0.0064`; `XJTU ec_ssm`: `0.270 -> 0.0164`; `JU325 gbdt`: `0.356 -> 0.0869`; `CALCE ec_ssm`: `0.167 -> 0.095`) and improves Brier score across every well-populated cohort (`JU325`, `MIT`, `XJTU`). (`NASA` `23` cells show slight out-of-fold Platt variance across heterogeneous 4C/24C/43C regimes: `0.193 -> 0.201`).
4. **Does Calibration Improve Scheduling (`CALIBRATION_SCHEDULING_IMPACT.csv`)?**
   - **Yes for `MK-RCS` with under-covering models (`JU325 ec_ssm`: `0.1528 -> 0.1380`, FS `0.53% -> 0.32%`; `MIT gbdt`: `0.1213 -> 0.0931`, FS `0.65% -> 0.16%`)**; **neutral/helpful on `MIT ec_ssm`** (`0.1427 -> 0.1361`).
   - **Harmful if blind-applied to `uncertainty_threshold` (`MIT gbdt` explodes to `100%` RPT -> `0.3558`; `NASA ec_ssm` -> `0.3447`)** or when shrinking an already-cautious prior on `XJTU` (`0.0811 -> 0.1309`, FS `0.00% -> 0.59%`).

![Calibration Diagnostics](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/CALIBRATION_DIAGNOSTIC_PLOTS.png)

---

## 2. Steps 4.2 & 4.3 — Named Policy Loss Dissections (`MIT` & `XJTU`)

- **MIT (`MIT_FAILURE_ANALYSIS.md`):** Loss of `ec_ssm MK-RCS` (`0.1427`) vs `UNC` (`0.0821`) is localized strictly to **`2018-02-20`** (`0.2333` vs `0.0893`) during late-life rapid knees (`0.023–0.029` vs `0.068–0.081` on the other 3 batches). Disabling noisy quick tests (`F1`) flips `MK-RCS` to **`0.0731`** (`0.15%` FS), beating `UNC`.
- **XJTU (`XJTU_POLICY_ANALYSIS.md`):** Loss vs `myopic_1step_voi` (`0.0811` vs `0.0675`) occurs uniformly across all 6 batches (`0.00%` FS for both) because free continuous telemetry + conservative `ec_ssm` risk + physical blind guard trigger `~4.4%` extra `full_rpt` without reducing decision errors.

---

## 3. Step 4.4 — Systematic Ablations A–G Across 4 Cohorts (`ABLATION_CONFIDENCE_INTERVALS.csv`, `ec_ssm`)

Positive `ΔCost = Ablated − Full MK-RCS` indicates that **the full component improves performance**; negative means removing/simplifying helps:

| Ablation (`ec_ssm`) | `JU325` ΔCost [95% CI] (ΔFS%) | `MIT` ΔCost [95% CI] (ΔFS%) | `XJTU` ΔCost [95% CI] (ΔFS%) | `NASA` ΔCost [95% CI] (ΔFS%) |
| --- | --- | --- | --- | --- |
| **A: No Joint Path Risk** | -0.0103 [-0.019, -0.003] (0.00%) | **+0.0413** [+0.019, +0.067] (+0.36%) | +0.0090 [-0.006, +0.035] (+0.11%) | -0.0044 [-0.034, +0.021] (-0.04%) |
| **B: No CVaR Shortfall** | -0.0003 [-0.001, 0.000] (0.00%) | 0.0000 [0.000, 0.000] | **+0.0080** [-0.005, +0.033] (+0.10%) | -0.0002 [0.000, 0.000] |
| **C: Fixed Dual $\lambda$** | +0.0006 [-0.002, +0.004] (+0.01%) | +0.0005 [0.000, +0.001] | +0.0224 [-0.004, +0.074] (+0.21%) | +0.0004 [0.000, +0.001] |
| **D: No Physical Blind Guard** | **+0.1826** [+0.090, +0.288] (**+1.69%**) | **+0.0392** [+0.013, +0.069] (**+0.41%**) | **-0.0053** [-0.008, -0.003] (0.00%) | -0.0030 [-0.005, -0.001] (0.00%) |
| **E: Horizon $H=1$ Myopic** | -0.0097 [-0.021, +0.001] (-0.02%) | **+0.0395** [+0.018, +0.065] (**+0.34%**) | +0.0204 [-0.007, +0.061] (+0.22%) | -0.0119 [-0.035, 0.000] (-0.10%) |
| **F1: Remove Quick Test** | **+0.0167** (`+20.3 h`, `p=3.8e-15`) | **-0.0696** [-0.112, -0.031] (**-0.78%**) | *(N/A)* | -0.0167 [-0.045, +0.003] (-0.17%) |
| **F2: Remove Res Check** | -0.0026 [-0.009, +0.003] | *(N/A)* | *(N/A)* | *(N/A)* |
| **G: No ACI Calibration** | +0.0003 [-0.001, +0.002] | +0.0049 [-0.008, +0.021] (+0.05%) | **+0.0053** [+0.003, +0.008] | -0.0115 [-0.035, +0.001] (-0.10%) |
| **G2: Train-Cal $\sigma$ (`s_cal`)** | **-0.0148** [-0.042, +0.009] (-0.21%) | **-0.0066** [-0.033, +0.017] (-0.07%) | +0.0498 [+0.007, +0.107] (+0.59%) | +0.0048 [-0.031, +0.033] (-0.17%) |

![Phase 4 Component Ablations](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/PHASE_4_ABLATIONS.png)

---

## 4. Step 4.5 — Representative Cell Trajectories (`CELL_TRAJECTORY_CASE_STUDIES.png`)

Selected deterministically by cohort/training rules:
1. **Success Case (`JU325:C00221`, median EOL-crossing calendar interval):** `MK-RCS` pairs `Quick Test` checks during slow drift with dense RPT confirmation exactly as SOH approaches $0.80$, achieving **Cost = `0.093` (`0` FS)** vs. `UNC` **`0.277`** (unnecessary high-cost periodic false alarms).
2. **Failure / Regime Boundary Case (`MIT:2018-02-20_..._0`, first EOL cell in stress batch):** Rapid late-life capacity drop is tracked by noisy `Quick Test` charge proxies (`1.2` bay-h total, `FS = 2`, Cost = `0.739`), whereas `UNC` triggers `full_rpt` whenever uncertainty crosses `0.016` (`28.0` bay-h, `FS = 0`, Cost = `0.085`).

![Cell Trajectories](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/CELL_TRAJECTORY_CASE_STUDIES.png)

---

## 5. Gate 4 Assessment & Phase 5 Go/No-Go
- **Gate 4 Disposition:** **PASS.** Every success (`JU325` blind guard `-0.183` cost, `MIT` joint-path `-0.041`), calibration gap (Platt ECE reduction across cohorts), and simpler-policy win (`MIT 2018-02-20` quick proxy shift, `XJTU` free-telemetry 1-step VOI regime) has a measured causal explanation.
- **Recommendation:** **PROCEED TO PHASE 5** (`doi:10.34810/DATA2395` external WLTP battery-pack audit & validation).
