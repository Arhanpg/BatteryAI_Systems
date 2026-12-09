# Phase 3 Experiment Report: Cost Sensitivity & Effort-vs-Risk Pareto Frontiers

**Branch:** `research/tte-offline-strengthening`  
**Config Reference:** `configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json` (`sha256=0aae56585c7cb06b2cfeb31839663819c3dcdaeabcbefa00268f3bdd9f5e7e79`)  
**Phase 3 Disposition:** **PASS WITH LIMITATIONS** *(All 13 re-selected cost scenarios across 5 cohorts × 4 estimators and 290+ cohort-specific Pareto operating configurations executed and verified; MK-RCS shows robust Pareto & cost dominance on sparse/multi-action `JU325` and `XJTU+kalman`, lower combined cost via reduced false alarms on `NASA+ec_ssm`, and clear Pareto/cost losses on `MIT` and `XJTU+ec_ssm`, carried to Phase 4 dissection)*

> **Cost Scenario Assumption Disclaimer:** All penalty parameters ($c_{\mathrm{FS}} \in \{4,8,12,20,30\}$, $c_{\mathrm{FA}}=2.0$) and diagnostic costs ($c_{\mathrm{full}}=0.35$, $c_{\mathrm{quick}}=0.08$, $c_{\mathrm{res}}=0.03$, scaled by $m_{\mathrm{test}} \in \{0.5, 1.0, 2.0\}$ and quick ratios $\{0.25\times, 2.50\times\}$) are **dimensionless relative scenario assumptions** for algorithmic trade-off analysis, NOT empirical warranty tariffs or commercial lab prices.

---

## 1. False-Safe Penalty Sweep ($c_{\mathrm{FS}} \in \{4, 8, 12, 20, 30\}$, Retuned per Fold)

Every scenario re-runs inner training-only `(horizon_H, risk_epsilon)` selection before untouched outer-test replay:

| Cohort | $c_{\mathrm{FS}}$ | Best `ec_ssm` Policy | `ec_ssm` MK-RCS Cost | Best Simpler Cost | `ec_ssm` MK-RCS FS% (`<=1%`?) | MK-RCS Hours | Best `kalman_drift` Policy |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| `JU325` | 4 | **MK-RCS** | **0.1004** | `UNC` (0.1500) | **0.67%** (Yes) | 21.97 | **MK-RCS** (0.091) |
| `JU325` | 8 | **MK-RCS** | **0.1298** | `UNC` (0.1935) | **0.58%** (Yes) | 22.42 | **MK-RCS** |
| `JU325` | 12 | **MK-RCS** | **0.1528** | `UNC` (0.2312) | **0.53%** (Yes) | 22.29 | **MK-RCS** (0.1154, 0.24%) |
| `JU325` | 20 | **MK-RCS** | **0.1923** | `UNC` (0.2847) | **0.52%** (Yes) | 22.92 | **MK-RCS** |
| `JU325` | 30 | **MK-RCS** | **0.2478** | `UNC` (0.3185) | **0.52%** (Yes) | 23.56 | **MK-RCS** (0.14% FS) |
| `MIT` | 4 | **MK-RCS** | **0.0692** | `VOI` (0.0727) / `UNC` (0.0777) | **0.97%** (Yes) | 12.80 | `VOI` |
| `MIT` | 12 | **`UNC`** | 0.1427 | **`UNC` (0.0821)** | **0.93%** (Yes) | 12.84 | `VOI` (0.0676) |
| `MIT` | 30 | **`UNC`** | 0.2980 | **`UNC` (0.088)** | **0.9%–1.0%** (Borderline) | ~12.8 | `VOI` |
| `NASA` | 4..30 | **MK-RCS** (all 5) | **0.080..0.155** | `Fix` / `VOI` | **0.3%–0.5%** (Yes) | ~53.8 | **MK-RCS** |
| `XJTU` (0.85) | 4..30 | **`VOI`** (all 5) | 0.073..0.104 | **`VOI` (0.04..0.07)** | **0.0%–0.2%** (Yes) | ~46.5 | **MK-RCS** (wins `c_FS >= 8`) |
| `CALCE` | 12..30 | **MK-RCS** (`c_FS>=12`) | **0.219..0.265** | `VOI` (0.240..0.31) | **0.16%–0.17%** (Yes) | 101.5–103.4 | `VOI` / `MK-RCS` |

---

## 2. Diagnostic Cost Multipliers & Quick-vs-Full Price Ratio (`DIAGNOSTIC_COST_SWEEP.csv`)

### 2.1 Uniform Diagnostic Multiplier $m_{\mathrm{test}} \in \{0.5, 1.0, 2.0\}$ (`ec_ssm`)
- **`JU325_JOULE_RPT`:** `MK-RCS` achieves **lowest combined cost across all multipliers** (`0.122`, `0.153`, `0.216` vs `UNC` `0.207`, `0.231`, `0.280`), maintaining `0.53%–0.6%` FS (`<1%` target).
- **`NASA_PCOE`:** `MK-RCS` keeps lowest combined cost (`0.0901`, `0.1095`, `0.1437`) across $m_{\mathrm{test}} \in \{0.5, 1.0, 2.0\}$ while adaptively shedding bay hours (`59.1 -> 53.8 -> 47.0 h`) at constant `0.33%` FS, whereas `VOI` cuts effort so steeply (`31.3 -> 21.9 -> 14.3 h`) that FS triples (`0.23% -> 0.85%`).
- **`CALCE_LCO`:** When full tests become $2\times$ expensive (`c_full = 0.70`), `MK-RCS`'s high RPT rate (`33.2%`, `73.9 h`) yields higher combined cost (`0.4140`) than `VOI` (`0.3642`, `62.2 h`) and narrows the advantage against `fixed_time` (`0.5428`).

### 2.2 Quick-vs-Full Relative Price Shift (`quick_mult in {0.25, 2.50}`, `c_full=0.35`, `ec_ssm`)
- **`JU325`:** As quick tests become $10\times$ more expensive (`0.02 -> 0.20`), `MK-RCS` smoothly reallocates demand away from `res_check` (`3.10% -> 0.95%`) and `quick_test` (`23.7% -> 21.4%`) toward slightly more `full_rpt` (`10.4% -> 11.3%`), holding cost at `0.1494 -> 0.1776` (`0.53%–0.61%` FS) vs `VOI` spiking to `0.6444` (`4.90%` FS).
- **`MIT` & `NASA`:** Reducing `c_quick` from `0.20` to `0.02` increases `quick_test_rate` on both `MIT` (`12.1% -> 12.6%`) and `NASA` (`1.71% -> 2.52%`), though `UNC` (`MIT`) continues to dominate by relying strictly on full RPTs at high effort (`40.1 h`).

---

## 3. Two-Dimensional Grid (`c_FS x m_test`, 9 Scenarios per Pair, `COST_SENSITIVITY_HEATMAPS.png`)

Summary of `MK-RCS` lowest-cost win count across the `3 × 3 = 9` `(c_FS ∈ {4,12,30} × m_test ∈ {0.5,1,2})` grid:
- **`JU325_JOULE_RPT`:** `ec_ssm` **9/9**, `kalman_drift` **9/9**, `matern_gpr` **9/9**, `gbdt` **4/9**.
- **`NASA_PCOE`:** `ec_ssm` **9/9**, `kalman_drift` **8/9**, `matern_gpr` **6/9**, `gbdt` **3/9** *(note: beats comparators via combined FA+FS+test cost even when `VOI` uses fewer bay-hours)*.
- **`XJTU_NCM` (`0.85`):** `kalman_drift` **8/9**, `gbdt` **5/9**, `matern_gpr` **4/9**, **`ec_ssm` 0/9** (`VOI` wins 9/9 with `ec_ssm`).
- **`CALCE_LCO` (`N=18`):** `ec_ssm` **4/9**, `gbdt` **3/9**, `matern_gpr` **2/9**, `kalman_drift` **1/9**.
- **`MIT_CHARGE_QUICK`:** `matern_gpr` **3/9**, `gbdt` **2/9**, **`ec_ssm` 1/9**, **`kalman_drift` 1/9**.

![2D Cost Sensitivity Heatmaps](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_3_pareto_cost/COST_SENSITIVITY_HEATMAPS.png)

---

## 4. Effort-vs-Risk Pareto Frontiers vs. Predeclared 1% / 2% FS Targets (`PARETO_FRONTIER_RESULTS.csv`)

Evaluating all cohort operating configurations cleanly on `(diagnostic_effort_hours_per_cell, false_safe_rate)` against the preregistered **primary `1%` (`<= 0.01`)** and **secondary `2%` (`<= 0.02`)** targets:
1. **`JU325_JOULE_RPT`:** **13** cohort-global non-dominated points (**9** meet `<= 1%`). **`MK-RCS` (`kalman_drift`) owns the critical low-effort `<=1%` segment** (`20.1–21.3 h` for `0.14%–0.26%` FS), beating fixed/UNC until effort climbs above `43.4 h`.
2. **`MIT_CHARGE_QUICK`:** **13** non-dominated points (**12** meet `<= 1%`). **`myopic_1step_voi` (`kalman_drift`: `3.85–6.78 h`, `0.13%–0.89%` FS) and `UNC` (`35.2–46.1 h`, `0.00%–0.09%` FS) dominate most of the frontier**, with `MK-RCS` (`kalman_drift`, `18.81 h`, `0.11%` FS) occupying a single intermediate point and `MK-RCS` (`ec_ssm`, `12.8 h`, `0.93%` FS) **Pareto-dominated** by `kalman_drift + VOI` (`6.78 h`, `0.13%` FS).
3. **`NASA_PCOE`:** **8** non-dominated points (**6** meet `<= 1%`) — **all 8 belong to `myopic_1step_voi`** (`5.8–23.9 h`, `0.23%–1.47%` FS). Even though `MK-RCS` (`ec_ssm`) minimizes configured combined decision+FA+test cost, it is **Pareto-dominated in `(effort, FS)` space** because it spends `53.8 h` for `0.33%` FS while `VOI` reaches `0.23%–0.29%` FS in `21.9–23.9 h`.
4. **`XJTU_NCM` (`0.85`):** **8** non-dominated points (**5** meet `<= 1%`). **`MK-RCS` (`kalman_drift`) forms the `28.3–29.0 h` (`0.69%–0.74%` FS) frontier knee**, while `ec_ssm + VOI` dominates above `29.1 h` (`0.00%–0.22%` FS).
5. **`CALCE_LCO` (`N=18`):** **6** non-dominated points (all **6** `<= 1%`). `fixed_time` (`17.9–26.6 h`, `0.26%–0.36%` FS) anchors low effort while `MK-RCS` (`ec_ssm`, `101.5–103.4 h`, `0.16%–0.17%` FS) anchors minimal FS.

![Effort-vs-Risk Pareto Frontiers](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_3_pareto_cost/PARETO_FRONTIERS_BY_COHORT.png)

---

## 5. Gate 3 Assessment & Transition to Phase 4
- **Hypothesis H3 Verdict:** **Partially Supported (Strongly Regime-Dependent).** On sparse/multi-action `JU325`, `MK-RCS` is both cost-optimal (`9/9`) and Pareto-efficient across penalty & test-price shifts. On `MIT`, `NASA` (effort-only space), and `XJTU+ec_ssm`, simpler policies (`UNC` / `VOI`) lie on or dominate the Pareto frontier.
- **Recommendation:** **PROCEED TO PHASE 4** to diagnose uncertainty calibration, explain the `MIT` & `XJTU` regimes quantitatively, and quantify component ablations A–G.
