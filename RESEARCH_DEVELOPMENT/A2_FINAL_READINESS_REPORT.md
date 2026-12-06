# Candidate A2 Final Research Readiness & Forensic Audit Summary

**Programme Title:** *Risk-Budgeted Active Battery Diagnostic Scheduling Under Sparse and Nonstationary Battery Observations* (`DR-VIO`)  
**Decision Status:** **CONDITIONAL GO FOR IEEE TTE MANUSCRIPT PREPARATION** (on multi-lab diagnostic replay, distribution-shift robustness, and depot queue control — explicitly scoped against unverified field claims until 48–72 V E2W hardware tests run)

---

## 1. Resolution of the 445 MB MIT File & Full Local Dataset Audit

1. **MIT Dataset inside [model_ready_all_sources.parquet](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase1/model_ready_all_sources.parquet) / `.csv` (445.07 MB):**
   - Verified **not missing**: contains **`117,729` rows across `141` MIT cells** (`2017-05-12` [46], `2018-02-20` [47], `2018-04-03_varcharge` [2], `2018-04-12` [46]), with `.csv` and `.parquet` matching at `0.0 Ah` max difference.
   - **Four real quality defects audited and repaired in [mit_cleaned_445mb.py](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/ingest/mit_cleaned_445mb.py):**
     1. **Quarantined `13` unflagged integration-spike rows** (`soh > 1.08`, max `2.6995` across `10` cells — none caught by `qc_included_model_ready=True`), retaining **`117,716 / 117,729` (`99.989%`)** monotonic cycles in `[0.7464, 1.0495]` SOH (`39` reaching 5-consecutive `<= 0.80` EOL).
     2. **Masked `5,976` `internal_resistance_ohm == 0.0` placeholder rows** across `25` cells as `NaN` with explicit `ir_available = False`.
     3. **Fixed duration unit label** (`*_duration_s` medians of `24.2–34.0` were minutes -> `*_duration_min`).
     4. **Stripped all 18 post-hoc/target leakage columns** (`eol_*`, `rul_*`, `soh*`, `capacity_slope_20_cycle`, `internal_resistance_change_ohm`, `baseline_capacity_ah`), while continuing to reject legacy `CALCE`/`XJTU` rows inside the 445 MB file in favor of raw-ingested [event_segments.parquet](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/event_segments.parquet).
2. **Additional Real Multi-Diagnostic Archives Discovered & Verified Locally:**
   - **JU325 (`ju325-osfstorage-archive.zip`):** `232` raw cells (`189` with $\ge 6$ RPTs, `180` with $\ge 8$ RPTs, up to `4,994` calendar days, `95` reaching EOL $\le 0.80$) containing 3 repeat `RPT0.2C` tests (`SD = 0.00239 Ah`, `0.156%` relative), `RPT_HighC`, and `Res_SS` quick resistance diagnostics.
   - **NASA PCoE (`Nasa-Battery-main.zip`):** `23` clean single-temperature aging cells (`4°C` [9], `24°C` [10], `43°C` [4], `15` reaching EOL $\le 0.80$) with EIS `Re`/`Rct` quick checks (`12` mixed-load/mixed-temp confounding cells quarantined).
   - **Verified Absent Locally (Never Fabricated):** `RWTH`, `PPL`, `Oxford OBDD1`, `NASA RW 28-cell`, and physical 48–72 V E2W pack logs.
3. **Codebase Bug Fix Applied:** Fixed `converged=bool(converged)` in [intermittent_anchor_em.py](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/models/intermittent_anchor_em.py#L299-L301) (removed `or len(ll_trace) >= 2`).

---

## 2. Executive Synthesis of Experimental Results (Stages 0–6)

1. **Stage 1 (`D_{i,t}` & 4 Independent Estimators):**
   - **Eq 1 Exposure Index:** Significantly reduces out-of-sample fade error on mixed-DoD `CALCE` (`0.0790` vs `0.1169`, `p=0.0023`, `77.8%` win rate), is neutral on `JU325` (`p=0.97`), and adds variance on fixed-DoD `MIT`/`XJTU` without cell-level rate adaptation.
   - **4 Independent Estimators:** Verified across all 5 cohorts without `xgboost`/`lightgbm` (scikit-learn `GradientBoostingRegressor` + Conformal, `MaternGPR`, `KalmanDrift`, `EC-SSM`), with MAE `0.0056–0.0150` on `MIT`, `0.0107–0.0156` on `JU325`, `0.0053–0.0219` on `XJTU`, `0.0166–0.0426` on `NASA`, and `0.0265–0.0357` on `CALCE`.
2. **Stage 2 (8 Policies × 4 Estimators Replay):**
   - `risk_budgeted_dr_vio` decisively passes both efficiency benchmarks ($\ge 25\%$ RPT reduction and $\ge 20\%$ combined cost reduction, `p_holm < 0.01`) on **`XJTU`** (`-68.1%` to `-68.9%` cost, `-74.5%` to `-79.4%` RPT across all 4 estimators), **`NASA`** (`-25.1%` to `-34.3%` cost, `-32.7%` to `-60.7%` RPT across EC-SSM/GPR/Kalman), **`MIT + ec_ssm`** (`-20.0%` cost, `-77.6%` RPT, `p_holm = 1.7e-13`), and **`CALCE + ec_ssm`** (`-45.5%` cost, `p_holm = 0.0029`).
   - **Honest Failure Mode Documented:** On `JU325`'s ~6-month (`185 day`) intervals, pure 1-step VOI under-triggers prior to sudden knees (`2.84%` false-safe vs `fixed_ah` `0.37%`), while still improving `+28% to +44.5%` over unbudgeted `myopic_expected_voi` thanks to the anti-selection-bias random audit quota (`p_audit = 5%`).
3. **Stage 3 & 4 (Ablations, Selection Bias, & Distribution Shifts):**
   - **Selection-bias audit proof:** Removing `p_audit = 5%` inflates `JU325` cost `+60.9%` (`0.457 -> 0.735`), increases false-safe rate to `5.85%`, and degrades coverage (`0.662` on `JU325`, `0.650` on `XJTU`). Removing quick tests raises `MIT` cost `+21.8%`. Shuffled/reversed/persistence controls fail as expected.
   - **Cold/OOD rescue (`NASA 24°C -> 4°C`):** `risk_budgeted_dr_vio` cuts average cost by **`-81.6%`** (`0.1629` vs `0.8868` `fixed_time`) and crushes `gbdt_conformal` OOD false-safe failures from **`18.72%` down to `0.00%`** via ACI residual escalation (`Cov95: 0.200 -> 0.743`). Cross-chemistry `MIT -> XJTU` (`-74.8%` cost, `-84.9%` RPT), `XJTU B1-3 -> B4-6` (`-59.5%` cost, `-78.2%` RPT), and `+5% Ah` bias (`-73.2%` cost) remain robust.
4. **Stage 5 & 6 (Depot Queue Simulator & E2W HIL Controller):**
   - Under congested 100-pack / 3-bay depot limits (`severe_congested_peak`), `queue_aware_dr_vio` reduces combined cost by **`-87.1%` to `-91.0%`** on `MIT_Fleet` (`0.0607` vs `0.470–0.671`, `-65%` bay hours, `47` vs `3,240–3,456` queue deferrals) and **`-16% to -22%`** on `JU325_Fleet` (`1.754` vs `2.034–2.240`).
   - `E2WHILController` achieves **`0.131 ms` mean / `0.336 ms` P99** CPU latency (`< 5 ms` target) with verified deterministic thermal/imbalance safety overrides.

---

## 3. Deliverable Artifacts Created Under `RESEARCH_DEVELOPMENT/`, `src_v2/`, & `outputs_v2/`

- **Stage Reports:** [A2_STAGE0_DATA_AND_AUDIT_REPORT.md](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/A2_STAGE0_DATA_AND_AUDIT_REPORT.md), [A2_STAGE1_ESTIMATOR_BENCHMARK.md](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/A2_STAGE1_ESTIMATOR_BENCHMARK.md), [A2_STAGE2_SCHEDULING_RESULTS.md](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/A2_STAGE2_SCHEDULING_RESULTS.md), [A2_STAGE3_4_ABLATIONS_AND_SHIFTS.md](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/A2_STAGE3_4_ABLATIONS_AND_SHIFTS.md), [A2_STAGE5_6_DEPOT_SIM_AND_E2W_HIL.md](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/A2_STAGE5_6_DEPOT_SIM_AND_E2W_HIL.md).
- **Figures (`outputs_v2/a2_figures/`):** [fig1_stage1_estimator_comparison.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig1_stage1_estimator_comparison.png), [fig2_stage2_policy_cost_and_rpt_reduction.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig2_stage2_policy_cost_and_rpt_reduction.png), [fig3_stage3_4_ablations_and_shifts.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig3_stage3_4_ablations_and_shifts.png), [fig4_stage5_depot_queue_and_hil.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig4_stage5_depot_queue_and_hil.png).
- **Unit & Integration Tests:** [test_a2_dr_vio.py](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_a2_dr_vio.py) (`tests_v2` suite).
