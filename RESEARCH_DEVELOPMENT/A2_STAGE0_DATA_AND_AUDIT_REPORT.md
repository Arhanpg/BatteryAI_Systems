# Candidate A2 Stage 0 — Local Data Ecosystem Audit, Cleaned 445 MB MIT Verification & Methodological Corrections

**Programme:** *Risk-Budgeted Active Battery Diagnostic Scheduling Under Sparse and Nonstationary Battery Observations* (`DR-VIO`, Candidate A2)  
**Audit Date:** 2026-12-06  
**Codebase Fixes Applied:** `src_v2/models/intermittent_anchor_em.py` (`converged=bool(converged)` only; removed `or len(ll_trace) >= 2` false convergence flag), `src_v2/ingest/mit_cleaned_445mb.py`, `src_v2/ingest/additional_cohorts.py`, `src_v2/ingest/a2_stage0_manifest.py`.

---

## 1. Audited Local Cohort Manifest (Independent Physical Cells, Never Pooled)

Unlike prior document drafts that referenced unverified pooled cell counts (e.g., $N=228$ across heterogeneous sources) or external datasets absent locally, every cohort verified below is kept **strictly separated by lab, chemistry, nominal capacity, and diagnostic cadence**:

| Cohort | Origin File | Independent Physical Cells | Retained Rows / Checkpoints | EOL $\le 0.80$ Cells | Quick Diagnostic / Covariate Signals | Full RPT Ground Truth |
|---|---|---:|---:|---:|---|---|
| **XJTU (`NCM523`)** | [event_segments.parquet](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/event_segments.parquet) | **55** | 38,248 (14,163 diag) | 38 | Partial voltage/duration/RW cycles (`e=2,3,4`) | `[test capacity]` (`e=0,1`) |
| **CALCE (`CS2/CX2 LCO`)** | [event_segments.parquet](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/event_segments.parquet) | **19** | 49,469 valid (18,532 diag) | 18 | Restricted voltage window cycling (`CS2_5/6/24/25`) | Full `0.2C`/`0.5C` RPT (`e=0,1`) |
| **MIT Cleaned (`445 MB` Legacy File)** | [model_ready_all_sources.parquet](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase1/model_ready_all_sources.parquet) | **141** | 117,716 / 117,729 | **39** (5-consec) | `internal_resistance_ohm` (`ir_available=True`), `charge_duration_min`, `qdlin_variance`, `dqdv_peak_voltage`, `temp_mean_c` | Withheld cycle `discharge_capacity_ah` ($h_t = Q_t / Q_0$) |
| **JU325 Joule Declassified** | `D:\Battery datasett\MIT Standford\ju325-osfstorage-archive.zip` | **189** (180 $\ge 8$ RPTs) | 9,365 | **95** | Real **`Res_SS`** (steady-state $R$) + **`RPT_HighC`** fast check + `Calendar_DateTime(days)` | Repeat **`RPT0.2C_{0,1,2}`** mean (repeatability SD = `0.00239 Ah`) |
| **NASA PCoE (`18650`)** | `D:\Battery datasett\Battery dataset opensource code\Nasa-Battery-main.zip` | **23** (single-temp aging of 34 raw) | 1,965 | **15** | Prior **EIS** `Re` & `Rct`, charge/discharge temps (`4°C` [9], `24°C` [10], `43°C` [4]) | Full constant-current discharge `Capacity` |
| **Absent Locally (Never Fabricated)** | `RWTH`, `PPL`, `Oxford OBDD1`, `NASA RW 28-cell`, Physical E2W Pack Telemetry | **0** | 0 | 0 | None on local disk (`Oxford-Lithium-Ion-Battery-SOC-prediction-AI-main.zip` has only notebooks/PNGs) | — |

> [!IMPORTANT]
> Machine-readable cohort manifest: [a2_cohort_manifest.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/a2_cohort_manifest.csv) and [stage0_cohort_audit.json](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage0_cohort_audit.json).

---

## 2. Forensic Audit of the 445 MB File (`outputs/phase1/model_ready_all_sources.*`)

Direct inspection verified that `.csv` (`466,684,923 B`) and `.parquet` (`190,457,694 B`) contain identical MIT records (`117,729` rows, `141` cells across `2017-05-12` [46], `2018-02-20` [47], `2018-04-03_varcharge` [2], `2018-04-12` [46], max difference `0.0 Ah`). Raw `archive.zip` was deleted externally for disk storage; auditing the cleaned 445 MB MIT subset revealed both high core utility and four concrete defects that had to be repaired before modeling:

1. **Unflagged Single-Cycle Integration Spikes (`13` rows / `10` cells):** `soh > 1.08` up to `2.6995` (`2.884 Ah` on a `1.1 Ah` A123 cell, at e.g. `2017-05-12_0 cyc 12`, `2017-05-12_18 cyc 40`, `2018-02-20_{22,23,35..40} cyc 99/100/101/1000`). All 13 passed legacy `qc_included_model_ready=True` without quarantine. Quarantining them retains **`117,716 / 117,729` (99.989%)** clean rows in `[0.7464, 1.0495]` SOH with zero duplicate `(cell_id, cycle_index)` pairs and strictly monotonic cycles.
2. **Zero-Ohm Internal Resistance Placeholders (`5,976` rows / `25` cells):** `internal_resistance_ohm == 0.0` occurs on `4,904` rows in `2018-02-20`, `1,053` rows (100%) in `2018-04-03_varcharge`, and `19` rows in `2017-05-12`. Treating `0.0` as physical resistance corrupts quick-test features; [mit_cleaned_445mb.py](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/ingest/mit_cleaned_445mb.py) masks all `<= 0` entries to `NaN` with explicit boolean flag `ir_available`.
3. **Duration Unit Mislabeling (`_s` Suffix):** `charge_duration_s`, `cc_duration_s`, and `cv_duration_s` have batch medians of `24.2–34.0`, `15.9–27.2`, and `7.1–17.1` — **minutes**, not seconds — and are explicitly converted to `*_duration_min` (hours = `/60`) for exposure integration.
4. **Target / Future Leakage Columns Stripped:** The legacy 106-column table embeds `eol_cycle`, `eol_observed`, `rul_cycles`, `soh`, `soh_relative_baseline`, `capacity_slope_20_cycle`, and `internal_resistance_change_ohm` alongside features. All 18 prohibited columns are verified absent from causal inputs, and legacy `CALCE`/`XJTU` rows inside the 445 MB file are **never** used (`CALCE` median `soh=0.3023` due to Arbin cumulative/partial-cycle bugs; `XJTU` has `7,319` rows `>1.05`).

---

## 3. Methodological & Literature Corrections to the 94-Page TTE Topic Document

Before launching Stage 1–6 experiments, several assumptions in the 94-page TTE planning document are corrected on record:

1. **No Synthetic Cohort Pooling:** Heterogeneous chemistries (`LFP`, `NCM523`, `LCO`, `JU325` multi-tier, `NASA` thermal) are **never** pooled into a fake single `N=228` sample for parametric inference or shared thresholds. All paired policy comparisons are run within homogeneous cohorts at the **independent physical cell level** ($N_{\text{MIT}}=141$, $N_{\text{JU325}}=180\text{--}189$, $N_{\text{XJTU}}=55$, $N_{\text{NASA}}=23$, $N_{\text{CALCE}}=18\text{--}19$).
2. **Conservative Statistical Power Reality:** Under paired Wilcoxon signed-rank tests with `Holm-Bonferroni` control across independent cells, large-N power claims depend on paired cell variance rather than checkpoint count $T_i$: with $N=39\text{--}141$ cells on MIT and $N=95\text{--}189$ on JU325, medium-to-large cell-level effect sizes ($d \ge 0.45$) achieve $>80\%$ power, whereas smaller shifts ($N=19$ CALCE, $N=24$ XJTU B4–B6) require larger effects ($d \ge 0.65$) and must not be overclaimed.
3. **Lab Data Does Not Directly Prove E2W Fleet ROI:** Static lab cycling lacks physical roadside courier swap queues and field sensor faults. Therefore:
   - Stages 2–4 evaluate real diagnostic replay directly on lab cells (`MIT`, `JU325`, `XJTU`, `CALCE`, `NASA`);
   - Stage 5 models a discrete-event 50–100 pack swapping station across **three explicitly labeled cost sensitivity scenarios** (`conservative`, `base`, `severe`);
   - Stage 6 delivers an embedded HIL timing benchmark (`<5 ms` CPU budget) and 48–72 V E2W protocol spec without claiming physical E2W fleet trial results.
4. **Adaptive Conformal Selection-Bias Risk:** Updating online adaptive conformal residuals **only** on policy-triggered RPTs introduces biased coverage under covariate shift; Stage 2 & 4 explicitly compare **Triggered-Only ACI** vs **Random Diagnostic-Audit Quota ACI** ($p_{\text{audit}} = 5\%$).
5. **Quick-Test Observation Noise Is Real (`JU325`, `NASA`, `MIT`):** Prior-art comparisons (e.g., Oxford 8-cell risk-aware maintenance) often treat checks as uniform or noiseless. `JU325` gives direct 3-repeat `RPT0.2C` repeatability (`SD = 0.00239 Ah`, `0.156%` relative) alongside genuine fast resistance (`Res_SS`) & high-C (`RPT_HighC`) check-ups, while `NASA` adds EIS `Re`/`Rct` across `4°C`, `24°C`, and `43°C`.
