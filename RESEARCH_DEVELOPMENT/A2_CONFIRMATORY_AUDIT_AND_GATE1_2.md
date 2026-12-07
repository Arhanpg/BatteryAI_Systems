# A2 Confirmatory Audit, Measurement Validation (Gate B), and Gate 1–2 Remediation Report

## 1. Executive Summary
Following the 6 December 2026 research audit, all causal leakage, NASA EIS freshness/staleness representation, repeatability validation, and deterministic seeding issues were audited, fixed, and re-verified on live data:
- **Zero future-horizon normalization:** `_causal_fill` replaces backward/global median imputation with strictly causal forward-fill from past observations (`src_v2/scheduling_v2/manifest_and_data.py`).
- **Process-independent SHA-256 seeding (Audit 4E):** `stable_cell_seed(base_seed, cell_id)` replaces Python `hash()`, verified bit-identical across subprocesses with `PYTHONHASHSEED=1` vs `999`.
- **NASA EIS freshness & staleness (Audit 4C):** `load_nasa_pcoe_cohort` now extracts real timestamp deltas (`eis_fresh_at_step`, `eis_age_cycles`, `eis_age_hours`) and passes `quick_available_mask = eis_fresh_at_step` (`797 / 1,965` steps, `40.56%`). Stale carried-forward EIS cannot be scheduled as a fresh quick diagnostic.
- **JU325 3-repeat repeatability & 4-action physical validation (Gate B):** Extracted all 3 repeats of `Res_SS_{0,1,2}_D`, `RPT_HighC_{0,1,2}_D_capacity`, and `RPT0.2C_{0,1,2}_D_capacity` across `189` local JU325 cells (`9,365` rows).

## 2. Gate 7 Authoritative Reconciled Dataset Manifest & SHA-256 Hashes

| Artifact | SHA-256 Prefix (Full Hash in `confirmatory_manifest_audit.json`) |
| --- | --- |
| `data_v2/a2_mit_cleaned.parquet` | `a574b46b2ed833f085f8f8a266ef61253607a53531d71d9676f5143c6ee10d2f` |
| `data_v2/a2_ju325_rpt.parquet` | `dda766cd3f0b755ae7e781da242478f22156484bfda44cbe1afefd0a8b5a76ed` |
| `data_v2/a2_nasa_cycles.parquet` | `347ffefebc14ec4a2024a4258a942b12b4a72617cb7067a790687abf30384565` |
| `data_v2/event_segments.parquet` | `2d496ae955412c39aeb6bc85b80b4d32f425eceaac0f6d2f66f5c10d42d4291c` |

| Cohort | Included Cells | Steps | Primary $h_{\text{crit}}$ | Native EOL Rule & Count | Reconciliation |
| --- | ---: | ---: | ---: | --- | --- |
| `JU325_JOULE_RPT` | 180 | 9,306 | 0.80 | 2 consec <= 0.80 (`95`) | 232 raw -> 189 (>=6 RPT) -> 180 (>=8 RPT) |
| `MIT_CHARGE_QUICK` | 141 | 8,052 | 0.80 | 5 consec <= 0.80 (`0`; 39 ever <= 0.80) | Audited 445 MB cleaned archive (raw 8.37 GB deleted) |
| `NASA_PCOE` | 23 | 1,965 | 0.80 | 3 consec <= 0.80 (`15`; 16 ever <= 0.80) | 34 raw -> 23 single-temp (11 mixed excluded) |
| `XJTU_NCM` | 55 | 3,618 | 0.85 | 5 consec <= 0.85 (`0`; 19 at 2-consec; 1 <= 0.80) | 55 raw -> 55 valid; fold-local Batch-3 bridge |
| `CALCE_LCO` | 18 | 1,185 | 0.80 | 5 consec <= 0.80 (`17`) | 23 raw -> 4 quarantined -> 19 -> 18 valid (`CX2_32` excluded) |

## 3. Gate B Empirical Quick-Diagnostic Validation (`gate_b_measurement_validation.csv`)

| Cohort | Action Ontology | Avail. | Repeat SD (rel) | OOF RMSE | OOF Bias | Duration (hr) | Unit Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `JU325_JOULE_RPT` | `JU325_Res_SS_only` | 100.0% | 0.00830 | 0.09066 | +0.00134 | 0.05 | 0.03 |
| `JU325_JOULE_RPT` | `JU325_RPT_HighC_only` | 100.0% | 0.00046 | 0.02897 | +0.00011 | 0.35 | 0.08 |
| `JU325_JOULE_RPT` | `JU325_Res_plus_HighC` | 100.0% | 0.00046 | 0.02518 | +0.00009 | 0.40 | 0.09 |
| `JU325_JOULE_RPT` | `JU325_RPT0.2C_full` | 100.0% | 0.00123 | 0.00123 | 0.00000 | 3.50 | 0.35 |
| `MIT_CHARGE_QUICK` | `MIT_charge_passive_only` | 100.0% | — | 0.03111 | +0.00013 | 0.00 | 0.00 |
| `MIT_CHARGE_QUICK` | `MIT_dcir_plus_charge` | 94.9% | — | 0.02613 | -0.00001 | 0.25 | 0.08 |
| `NASA_PCOE` | `NASA_EIS_fresh_only` | 40.6% | — | 0.10903 | +0.01000 | 0.25 | 0.08 |
| `NASA_PCOE` | `NASA_EIS_fresh_24C_only` | 30.4% | — | 0.08182 | -0.01543 | 0.25 | 0.08 |
| `XJTU_NCM` | Passive telemetry only | 0.0% | — | — | — | 0.00 | 0.00 |
| `CALCE_LCO` | Passive telemetry only | 0.0% | — | — | — | 0.00 | 0.00 |

Stratification (`gate_b_repeatability_and_stratification.csv`) confirms:
- `JU325_Res_plus_HighC` OOF RMSE degrades cleanly from `0.01291` (healthy $>0.90$) to `0.03383` (aged $\le 0.85$), matching heteroscedastic residual scaling (`corr = 0.656`).
- `MIT_dcir_plus_charge` improves over passive charge telemetry across aged states (`0.05306` vs `0.07430` RMSE at $\le 0.85$), though remaining heteroscedastic (`corr = 0.508`).
- `NASA_PCOE` fresh EIS accuracy varies strongly with ambient temperature (`amb_43C`: `0.03964`, `amb_24C`: `0.09449`, `amb_4C`: `0.15684`), and fresh EIS is more accurate than stale carried-forward EIS (`0.10792` vs `0.12231` OOF RMSE).

## 4. Gate 1–2 Conformal & Quick-Model Fold Audit (`confirmatory_gate1_2_quick_and_conformal_audit.csv`)
- **JU325 (`144` cal cells/fold):** Quick RMSE `0.0274`, heteroscedastic corr `0.656`, `small_cohort_warning=False`.
- **MIT (`112.8` cal cells/fold):** Quick RMSE `0.0187`, heteroscedastic corr `0.508`, `small_cohort_warning=False`.
- **NASA (`18.4` cal cells/fold):** Quick RMSE `0.1278`, heteroscedastic corr `0.713`, `gbdt_oof_q_mult_mean = 1.025`.
- **XJTU (`44.0` cal cells/fold):** No paid quick action (`has_independent_quick_test=False`).
- **CALCE (`14.4` cal cells/fold):** `small_cohort_warning=True` (`gbdt_oof_q_mult_mean = 0.999`).
