# Data Pipeline Reproducibility Report (Phase 1)

**Audit Output:** [reproducibility_audit_results.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_1_data_audit/reproducibility_audit_results.json)  
**Test Suite:** [test_tte_phase1_reproducibility.py](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_phase1_reproducibility.py)  
**Overall Automated Check Flag:** `all_automated_checks_passed = true`

---

## 1. Exact Regeneration Commands (CPU Only, Zero Paid Dependencies)

```powershell
# 1. Run Phase 1 provenance, MIT 3-layer verification, SHA-256 manifest, & invariant audit
python -m src_v2.tte_experiments.phase1_data_audit --project-root . --data-root "D:\Battery datasett"

# 2. Optional: Regenerate Stage 1 XJTU & CALCE raw event_segments & splits from local ZIPs
python -m src_v2.ingest.build_v2_dataset

# 3. Run full automated unit, causality, & reproducibility verification
python -m unittest discover -s tests_v2 -p "test_*.py" -v
python -m unittest tests.test_measurement_semantics_gate12_raw -v
```

*(Note: Full raw regeneration of MIT Layer A requires first restoring the external CC BY 4.0 raw batch files to `D:\Battery datasett\MIT Standford` via `--download-mit-raw`, as documented in [MIT_RAW_RECONSTRUCTION_REPORT.md](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY/MIT_RAW_RECONSTRUCTION_REPORT.md).)*

---

## 2. Step 1.3 Invariant & Reproducibility Audit Results

| Verification Check | Result | Evidence |
| --- | --- | --- |
| **Deterministic Rebuild (`JU325`)** | **PASS (`True`)** | `load_ju325_rpt_cohort(min_rpts=6)` reproduces `a2_ju325_rpt.parquet` byte/DataFrame-identically (`232` raw -> `189` -> `180` retained cells) |
| **Deterministic Rebuild (`NASA`)** | **PASS (`True`)** | `load_nasa_pcoe_cohort(min_cycles=10)` reproduces `a2_nasa_cycles.parquet` DataFrame-identically (`34` raw -> `23` single-temp cells) |
| **Deterministic Rebuild (`MIT` Layer B->C)** | **PASS (`True`)** | `load_clean_mit_from_v1_parquet()` reproduces `a2_mit_cleaned.parquet` DataFrame-identically (`141` cells, `117,716` rows); Layer A raw `archive.zip` absent externally |
| **Duplicate Cell / Cycle Records** | **PASS (`0` dups)** | `0` duplicate `physical_cell_id`s and `0` duplicate `(physical_cell_id, cycle_index)` keys across `JU325`, `MIT`, `NASA`, `XJTU`, `CALCE` |
| **Monotonic Timestamps & Steps** | **PASS (`True`)** | Strict `t_steps` increase and non-decreasing `elapsed_days` across all `417` cells (`24,126` decision epochs) |
| **Unit Conversions** | **PASS** | `MIT` `charge_duration_min` median `26.77 min` (corrected from historical min-in-`_s` bug); `NASA` EIS `67` pre-first-EIS sentinels (`eis_age_cycles==-1`, `eis_age_hours=NaN`, `eis_fresh_at_step=False`) and all `1,898` post-EIS rows have `eis_age_hours >= 0` |
| **Causal Fill & Leak Columns** | **PASS** | `_causal_fill` bit-identical across prefix perturbations; `0` of `18` `MIT_PROHIBITED_LEAK_COLS` present |
| **Cell-Disjoint Splits** | **PASS (`0` overlap)** | Max `train ∩ test` cell overlap across all 5 outer folds on all 5 cohorts = `0` (`seed=42`, SHA-256 derived cell RNG) |

---

## 3. Unit Test Summary
- `tests_v2`: **31 / 31 tests passed** (`49.250s`, `OK`) — includes `4` new Phase 0/1 tests in `test_tte_phase1_reproducibility.py`.
- `tests.test_measurement_semantics_gate12_raw`: **6 / 6 tests passed** (`0.002s`, `OK`).
