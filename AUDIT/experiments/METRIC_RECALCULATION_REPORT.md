# Metric Recalculation & Verification Report

**Audit Script:** [`AUDIT/tools/audit_phase10_to_14.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/audit_phase10_to_14.py)
**Outputs:** [`REPORTED_VS_RECALCULATED_METRICS.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/REPORTED_VS_RECALCULATED_METRICS.csv), [`PREDICTION_ALIGNMENT_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/PREDICTION_ALIGNMENT_AUDIT.csv), [`TRAINING_COMPLETENESS_MATRIX.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/TRAINING_COMPLETENESS_MATRIX.csv), [`EXPERIMENT_REGISTRY_VERIFICATION.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/EXPERIMENT_REGISTRY_VERIFICATION.csv)

---

## 1. Scope of Independent Recalculation

Every saved prediction file across all experiment directories (`137` runs with `test_predictions.csv` or `safety_decisions.csv`, plus `150` summary cells across the 15 `outputs/lodo_partial_telemetry/*/*` runs) was independently loaded and evaluated using exact formulas:
$$\text{MAE} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}, \qquad R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

## 2. Verification Summary Results

| Family | Files Checked | Count Match Rate | Max $\|\Delta\text{MAE}\|$ | Max $\|\Delta\text{RMSE}\|$ | Duplicate `(cell_id, cycle_index)` | NaN Predictions | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `phase2` (`lodo_*` + `mixed`) | 20 | 20 / 20 (100%) | `2.29e-08` | `1.74e-08` | 0 | 0 | `VERIFIED_FACT` |
| `phase3_exploratory` | 13 | 13 / 13 (100%) | `2.61e-08` | `1.54e-08` | 0 | 0 | `VERIFIED_FACT` |
| `phase3_research` | 95 | 95 / 95 (100%) | `3.31e-08` | `2.88e-08` | 0 | 0 | `VERIFIED_FACT` |
| `phase4_exploratory` | 1 | 1 / 1 (100%) | `4.44e-06` | `6.42e-06` | 0 | 0 | `VERIFIED_FACT` (minor drift) |
| `phase4_research` (seeds 11–55) | 5 | 5 / 5 (100%) | `3.94e-05` | `4.89e-05` | 0 | 0 | `VERIFIED_FACT` (minor drift) |
| `smoke` (`phase3_smoke` + `phase4_smoke`) | 3 | 3 / 3 (100%) | `2.31e-05` | `1.98e-04` | 0 | 0 | `VERIFIED_FACT` |
| `lodo_partial_telemetry` (summary vs `metrics.json`) | 150 cells | 150 / 150 (100%) | `1.59e-09` | — | — | — | `VERIFIED_FACT` |

*Note on `phase5_research` & `phase5` deployment CSVs:* Phase 5 generates aggregate `comparison.csv` rather than row-level `test_predictions.csv`, so Phase 5 SOH/RUL numbers cannot be recomputed from stored per-cycle predictions without re-running inference (`MISSING_EVIDENCE` for row-level verification, though `comparison.csv` aligns directly with `table_11_deployment_comparison.csv`).

## 3. Discrepancy Root Causes Identified

1. **Phase 4 `safety_decisions.csv` vs `metrics.json` (`~4e-5` MAE difference):** `metrics.json` records `fraction=1.0` full-input evaluation computed directly over unrounded PyTorch outputs, whereas `safety_decisions.csv` (`phase4/run.py`) undergoes serialization/MC-mean formatting across `21,017` rows.
2. **Row-count shifts across supposedly comparable LODO columns (`24,635` vs `43,525` vs `19,741` on CALCE):**
   - `phase2/lodo_CALCE` neural (`43,525`, 19 cells) vs `phase2/lodo_CALCE` tabular (`44,169`, 35 cells) vs `phase3/lodo_CALCE` native (`24,635`, 15 cells) vs `phase3/lodo_CALCE` `relative_early` (`19,741`, 15 cells).
   - **Audit verdict:** Recalculated metrics are mathematically faithful to the prediction CSVs on disk, **except** cross-regime comparisons must explicitly account for differing cell/row denominators caused by `lookback=32` (dropping all 16 `A123` cells), Phase 2 vs Phase 3 split differences (`heldout_all` vs `heldout_test`), and the `soh <= 1.30` filter removing different cycles under `native` vs `relative_early`.
