# Experimental Evaluation Audit (Phases 2–5 & Research Suite)

**Primary Evidence Sources:**
- `AUDIT/experiments/EXPERIMENT_REGISTRY_VERIFICATION.csv` (116 registered runs scanned)
- `AUDIT/experiments/TRAINING_COMPLETENESS_MATRIX.csv` (157 total artifact directories scanned on disk)
- `AUDIT/experiments/REPORTED_VS_RECALCULATED_METRICS.csv` (137 prediction files independently recomputed)
- `AUDIT/experiments/PREDICTION_ALIGNMENT_AUDIT.csv` (all 137 prediction CSVs verified for duplicates, NaNs, row counts, and cell coverage)
- `AUDIT/experiments/CONFIGURATION_DIFFERENCES.csv` (154 config-bearing runs inspected)

---

## 1. Run Completeness & Registry Accounting

* **157 experiment directories** exist under `outputs/` across:
  - **Phase 2 exploratory** (`outputs/phase2/`): 20 runs (`ridge`, `pcr`, `gru`, `hierarchical`, `domain_mtl` across `mixed` and `lodo_{CALCE,MIT,XJTU}`; seed 42; CPU; not registered in `experiment_registry.csv`).
  - **Phase 3 exploratory** (`outputs/phase3/`): 13 runs (seed 42; CUDA; not registered).
  - **Phase 3 research** (`outputs/phase3_research/`): 95 runs across seeds `{11,22,33,44,55}` (5 foundation mixed + 90 LODO runs covering LSTM/GRU, zero-shot/few-shot, masks/no-masks, native/relative_early labels). All 95 are `COMPLETED` in `experiment_registry.csv` (`VERIFIED_FACT`).
  - **Phase 4 exploratory & research** (`outputs/phase4/`, `outputs/phase4_research/`): 1 + 5 runs (CUDA; all 5 research seeds registered `COMPLETED`).
  - **LODO partial telemetry** (`outputs/lodo_partial_telemetry/`): 15 runs (`CALCE`, `MIT`, `XJTU` × 5 seeds; all 15 registered `COMPLETED`).
  - **Phase 5 exploratory & research** (`outputs/phase5/`, `outputs/phase5_research/seed11`): 1 + 1 runs (`phase5_deployment` run `94fe4713f7a80ad9` registered `COMPLETED`).
  - **Phase 4 reliability** (`outputs/research/reliability/`): 5 registered records in `experiment_registry.csv`.
  - **Feature baselines** (`outputs/research/feature_baselines/`): 3 LODO runs (`ridge`, `pcr` per held-out source using previous-cycle features, not registered).
  - **Smoke runs** (`outputs/research/phase3_smoke/`, `outputs/research/phase4_smoke/`, `feature_baselines_smoke/`): 3 + 3 runs (1 epoch, batch size 512, CPU/CUDA).

---

## 2. Independent Metric Recalculation & Prediction Alignment

Across all **137 prediction files** (`test_predictions.csv`, `safety_decisions.csv`, plus **150 rows** across `outputs/lodo_partial_telemetry/*/metrics.json` vs `lodo_partial_summary.csv`):
- **Row-count, duplicate, and NaN integrity (`PREDICTION_ALIGNMENT_AUDIT.csv`):** `0` duplicate `(cell_id, cycle_index)` pairs and `0` `NaN` predictions across every evaluated file (`VERIFIED_FACT`).
- **Metric exactness (`REPORTED_VS_RECALCULATED_METRICS.csv`):**
  - Phase 2 & Phase 3 (`130` files): Recalculated MAE and RMSE match `metrics.json` to floating-point precision (`max |MAE diff| = 3.31e-8`, `max |RMSE diff| = 2.88e-8`). (`VERIFIED_FACT`)
  - LODO Partial Telemetry (`150` summary cells): `max |MAE diff| = 1.59e-9`. (`VERIFIED_FACT`)
  - Phase 4 (`safety_decisions.csv` vs `metrics.json`): Small discrepancy `max |MAE diff| = 3.94e-5` (`seed55`: `0.010685` reported vs `0.010725` recalculated from `safety_decisions.csv`), and smoke Phase 4 (`2.31e-5` MAE, `1.98e-4` RMSE). *(Cause inferred: `safety_decisions.csv` serializes rounded CSV floats or slightly different batch evaluation vs `metrics.json` raw tensor metrics.)*
- **Wait — Test-Set Coverage Discrepancy Across Models (CRITICAL):**
  - Phase 2 neural sequence models (`lookback=32`) evaluate on `21,017` mixed test rows across **`32` cells** (`CALCE: 3`, `MIT: 21`, `XJTU: 8`), whereas `ridge`/`pcr` tabular baselines evaluate on `22,045` test rows across **`34` cells** (because 2 short `A123` test cells with 2 cycles each are dropped by `lookback=32`!).
  - Under `lodo_CALCE`, sequence models drop ALL 16 `A123` cells (`24,635` rows across `15` cells vs Phase 2 tabular `44,169` across `35` cells; wait: in Phase 3 `lodo_CALCE`, `target_test` excludes adapt cells — wait in `lodo_CALCE/zero_shot` test has `15` cells, `24,635` rows vs Phase 2 `lodo_CALCE/gru` having `19` cells, `43,525` rows! Why? Because `Phase 3` sets `target_test = heldout & (split != "train")`, or wait: in `phase3/data.py`, zero-shot tests only on `(split == "test")` / held-out non-adapt subset vs Phase 2 testing on ALL `CALCE`!).
  - And in `lodo_CALCE` `relative_early` (`19,741` test rows across `15` cells), rows change AGAIN (`-4,894` rows relative to `24,635`) because `soh_relative_early > 1.30` filters differently than `soh > 1.30`! Direct comparison of `native` vs `relative_early` LODO test MAE compares **different subsets of cycles**. (`VERIFIED_DEFECT`, `HIGH` confidence)

---

## 3. Summary of Actual Observed Benchmark Performance

### 3.1 Mixed-Source All-Lab Benchmark (In-Distribution, Cell-Disjoint Test)
- Phase 2 `mixed/domain_mtl`: `0.00915` SOH MAE (`RMSE 0.02048`, `R^2 0.9720`); `mixed/gru`: `0.00934` (`RMSE 0.01908`, `R^2 0.9757`); tabular `mixed/pcr`: `0.03561`; `mixed/ridge`: `0.03705`. *(Note: Phase 2 tabular baselines lacked the 1-cycle lag enforced in `research/run_feature_baselines.py`.)*
- Phase 3 Foundation LSTM (5 seeds, mixed): Mean test SOH MAE ≈ `0.01253` (range `0.01073` [seed 44] to `0.01591` [seed 33]; `seed55` selected by val RMSE: `0.01157` MAE, `0.02262` RMSE, `R^2 0.9659`).
- Phase 4 Partial-Robust LSTM (at `fraction=1.0`, 5 seeds): Test SOH MAE `0.00950`–`0.01069` (`seed55` selected by val RMSE: `0.01069` MAE, `0.02229` RMSE). Notice partial fine-tuning slightly **improves** full-input test MAE over Phase 3 (`0.0107` vs `0.0116`), though validation RMSE worsened (`0.0890` vs `0.0594`) because validation is evaluated at `fraction=0.50`.

### 3.2 Leave-One-Dataset-Out (LODO) Generalization (`model_family_summary.csv`)
| Held-Out Lab | Mode | Model | Label Mode | Val RMSE Mean | Test SOH MAE Mean ± Std | Test SOH RMSE Mean | Test RUL MAE (cycles) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CALCE | `zero_shot` | LSTM | `native` | `0.0133` | `0.3736 ± 0.0275` | `0.4714` | `230.3` |
| CALCE | `zero_shot` | GRU | `native` | `0.0448` | `0.3539 ± 0.0348` | `0.4519` | `106.8` |
| CALCE | `zero_shot` | LSTM | `relative_early` | `0.0134` | `0.2634 ± 0.0580` | `0.3202` | `388.6` |
| CALCE | `few_shot` | GRU | `native` | `0.1277` | `0.3049 ± 0.0102` | `0.3795` | `72.6` |
| CALCE | `few_shot` | LSTM | `native` | `0.0559` | `0.3533 ± 0.0164` | `0.4295` | `147.3` |
| MIT | `zero_shot` | LSTM | `native` | `0.0799` | `0.0592 ± 0.0194` | `0.0728` | `230.8` |
| MIT | `zero_shot` | LSTM | `native` (no masks) | `0.0828` | `0.0537 ± 0.0302` | `0.0653` | `223.4` |
| MIT | `zero_shot` | GRU | `native` | `0.0817` | `0.2119 ± 0.0361` | `0.2248` | `247.9` |
| MIT | `few_shot` | LSTM | `native` | `0.3994` | `0.0238 ± 0.0014` | `0.0350` | `156.9` |
| XJTU | `zero_shot` | LSTM | `native` | `0.0682` | `0.0816 ± 0.0018` | `0.1435` | `459.1` |
| XJTU | `zero_shot` | GRU | `native` | `0.0653` | `0.1088 ± 0.0080` | `0.1633` | `2894.4` |
| XJTU | `few_shot` | LSTM | `native` | `0.0749` | `0.0787 ± 0.0027` | `0.1418` | `197.9` |

**Critical Scientific Findings in LODO Evaluation:**
1. **Cross-Lab Zero-Shot SOH Fails Critically on CALCE (`MAE 0.35–0.43`, negative $R^2$) and Degrades Severely on XJTU (`MAE 0.082–0.109`, $R^2 \approx -0.2$ to $+0.1$):** Neural models trained on MIT+XJTU cannot predict CALCE LCO nominal-capacity SOH (even 20% few-shot fine-tuning on CALCE only reaches `0.305`–`0.353` MAE!).
2. **Tabular Linear Baselines (`run_feature_baselines.py`) Collapse on MIT Ridge (`MAE 0.885`, $R^2 = -392.2$) vs LSTM (`MAE 0.059`):** While neural sequence models clearly outperform Ridge/PCR (`0.162–0.885`) on MIT and XJTU LODO, Ridge (`0.194`) and PCR (`0.209`) actually achieve **lower MAE and positive $R^2$ (`0.122`/`0.112`)** than all Phase 3 neural LODO models (`0.263–0.427` MAE, all negative $R^2$!) on `lodo_CALCE` (`REPORTED_VS_RECALCULATED_METRICS.csv` & `table_04_baseline_comparison.csv`). Note also that tabular baselines included all 15 CALCE test cells without sequence drop, wait: `table_04` says `test_cells = 15`, `24,635` rows — matching Phase 3 test cells!
3. **Validation Model Selection Inversion:** Because validation in zero-shot LODO comes from the *training* sources rather than target domain, selecting between LSTM and GRU via lowest validation RMSE selected **GRU on `lodo_XJTU zero_shot`** (`0.0653` vs `0.0682` val RMSE), which yielded worse test SOH (`0.1088` vs `0.0816` MAE) and catastrophic RUL MAE (**`2,894.4`** cycles vs `459.1`)!
4. **Selective Prediction Unexecuted (`table_09` & `table_15`):** Both `table_09_selective_prediction.csv` and `table_15_selective_prediction.csv` contain only `NOT_MEASURED,Run run_selective_prediction.py first.` (`VERIFIED_FACT`).
