# Phase 15: Statistical Validity & Inference Audit

**Primary Evidence Sources:** [`research/statistics.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/statistics.py), [`research/evaluation/evaluate_grouped_conformal.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/evaluation/evaluate_grouped_conformal.py), `outputs/research/publication/final/table_03..14`, [`AUDIT/experiments/REPORTED_VS_RECALCULATED_METRICS.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/REPORTED_VS_RECALCULATED_METRICS.csv)

---

## 1. Unit of Independence: Cell-Clustered Bootstrap vs Sequence-Level Averages

* **Strength (`VERIFIED_FACT`):** `research/statistics.py::cell_bootstrap` (`repeats=1000`; default `seed=42` in `statistics.py`, passed run seed `11..55` in Phase 3/4/LODO) resamples **complete battery `cell_id` trajectories with replacement**, NOT individual cycles/rows. This properly respects within-cell serial autocorrelation (`32` test cells in mixed; `15` CALCE, `108` MIT, `49` XJTU test cells in LODO).
* **Critical Statistical Limitation (`SCIENTIFIC_AMBIGUITY`, HIGH) — Small Sample Size in CALCE & XJTU Subgroups:**
  - In mixed test (`32` cells), **CALCE has only `3` cells** (`CS2_33`, `CS2_37`, `CS2_38`) and **XJTU has only `8` cells**, while **MIT dominates with `21` cells (`14,193 / 21,017 = 67.5%` of test rows)**.
  - Any single aggregate "mixed test MAE" (`0.01157`) is overwhelmingly weighted toward MIT LFP behavior (`0.00588` MAE on MIT vs `0.02623` on CALCE and `0.01037` on XJTU in `shadow_source_coverage.csv`!).
  - Resampling `N=3` CALCE test cells in a bootstrap yields discrete coarse quantiles; cell-level CIs in `lodo_CALCE` (`15` test cells) reflect massive heterogeneity: Ridge 95% CI $R^2$ spans `[-1.78, +0.46]`, PCR spans `[-1.88, +0.32]`.

---

## 2. Multi-Seed Reporting & Significance Gaps

1. **Five-Seed Runs (`11, 22, 33, 44, 55`):**
   - Properly executed for `phase3_research` (`95` runs), `phase4_research` (`5` runs), and `lodo_partial_telemetry` (`15` runs).
   - **Gaps (`MISSING_EVIDENCE`):**
     - `phase2` (`mixed`, `lodo_*`) ran **only seed 42** (single run, `N=1`).
     - `phase5_research` (`deployment`) ran **only seed 11** (`outputs/phase5_research/seed11/`), whereas `phase7` (`shadow_pilot_report.json`) pulled `phase5` exploratory **seed 42**!
     - `grouped_conformal` & `within_source_ood` were evaluated on single selected prediction sets rather than across all 5 seeds (`table_07` & `table_08` cover all 5 Phase 4 seeds).
2. **Absence of Paired Statistical Hypothesis Testing (`MISSING_EVIDENCE`):**
   - While `table_04`, `table_03`, `table_12` report mean ± std across 5 seeds and cell-bootstrap CIs on individual models, there are **no paired statistical tests** (e.g., paired Wilcoxon signed-rank or paired cell-level bootstrap difference CIs) comparing LSTM vs GRU, masks vs no-masks, or `partial_robust_lstm` vs `baseline_lstm` per held-out cell.
   - Visually, many reported differences fall well within seed standard deviation:
     - `lodo_XJTU zero_shot`: LSTM `0.0816 ± 0.0018` vs LSTM no-masks `0.0820 ± 0.0013` vs `relative_early` `0.0821 ± 0.0012` — statistically indistinguishable!
     - `lodo_MIT zero_shot`: LSTM with masks `0.0592 ± 0.0194` vs LSTM without masks `0.0537 ± 0.0302` — massive variance overlap (`std > 0.02–0.03`), and masks actually worsened mean MAE (`+0.0055`)!

---

## 3. Sample-Size Shifts Invalidate Naive Cross-Table Comparisons

As proven in [`PREDICTION_ALIGNMENT_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/PREDICTION_ALIGNMENT_AUDIT.csv):
- **Phase 2 CALCE LODO vs Phase 3 CALCE LODO:** `43,525` rows / `19` cells (Phase 2) vs `24,635` rows / `15` cells (Phase 3).
- **`native` vs `relative_early` CALCE LODO:** `24,635` rows vs `19,741` rows (`-4,894` cycles due to differing `<= 1.30` survival on partial-discharge CS2 cells).
- **Phase 3/4 Sequence vs `load_frame` Tabular:** `21,017` rows (`32` cells) vs `22,045` rows (`34` cells) because `lookback=32` excludes 2 short `A123` cells from mixed test.
- **Implication:** Direct table-to-table comparisons between `native` and `relative_early` or Phase 2 and Phase 3 evaluate **different sample populations**, violating fixed-testset statistical comparability.
