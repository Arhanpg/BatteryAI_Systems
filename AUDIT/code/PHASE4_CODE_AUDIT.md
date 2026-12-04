# Code Audit: Phase 4 (`phase4/data.py`, `phase4/run.py`, `run_phase4.py`)

## 1. `phase4/data.py` (125 lines)
- **Purpose:** Implements `PartialTelemetryDataset`, simulating a "voltage-only partial-cycle surrogate" by truncating the 128-point `raw_voltage_curve_128` to a prefix (`observed = max(4, round(128 * fraction))`), padding the tail with `curve[..., observed-1:observed]` (zero-order hold), masking `CURVE_DEPENDENT` features to `0.0` (training median after robust scaling), and recomputing 15 `VOLTAGE_RECOMPUTABLE` features from the observed voltage prefix.
- **CRITICAL DEFECTS (`VERIFIED_DEFECT`, HIGH):**
  1. **Formula divergence between `voltage_prefix_features` (L45–60) and Phase 1 (`phase1/pipeline.py`):**
     - `voltage_entropy`: `_entropy` (L39–42) uses `min(16, max(2, len(a)//2))` bins and **natural log (`np.log`)**; Phase 1 `entropy` (`phase1/pipeline.py:57–62`) uses `bins=32` and **base-2 log (`np.log2`)**.
     - `voltage_skew`, `voltage_kurtosis`, `qdlin_skew`, `qdlin_kurtosis`: `_moments` (L31–36) uses biased population moments (`mean(z^3)`, `mean(z^4)-3`); Phase 1 uses `scipy.stats.skew/kurtosis(..., bias=False)`.
     - `qdlin_min`, `qdlin_variance`, `qdlin_skew`, `qdlin_kurtosis`, `qdlin_log_abs_min`: Phase 4 computes these on **`dv = np.gradient(v)` (voltage step in Volts)** instead of **`Qdlin` (discharge capacity in Ah)**! Even worse, `qdlin_log_abs_min` uses `np.log(...)` (natural log) at L59 instead of `np.log10(...)` at `phase1/pipeline.py:100`!
     - `dqdv_peak_height`: Phase 4 computes `1.0 / np.maximum(np.abs(dv), 1e-5)` (inverse voltage step per curve bin, up to `1e5`) instead of smoothed `|dQ/dV|` in Ah/V!
     - **Impact:** Even at `fraction=0.75` or `0.50`, the recomputed features live on a completely different scale/unit from Phase 1 full-cycle features (`fraction=1.0`), forcing the model to adapt to a synthetic formula mismatch rather than genuine partial-cycle physics!
  2. **Voltage-prefix truncation on `resample_curve` output:** Because Phase 1's `raw_voltage_curve_128` was already resampled (and for CALCE/MIT sometimes sorted by `Q` or scrambled across charge+discharge), taking `curve[:observed]` does not reliably correspond to a monotonic prefix of charge or discharge time!
  3. **Cache ignores `rng` / fraction mismatch risk:** `_cell_cache` caches `(int(cell), frac)` cleanly when `augment=False` or `augment=True` (since `frac` is drawn from `{0.25, 0.50, 0.75, 1.0}`), but note `self.rng` is non-threadsafe if `num_workers > 0` were ever used (`num_workers=0` in `phase4/run.py:27`).

## 2. `phase4/run.py` (198 lines) & `run_phase4.py` (4 lines)
- **Purpose:** Evaluates frozen foundation LSTM on `fractions=(1.0, 0.75, 0.50, 0.25)`, fine-tunes all weights (`fit_partial`, L40–59) on augmented partial prefixes using `val` at `fraction=0.50` for early stopping, re-evaluates all fractions, fits median/MAD OOD detector on last-cycle training features, computes held-out-source OOD screening AUROC/TPR/FPR (`source_ood_evaluation`, L77–106), derives conformal multiplier at `fraction=1.0`, assigns action policy & fault hypotheses, and writes `safety_decisions.csv` + `metrics.json`.
- **Key Findings:**
  - `fit_partial` (L49): Uses `reversal_weight=0.0` (no domain-adversarial reversal during partial fine-tuning, unlike Phase 3 `train_base` which schedules `alpha`).
  - `ood_reference` & `source_ood_evaluation` (L62–106): Computes RMS standardized distance `sqrt(mean(((x - median) / (1.4826 * MAD))^2))` on the **last cycle (`[-1]`)** of each 32-cycle sequence (`full` telemetry only — OOD is NOT evaluated on partial telemetry!). Constant dimensions (`scale <= 1e-6`) are clamped to `1.0`.
  - `source_ood_evaluation` (L77–106): Evaluates `train` (minus heldout) vs `test` (all 3 sources), labeling `test_sources == heldout` as positive. Because `*_available` masks and source-specific feature distributions are included, high AUROC reflects inter-dataset separability rather than real-field OOD.
  - `action` (L109–116): Thresholds (`width > 0.15`, `high < 0.70/0.80/0.90`) are hardcoded heuristics, not cost-calibrated clinical/operational thresholds.
  - `fault_hypotheses` (L119–134): Compares raw feature values against training-split 99th percentiles **per source** (`reference_frame.loc[train_mask].groupby("source")`), meaning source identity is required at inference time (`raw.source`).
