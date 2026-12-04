# Phase 8: Data Cleaning, Filtering & Transformation Audit

**Primary Code & Artifacts:** [`phase1/pipeline.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase1/pipeline.py), [`phase2/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/data.py), [`phase3/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/data.py), [`AUDIT/data/CLEANING_TRANSFORMATION_REGISTER.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CLEANING_TRANSFORMATION_REGISTER.csv), [`AUDIT/data/DATA_EXCLUSION_REGISTER.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/DATA_EXCLUSION_REGISTER.csv), [`AUDIT/data/SOH_GT_130_BREAKDOWN.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/SOH_GT_130_BREAKDOWN.csv)

---

## 1. Two-Stage Attrition Reconciliation (Raw Archives -> Sequences)

1. **Stage 0 (Raw Archives Not Parsed):**
   - `48` non-cycling CALCE ZIPs (`Capacity*`, `Impedance*`, `PLN*`, `SOC*`, `SP1*`, `SP2*`, `SP3*`) ignored by `phase1/pipeline.py:212`.
   - `4` CALCE cycling archives (`CS2_21`, `CS2_8`, `CX2_31`, `CX2_4`) yield `0` extracted cycles in `cell_metadata.csv`.
   - **`235` per-cell Parquet parts** generated under `outputs/phase1/parts/` (`193,677` rows across `235` cells: CALCE `39`, MIT `141`, XJTU `55`).
2. **Stage 1 (`phase1/pipeline.py::add_labels_splits` -> `model_ready_all_sources`):**
   - **`CALCE_MANUAL_HOLDOUT` (`4` cells, `4,071` part rows):** Unconditionally excluded (`CS2_3`: `329`, `CS2_9`: `179`, `CX2_3`: `3,531`, `CX2_8`: `32`).
   - **CALCE implausible capacity filter (`37` part rows):** Drops cycles `< 0.02 Ah` or `> 1.50 * nominal_ah` (`CS2_5`: `35` rows, `CS2_7`: `1`, `CX2_16`: `1`).
   - **Result:** `193,677 - 4,071 - 37 = 189,569` rows across `231` cells (`VERIFIED_FACT` exact arithmetic reconciliation).
3. **Stage 2 (`phase2/data.py::load_frame` Silent Load-Time Clip `[0.0, 1.30]`):**
   - Silently filters `df[df["soh"].between(0.0, 1.30)]` at modeling load time -> leaves **`184,689` rows** across `231` cells.
   - **Drops `4,880` rows:**
     - **XJTU Batch-6 (`8` cells): `4,838` rows** dropped! Because Batch-6 (`Sim_satellite_battery-1..8`) alternates shallow eclipse discharges with periodic `~2.0 Ah` full reference discharges, normalizing by `median(first 10) ≈ 1.0675 Ah` inflates ALL full-capacity reference cycles to SOH `1.33–1.91`, so `soh <= 1.30` **silently deletes every full-capacity cycle in Batch-6**, leaving only shallow partial-discharge rows (`0.10–1.30`)! (`VERIFIED_DEFECT`, `HIGH`)
     - **CALCE (`3` cells): `29` rows** (`CS2_5`: `20`, `CS2_25`: `7`, `CS2_24`: `2` with SOH `1.30–1.50`).
     - **MIT (`10` cells): `13` rows** (formation/outlier capacity spikes up to SOH `2.70`).
4. **Stage 3 (`SequenceStore` `lookback=32` Silent Cell Exclusion):**
   - Requiring `len(cell_cycles) > 32` silently drops **all `16` CALCE A123 cells** (`36` rows total: `15` cells with `2` cycles + `1` cell with `6` cycles) from EVERY recurrent model (`GRU`/`LSTM`/Phase 3/Phase 4/Phase 5), even though all `16` remain in `model_ready_all_sources`, in `train` scaling statistics, and in Phase 2 `ridge`/`pcr`! (`VERIFIED_DEFECT`, `HIGH`)

---

## 2. Imputation, Scaling & Silent Fallbacks

| Transformation | Implementation | Scientific Assessment | Classification |
| :--- | :--- | :--- | :--- |
| **Missing feature imputation** | `phase2/data.py`: `MedianImputer` fit on `train` split only (falls back to `0.0` if column all-NaN in train) | Imputes missing `temperature_*` on CALCE (`99.92%` NaN) using MIT/XJTU medians (~32.5°C), and missing `internal_resistance_ohm` on XJTU (`100%` NaN) using CALCE/MIT medians (~0.017 $\Omega$). In `lodo_CALCE`, non-CALCE train has 100% temp availability; in `lodo_MIT`, CALCE temp (`0.08%`) + XJTU temp differ sharply. | `VERIFIED_FACT` |
| **Robust scaling & raw curve pass-through** | `RobustScalerNumpy`: `(x - median) / scale` on `train` where `scale = q90 - q10` (`scale[scale < 1e-8] = 1.0`, `phase2/data.py:169`); `_curve()` passes `raw_voltage_curve_128` unscaled | Uses 10th–90th percentile spread rather than IQR (25–75) or std — YET `dqdv_peak_height` (`p99 = 177,547` vs `max = 1.616e8`) still explodes standardized distances (`within_source_ood` threshold = `27,249.6`!), while voltage curves remain raw unscaled volts across chemistries (LFP `2.0–3.6 V` vs LCO/NCM `2.5–4.2 V`). | `VERIFIED_DEFECT` (outlier amplification) |
| **Phase 5 double scaling** | `phase5/run.py:24,163` | Loads already-standardized `Document from Arhan Ghosarwade.csv` and runs `RobustScalerNumpy` a second time. | `VERIFIED_DEFECT` (HIGH) |
| **Unparseable curve fallback** | `phase2/data.py:122-130` (`_curve`) | Silently returns `np.zeros(128)` on unparseable or non-finite curve entries. (No NaNs observed in current Parquet `raw_voltage_curve_128`.) | `POTENTIAL_DEFECT` |
