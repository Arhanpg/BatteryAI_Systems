# Code Audit: Phase 1 (`phase1/pipeline.py`, `run_phase1.py`, `train_accelerator.py`)

## 1. `phase1/pipeline.py` (408 lines)
- **Purpose:** Extracts raw cycling/test files from CALCE, MIT/Stanford, and XJTU archives; computes per-cycle statistical, differential-capacity, CC/CV, and 128-point voltage-curve features; builds SOH/RUL/EOL labels; applies QC exclusions; assigns deterministic cell-disjoint splits; saves `parts/<source>/<cell>.parquet` and `model_ready_all_sources.{parquet,csv}`.
- **Main Classes & Functions:**
  - `Config` (L38): frozen dataclass (`root`, `output`, `work_dir`, `seed=42`, `resume=False`, `raw_curves=False`, `max_cells=None`). Note: `raw_curves` is defined on L44 and **never referenced anywhere** (dead config field).
  - `Parts` (L152–161): manages per-cell Parquet read/write under `outputs/phase1/parts/<source>/`.
  - `numeric` (L52), `entropy` (L57), `curve_statistics` (L65), `resample_curve` (L79), `dq_features` (L90), `event_features` (L122).
  - `inventory` (L164): inventories `.zip` members and loose `.mat`/`.xlsx`/`.xls`/`.csv` files across the 3 source directories.
  - `calce` (L209), `mit` (L281), `xjtu` (L319): source-specific extractors.
  - `add_labels_splits` (L344): QC filtering, SOH/RUL/EOL construction, cell-wise split, availability mask creation, and rolling/baseline features.
  - `main` (L383): CLI entrypoint.
- **Global Constants:**
  - `SOURCES = {"CALCE": "University of maryland", "MIT": "MIT Standford", "XJTU": "XJTU Dataset"}` (L28)
  - `NOMINAL_AH = {"CS2": 1.10, "CX2": 1.35}` (L29)
  - `CURVE_BINS = 128` (L30)
  - `CALCE_MANUAL_HOLDOUT = {"CALCE:CX2_3", "CALCE:CS2_3", "CALCE:CX2_8", "CALCE:CS2_9"}` (L34)
- **Key Defects & Scientific Issues:**
  1. `calce()` (L212) globs only `CS2_*.zip`, `CX2_*.zip`, `A123_*.zip`, omitting 48 other CALCE ZIPs in `University of maryland/` (Capacity, Impedance, PLN, SOC, SP1–SP3).
  2. `calce()` (L233–237) silently swallows `(ValueError, OSError, zipfile.BadZipFile)` after printing to stdout without writing a persistent error manifest.
  3. `calce()` (L240, L253, L256) advances `offset += len(local_cycles)` while assigning `cycle_index = offset + int(local_cycle)`. If `local_cycle` has gaps or starts > 1 (or restarts at 1 with missing intermediate cycles), `offset + int(local_cycle)` can leave gaps or collide if a workbook has fewer unique cycles than `max(local_cycle)`.
  4. `calce()` (L247) computes `cap = np.nanmax(q) - np.nanmin(q)` across an entire `cycle_index` group. If a single `cycle_index` has multiple discharge segments or counter resets, `max - min` can misstate single-discharge capacity; conversely if `q` is cumulative across workbooks/cycles, `max - min` recovers delta only within monotonic segments.
  5. `mit()` (L282) hardcodes `archive.zip`, which is absent from `MIT Standford/` on disk. In addition, L290–293 (`if cfg.resume and existing: continue`) skips an entire `.mat` batch if *any* cell part with that stem exists — an interrupted run could leave partial cells in that batch skipped on `--resume`!
  6. `mit()` (L308) passes `qd=qdlin` and `v=c["V"][j]` into `event_features` -> `dq_features` (L103) and `resample_curve` (L84). Because `dq_features` slices `n = min(q.size, v.size); q, v = q[:n], v[:n]`, if `Qdlin` (interpolated on a fixed voltage grid) and `V` (raw cycle time series) differ in length or domain, `dQ/dV` pairs unrelated indices. Similarly `resample_curve` branches on `q.size == v.size` vs sample-index fallback.
  7. `event_features` (L133–138) defines `cv = charge & (v >= vmax - 0.01)` across the full cycle, misclassifying drive-cycle voltage peaks as CV charging.
  8. `add_labels_splits` (L352–355) filters `discharge_capacity_ah` using `family_nominal * 1.50` only for `CS2` and `CX2`, then computes `soh = soh_nominal.fillna(soh_relative_baseline)` (L360) — mixing nominal-capacity SOH (`CS2`/`CX2`) with first-10-cycle median-normalized SOH (`A123`, `MIT`, `XJTU`).
  9. `add_labels_splits` (L363) leaves `rul_cycles = eol_cycle - cycle_index` negative after EOL instead of masking or clamping.
  10. `add_labels_splits` (L376–377) generates `*_available` masks for `discharge_*` columns (including `discharge_capacity_ah_available`, `discharge_samples_available`), though `phase2/data.py::FEATURES` excludes `discharge_capacity_ah*`.

## 2. `run_phase1.py` (4 lines)
- Thin wrapper calling `phase1.pipeline.main()`.

## 3. `train_accelerator.py` (181 lines)
- **Status:** **Dead / standalone legacy course script** (not called by Phases 1–7 or `research/`).
- Builds a minimal univariate SOH sequence dataset (`lookback=16`, `soh` only, `RNN(gru|lstm)` hidden=32), trains on CPU, applies 50% magnitude pruning, dynamic INT8, and ONNX export (opset 17) into `./outputs/`. Also hardcodes `MIT Standford/archive.zip` (L53) and omits `A123` in `calce_rows` (L75).
