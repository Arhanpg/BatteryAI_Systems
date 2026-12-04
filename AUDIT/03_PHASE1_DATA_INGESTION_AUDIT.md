# Phase 1 Data Ingestion Audit (`phase1/pipeline.py` & Derived Artifacts)

**Primary Code Audited:** [`phase1/pipeline.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase1/pipeline.py) (408 lines), [`run_phase1.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/run_phase1.py), [`research/measurement_semantics/provenance.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/measurement_semantics/provenance.py)
**Derived Outputs Audited:** `outputs/phase1/parts/{CALCE,MIT,XJTU}/*.parquet` (235 files, 193,677 rows), [`outputs/phase1/cell_metadata.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase1/cell_metadata.csv) (239 cell rows), [`outputs/phase1/run_manifest.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase1/run_manifest.json), `outputs/phase1/model_ready_all_sources.{parquet,csv}` (189,569 rows, 231 cells, 106 columns).

---

## 1. Ingestion Architecture & Execution Flow

1. **`Config` (L38–46):** Configures `root=D:\Battery datasett`, `output=outputs/phase1`, `work_dir=work`, `seed=42`, `resume`, unused dead field `raw_curves=False`, and `max_cells=None`.
2. **`inventory()` (L164–207):** Recursively walks `.zip` archives and loose `.mat`, `.xlsx`, `.xls`, `.csv` files under `University of maryland`, `MIT Standford`, and `XJTU Dataset`.
3. **Source Extractors:**
   - **`calce()` (L209–280):** Filters only `CS2_*.zip`, `CX2_*.zip`, `A123_*.zip` (43 of 91 ZIPs), excluding the remaining 48 ZIPs (`Capacity*`, `Impedance*`, `PLN*`, `SOC*`, `SP1*`, `SP2*`, `SP3*`). Extracts **only `.xlsx` and `.xls` members** (`L219`, ignoring `.csv` and `.txt` logs), merges by cumulative cycle offset (`L240, 256`), computes `cap = np.nanmax(q) - np.nanmin(q)`, calls `event_features()`, and writes `parts/CALCE/<cell>.parquet`.
   - **`mit()` (L281–318):** Expects `MIT Standford/archive.zip` containing Severson et al. (2019) MATLAB v7.3 (`h5py`) files. Reads `batch.summary` (`QDischarge`, `IR`, `Tavg`, `Tmax`, `Tmin`) and `batch.cycles` (`V`, `I`, `T`, `t`, `Qdlin`). Currently **non-re-runnable** because `archive.zip` is absent from `MIT Standford/`.
   - **`xjtu()` (L319–343):** Unpacks `Batch-1`..`Batch-6` `.mat` members from `drive-download-*.zip`, reads `summary.discharge_capacity_Ah` and `data` struct arrays via `scipy.io.loadmat`.
4. **`add_labels_splits()` (L344–382):**
   - Drops `CALCE_MANUAL_HOLDOUT` (`CALCE:CX2_3`, `CALCE:CS2_3`, `CALCE:CX2_8`, `CALCE:CS2_9`).
   - Filters `CALCE` `CS2`/`CX2` capacities by `[0.02, 1.50 * nominal_ah]` (`1.10` Ah for CS2, `1.35` Ah for CX2).
   - Computes `soh_nominal` (`CS2`/`CX2`), `soh_relative_baseline = Q / median(first 10 cycles)` (`A123`, `MIT`, `XJTU`), and unified `soh = soh_nominal.fillna(soh_relative_baseline)`.
   - Computes `eol_cycle` (first cycle with `soh <= 0.80`) and `rul_cycles = eol_cycle - cycle_index` (when `eol_observed`).
   - Assigns deterministic SHA256-sorted cell splits (`70%` train / `15%` validation / `15%` test per source).

---

## 2. Quantitative Audit of Phase 1 Outputs vs Parts

| Stage / Subset | Count / Value | Audit Classification | Evidence |
| :--- | :--- | :--- | :--- |
| `outputs/phase1/cell_metadata.csv` total cell entries | 239 cells (CALCE: 43, MIT: 141, XJTU: 55) | `VERIFIED_FACT` | [`cell_metadata.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase1/cell_metadata.csv) |
| CALCE archives yielding 0 extracted cycles | 4 cells (`CS2_21`, `CS2_8`, `CX2_31`, `CX2_4`) | `VERIFIED_FACT` | `cell_metadata.csv#L2-L5`; `parts/CALCE/` has 39 parquet files |
| `outputs/phase1/parts/` total parquet files & rows | 235 files, 193,677 rows | `VERIFIED_FACT` | `AUDIT/tools/audit_phase6_to_9_summary.json` |
| `CALCE_MANUAL_HOLDOUT` excluded rows | 4 cells (`CS2_3`: 329, `CS2_9`: 179, `CX2_3`: 3,531, `CX2_8`: 32; 4,071 rows total) | `VERIFIED_FACT` | `DATA_EXCLUSION_REGISTER.csv`, `cell_metadata.csv` |
| CALCE implausible capacity filter dropped rows | 37 rows (`CS2_5`: 35, `CS2_7`: 1, `CX2_16`: 1) | `VERIFIED_FACT` | `DATA_EXCLUSION_REGISTER.csv` |
| `model_ready_all_sources.{parquet,csv}` final size | 189,569 rows, 231 cells, 106 columns | `VERIFIED_FACT` | `193,677 - 4,071 - 37 = 189,569` exact reconciliation |
| `model_ready` split row counts | `train`: 137,213; `validation`: 30,307; `test`: 22,049 | `VERIFIED_FACT` | `AUDIT/data/SPLIT_INTEGRITY_REPORT.csv` |

---

## 3. Verified Ingestion Bugs & Scientific Risks

| ID | Class | Conf. | Location | Finding & Impact |
| :--- | :--- | :--- | :--- | :--- |
| `ING-01` | `MISSING_EVIDENCE` | HIGH | `phase1/pipeline.py:282` | Hardcodes `MIT Standford/archive.zip`, which no longer exists on disk (only a truncated `1.37 GB` copy of `2018-02-20` exists in `work/`). Re-running Phase 1 fails on MIT. |
| `ING-02` | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:290-293` | `--resume` skips an entire MIT `.mat` batch if *any* cell parquet with that stem exists, risking silent partial-batch truncation on interrupted runs. |
| `ING-03` | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:308`, `84`, `103` | Passes MIT `Qdlin` (length 1,000 fixed voltage grid) and raw `V` (variable time-series length) index-by-index into `dq_features()` and `resample_curve()`, producing unphysical `dqdv_peak_height` spikes up to `1.616e8`. |
| `ING-04` | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:240,253-256` | CALCE cycle offset advances by `len(local_cycles)` rather than `max(local_cycle)`, causing potential cycle-index collisions or misordered timestamps across multi-file cells. |
| `ING-05` | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:133-138` | `cv = charge & (v >= vmax - 0.01)` evaluates per-cycle voltage maxima across the entire cycle (ignoring step index), mislabeling pulse/drive peaks as CV charging (`cv_duration_s > 0` during dynamic profiles). |
| `ING-06` | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:233-237` | Catches `(ValueError, OSError, zipfile.BadZipFile)` and prints to stdout only; does not persist failure diagnostics into `run_manifest.json` or an error CSV. |
| `ING-07` | `VERIFIED_DEFECT` | MEDIUM | `phase1/pipeline.py:44` | `Config.raw_curves` flag is declared and saved in `run_manifest.json` (`raw_curves: false`) yet completely ignored — 128-point `v_curve_*` is always extracted. |
| `ING-08` | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:352-360` | Unconditionally overwrites missing `soh_nominal` with `soh_relative_baseline`, silently mixing nominal-capacity SOH (`CS2`/`CX2`) with partial/early-median-normalized SOH (`A123`, `MIT`, `XJTU` Batch-6). |
