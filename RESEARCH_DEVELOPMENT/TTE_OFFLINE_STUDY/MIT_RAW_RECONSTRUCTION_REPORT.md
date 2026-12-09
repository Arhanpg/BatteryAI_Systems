# MIT / Stanford Raw-Data Provenance & Three-Layer Reconstruction Audit

**Audit Module:** `src_v2.tte_experiments.phase1_data_audit::audit_mit_three_layers`  
**Audit Output:** [mit_raw_reconstruction_audit.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_1_data_audit/mit_raw_reconstruction_audit.json)  
**Classification:** **`PARTIALLY_BLOCKED_RAW_A_MISSING__LAYER_B_TO_C_BIT_EXACT`**

---

## 1. Objective Honest Provenance Summary
We trace MIT/Stanford (Severson et al., *Nature Energy* 2019; Attia et al., *Nature* 2020; CC BY 4.0) across three physical pipeline layers instead of claiming unverified end-to-end raw rebuild:

1. **Layer A (Canonical Raw `.mat` Archives — Externally Deleted on Disk):**
   - Historical ingestion scripts (`phase1/pipeline.py:282`, `outputs/phase1/inventory.csv` rows 2154–2157) confirm `D:\Battery datasett\MIT Standford\archive.zip` originally existed when Phase 1 ran (`2026-09-13`) and held 4 MATLAB v7.3 (HDF5) batch structs totaling **8,373,735,777 bytes** uncompressed:
     - `2017-05-12_batchdata_updated_struct_errorcorrect.mat` (`3,025,320,241 B`)
     - `2018-02-20_batchdata_updated_struct_errorcorrect.mat` (`2,022,599,329 B`)
     - `2018-04-03_varcharge_batchdata_updated_struct_errorcorrect.mat` (`89,125,795 B`)
     - `2018-04-12_batchdata_updated_struct_errorcorrect.mat` (`3,236,690,412 B`)
   - Today, `archive.zip` is **absent**. Only a truncated residual fragment (`work/080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat`, `1,367,343,104 B`, `sha256=ea417c6344f17c2bcb8644225590e56590215aa04a33d717c035e73a1579a7fe`) remains, raising `OSError` (`stored_eof = 2022599329`, `eof = 1367342592`) in `h5py`.
   - Other ZIPs inside `D:\Battery datasett\MIT Standford\` (`ju325-osfstorage-archive.zip`, `8jnr5-osfstorage-archive.zip`, `ML_SOC_Estimation_ACS_Energy_Letters-main.zip`, `COBRAPRO-main.zip`) are distinct Stanford/Onori/Chueh datasets verified unrelated to Severson et al. (2019).
   - **Verified Public Source URLs** (traced directly from local open-source `BatteryML-main.zip/batteryml/preprocess/download.py` and `https://data.matr.io/1`, CC BY 4.0):
     - `https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download` (`MATR_batch_20170512.mat`)
     - `https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download` (`MATR_batch_20170630.mat`)
     - `https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download` (`MATR_batch_20180412.mat`)
     - `https://data.matr.io/1/api/v1/file/5dcef152110002c7215b2c90/download` (`MATR_batch_20190124.mat`)

2. **Layer B (Phase 1 Extracted Derivatives — Present & Consistent Locally):**
   - All **141 per-cell Parquet files** (`outputs/phase1/parts/MIT/*.parquet`) totaling **117,729 rows** match the `MIT` subset inside LFS-tracked `outputs/phase1/model_ready_all_sources.parquet` (`190,457,694 B`, `sha256=46a596820a4f1188a72bf3e5a44d6a5af3de31b605c84b47505fb2f502094f75`).
   - Confirmed historical extraction bugs noted in `AUDIT/05_RAW_MIT_DATASET_AUDIT.md` (minutes stored in `*_duration_s`, `Qdlin` vs `V` unaligned `dqdv`, `13` spikes `>1.08`, `5,976` `IR==0` rows).

3. **Layer C (Cleaned Causal Derivative `data_v2/a2_mit_cleaned.parquet` — Bit-Exact Deterministic Rebuild Verified):**
   - Executing `src_v2.ingest.mit_cleaned_445mb::load_clean_mit_from_v1_parquet()` against Layer B deterministically reproduces `data_v2/a2_mit_cleaned.parquet` (`19,339,098 B`, `sha256=a574b46b2ed833f085f8f8a266ef61253607a53531d71d9676f5143c6ee10d2f`) with **exact DataFrame equality (`True`)**:
     - `141` cells, `117,716` retained rows (`13` >1.08 spike rows across `10` cells removed; `5,976` `IR==0` rows across `25` cells masked via `ir_available=False`; `39` EOL80 cells under 5-consecutive rule).
     - `18` prohibited leakage / corrupt columns (`dqdv_peak_height`, `raw_voltage_curve_128`, `capacity_slope_20_cycle`, `eol_cycle`, `rul_cycles`, etc.) are stripped cleanly.

---

## 2. How to Restore Raw MIT Layer A (Optional Full-Raw Rebuild)
Without claiming Layer A is currently materialized on disk, a clean environment with ~10 GB free disk space can fetch the official CC BY 4.0 raw batch files into external storage (never committed to Git):
```powershell
python -m src_v2.tte_experiments.phase1_data_audit --project-root . --data-root "D:\Battery datasett" --download-mit-raw
```
Until Layer A is re-downloaded, **this study strictly discloses** that `MIT_CHARGE_QUICK` runs from verified Layer B -> Layer C (`model_ready_all_sources.parquet` -> `a2_mit_cleaned.parquet`), NOT fresh offline parsing of the deleted 8.37 GB `archive.zip`.
