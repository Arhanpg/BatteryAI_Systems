# Phase 3: Raw MIT/Stanford Dataset Forensic Audit

**Audit Scope:** `D:\Battery datasett\MIT Standford\`, leftover extracted member in `EV_ACCELERATOR_PROJECT\work\`, `EV_BATTERY_PIPELINE_OUTPUT_REBUILT\20260909_181738\mit_probe_index.json`, `outputs\phase1\inventory.csv`, and all 141 per-cell Parquet parts in `outputs\phase1\parts\MIT\`.  
**Generated Data Manifests:**
- `AUDIT/data/MIT_FILE_INVENTORY.csv`
- `AUDIT/data/MIT_CELL_LEVEL_STATISTICS.csv`
- `AUDIT/data/MIT_PROTOCOL_AUDIT.csv`
- `AUDIT/data/MIT_CHANNEL_AVAILABILITY.csv`
- `AUDIT/data/MIT_PROVENANCE_MANIFEST.csv`

---

## 1. Critical Raw-Source Availability & Provenance Finding (`MISSING_EVIDENCE` / `VERIFIED_FACT`, HIGH)

1. **`MIT Standford\archive.zip` IS MISSING ON DISK:**
   - `README.md`, `phase1/README.md`, `phase1/pipeline.py:282`, and `train_accelerator.py:53` all specify `D:\Battery datasett\MIT Standford\archive.zip` as the MIT/Stanford Severson et al. (2019) dataset source.
   - `outputs/phase1/inventory.csv` (rows 2154–2157) confirms that `MIT Standford\archive.zip` previously existed when Phase 1 ran on `2026-09-13` and contained 4 MATLAB v7.3 `.mat` files totaling **8,373,735,777 bytes (8.37 GB uncompressed)**:
     1. `2017-05-12_batchdata_updated_struct_errorcorrect.mat` (3,025,320,241 B)
     2. `2018-02-20_batchdata_updated_struct_errorcorrect.mat` (2,022,599,329 B)
     3. `2018-04-03_varcharge_batchdata_updated_struct_errorcorrect.mat` (89,125,795 B)
     4. `2018-04-12_batchdata_updated_struct_errorcorrect.mat` (3,236,690,412 B)
   - On disk today, `archive.zip` is **ABSENT**. Only a truncated leftover copy of the second member remains at `EV_ACCELERATOR_PROJECT/work/080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat` (`1,367,343,104` bytes vs `2,022,599,329` expected; `h5py.File` fails with `OSError: truncated file: eof = 1367342592, stored_eof = 2022599329`).
   - **Impact:** Fresh end-to-end Phase 1 raw re-parsing of MIT/Stanford is **BLOCKED** until `archive.zip` (Severson et al. 2019 / Attia et al. 2020 `data.matr.io/1/`) is restored. Current pipeline continuity relies on the 141 pre-extracted `outputs/phase1/parts/MIT/*.parquet` files.

2. **Other Files Currently in `MIT Standford\` Are Different Datasets/Papers (Unused by Phase 1):**
   - `8jnr5-osfstorage-archive.zip` (2.15 GB): contains `SL_Dataset_SECL_INR21700-M50T.zip` (Stanford Energy Control Lab LG INR21700-M50T cycling/diagnostic dataset).
   - `ju325-osfstorage-archive.zip` (1.70 GB): contains `joule_declass_sum.zip` & `joule_declass_raw.zip` (491 JSON files).
   - `ML_SOC_Estimation_ACS_Energy_Letters-main.zip` (2.42 GB): 116 `.xlsx` files (`YX01`–`YX08` WLTP/drive-cycle tests at 10/25/35/45 °C).
   - `COBRAPRO-main.zip` (6.13 MB): MATLAB DFN parameter-optimization toolbox + 13 `.mat` files.
   - Three PDFs: `1-s2.0-S2352340921001785-main.pdf` (Catenaro & Onori 2021, *Data in Brief*), `106.pdf` (Ha & Onori 2025, *JOSS* COBRAPRO), `692f51_...pdf` (Lee & Onori 2021, *JES* DEARLIBS). **None of these are Severson et al. (2019).**

---

## 2. MATLAB v7.3 Internal Structure & Phase 1 Extraction Audit

Evidence from `EV_BATTERY_PIPELINE_OUTPUT_REBUILT/20260909_181738/mit_probe_index.json` (HDF5 tree probe captured before `archive.zip` was removed), `phase1/pipeline.py:281–316`, and `outputs/phase1/parts/MIT/*.parquet`:

- **File Format:** MATLAB v7.3 (HDF5), requiring `h5py` and reference dereferencing (`batch.summary`, `batch.cycles`).
- **Extracted Cell Count:** **141 cells** (`117,729` cycle rows total), matching the 141 `parts/MIT/*.parquet` files:
  - `2017-05-12_batchdata_updated_struct_errorcorrect`: **46 cells**, `38,765` rows (532–1,225 cycles/cell)
  - `2018-02-20_batchdata_updated_struct_errorcorrect`: **47 cells**, `26,904` rows (101–1,252 cycles/cell)
  - `2018-04-03_varcharge_batchdata_updated_struct_errorcorrect`: **2 cells**, `1,053` rows (240 & 813 cycles)
  - `2018-04-12_batchdata_updated_struct_errorcorrect`: **46 cells**, `51,007` rows (540–2,237 cycles/cell)
- **Nominal Specs (Severson et al. 2019):** A123 APR18650M1A, LFP/graphite, nominal capacity **1.10 Ah**, nominal voltage **3.3 V**, cutoff bounds **2.0–3.6 V**, chamber ~30 °C, multi-step fast-charging policies + 4C constant-current discharge.
  - **Label discrepancy in Phase 1:** `phase1/pipeline.py:29` omits MIT from `NOMINAL_AH`, so all 141 MIT cells receive `nominal_capacity_ah = NaN` and `soh_label_basis = "relative_baseline"` (`QDischarge / median(first 10 positive cycles)`), where median first-10 capacity is `1.010–1.095 Ah`.
  - **Termination criterion discrepancy across batches (`VERIFIED_FACT`, HIGH):** In `2017-05-12` and `2018-04-12`, cells terminate at `0.880 Ah` (`80%` of `1.10 Ah`), whereas in `2018-02-20` (cells 0–21, 24–34, 41–46), cells terminate at **`0.825–0.829 Ah` (`75%` of `1.10 Ah`)** — i.e., cycled deeper past the 80% EOL threshold!

---

## 3. Verified Extraction & Parsing Defects in MIT (`VERIFIED_DEFECT`, HIGH)

1. **Unaligned `V` vs `Qdlin` Pairing in `dq_features` (`phase1/pipeline.py:103, 308`):**
   - `mit_probe_index.json` shows raw cycle arrays `#refs#/#a/*` have **variable lengths** (e.g., `1056`, `1104`, `1123`, `1044`, `979`, `1079`, `1063`, `1000`, `1071`), whereas `Qdlin` in Severson structs is interpolated onto a **fixed 1,000-point discharge voltage grid**.
   - `phase1/pipeline.py:308` passes `v = c["V"][j]` and `qd = c["Qdlin"][j]` into `dq_features(qd, v)`, which truncates `q, v = q[:min(len(q), len(v))], v[:min(len(q), len(v))]` (`pipeline.py:103`), pairing discharge-grid capacity values against full-cycle charge+CV+discharge raw voltage samples!
   - **Verified consequence in `parts/MIT/`:** In `2018-02-20_..._0.parquet`, `dqdv_peak_height` reaches **`28,533` to `119,801 Ah/V`** at `dqdv_peak_voltage = 3.600041 V` (CV charging plateau noise), orders of magnitude above physical LFP dQ/dV (~5–25 Ah/V).
2. **Inconsistent `raw_voltage_curve_128` Resampling (`phase1/pipeline.py:84`):**
   - `resample_curve(v, qdlin)` uses `np.argsort(qdlin)` ONLY when `len(Qdlin) == len(V)` (e.g. `1000 == 1000`), and otherwise falls back to uniform index interpolation over the entire charge+CV+discharge+rest `V` vector (verified directly in `2018-02-20_..._0.parquet` cycle 10, whose curve runs `2.35V -> 3.60V -> 2.00V -> 2.33V rest rebound`).
3. **Glitch / High-SOH Cycles & Early-Aborted Cells Retained:**
   - **11 `QDischarge` spike cycles > 1.30 SOH** exist in `parts/MIT/` and `model_ready_all_sources.csv` (`2017-05-12` cells 0 [1.539 Ah] & 18 [2.884 Ah, SOH=2.70!]; `2018-02-20` cells 22, 23, 35, 36, 39, 40 spiking to `2.01–2.17 Ah` at cycle 99–100 or 1000).
   - **Cells `2018-02-20_..._37` and `_38`** have only `101` cycles, end with `QDischarge = 2.165–2.169 Ah` (`SOH ~ 2.00`), and cell `_38` contains extreme thermocouple spikes (`temp_min_mean = -8.66 °C`, `temp_max_mean = +73.55 °C`).
   - **Zero IR (`0.000 Ω`)** appears in `2018-02-20` cells 40–46 (7 cells) and both `2018-04-03_varcharge` cells (0–1), because `IR` was recorded as `0.0` (rather than `NaN`) in the source summary struct!
4. **Silent Skip Risk on `--resume` (`phase1/pipeline.py:290–293`):**
   - `mit()` skips an entire `.mat` batch if *any* matching parquet part already exists, meaning an interrupted batch extraction would silently omit remaining cells on resume.
5. **Non-traceable Cell Barcodes (`phase1/pipeline.py:299`):**
   - Cells are named `{mat_stem}_{idx}` instead of recording Severson `batch.barcode` / `batch.channel_id` / `batch.policy`, weakening physical-cell traceability.
