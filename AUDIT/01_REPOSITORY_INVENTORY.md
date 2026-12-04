# Phase 0: Repository & Corpus Inventory

**Audit Timestamp (UTC):** 2026-12-03T18:43:30Z  
**Corpus Root:** `D:\Battery datasett`  
**Git Repository Root:** `D:\Battery datasett\EV_ACCELERATOR_PROJECT` (`https://github.com/Arhanpg/BatteryAI_Systems.git`)  
**Branch / HEAD:** `research/measurement-semantics-v2` @ `7e6025993365f3c5f42cac1b1323cc5c2996d815`  
**Machine-Readable Manifests:**  
- `AUDIT/FILE_BY_FILE_AUDIT_INDEX.csv` (1,694 indexed project/data/artifact files; excludes `.venv`, `.git` internals, `__pycache__`, and `AUDIT/` itself)
- `AUDIT/DATASET_FILE_MANIFEST.csv` (1,063 dataset, archive, checkpoint, and data-artifact rows)
- `AUDIT/CODE_FILE_AUDIT_MATRIX.csv` (97 code/script files)
- `AUDIT/tools/phase0_summary.json` (deterministic discovery summary)

---

## 1. Global Corpus Counts & Storage Size

| Metric | Count / Size |
|---|---:|
| Total directories (including `.venv`, `.git`, `__pycache__`) | 7,723 |
| Total files (including `.venv`, `.git`, `__pycache__`) | 46,473 |
| Total corpus storage size | 35,962,021,245 bytes (35.96 GB / 33.49 GiB) |
| `.venv` files excluded from `FILE_BY_FILE_AUDIT_INDEX.csv` | 44,140 files (4,938,855,149 bytes / 4.94 GB) |
| `.git` internal object/metadata files excluded | 551 files (6,270,353,136 bytes / 6.27 GB) |
| `__pycache__` bytecode files excluded | 87 files (754,389 bytes) |
| **Indexed project, raw-data, code & experiment files** | **1,694 files (24,752,036,626 bytes / 24.75 GB)** |

---

## 2. File Counts by Extension

### Indexed Files (1,694 files)
`.csv` (398), `.json` (375), `.pt` (292), `.parquet` (243), `.zip` (115), `.py` (96), `.md` (65), `.pkl` (41), `.png` (16), `.txt` (13), `.log` (13), `.pdf` (6), `.onnx` (5), `.data` (5 — ONNX external weights), `<no_ext>` (4), `.yaml` (2), `.mat` (2), `.db` (1), `.tmp` (1), `.ps1` (1).

### Full Corpus Top Extensions (46,473 files, including `.venv` & `.git`)
`.py` (12,095), `.h` (9,969), `.pyc` (9,954), `.pb` (6,356), `.onnx` (1,922), `<no_ext>` (1,569), `.pyi` (488), `.csv` (437), `.json` (395), `.pyd` (318), `.pt` (292), `.parquet` (247).

---

## 3. Largest Directories & Largest Files

### Top-Level Directories (`D:\Battery datasett`)
| Directory | Total Files | Total Bytes | Role |
|---|---:|---:|---|
| `EV_ACCELERATOR_PROJECT` | 2,086 | 15,133,980,801 | Primary Git repo, code, outputs, dumps, `.git` |
| `MIT Standford` | 7 | 6,282,050,981 | MIT/Stanford-named raw download folder |
| `EV_Battery_Feature_Pipeline_Package` | 44,143 | 4,938,917,914 | Legacy feature pipeline + active `.venv` |
| `University of maryland` | 91 | 3,997,500,240 | CALCE raw ZIP archives |
| `XJTU Dataset` | 5 | 2,897,006,918 | XJTU raw ZIP archives & reference repos |
| `EV_BATTERY_PIPELINE_OUTPUT` | 10 | 1,021,512,073 | Earlier CALCE pipeline output |
| `Battery dataset opensource code` | 11 | 898,395,185 | Open-source battery code archives |
| `.` (root files) | 6 | 765,531,279 | `EV_BATTERY_PIPELINE_OUTPUT.zip`, `BATTERY_DATA_AUDIT.yaml`, etc. |
| `FULL_FORENSIC_AUDIT_EXPORT_SMOKE` | 6 | 25,678,554 | Markdown forensic export smoke output |
| `private_reports` | 5 | 774,960 | Private 3-page PDF & rendered PNGs |
| `EV_BATTERY_PIPELINE_OUTPUT_REBUILT` | 4 | 213,302 | Rebuilt pipeline run logs & MIT probe JSON |
| `BatteryAI_Systems_remote_inspect` | 67 | 146,440 | Shallow clone of `BatteryAI_Systems` `main` |
| `EV_Battery_Feature_Pipeline_Package (1)` | 4 | 141,534 | Secondary copy of legacy pipeline |
| `EV_BATTERY_PIPELINE_REBUILD_V2` | 25 | 98,474 | Modular legacy rebuild (`battery_pipeline/`) |
| `EV_Battery_Dataset_Auditor_Package` | 3 | 72,590 | Legacy dataset auditor script |

### `EV_ACCELERATOR_PROJECT` Subdirectories (Indexed, Non-`.git`/Non-`__pycache__`)
| Subdirectory | Indexed Files | Bytes |
|---|---:|---:|
| `.` (root) | 31 | 4,123,304,075 |
| `outputs` | 1,366 | 3,022,756,482 |
| `work` | 2 | 1,413,590,961 |
| `phase5` | 4 | 296,577,988 |
| `phase1_smoke2` | 11 | 4,103,912 |
| `tmp` | 12 | 2,404,569 |
| `research` | 46 | 149,088 |
| `logs` | 13 | 41,166 |
| `phase3` | 6 | 30,134 |
| `phase1` | 3 | 29,214 |
| `phase2` | 5 | 25,706 |
| `scripts` | 2 | 23,151 |
| `output` | 1 | 23,099 |
| `phase4` | 4 | 21,411 |
| `phase6` | 4 | 13,845 |
| `FULL_FORENSIC_AUDIT` | 2 | 9,274 |
| `phase7` | 3 | 3,645 |
| `tests` | 3 | 3,421 |
| `reports` | 4 | 2,729 |
| `probes` | 1 | 47 |
| `phase1_smoke2_work` | 1 | 0 |

### Top 15 Largest Indexed Files
1. `MIT Standford/ML_SOC_Estimation_ACS_Energy_Letters-main.zip` — 2,419.73 MB
2. `MIT Standford/8jnr5-osfstorage-archive.zip` — 2,153.88 MB
3. `EV_ACCELERATOR_PROJECT/MASTER_RESEARCH_DUMP.md` — 2,111.98 MB
4. `XJTU Dataset/drive-download-20260902T190928Z-1-001.zip` — 1,768.12 MB
5. `MIT Standford/ju325-osfstorage-archive.zip` — 1,698.12 MB
6. `EV_ACCELERATOR_PROJECT/MASTER_RESEARCH_DUMP.zip` — 1,469.44 MB
7. `EV_ACCELERATOR_PROJECT/work/080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat` — 1,367.34 MB
8. `EV_BATTERY_PIPELINE_OUTPUT/preprocessing/calce_cycling_raw_curves.parquet` — 917.91 MB
9. `EV_BATTERY_PIPELINE_OUTPUT.zip` — 751.89 MB
10. `XJTU Dataset/drive-download-20260902T190928Z-1-002.zip` — 668.66 MB
11. `EV_ACCELERATOR_PROJECT/outputs.zip` — 490.81 MB
12. `EV_ACCELERATOR_PROJECT/outputs/phase1/model_ready_all_sources.csv` — 466.68 MB
13. `Battery dataset opensource code/SOHbenchmark-main.zip` — 437.51 MB (duplicate of #14)
14. `XJTU Dataset/SOHbenchmark-main.zip` — 437.51 MB
15. `University of maryland/CX2_3.zip` — 425.52 MB

---

## 4. Artifact Category Breakdown

- **Archives (`.zip`):** 115 total (`University of maryland`: 91, `Battery dataset opensource code`: 11, `XJTU Dataset`: 5, `MIT Standford`: 4, `EV_ACCELERATOR_PROJECT`: 3 [`code.zip`, `outputs.zip`, `MASTER_RESEARCH_DUMP.zip`], corpus root: 1 [`EV_BATTERY_PIPELINE_OUTPUT.zip`]).
- **Raw Datasets:** 100 archive files + 3 PDFs across `University of maryland/` (91 ZIPs), `MIT Standford/` (4 ZIPs + 3 PDFs), and `XJTU Dataset/` (5 ZIPs), plus 2 leftover extracted `.mat` files in `EV_ACCELERATOR_PROJECT/work/`.
- **Derived Datasets & Manifests:** 243 files under `outputs/phase1/` (including 235 per-cell `.parquet` files in `parts/{CALCE:39, MIT:141, XJTU:55}`, `model_ready_all_sources.{csv,parquet}`, `inventory.csv`, `cell_metadata.csv`, `split_assignment.csv`), plus `phase5/Document from Arhan Ghosarwade.csv` (296.56 MB), `EV_BATTERY_PIPELINE_OUTPUT/`, and `outputs/research/measurement_semantics_v2/`.
- **Model Checkpoints & Serialized Artifacts:** 297 files (292 `.pt`, 5 `.onnx`) + 5 `.onnx.data` external weight blobs + 41 `.pkl` preprocessors/models/OOD references.
- **Experimental Outputs:** 778 `.csv`/`.json`/`.md`/`.png`/`.pdf`/`.parquet` files + 48 other output files under `EV_ACCELERATOR_PROJECT/outputs/`.
- **Source Code & Scripts:** 97 files (`EV_ACCELERATOR_PROJECT`: 78 `.py` + 1 `.ps1`; legacy packages & root: 18 `.py`).
- **Documentation & Reports:** 84 `.md`/`.pdf`/`.txt` files across root, `EV_ACCELERATOR_PROJECT`, `reports/`, `output/pdf/`, `private_reports/`, and `FULL_FORENSIC_AUDIT/`.

---

## 5. Integrity Checks: Duplicates, Empty Files, Symlinks, LFS, Git Tracking & Missing References

1. **Duplicate Files by SHA-256:** 38 duplicate hash groups detected:
   - `Battery dataset opensource code/SOHbenchmark-main.zip` == `XJTU Dataset/SOHbenchmark-main.zip` (437,513,033 B)
   - `Battery dataset opensource code/XJTU-Battery-Dataset-Papers-Summary-main.zip` == `XJTU Dataset/XJTU-Battery-Dataset-Papers-Summary-main.zip` (20,826,196 B)
   - `Battery dataset opensource code/Battery-dataset-preprocessing-code-library-main.zip` == `XJTU Dataset/Battery-dataset-preprocessing-code-library-main.zip` (1,882,515 B)
   - `University of maryland/SP1_Initial capacity_10_16_2015 (1).zip` == `SP1_Initial capacity_10_16_2015.zip` (3,370,015 B)
   - `University of maryland/SP3_Initial capacity_10_16_2015 (1).zip` == `SP3_Initial capacity_10_16_2015.zip` (3,604,342 B)
   - `outputs/research/measurement_semantics_v2/events/measurement_events_exploratory.csv` == `manifests/cycle_semantics_exploratory.csv` (137,893,555 B; same for `.parquet` pair at 13,350,610 B)
   - `outputs/phase5_research/seed11/benchmark.csv` == `comparison.csv` (3,093 B; same in `outputs/phase5/` at 3,017 B)
   - `outputs/research/publication/final/table_09_selective_prediction.csv` == `table_15_selective_prediction.csv` (68 B)
   - `outputs/phase2/*/preprocessor.{pkl,json}` identical across models within each experiment; `outputs/phase3/foundation_mixed_lstm/{preprocessor.pkl,feature_contract.json}` identical across all 5 foundation seeds; `ood_reference.pkl` identical across all 5 Phase 4 seeds.
2. **Empty Files:** 1 (`EV_ACCELERATOR_PROJECT/phase1_smoke2_work/powershell_can_write.tmp`, 0 bytes).
3. **Broken Symbolic Links:** 0.
4. **Unexpected File Formats / Artifacts:**
   - `.onnx.data` (5 files): ONNX external-data sidecar weight files created alongside `.onnx` exports.
   - `EV_ACCELERATOR_PROJECT/phase5/Document from Arhan Ghosarwade.csv` (296.56 MB, LFS-tracked): Despite its generic name, it has the exact 106-column Phase 1 schema and 189,569 rows, **but its feature values (`voltage_mean = -0.5356`, `discharge_capacity_ah = 5.5859`) are pre-scaled and truncated to ~4 decimals, unlike `outputs/phase1/model_ready_all_sources.csv` (`voltage_mean = 3.1687`)** — yet `phase5/run.py` defaults to reading this file! (Investigated in Phase 6 / Phase 16.)
   - `EV_ACCELERATOR_PROJECT/work/` retains 2 leftover extracted `.mat` files (`080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat` [1.37 GB] and `8f867671f0cfafb5_2C_battery-2.mat` [46.2 MB]).
5. **Git LFS Status:** All 8 LFS-tracked paths in `.gitattributes` are materialized locally (`0` pointer-only files).
6. **Git Tracking vs Local Files (`EV_ACCELERATOR_PROJECT`):**
   - Tracked: 1,463 files (`1` tracked modified: `research/measurement_semantics/README.md`).
   - Untracked (excluding `AUDIT/`): 11 files (`FULL_FORENSIC_AUDIT/*`, `research/measurement_semantics/{identity_review,raw_events,reconstruct_raw_events}.py`, `scripts/create_forensic_markdown.py`, `tests/test_measurement_semantics_gate12_raw.py`, and `outputs/research/measurement_semantics_v2/*` gate1_2/identity_review files).
   - Gitignored on disk: 50 indexed files (`MASTER_RESEARCH_DUMP.{md,zip}`, `code.zip`, `outputs.zip`, `work/*`, smoke runs, exploratory CSVs).
   - Outside Git repo: All sibling directories in `D:\Battery datasett\` (raw datasets, legacy packages, `private_reports/`, `EV_BATTERY_PIPELINE_OUTPUT*`, `Battery dataset opensource code/`).
7. **Files Mentioned in Documentation but Missing from Disk:**
   - **`MIT Standford/archive.zip`** (mentioned in `README.md`, `phase1/README.md`, `phase1/pipeline.py`, `train_accelerator.py`, and recorded in `outputs/phase1/inventory.csv` as containing the 4 Severson 2019 MATLAB v7.3 `.mat` files totaling 8.37 GB uncompressed): **ABSENT from `MIT Standford/` on disk.** Only one extracted member (`2018-02-20_batchdata_updated_struct_errorcorrect.mat`) remains in `EV_ACCELERATOR_PROJECT/work/`.
   - **`outputs/research/measurement_semantics_v2/audit/gate1_1_identity_evidence_report.md`** (referenced in `FULL_FORENSIC_AUDIT/README.md`): **ABSENT from disk** (only `gate1_1_decision_report.md` and `gate1_1_summary.json` exist).
