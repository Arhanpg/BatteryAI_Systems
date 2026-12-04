# Phase 19: Reproducibility & Provenance Audit

**Primary Evidence Sources:**
- [`AUDIT/FILE_BY_FILE_AUDIT_INDEX.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/FILE_BY_FILE_AUDIT_INDEX.csv)
- [`outputs/research/reproducibility/data_availability_report.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/reproducibility/data_availability_report.json)
- [`outputs/experiments/experiment_registry_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/experiments/experiment_registry_summary.json) & [`outputs/experiments/provenance_audit.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/experiments/provenance_audit.csv)
- [`outputs/research/data_integrity/final_audit/final_dataset_manifest.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/data_integrity/final_audit/final_dataset_manifest.json)
- [`phase3/train.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/train.py), [`research/audit_repository.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/audit_repository.py), [`research/verify_run_provenance.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/verify_run_provenance.py)

---

## 1. End-to-End Raw-to-Model Reproducibility Status

| Pipeline Stage | End-to-End Re-Runnable From Scratch Today? | Exact Audit Classification & Evidence |
| :--- | :---: | :--- |
| **Phase 1: CALCE raw ingestion** | YES (43 cycling ZIPs; slow) | `University of maryland/` contains all 91 original ZIPs on disk. |
| **Phase 1: XJTU raw ingestion** | YES (55 `.mat` files) | `XJTU Dataset/` contains both `drive-download-*.zip` archives intact on disk. |
| **Phase 1: MIT raw ingestion** | **NO (BLOCKED)** | `MIT Standford/archive.zip` (8.37 GB Severson `.mat` archive) is **missing from disk** (`MISSING_EVIDENCE`, HIGH). Only a truncated `1.37 GB` copy of `2018-02-20` sits in `work/`. Existing Phase 1 cannot be freshly regenerated for MIT. |
| **Phase 2–4 & `research/` from `model_ready`** | YES (on existing Parquet/CSV) | Both `model_ready_all_sources.parquet` (`190.5 MB`) and `.csv` (`466.7 MB`) are materialized locally (all 8 LFS pointers verified intact). |
| **Phase 5 (`phase5/run.py`)** | Broken default path | Defaults to pre-scaled `phase5/Document from Arhan Ghosarwade.csv` instead of `model_ready_all_sources.parquet`. |

---

## 2. Provenance & Verification Tool Defects

1. **False `HISTORICAL_DIFFERENT_OR_UNKNOWN_DATA` Flag Across 115 Registered Runs (`outputs/experiments/provenance_audit.csv`, `VERIFIED_DEFECT`, HIGH):**
   - Historical configs declared `declared_dataset_path = outputs\phase1\model_ready_all_sources.parquet` with `declared_dataset_sha256 = 46a596820a4f1188a72bf3e5a44d6a5af3de31b605c84b47505fb2f502094f75` (exact SHA256 of `.parquet`!).
   - `verify_run_provenance.py` computed `current_dataset_sha256 = 2dc608de125f8406cc096cc0c70eafbf145fc3027fb135cb5725bee1ad52243e` — which is the SHA256 of **`model_ready_all_sources.csv`**, NOT `.parquet`!
   - Comparing the CSV hash against each run's `.parquet` hash marked **115/116** registered runs `dataset_matches_current = False` (`HISTORICAL_DIFFERENT_OR_UNKNOWN_DATA`) falsely! (`data_availability_report.json` confirms `.csv` = `2dc608de...` and `.parquet` = `46a59682...`.)
2. **Broken Schema Checker in `research/audit_repository.py` (`data_availability_report.json:22-31`, `VERIFIED_DEFECT`, MEDIUM):**
   - `data_availability_report.json` lists all 8 required columns under `"schema_missing_columns"` for `model_ready_all_sources.csv` because `research/audit_repository.py:38` reads only `256` bytes (`stream.read(256)`), truncating the `106`-column CSV header line before `"source"`, `"cycle_index"`, `"split"`, `"soh"`, etc. — yet sets `"readable": true` and `"run_eligibility": {"phase3_to_phase5": true}` anyway!
3. **Dataset Not Frozen (`final_dataset_manifest.json`, `VERIFIED_FACT`):**
   - Explicitly carries `"dataset_version": "v004_candidate_not_frozen"` and `"freeze_status": "NOT_FROZEN_PENDING_ORIGINAL_DATASET_PROTOCOL_REVIEW"`.
4. **Commit Identity & Uncommitted Files:**
   - Recorded historical runs cite commit `594ee63...`; `initial_repository_audit.md` cites `86ea005...`; current workspace HEAD is `7e60259` on branch `research/measurement-semantics-v2` with pre-existing untracked `measurement_semantics_v2` / `FULL_FORENSIC_AUDIT` artifacts.
   - `phase3/train.py:24` uses `torch.backends.cudnn.benchmark = True`, preventing bit-exact GPU determinism across repeated runs.
5. **Test Coverage Gap (`tests/`):**
   - `python -B -m unittest discover -s tests -v` (in `EV_ACCELERATOR_PROJECT`) runs `14` unit tests (`0.019s`, `OK`) covering only `research/measurement_semantics/`. Zero automated tests exist for `phase1`–`phase7`, feature extraction, label construction, `PartialTelemetryDataset`, or API inference.
