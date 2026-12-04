# Legacy & Sibling Packages Audit

**Scope:** Non-production and historical packages outside `phase1`–`phase7`:
1. `D:\Battery datasett\EV_BATTERY_PIPELINE_REBUILD_V2\` (`battery_pipeline/{calce.py, features.py, labels.py, mit.py, xjtu.py}`, `README.md`)
2. `D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\ev_battery_feature_pipeline.py` (1,602 lines)
3. `D:\Battery datasett\EV_Battery_Dataset_Auditor_Package\ev_battery_dataset_auditor.py` (1,835 lines)
4. Root/sibling scripts: `EV_ACCELERATOR_PROJECT\train_accelerator.py` (181 lines), `D:\Battery datasett\ev_battery_recursive_to_csv (1).py`, `D:\Battery datasett\private_reports\create_project_summary.py`

---

## 1. `EV_BATTERY_PIPELINE_REBUILD_V2/`

* **Purpose:** An earlier clean-room rebuild attempt that completed CALCE parsing + conservative SOH labeling, while leaving MIT and XJTU explicitly **blocked on raw schema probing**.
* **Observed Behavior (`calce.py`, `features.py`, `labels.py`, `mit.py`, `xjtu.py`):**
  - `mit.py:60-61` (`extract_mit`): Probes up to 20 `.mat` files, saves `mit_probe_index.json`, and stops: `"Probe complete. Full parsing remains intentionally blocked until the actual MAT field mapping is confirmed."` (Classification: `VERIFIED_FACT`)
  - `xjtu.py:60-66` (`extract_xjtu`): Contains a duplicate `def extract_xjtu(root, out): return probe_xjtu(root, out)` at L65 that **shadows** the L21 definition and calls an undefined `probe_xjtu()` name (`NameError` if executed!). (`VERIFIED_DEFECT`, `HIGH` confidence)
  - `labels.py` (observed prior to Phase 1 refactor): Keeps `soh` and `soh_relative_to_baseline` distinct when nominal capacity is unknown rather than silently conflating them (more conservative than `phase1/pipeline.py:360`).

---

## 2. `EV_Battery_Feature_Pipeline_Package/`

* **Environment Role:** Houses the active `.venv\` (Python 3.14.6, PyTorch 2.14.0+cu126, pandas, pyarrow, etc.) used to run `EV_ACCELERATOR_PROJECT`.
* **Source Code (`ev_battery_feature_pipeline.py`, L1–73):**
  - Explicitly refuses to guess unresolved schemas (CALCE `SP1`/`SP2`/`SP3` `.xls`, calendar capacity `.xls`, headerless EIS, MIT MATLAB v7.3 refs, XJTU struct names) and separates `soh` (requires `--nominal-capacity-map`) from `soh_relative_to_baseline` (`NaN` if unmapped).
  - Causal design note (`L70-72`): builds cell-wise splits before computing train statistics.
  - **Execution status relative to current pipeline:** **Superseded / Not called** by `EV_ACCELERATOR_PROJECT` Phases 1–7.

---

## 3. `EV_Battery_Dataset_Auditor_Package/`

* **Source Code (`ev_battery_dataset_auditor.py`, L1–100+):**
  - Recursive dataset/repo/ZIP/MAT/Excel/AST auditor (~1,835 lines) producing structured YAML/Markdown audits (`output_audit/`, `output_audit2/`).
  - **Defect / Risk Note:** Historical runs left artifacts inside `EV_BATTERY_PIPELINE_OUTPUT_REBUILT\20260909_181738\mit_probe_index.json` which serves as indirect metadata evidence of the now-missing `MIT Standford/archive.zip` member (`2017-05-12`, alongside `outputs/phase1/inventory.csv` listing `2017-05-12`, `2018-02-20`, `2018-04-03_varcharge`, `2018-04-12`).

---

## 4. `train_accelerator.py` & Other Standalone Utilities

* **`EV_ACCELERATOR_PROJECT\train_accelerator.py` (181 lines):** **Dead standalone prototype.** Hardcodes `MIT Standford/archive.zip` (L53), excludes `A123` CALCE cells (L75), trains a tiny 1-feature (`soh` only, `lookback=16`, `hidden=32`) RNN, and exports to `outputs/`. Never invoked by `run_phase*.py` or `research/`. (`VERIFIED_FACT`)
* **`ev_battery_recursive_to_csv (1).py`:** Standalone recursive Excel/MAT flattener script outside the git repository (`D:\Battery datasett`). Not used by Phase 1–7.
* **`private_reports\create_project_summary.py` (64 lines):** ReportLab script generating the 3-page PDF `private_reports/BatteryAI_Systems_Three_Page_Project_Report.pdf` (`L8`, inline hardcoded metrics; contains no training or evaluation logic).

---

## 5. Why Legacy Separation Matters for Research Integrity

1. Three different engineering lineages coexist in `D:\Battery datasett`: the conservative `EV_Battery_Feature_Pipeline_Package` / `REBUILD_V2` prototypes (which kept nominal SOH and relative SOH separate and refused unprobed schemas), the main `EV_ACCELERATOR_PROJECT` `phase1`–`phase7` pipeline, and the `research/` hardening layer.
2. When `EV_ACCELERATOR_PROJECT\phase1\pipeline.py` replaced the conservative prototype, it **relaxed** two safeguards: it merged `soh_nominal` and `soh_relative_baseline` into one `soh` column (`L360`) and ingested MIT + XJTU Batch-6 without resolving index misalignment or partial-discharge reference cycles — creating the downstream `4,880` high-SOH rows and `CALCE` protocol mismatch later flagged by Gate 1.
