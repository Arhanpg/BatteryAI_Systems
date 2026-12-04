# Code Audit: Tests & Legacy Packages (`tests/`, `EV_BATTERY_PIPELINE_REBUILD_V2/`, Root Legacy Scripts)

## 1. Unit Tests (`EV_ACCELERATOR_PROJECT/tests/`)
Three unittest modules exist (58 lines total, 14 test methods):
1. `tests/test_measurement_semantics_gate1.py` (30 lines, 4 tests): Tests `sha256`, `candidate_identity` for CALCE/XJTU, and `ZipFile` preservation.
2. `tests/test_measurement_semantics_exploratory.py` (12 lines, 4 tests): Tests `classify()` on `CS2_24`, `A123_DST-US06-FUDS-0`, `MIT`, and `XJTU Batch-6`.
3. `tests/test_measurement_semantics_gate12_raw.py` (16 lines, 6 tests): Tests `integrate_abs_ah`, `sign_summary`, and `cutoff_status`.

- **Execution Result (2026-12-04):**
  - Running `unittest discover -s EV_ACCELERATOR_PROJECT/tests` from `D:\Battery datasett` fails (`ModuleNotFoundError: No module named 'research'`).
  - Running from `EV_ACCELERATOR_PROJECT`: **14/14 tests PASS** in 0.019s.
- **Coverage Gap (`MISSING_EVIDENCE` / `NOT_TESTED`):** **Zero automated unit or integration tests exist** for `phase1/pipeline.py`, `phase2/*`, `phase3/*`, `phase4/*`, `phase5/*`, `phase6/*`, `phase7/*`, `research/statistics.py`, `research/run_feature_baselines.py`, or `research/evaluation/*`.

## 2. Legacy Packages Outside `EV_ACCELERATOR_PROJECT`
1. `EV_BATTERY_PIPELINE_REBUILD_V2/` (13 `.py` files, ~800 lines): An intermediate modular rebuild (`battery_pipeline/{calce,mit,xjtu,features,labels,qc,split,utils,archive_io,config,pipeline}.py`) created before `phase1/pipeline.py`. Uses `hampel` outlier filtering, `step_index`-aware CC/CV heuristic, and 1,000-pt Severson `delta_qdlin`, and outputs to `EV_BATTERY_PIPELINE_OUTPUT_REBUILT/`. Superseded by `phase1/pipeline.py` (note `calce.py` in V2 segmented counter resets with `reset = q < prev - max(0.05, 0.10*prev.abs())`, whereas `phase1/pipeline.py` dropped that explicit mid-cycle reset segmentation!).
2. `EV_Battery_Feature_Pipeline_Package/ev_battery_feature_pipeline.py` (1,602 lines) & `EV_Battery_Feature_Pipeline_Package (1)/ev_battery_feature_pipeline.py` (1,627 lines): Earlier monolithic CALCE-only pipeline producing `EV_BATTERY_PIPELINE_OUTPUT/` (31.45 MB Track-A CSV + 917.9 MB raw curves Parquet). Hosts the active Python 3.14 `.venv` used by `EV_ACCELERATOR_PROJECT`.
3. `EV_Battery_Dataset_Auditor_Package/ev_battery_dataset_auditor.py` (1,835 lines): Standalone recursive dataset/repo auditor that produced `BATTERY_DATA_AUDIT.yaml` (11.2 MB) and `BATTERY_DATA_AUDIT.yaml.md` (1.38 MB).
4. `ev_battery_recursive_to_csv (1).py` (1,993 lines): Standalone conversion script at corpus root.
5. `private_reports/create_project_summary.py` (64 lines): ReportLab generator for `private_reports/BatteryAI_Systems_Three_Page_Project_Report.pdf` (hardcodes inline summary metrics).
