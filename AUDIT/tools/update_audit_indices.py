#!/usr/bin/env python3
"""
Updates AUDIT/CODE_FILE_AUDIT_MATRIX.csv, AUDIT/FILE_BY_FILE_AUDIT_INDEX.csv,
and creates AUDIT/EVIDENCE_AND_ISSUE_REGISTER.csv so every audited file,
report, dataset, and defect is cross-linked with exact classifications.
"""
from __future__ import annotations

import pandas as pd
from pathlib import Path

AUDIT_DIR = Path(r"D:\Battery datasett\EV_ACCELERATOR_PROJECT\AUDIT")


def main() -> None:
    # 1. Update CODE_FILE_AUDIT_MATRIX.csv
    cm_path = AUDIT_DIR / "CODE_FILE_AUDIT_MATRIX.csv"
    cm = pd.read_csv(cm_path)
    def map_code_status(rel: str) -> str:
        if rel.startswith("EV_ACCELERATOR_PROJECT/") or rel.startswith("EV_BATTERY_PIPELINE_REBUILD_V2/"):
            return "CODE_INSPECTED"
        if rel in (
            "EV_Battery_Feature_Pipeline_Package/ev_battery_feature_pipeline.py",
            "EV_Battery_Dataset_Auditor_Package/ev_battery_dataset_auditor.py",
            "ev_battery_recursive_to_csv (1).py",
            "private_reports/create_project_summary.py",
        ):
            return "CODE_INSPECTED"
        return "HEADER_INSPECTED"
    cm["audit_status"] = cm["relative_path"].map(map_code_status)
    cm.to_csv(cm_path, index=False)

    # 2. Update FILE_BY_FILE_AUDIT_INDEX.csv
    idx_path = AUDIT_DIR / "FILE_BY_FILE_AUDIT_INDEX.csv"
    idx = pd.read_csv(idx_path)

    def update_row(row):
        rel = str(row["relative_path"])
        cat = str(row["category"])
        ext = str(row["extension"])
        # Direct code modules
        if rel in set(cm["relative_path"]):
            row["inspected"] = "yes"
            row["audit_status"] = "CODE_INSPECTED"
            if "/phase1/" in rel or rel.endswith("run_phase1.py") or rel.endswith("train_accelerator.py"):
                row["related_report"] = "AUDIT/code/PHASE1_CODE_AUDIT.md"
            elif "/phase2/" in rel or rel.endswith("run_phase2.py"):
                row["related_report"] = "AUDIT/code/PHASE2_CODE_AUDIT.md"
            elif "/phase3/" in rel or "run_phase3" in rel:
                row["related_report"] = "AUDIT/code/PHASE3_CODE_AUDIT.md"
            elif "/phase4/" in rel or rel.endswith("run_phase4.py"):
                row["related_report"] = "AUDIT/code/PHASE4_CODE_AUDIT.md"
            elif "/phase5/" in rel or rel.endswith("run_phase5.py"):
                row["related_report"] = "AUDIT/code/PHASE5_CODE_AUDIT.md"
            elif "/phase6/" in rel or "run_phase6_phase7" in rel:
                row["related_report"] = "AUDIT/code/PHASE6_CODE_AUDIT.md"
            elif "/phase7/" in rel or rel.endswith("create_phase5_7_report.py"):
                row["related_report"] = "AUDIT/code/PHASE7_CODE_AUDIT.md"
            elif "/tests/" in rel:
                row["related_report"] = "AUDIT/code/TESTS_AUDIT.md"
            elif "/research/" in rel or "/scripts/" in rel or rel.endswith("summarize_phase3.py"):
                row["related_report"] = "AUDIT/code/RESEARCH_UTILITIES_AUDIT.md"
            else:
                row["related_report"] = "AUDIT/code/LEGACY_PACKAGES_AUDIT.md"
            return row

        # Raw datasets
        if rel.startswith("University of maryland/"):
            row["inspected"] = "yes"
            row["audit_status"] = "RAW_ARCHIVE_AUDITED"
            row["related_report"] = "AUDIT/04_RAW_CALCE_DATASET_AUDIT.md"
        elif rel.startswith("MIT Standford/"):
            row["inspected"] = "yes"
            row["audit_status"] = "RAW_SOURCE_AUDITED"
            row["related_report"] = "AUDIT/05_RAW_MIT_DATASET_AUDIT.md"
        elif rel.startswith("XJTU Dataset/"):
            row["inspected"] = "yes"
            row["audit_status"] = "RAW_ARCHIVE_AUDITED"
            row["related_report"] = "AUDIT/06_RAW_XJTU_DATASET_AUDIT.md"
        elif rel.startswith("EV_ACCELERATOR_PROJECT/outputs/phase1/parts/"):
            row["inspected"] = "yes"
            row["audit_status"] = "PART_PARQUET_AUDITED"
            row["related_report"] = "AUDIT/03_PHASE1_DATA_INGESTION_AUDIT.md"
        elif "model_ready_all_sources" in rel or "Document from Arhan Ghosarwade" in rel:
            row["inspected"] = "yes"
            row["audit_status"] = "FORENSIC_DATA_AUDITED"
            row["related_report"] = "AUDIT/08_DATA_CLEANING_AUDIT.md"
        elif ext == ".pt":
            row["inspected"] = "yes"
            row["audit_status"] = "CHECKPOINT_AUDITED"
            row["related_report"] = "AUDIT/models/MODEL_CONFIGURATION_MATRIX.csv"
        elif ext == ".onnx" or rel.endswith(".onnx.data"):
            row["inspected"] = "yes"
            row["audit_status"] = "EXPORT_INVENTORIED"
            row["related_report"] = "AUDIT/18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md"
        elif rel.endswith("test_predictions.csv") or rel.endswith("safety_decisions.csv") or rel.endswith("metrics.json") or rel.endswith("config.json"):
            row["inspected"] = "yes"
            row["audit_status"] = "EXPERIMENT_RECALCULATED"
            row["related_report"] = "AUDIT/experiments/METRIC_RECALCULATION_REPORT.md"
        elif rel.startswith("EV_ACCELERATOR_PROJECT/outputs/research/publication/final/") or rel.startswith("EV_ACCELERATOR_PROJECT/outputs/research/reliability/") or rel.startswith("EV_ACCELERATOR_PROJECT/outputs/phase"):
            row["inspected"] = "yes"
            row["audit_status"] = "ARTIFACT_AUDITED"
            row["related_report"] = "AUDIT/20_EXISTING_CLAIMS_VERIFICATION.md"
        elif rel.startswith("EV_ACCELERATOR_PROJECT/") and ext == ".md":
            row["inspected"] = "yes"
            row["audit_status"] = "DOC_AUDITED"
            row["related_report"] = "AUDIT/20_EXISTING_CLAIMS_VERIFICATION.md"
        return row

    idx = idx.apply(update_row, axis=1)
    idx.to_csv(idx_path, index=False)

    # 3. Create EVIDENCE_AND_ISSUE_REGISTER.csv
    issues = [
        ("ISS-001", "MISSING_EVIDENCE", "HIGH", "Raw MIT Dataset", "MIT Standford/archive.zip & EV_ACCELERATOR_PROJECT/phase1/pipeline.py:282", "mit()", "Expected 8.37 GB archive.zip of 4 Severson 2019 .mat files is ABSENT from disk; only a 1.37 GB truncated fragment of 2018-02-20 sits in work/ (OSError on h5py). Blocks fresh Phase 1 MIT reconstruction.", "AUDIT/05_RAW_MIT_DATASET_AUDIT.md"),
        ("ISS-002", "VERIFIED_DEFECT", "HIGH", "Phase 1 Features", "EV_ACCELERATOR_PROJECT/phase1/pipeline.py:75,139-143,281-318", "charge_duration_s, cc_duration_s, cv_duration_s", "MIT time array t is in minutes while CALCE Test_Time(s) & XJTU relative_time_min*60 are in seconds -> 60x implicit unit mismatch in *_duration_s (MIT charge_duration_s median 26.8 vs CALCE 3661 & XJTU 2960); separately curve_statistics *_slope uses sample index np.arange(x.size) rather than dt.", "AUDIT/10_FEATURE_ENGINEERING_AUDIT.md"),
        ("ISS-003", "VERIFIED_DEFECT", "HIGH", "Phase 1 Features", "EV_ACCELERATOR_PROJECT/phase1/pipeline.py:84,103,308", "dq_features / resample_curve", "Pairs MIT Qdlin (fixed len 1000 on V grid) index-by-index with variable-length raw V(t), creating unphysical dqdv_peak_height spikes up to 1.616e8 (median 53,092 on MIT vs 30.9 CALCE).", "AUDIT/10_FEATURE_ENGINEERING_AUDIT.md"),
        ("ISS-004", "VERIFIED_DEFECT", "HIGH", "Phase 1 Features", "outputs/phase1/model_ready_all_sources.parquet", "qdlin_min, qdlin_log_abs_min", "CALCE cumulative workbook Qd makes qdlin_min climb to 65.87 Ah (median 13.93); MIT uses normalized Qdlin (median -0.00025); XJTU resets Qd to 0 giving constant qdlin_min=0.0 & log_abs_min=-12.0 across all 27,642 rows.", "AUDIT/10_FEATURE_ENGINEERING_AUDIT.md"),
        ("ISS-005", "VERIFIED_DEFECT", "HIGH", "Phase 5 Deployment", "EV_ACCELERATOR_PROJECT/phase5/run.py:24,156,163", "PHASE5_CSV", "phase5/run.py defaults --data to pre-scaled/4-decimal-rounded 'Document from Arhan Ghosarwade.csv', then fits a second RobustScalerNumpy on top of already-scaled features, degrading SOH MAE from 0.0116 to 0.0138-0.0142.", "AUDIT/18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md"),
        ("ISS-006", "VERIFIED_DEFECT", "HIGH", "Phase 4 Partial Telemetry", "EV_ACCELERATOR_PROJECT/phase4/data.py:31-60", "voltage_prefix_features()", "Formula mismatch vs Phase 1 at frac=1.0: voltage_entropy uses np.log & <=16 bins (0.55x); qdlin_min/variance use dv=grad(V) instead of Qdlin (495x / 0.014x); dqdv_peak_height uses 1/|dv| clipping at 1e5.", "AUDIT/17_PARTIAL_TELEMETRY_AUDIT.md"),
        ("ISS-007", "VERIFIED_DEFECT", "HIGH", "Phase 6 Serving", "EV_ACCELERATOR_PROJECT/phase6/app.py:65-71", "_vectorize()", "Masks all 30 CURVE_DEPENDENT features to 0.0 on incomplete telemetry without calling voltage_prefix_features(), contradicting Phase 4 training.", "AUDIT/code/PHASE6_CODE_AUDIT.md"),
        ("ISS-008", "VERIFIED_DEFECT", "HIGH", "Labels & Filtering", "EV_ACCELERATOR_PROJECT/phase1/pipeline.py:360 & phase2/data.py:92", "load_frame / add_labels_splits", "Mixes nominal SOH (CS2/CX2) with first-10-median SOH (A123/MIT/XJTU), then load_frame() silently drops 4,880 rows with SOH > 1.30 (deleting 4,838 full ~2.0 Ah reference cycles from XJTU Batch-6!).", "AUDIT/08_DATA_CLEANING_AUDIT.md"),
        ("ISS-009", "VERIFIED_DEFECT", "HIGH", "Labels / EOL / RUL", "outputs/phase1/model_ready_all_sources.parquet", "eol_cycle, rul_cycles", "Partial-V CALCE cells (CS2_5,6,24,25) & XJTU Batch-6 yield eol_cycle=1..3 (min rul=-6959); MIT normalization < nominal shifts 2017-05-12 & 2018-04-12 SOH > 0.80 leaving 72.3% MIT right-censored (all 39 EOL MIT cells come from 2018-02-20).", "AUDIT/09_LABEL_CONSTRUCTION_AUDIT.md"),
        ("ISS-010", "VERIFIED_DEFECT", "HIGH", "Splitting / Exclusions", "EV_ACCELERATOR_PROJECT/phase2/data.py:SequenceStore", "lookback=32", "Silently excludes all 16 CALCE A123 cells (length 2 or 6 cycles) from every recurrent model while keeping them in train scaler and Phase 2 tabular Ridge/PCR.", "AUDIT/08_DATA_CLEANING_AUDIT.md"),
        ("ISS-011", "VERIFIED_DEFECT", "HIGH", "Uncertainty & Conformal", "outputs/research/publication/final/table_07_conformal_calibration.csv & grouped_conformal.json", "conformal multiplier", "Sequence-split conformal misses nominal 95% (89.18% mean) & 90% (80.07%, MIT cell down to 7.1%); cell-grouped max-residual reaches 99.98% but blows up width to 0.39-0.48 SOH.", "AUDIT/16_UNCERTAINTY_AND_OOD_AUDIT.md"),
        ("ISS-012", "VERIFIED_DEFECT", "HIGH", "OOD Screening", "outputs/research/publication/final/table_08 & within_source_ood.json", "threshold_selected_on_validation", "Extreme robust-z feature spikes drive pooled OOD threshold to 27,250-32,971, causing 0.0% TPR on held-out XJTU and 0.00-0.07% TPR on MIT/XJTU synthetic noise/bias; missing_temp AUROC 0.385-0.500.", "AUDIT/16_UNCERTAINTY_AND_OOD_AUDIT.md"),
        ("ISS-013", "NOT_TESTED", "HIGH", "Selective Prediction", "outputs/research/publication/final/table_09 & table_15", "run_selective_prediction.py", "Selective prediction never executed (both tables contain NOT_MEASURED placeholder; build_publication_tables.py:52,59 duplicates the same missing CSV into table_09 & table_15).", "AUDIT/16_UNCERTAINTY_AND_OOD_AUDIT.md"),
        ("ISS-014", "VERIFIED_DEFECT", "HIGH", "MCU / Resource Proxy", "EV_ACCELERATOR_PROJECT/research/deployment/analyze_embedded_model.py:11", "macs_analytical_per_inference", "Omits lookback=32 multiplier on CurveCycleEncoder Conv1d+Linear: reports 4,510,496 MACs vs true 25,588,512 MACs for n_feat_ckpt=40, param_count=147,655 (5.67x undercount).", "AUDIT/18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md"),
        ("ISS-015", "VERIFIED_DEFECT", "HIGH", "LODO Partial Protocol", "EV_ACCELERATOR_PROJECT/research/run_lodo_partial_telemetry.py:26", "prefix_25 vs voltage_only", "Both conditions run identical fraction=0.25 evaluation, making voltage_only redundant.", "AUDIT/17_PARTIAL_TELEMETRY_AUDIT.md"),
        ("ISS-016", "VERIFIED_DEFECT", "HIGH", "Feature Redundancy / Leakage", "EV_ACCELERATOR_PROJECT/phase2/data.py:FEATURES", "temperature_available == temperature_mean_available", "100% identical binary columns (r=1.0). LogisticRegression separates labs at 99.99% with 40 features and 100.00% even after dropping all 3 masks.", "AUDIT/features/FEATURE_REDUNDANCY_REPORT.md"),
        ("ISS-017", "VERIFIED_DEFECT", "HIGH", "Provenance Verification", "EV_ACCELERATOR_PROJECT/research/verify_run_provenance.py", "provenance_audit.csv", "Compares model_ready_all_sources.csv SHA256 (2dc608de...) against historical runs' .parquet SHA256 (46a59682...), falsely flagging 115/116 completed runs as HISTORICAL_DIFFERENT_OR_UNKNOWN_DATA.", "AUDIT/19_REPRODUCIBILITY_AND_PROVENANCE_AUDIT.md"),
        ("ISS-018", "VERIFIED_DEFECT", "HIGH", "Documentation & Phase 6/7 Wiring", "README.md, phase6/bootstrap.py, phase7/run.py, create_phase5_7_report.py", "Exploratory vs Research mismatch", "README, Phase 6 registry, Phase 7 shadow report, and Phase 5-7 PDF pull stale exploratory seed-42 / Document CSV results (1.38% MAE, 0.86ms) rather than validated Phase 3/4/5 research runs.", "AUDIT/20_EXISTING_CLAIMS_VERIFICATION.md"),
        ("ISS-019", "VERIFIED_DEFECT", "MEDIUM", "Phase 1 Ingestion", "EV_ACCELERATOR_PROJECT/phase1/pipeline.py:133-138,240", "event_features / calce cycle offset", "CV detection uses cycle-wide vmax - 0.01 without step separation (misclassifies pulse/drive peaks as CV); CALCE cycle offset advances by len(local_cycles) rather than max.", "AUDIT/03_PHASE1_DATA_INGESTION_AUDIT.md"),
        ("ISS-020", "VERIFIED_DEFECT", "MEDIUM", "Phase 2 Training / Models", "phase2/models.py:8, phase2/train.py:51-97", "FeatureGRU / make_static / rul_mask", "Phase 2 tabular Ridge/PCR use same-cycle contemporaneous features; FeatureGRU has dead 1>1 check; DomainMultiTask MC drops aleatoric variance; negative RUL included against softplus.", "AUDIT/code/PHASE2_CODE_AUDIT.md"),
        ("ISS-021", "VERIFIED_DEFECT", "MEDIUM", "Phase 3 Determinism / Selection", "phase3/train.py:24,79", "set_seed / train_base / lodo val", "cudnn.benchmark=True prevents bit-exact GPU determinism; validation inside training loop runs mc=20 stochastic dropout; LODO model selection uses source-domain val RMSE (picks GRU on XJTU -> 2894-cycle RUL MAE).", "AUDIT/13_TRAINING_AND_HYPERPARAMETER_AUDIT.md"),
        ("ISS-022", "VERIFIED_DEFECT", "MEDIUM", "Deployment / Quantization", "outputs/phase_mcu/final/quantization.json & phase5/run.py", "dynamic_int8 & prune_copy & onnx", "CPU dynamic INT8 is 2.7-4.3x slower than FP32 on CPU; unstructured pruning touches only ~5.6% total weights (LSTM unpruned); ONNX parity unverified; static INT8 & MCU board measurements not attempted.", "AUDIT/18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md"),
        ("ISS-023", "MISSING_EVIDENCE", "HIGH", "Experimental Ablations & Baselines", "outputs/phase3_research/ & research/run_feature_baselines.py", "Missing ablations & baselines", "No tabular-only LSTM/GRU ablation (no_curve), no DANN domain_weight=0 ablation, no XGBoost/LightGBM/Transformer baselines, no paired cell-level significance tests, no within-lab leave-one-batch-out test.", "AUDIT/21_RESEARCH_GAPS_AND_UNRESOLVED_QUESTIONS.md"),
        ("ISS-024", "VERIFIED_FACT", "HIGH", "Verification Metrics", "AUDIT/experiments/REPORTED_VS_RECALCULATED_METRICS.csv", "137 pred CSVs + 150 LODO partial", "All saved prediction metrics mathematically match reported CSV/JSONs (<=3.9e-5) with 0 NaNs and 0 duplicate (cell_id, cycle_index); cell-disjoint splits have 0 cell overlap across all splits.", "AUDIT/experiments/METRIC_RECALCULATION_REPORT.md"),
        ("ISS-025", "VERIFIED_FACT", "HIGH", "Measurement Semantics Gate", "research/measurement_semantics/ & tests/", "gate1_1, gate1_2, 14 unit tests", "All 14 unittest tests pass (0.019s). Gate 1.1 & 1.2 conservatively hold at STOP_FOR_HUMAN_REVIEW; 0 unit tests exist for phase1-phase7.", "AUDIT/code/TESTS_AUDIT.md"),
        ("ISS-026", "VERIFIED_DEFECT", "HIGH", "Raw CALCE Dataset & Parsing", "University of maryland/*.zip & EV_ACCELERATOR_PROJECT/phase1/pipeline.py", "CALCE Excel-only parser & filename sort", "48 of 91 CALCE ZIPs ignored; 4 cycling cells (CS2_21, CS2_8, CX2_31, CX2_4) fail solely because raw files are Arbin .txt/.csv (383 skipped members); string M_DD_YY workbook sorting misorders dates in CS2_33/34/35 & CX2_3.", "AUDIT/04_RAW_CALCE_DATASET_AUDIT.md"),
        ("ISS-027", "VERIFIED_FACT", "HIGH", "Raw XJTU Dataset Coverage & Batch-6", "XJTU Dataset/drive-download-*.zip", "Batch-1..6 .mat structs (55 cells, 27642 cycles)", "Batch-1..3 have 0/31 cells reaching 80% rel EOL; Batch-1/2C_battery-1 peaks at 4.6397 V; Batch-6 Sim_satellite mixes 0.11-1.33 Ah partial cycles with ~1.92 Ah [test capacity] cycles every 6th cycle.", "AUDIT/06_RAW_XJTU_DATASET_AUDIT.md"),
    ]
    pd.DataFrame(
        issues,
        columns=["issue_id", "classification", "confidence", "subsystem", "location", "target_or_symbol", "evidence_summary", "related_report"]
    ).to_csv(AUDIT_DIR / "EVIDENCE_AND_ISSUE_REGISTER.csv", index=False)
    print(f"Updated matrices: code={len(cm)}, index={len(idx)}, issues={len(issues)}")


if __name__ == "__main__":
    main()
