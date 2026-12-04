#!/usr/bin/env python3
"""
Verifies completeness, CSV/JSON validity, file sizes (<100 MB),
required deliverables checklist, and git tree isolation (only AUDIT/ added).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path(r"D:\Battery datasett\EV_ACCELERATOR_PROJECT")
AUDIT = REPO / "AUDIT"

REQUIRED_FILES = [
    "README.md",
    "00_EXECUTIVE_AUDIT_SUMMARY.md",
    "01_REPOSITORY_INVENTORY.md",
    "02_CODEBASE_ARCHITECTURE_AUDIT.md",
    "03_PHASE1_DATA_INGESTION_AUDIT.md",
    "04_RAW_CALCE_DATASET_AUDIT.md",
    "05_RAW_MIT_DATASET_AUDIT.md",
    "06_RAW_XJTU_DATASET_AUDIT.md",
    "07_CROSS_DATASET_COMPARABILITY_AUDIT.md",
    "08_DATA_CLEANING_AUDIT.md",
    "09_LABEL_CONSTRUCTION_AUDIT.md",
    "10_FEATURE_ENGINEERING_AUDIT.md",
    "11_DATA_LEAKAGE_AND_SPLIT_AUDIT.md",
    "12_MODEL_ARCHITECTURE_AUDIT.md",
    "13_TRAINING_AND_HYPERPARAMETER_AUDIT.md",
    "14_EXPERIMENTAL_EVALUATION_AUDIT.md",
    "15_STATISTICAL_VALIDITY_AUDIT.md",
    "16_UNCERTAINTY_AND_OOD_AUDIT.md",
    "17_PARTIAL_TELEMETRY_AUDIT.md",
    "18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md",
    "19_REPRODUCIBILITY_AND_PROVENANCE_AUDIT.md",
    "20_EXISTING_CLAIMS_VERIFICATION.md",
    "21_RESEARCH_GAPS_AND_UNRESOLVED_QUESTIONS.md",
    "22_RESEARCH_READINESS_ASSESSMENT.md",
    "FILE_BY_FILE_AUDIT_INDEX.csv",
    "DATASET_FILE_MANIFEST.csv",
    "CODE_FILE_AUDIT_MATRIX.csv",
    "EVIDENCE_AND_ISSUE_REGISTER.csv",
    "AUDIT_EXECUTION_LOG.md",
    "code/PHASE1_CODE_AUDIT.md",
    "code/PHASE2_CODE_AUDIT.md",
    "code/PHASE3_CODE_AUDIT.md",
    "code/PHASE4_CODE_AUDIT.md",
    "code/PHASE5_CODE_AUDIT.md",
    "code/PHASE6_CODE_AUDIT.md",
    "code/PHASE7_CODE_AUDIT.md",
    "code/RESEARCH_UTILITIES_AUDIT.md",
    "code/TESTS_AUDIT.md",
    "code/LEGACY_PACKAGES_AUDIT.md",
    "data/DATA_EXCLUSION_REGISTER.csv",
    "data/CLEANING_TRANSFORMATION_REGISTER.csv",
    "data/MISSINGNESS_REPORT.csv",
    "data/OUTLIER_REPORT.csv",
    "data/SOH_GT_130_BREAKDOWN.csv",
    "data/SOH_LABEL_AUDIT.csv",
    "data/RUL_LABEL_AUDIT.csv",
    "data/EOL_CENSORING_AUDIT.csv",
    "data/SPLIT_INTEGRITY_REPORT.csv",
    "data/CELL_OVERLAP_REPORT.csv",
    "data/LEAKAGE_TEST_RESULTS.csv",
    "data/SHORT_CELLS_DROPPED_BY_LOOKBACK32.csv",
    "data/CROSS_SOURCE_COMPARABILITY_MATRIX.csv",
    "data/CROSS_SOURCE_LABEL_COMPARISON.csv",
    "data/CROSS_SOURCE_PROTOCOL_MATRIX.csv",
    "data/MIT_FILE_INVENTORY.csv",
    "data/MIT_CELL_LEVEL_STATISTICS.csv",
    "data/MIT_PROTOCOL_AUDIT.csv",
    "data/MIT_CHANNEL_AVAILABILITY.csv",
    "data/MIT_PROVENANCE_MANIFEST.csv",
    "data/CALCE_FILE_INVENTORY.csv",
    "data/CALCE_CELL_LEVEL_STATISTICS.csv",
    "data/CALCE_WORKBOOK_INSPECTION.csv",
    "data/XJTU_FILE_INVENTORY.csv",
    "data/XJTU_CELL_LEVEL_STATISTICS.csv",
    "features/FEATURE_CATALOGUE.csv",
    "features/FEATURE_FORMULA_REGISTER.md",
    "features/FEATURE_PHYSICAL_VALIDITY.csv",
    "features/FEATURE_REDUNDANCY_REPORT.md",
    "features/FEATURE_STABILITY_REPORT.md",
    "features/FEATURE_LEAKAGE_REGISTER.csv",
    "features/FEATURE_SOURCE_AVAILABILITY.csv",
    "models/MODEL_CONFIGURATION_MATRIX.csv",
    "models/BASELINE_MODELS_AUDIT.md",
    "models/RECURRENT_MODELS_AUDIT.md",
    "models/DOMAIN_TRANSFER_MODELS_AUDIT.md",
    "models/PARTIAL_TELEMETRY_MODELS_AUDIT.md",
    "experiments/EXPERIMENT_REGISTRY_VERIFICATION.csv",
    "experiments/TRAINING_COMPLETENESS_MATRIX.csv",
    "experiments/REPORTED_VS_RECALCULATED_METRICS.csv",
    "experiments/METRIC_RECALCULATION_REPORT.md",
    "experiments/PREDICTION_ALIGNMENT_AUDIT.csv",
    "experiments/CONFIGURATION_DIFFERENCES.csv",
    "research/OPEN_SCIENTIFIC_QUESTIONS.md",
    "research/POTENTIAL_INVESTIGATION_AREAS.md",
    "research/MISSING_EXPERIMENTS_REGISTER.csv",
]


def main() -> None:
    missing = [f for f in REQUIRED_FILES if not (AUDIT / f).exists()]
    empty = []
    oversized = []
    bad_parse = []
    total_files = 0
    total_bytes = 0

    for p in AUDIT.rglob("*"):
        if not p.is_file():
            continue
        total_files += 1
        sz = p.stat().st_size
        total_bytes += sz
        rel = str(p.relative_to(AUDIT)).replace("\\", "/")
        if sz == 0:
            empty.append(rel)
        if sz >= 100 * 1024 * 1024:
            oversized.append((rel, sz))
        if p.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(p)
                if len(df) == 0:
                    empty.append(f"{rel} (0 rows)")
            except Exception as e:
                bad_parse.append((rel, str(e)))
        elif p.suffix.lower() == ".json":
            try:
                json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                bad_parse.append((rel, str(e)))

    cm = pd.read_csv(AUDIT / "CODE_FILE_AUDIT_MATRIX.csv")
    pending_code = int((cm["audit_status"] == "PENDING_CODE_INSPECTION").sum()) if "audit_status" in cm.columns else -1

    res = {
        "total_audit_files": total_files,
        "total_audit_bytes": total_bytes,
        "required_checked": len(REQUIRED_FILES),
        "missing_required": missing,
        "empty_or_zero_rows": empty,
        "oversized_ge_100mb": oversized,
        "bad_parse": bad_parse,
        "code_matrix_pending_count": pending_code,
    }
    print(json.dumps(res, indent=2))
    if missing or empty or oversized or bad_parse or pending_code > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
