# BatteryAI Systems — Forensic Codebase, Raw Dataset & Scientific Research Audit

This directory (`AUDIT/`) contains an evidence-driven, non-destructive forensic audit of the entire `D:\Battery datasett` workspace and the `EV_ACCELERATOR_PROJECT` (`BatteryAI_Systems`) repository on branch `research/measurement-semantics-v2` (`7e60259`).

No existing source code, configurations, raw datasets, model-ready tables, checkpoints, or historical reports were modified by this audit.

## Document Map

| Report | Scope |
|---|---|
| `00_EXECUTIVE_AUDIT_SUMMARY.md` | High-level synthesis of findings, evidence, and research readiness |
| `01_REPOSITORY_INVENTORY.md` | Phase 0 corpus/repository inventory, hashes, duplicates, LFS, missing refs |
| `02_CODEBASE_ARCHITECTURE_AUDIT.md` | Phase 1 end-to-end dependency map & cross-module defects |
| `03_PHASE1_DATA_INGESTION_AUDIT.md` | Phase 1 extraction, parsing & ingestion lineage audit |
| `04_RAW_CALCE_DATASET_AUDIT.md` | Raw CALCE (`University of maryland/`) forensic audit (Audit Report Phase 2) |
| `05_RAW_MIT_DATASET_AUDIT.md` | Raw MIT/Stanford (`MIT Standford/` + `work/` + `parts/MIT/`) audit (Audit Report Phase 3) |
| `06_RAW_XJTU_DATASET_AUDIT.md` | Raw XJTU (`XJTU Dataset/`) & Batch-6 forensic audit (Audit Report Phase 4) |
| `07_CROSS_DATASET_COMPARABILITY_AUDIT.md` | Phase 7: Cross-source protocol, chemistry & comparability audit |
| `08_DATA_CLEANING_AUDIT.md` | Phase 8: Cleaning, filtering, imputation, scaling & QC exclusions |
| `09_LABEL_CONSTRUCTION_AUDIT.md` | Phase 9: SOH, RUL, EOL, censoring & `>1.30` SOH audit |
| `10_FEATURE_ENGINEERING_AUDIT.md` | Phase 10: Physical validity, formulas, leakage & redundancy of 40 features + 128-pt curve |
| `11_DATA_LEAKAGE_AND_SPLIT_AUDIT.md` | Phase 11: Split integrity, LODO & leakage verification |
| `12_MODEL_ARCHITECTURE_AUDIT.md` | Phase 12: Architectures, parameter counts & "foundation" claim audit |
| `13_TRAINING_AND_HYPERPARAMETER_AUDIT.md` | Phase 13: Training completeness, seeds, configs & checkpoints |
| `14_EXPERIMENTAL_EVALUATION_AUDIT.md` | Phase 14: Metric recalculation & prediction alignment audit |
| `15_STATISTICAL_VALIDITY_AUDIT.md` | Phase 15: Cell-level dependence, bootstrap & sample-size audit |
| `16_UNCERTAINTY_AND_OOD_AUDIT.md` | Phase 16: Heteroscedastic NLL, MC dropout, conformal, OOD & selective risk |
| `17_PARTIAL_TELEMETRY_AUDIT.md` | Phase 17: Phase 4 voltage-only partial-cycle surrogate & LODO partial audit |
| `18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md` | Phase 18: Phase 5–7 CPU/GPU/INT8/pruning/ONNX/API/shadow-pilot audit |
| `19_REPRODUCIBILITY_AND_PROVENANCE_AUDIT.md` | Phase 19: End-to-end lineage & independent reproducibility assessment |
| `20_EXISTING_CLAIMS_VERIFICATION.md` | Phase 20: Claim-by-claim verification of README/Protocol/Reports |
| `21_RESEARCH_GAPS_AND_UNRESOLVED_QUESTIONS.md` | Phase 21: Scientific gaps & open questions |
| `22_RESEARCH_READINESS_ASSESSMENT.md` | Phase 22: Dimension-by-dimension research readiness decision |

Subdirectories: `code/`, `data/`, `features/`, `models/`, `experiments/`, `research/`, `evidence/`, `tools/`.  
Top-level indices: `FILE_BY_FILE_AUDIT_INDEX.csv`, `DATASET_FILE_MANIFEST.csv`, `CODE_FILE_AUDIT_MATRIX.csv`, `EVIDENCE_AND_ISSUE_REGISTER.csv`, `AUDIT_EXECUTION_LOG.md`.
