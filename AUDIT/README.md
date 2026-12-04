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
| `04_RAW_CALCE_DATASET_AUDIT.md` | Phase 2 raw CALCE (`University of maryland/`) forensic audit |
| `05_RAW_MIT_DATASET_AUDIT.md` | Phase 3 raw MIT/Stanford (`MIT Standford/` + `work/` + `parts/MIT/`) audit |
| `06_RAW_XJTU_DATASET_AUDIT.md` | Phase 4 raw XJTU (`XJTU Dataset/`) & Batch-6 forensic audit |
| `07_CROSS_DATASET_COMPARABILITY_AUDIT.md` | Phase 5 cross-source protocol, chemistry & comparability audit |
| `08_DATA_CLEANING_AUDIT.md` | Phase 6 cleaning, filtering, imputation, scaling & QC exclusions |
| `09_LABEL_CONSTRUCTION_AUDIT.md` | Phase 7 SOH, RUL, EOL, censoring & >1.30 SOH audit |
| `10_FEATURE_ENGINEERING_AUDIT.md` | Phase 8 physical validity, formulas, leakage & redundancy of 40 features + 128-pt curve |
| `11_DATA_LEAKAGE_AND_SPLIT_AUDIT.md` | Phase 9 split integrity, LODO & leakage verification |
| `12_MODEL_ARCHITECTURE_AUDIT.md` | Phase 10 architectures, parameter counts & "foundation" claim audit |
| `13_TRAINING_AND_HYPERPARAMETER_AUDIT.md` | Phase 11 training completeness, seeds, configs & checkpoints |
| `14_EXPERIMENTAL_EVALUATION_AUDIT.md` | Phase 12 metric recalculation & prediction alignment audit |
| `15_STATISTICAL_VALIDITY_AUDIT.md` | Phase 13 cell-level dependence, bootstrap & sample-size audit |
| `16_UNCERTAINTY_AND_OOD_AUDIT.md` | Phase 14 heteroscedastic NLL, MC dropout, conformal, OOD & selective risk |
| `17_PARTIAL_TELEMETRY_AUDIT.md` | Phase 15 Phase 4 voltage-only partial-cycle surrogate & LODO partial audit |
| `18_DEPLOYMENT_AND_BENCHMARK_AUDIT.md` | Phase 16 Phase 5–7 CPU/GPU/INT8/pruning/ONNX/API/shadow-pilot audit |
| `19_REPRODUCIBILITY_AND_PROVENANCE_AUDIT.md` | Phase 17 end-to-end lineage & independent reproducibility assessment |
| `20_EXISTING_CLAIMS_VERIFICATION.md` | Phase 18 claim-by-claim verification of README/Protocol/Reports |
| `21_RESEARCH_GAPS_AND_UNRESOLVED_QUESTIONS.md` | Phase 19 scientific gaps & open questions |
| `22_RESEARCH_READINESS_ASSESSMENT.md` | Phase 20 dimension-by-dimension research readiness decision |

Subdirectories: `code/`, `data/`, `features/`, `models/`, `experiments/`, `research/`, `evidence/`, `tools/`.  
Top-level indices: `FILE_BY_FILE_AUDIT_INDEX.csv`, `DATASET_FILE_MANIFEST.csv`, `CODE_FILE_AUDIT_MATRIX.csv`, `EVIDENCE_AND_ISSUE_REGISTER.csv`, `AUDIT_EXECUTION_LOG.md`.
