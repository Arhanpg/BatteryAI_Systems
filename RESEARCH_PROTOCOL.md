# Research protocol: BatteryAI Systems

This protocol replaces the exploratory Phase 3–5 interpretation for paper use.
It must be completed before reporting final performance claims.

## Data gate status (current local evidence)

The model-ready data passed hard cell-split, cycle-order, and finite-target checks
with a **CONDITIONAL_PASS** decision. It has 231 cells and 189,569 rows. The
remaining review conditions are: SOH above 1.30 must be interpreted as a label
reference issue rather than deleted automatically; CALCE A123 records require a
documented characterisation-protocol inclusion rationale; and XJTU Batch-6 needs
source-semantic review before being described as electrochemical domain shift.

## Fixed evaluation rules

- Splits are by battery cell, never by row/cycle.
- Five fixed seeds are used: `11, 22, 33, 44, 55`.
- Architecture choice is made by mean **validation** SOH RMSE only. Test data is reported after selection and is never used to choose LSTM versus GRU.
- SOH uncertainty uses 1,000 cell-level bootstrap repetitions. Cycles within a battery are not treated as independent.
- RUL is reported only for sequences with observed EOL, with the evaluated count printed beside every RUL number.
- All public-source results are laboratory-cell evidence, not an OEM pack or safety claim.

## Reviewer-driven corrections

1. Phase 4 now recomputes voltage-derived features from the observed voltage prefix and masks unavailable current/time/full-cycle variables. It is called a **voltage-only partial-cycle surrogate**, not generic partial telemetry.
2. OOD output includes public held-out-source AUROC, TPR, and FPR. This is source-shift screening only, not a real-field OOD claim.
3. Phase 3 produces seed-separated outputs, bootstrap CIs, and validation-selected model tables.
4. `--label-mode relative_early` is a controlled CALCE label-definition sensitivity analysis.
5. `--no-include-availability-masks` is the source-missingness leakage ablation.
6. Existing Phase 2 Ridge/PCR and hierarchical curve-temporal models are retained as baselines. They must be rerun under the same final split protocol before direct paper comparison.
7. Phase 5 reports unstructured pruning as a negative systems result. No NPU, MCU, TensorRT-INT8, power, or structured-pruning speed claim is made without a measured target.

## Required output artefacts

- `outputs/research/label_audit/`: CALCE target-definition audit.
- `outputs/phase3_research/`: raw seed-separated experiment artefacts.
- `outputs/research/phase3_summary/`: validation-selected paper tables.
- `outputs/phase4_research/`: partial-cycle and public-source OOD records.
- `outputs/phase5_research/`: target-host deployment benchmark, only after final candidate selection.

Do not overwrite exploratory `outputs/phase3`, `outputs/phase4`, or `outputs/phase5`; they are historical results, not final paper tables.
