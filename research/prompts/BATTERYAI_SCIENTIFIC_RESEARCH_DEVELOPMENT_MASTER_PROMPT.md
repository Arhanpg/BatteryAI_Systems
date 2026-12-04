# BatteryAI Systems — Scientific Research Development Master Prompt
## Self-contained project dossier, deep literature investigation, novelty assessment, methodology design, and IEEE research programme

**Prepared:** 4 December 2026  
**Repository:** https://github.com/Arhanpg/BatteryAI_Systems  
**Baseline revision reviewed:** f830f7f9999e6782aaa595544f988d9527bde554 (main)  
**Baseline audit:** Comprehensive forensic audit committed under AUDIT/  
**Primary target journal to assess:** IEEE Transactions on Transportation Electrification (IEEE TTE)  
**Purpose:** This document is the complete initial brief for an independent research agent. The agent is not expected to have access to the repository or local raw files.

---

# 1. ROLE AND OVERALL MISSION

Act as an independent research group with expertise in:

1. Electrochemical battery degradation and capacity-fade mechanisms.
2. Battery test protocols, capacity measurement, diagnostic reference tests, and measurement science.
3. Lithium-ion SOH and RUL estimation.
4. Battery management systems and transportation electrification.
5. Scientific machine learning, time series, recurrent models, and probabilistic modelling.
6. Domain generalization, domain adaptation, cross-chemistry and cross-protocol evaluation.
7. State-space models, Bayesian estimation, survival analysis, and censoring.
8. Measurement uncertainty, calibration, conformal prediction, and decision-making.
9. Research reproducibility, data provenance, and statistical inference.
10. IEEE Transactions peer review.

Your mission is to identify, formulate, and eventually validate **one genuinely defensible scientific contribution** emerging from the BatteryAI Systems engineering project.

The existing project already contains substantial engineering: multi-source data processing, feature extraction, recurrent models, domain-adversarial learning, uncertainty outputs, partial-telemetry experiments, deployment prototypes, and a large forensic audit. Do not simply add a larger neural network or combine familiar modules and describe the result as novel.

The research process must establish:

- The exact scientific problem that remains unresolved.
- What the closest published work has already solved.
- What the project can validly investigate with its existing sources.
- What raw data, labels, identities, or experiments are missing.
- Whether the proposed research question is identifiable from the available data.
- What mathematical contribution is genuinely different from prior work.
- What experiments could falsify the hypothesis.
- Whether the contribution is sufficiently important and relevant for IEEE TTE.

Publication is not guaranteed. Your responsibility is to recommend a scientifically sound GO, CONDITIONAL GO, or NO-GO.

---

# 2. CRITICAL RULES: NO FILE ACCESS, NO FABRICATION

You do not have the GitHub repository, local files, raw archives, source code, model checkpoints, or AUDIT directory available in this task. The dossier below is all the project context provided to you.

Therefore:

- Treat the project facts and audit results below as **reported findings from a committed audit**, not as work you personally re-executed.
- Do not claim to have inspected actual source code, run scripts, reproduced metrics, or loaded raw data.
- Distinguish facts supplied in this dossier from facts found in your own external research, interpretations, and hypotheses.
- When a claim requires code or data access, state exactly what evidence is needed.
- Do not invent missing files, data records, source-code behaviour, metrics, DOI numbers, authors, publications, or experimental outcomes.
- Do not assume that a path in the dossier means the file is currently accessible.
- Do not silently replace missing raw source data with derived Parquet/CSV artifacts.
- Do not use old model-ready metrics as proof of a corrected scientific method.

Use evidence-status tags in all major reports:

- DOSSIER_REPORTED_FACT
- LITERATURE_VERIFIED
- REASONED_INTERPRETATION
- HYPOTHESIS
- REQUIRES_RAW_DATA
- REQUIRES_CODE_VERIFICATION
- NOT_IDENTIFIABLE
- NOT_TESTED

Be a sceptical reviewer, not a project promoter.

## Research integrity requirements

1. Do not call a contribution novel until the closest-work matrix and novelty kill-test are complete.
2. Do not claim first-ever, state-of-the-art, universal generalization, or field readiness without strong evidence.
3. Distinguish DOI publication, online publication, issue publication, and preprint dates.
4. Read full-text methods, equations, data protocol, supplementary material, and code where available; abstracts alone are insufficient.
5. Search with synonyms and inspect citations in both directions.
6. A new dataset, backbone, acronym, optimizer, loss coefficient, or combination of standard modules is not automatically novel.
7. Do not treat cycles from one battery as independent samples.
8. Do not treat file names, archive members, laboratory channels, or protocol folders as proof of physical-cell identity.
9. Do not treat partial operational discharge capacity as equivalent to a complete diagnostic capacity measurement.
10. Do not silently remove high-SOH points, partial cycles, right-censored cells, anomalous records, or difficult test cells.
11. Do not tune on a held-out target domain and call the result zero-shot.
12. Do not select a target definition after inspecting test performance.
13. Preserve failed hypotheses and negative results.
14. State when sample size, data lineage, or source ambiguity prevents a claim.
15. The objective is an important scientific contribution, not merely a paper with attractive metric tables.

---

# PART I — BATTERYAi SYSTEMS PROJECT DOSSIER

# 3. PROJECT IDENTITY AND CURRENT ENGINEERING SCOPE

BatteryAI Systems is an EV battery-health engineering and research prototype. Its original seven-phase workflow is:

**Phase 1 — Data ingestion and preparation**
- Raw source inventory and parsing.
- Data cleaning and exclusions.
- Cycle and cell metadata.
- SOH, EOL, and RUL labels.
- 40 tabular features.
- A 128-point voltage-curve representation.
- Cell-disjoint train/validation/test splits.

**Phase 2 — Initial models**
- Ridge regression.
- Principal component regression (PCR).
- GRU.
- Hierarchical curve-plus-temporal model.
- Domain multi-task model.
- Mixed-source and leave-one-dataset-out experiments.

**Phase 3 — Multi-source and transfer research**
- LSTM/GRU recurrent models.
- A CNN voltage-curve encoder.
- Zero-shot and few-shot leave-one-dataset-out evaluation.
- Heteroscedastic SOH/RUL output heads.
- Monte Carlo dropout.
- Domain-adversarial learning with gradient reversal.
- Five-seed research runs.

**Phase 4 — Partial telemetry and reliability**
- Synthetic voltage-prefix truncation.
- Partial-robust LSTM fine-tuning.
- OOD and uncertainty-related scoring.
- Safety/abstention decision scaffolding.

**Phase 5 — Deployment experiments**
- CPU/GPU inference.
- FP32, FP16, dynamic INT8.
- Unstructured pruning.
- ONNX export.
- Model size, MACs, and latency analysis.

**Phase 6 — API scaffold**
- FastAPI.
- Model registry.
- SQLite event/prediction audit tables.
- Telemetry intake.

**Phase 7 — Shadow-pilot readiness**
- Telemetry contract and decision reporting.
- No verified OEM or field dataset is part of the audited evaluation.

The engineering ambition was multi-source battery SOH/RUL estimation with cross-source transfer, incomplete telemetry handling, uncertainty and edge feasibility. The next phase must first repair the scientific task definition and identify a truly distinct research contribution.

# 4. SOURCE DATASET FAMILIES

The project combines three source families. The counts below are the forensic audit's reported counts, not a fresh reconstruction performed by this research agent.

## 4.1 CALCE — University of Maryland

The audit reports:

- 91 ZIP archives.
- 2,153 archive members.
- Approximately 4.66 GB uncompressed.
- 43 CS2/CX2/A123 archives targeted by the existing Phase 1 parser.
- 48 additional archives ignored by that parser, including Capacity, Impedance, PLN, SOC, and SP1/SP2/SP3 families.
- 1,390 Excel/CSV/TXT members in the targeted 43 archives inspected by streaming audit tools.
- 955 Channel_* workbooks parsed successfully by the audit.
- 39 CALCE per-cell Parquet parts in Phase 1; 35 CALCE cell entries in the final model-ready dataset after exclusions/filtering.
- Four archives (CS2_21, CS2_8, CX2_31, CX2_4) were not parsed by the existing Phase 1 parser because their source measurements were TXT/CSV rather than XLSX/XLS. The audit identifies 383 skipped text/CSV members associated with affected cells.
- Some Arbin discharge-capacity counters are cumulative or otherwise do not reset as assumed. The current pipeline may treat cumulative values as individual-cycle capacity.
- Lexicographic workbook sorting can misorder dates where filenames use non-zero-padded month/day strings.
- Four partial-voltage-window cells (CS2_5, CS2_6, CS2_24, CS2_25) contribute 24,867 of the 44,198 model-ready CALCE rows (reported as 56.26%). Their capacity-like measurements are not necessarily complete full-discharge capacity observations.
- Some source files contain negative or out-of-range voltage observations and implausible capacity values.
- Sixteen A123 ZIP folders contain short 2–6 cycle records. The audit warns these may represent test conditions rather than 16 distinct physical batteries. Identity must not be inferred from archive names alone.
- The 32-cycle lookback causes the A123 records to be omitted from recurrent sequence datasets.
- The official CALCE collection contains multiple battery families and test protocols. Do not assume the source is one homogeneous experiment.

Primary CALCE links:
- https://calce.umd.edu/data
- https://web.calce.umd.edu/batteries/data/

## 4.2 MIT/Stanford — Severson/Attia fast-charging dataset

Audit-reported facts:

- 141 previously extracted MIT Parquet cell parts.
- 117,729 model-ready MIT cycle rows.
- The historical Phase 1 source was expected to contain four MATLAB v7.3 files in an 8.37 GB archive:
  1. 2017-05-12_batchdata_updated_struct_errorcorrect.mat
  2. 2018-02-20_batchdata_updated_struct_errorcorrect.mat
  3. 2018-04-03_varcharge_batchdata_updated_struct_errorcorrect.mat
  4. 2018-04-12_batchdata_updated_struct_errorcorrect.mat
- The canonical archive.zip was missing from the local workspace at the time of the audit. A truncated approximately 1.37 GB fragment remained and could not be opened as a valid complete HDF5 file.
- Other archives in the MIT Standford folder were different datasets or software, including an INR21700 dataset, declassified JSON data, an ML SOC estimation dataset, and COBRAPRO. They must not be mistaken for the Severson dataset.
- The historic 141 cells came from four source batches with 46, 47, 2, and 46 cells, respectively.
- The source cell family is LFP/graphite A123 APR18650M1A, nominal capacity approximately 1.10 Ah, nominal voltage approximately 3.3 V, stated voltage window approximately 2.0–3.6 V, and fast-charge policies. Verify exact source details against the original publication and MAT file metadata.
- The Phase 1 code omitted MIT from its nominal-capacity mapping and used a first-ten-cycle relative capacity baseline.
- MIT time values are reported in minutes, but the old pipeline stored durations under seconds-suffixed names without converting units.
- The old parser paired fixed-grid Qdlin values with variable-length raw V values by truncating both arrays to their minimum length. The audit reports physically implausible dQ/dV spikes.
- Fresh end-to-end MIT reconstruction is blocked until the original source archive is restored and verified.

Primary sources:
- Severson et al., “Data-driven prediction of battery cycle life before capacity degradation,” Nature Energy, 2019. DOI: https://doi.org/10.1038/s41560-019-0356-8
- Original dataset portal: https://data.matr.io/1
- XJTU authors' data page: https://wang-fujin.github.io/

## 4.3 XJTU — Xi'an Jiaotong University

Audit-reported facts:

- 55 raw MATLAB battery files.
- 27,642 raw/model-ready cycle rows.
- Six batches and different charging/discharging strategies.
- Source is described as LISHEN 18650 NCM (LiNi0.5Co0.2Mn0.3O2), nominal capacity around 2.0 Ah, nominal voltage around 3.6 V, 4.2 V upper cutoff, 2.5 V lower cutoff, approximately 1 Hz sampling.
- Raw MATLAB data structures contain voltage, current, temperature, relative time, capacity, power, system-time and description fields.
- The existing Phase 1 code did not use the original description-based event semantics and treated all records as equivalent capacity observations.
- The audit reports Batch 6 contains operational partial discharges and periodic approximately 1.9–2.0 Ah diagnostic capacity tests. In the audit's inspected samples these tests appear around cycles 1, 7, 13, etc. Original documentation and code must be read to reconcile exact spacing and wording.
- The original XJTU MATLAB code reportedly searches the descriptions for “[test capacity]” and uses a capacity interpolation routine to estimate health between diagnostic tests. This must be verified from the original files and code, including assumptions and limitations.
- The old Phase 1 code used a first-ten-cycle median for Batch 6, reportedly approximately 1.0675 Ah because shallow operational cycles contaminated the baseline.
- The later SOH <= 1.30 filter reportedly removed 4,838 of 8,404 Batch-6 rows.
- The audit reports that 0/31 Batches 1–3 cells cross the current relative 80% EOL threshold, while all eight Batch-6 cells receive a false early EOL under the contaminated baseline.
- These are serious source-semantics issues and must be resolved before scientific model experiments.

Primary sources:
- XJTU dataset documentation: https://wang-fujin.github.io/
- Official Zenodo record: https://doi.org/10.5281/zenodo.10963339
- Wang et al., “Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis,” Nature Communications, 2024. DOI: https://doi.org/10.1038/s41467-024-48779-z
- Wang et al., “Open access dataset, code library and benchmarking deep learning approaches for state-of-health estimation of lithium-ion batteries,” Journal of Energy Storage, 2024. DOI: https://doi.org/10.1016/j.est.2023.109884

# 5. MODEL-READY DATASET AND INPUT FEATURES

The historic Phase 1 outputs reportedly contain:

- 189,569 rows.
- 231 source-labelled cell entries.
- 106 columns.
- CALCE: 35 entries.
- MIT: 141 entries.
- XJTU: 55 entries.
- 40 selected tabular features.
- One 128-point raw voltage-curve vector.
- Metadata, labels, source, protocol, split and availability fields.
- A deterministic cell-level 70/15/15 split within each source using SHA256 ordering.
- The audit reports zero cell-ID overlap across train/validation/test in the historic split.

The 40 selected tabular features are grouped as follows:

**Voltage statistics (8):** mean, standard deviation, minimum, maximum, skewness, kurtosis, slope, entropy.

**Current statistics (8):** mean, standard deviation, minimum, maximum, skewness, kurtosis, slope, entropy.

**Temperature statistics (5):** mean, standard deviation, maximum, slope, entropy.

**Internal resistance (2):** resistance and resistance change.

**Protocol duration/sample counts (7):** charge/CC/CV durations and charge/discharge/CC/CV sample counts.

**Incremental-capacity/Qdlin summaries (7):** dQ/dV peak height, dQ/dV peak voltage, Qdlin minimum, variance, skewness, kurtosis and log absolute minimum.

**Availability masks (3):** temperature availability, internal-resistance availability and temperature-mean availability.

Additional input: a 128-element voltage curve.

The forensic audit reports that multiple features are not physically comparable in the old pipeline:

- MIT time values are minutes stored under seconds-suffixed columns.
- Several slope features use sample index rather than physical time.
- CALCE Qd may be cumulative across a workbook, MIT Qdlin is interpolated onto a fixed grid, and XJTU Qd resets per cycle.
- XJTU qdlin_min is reported as zero for all rows, with a constant log fallback.
- MIT dQ/dV has severe voltage/capacity alignment artifacts.
- Temperature and internal-resistance missingness patterns expose source identity.
- temperature_available and temperature_mean_available are identical.
- A source classifier reportedly reaches around 100% accuracy even after availability masks are removed.

Do not treat the current 40-feature vector or 128-point curve as a validated universal representation.

Every feature retained for new work must have a formula, units, source semantics, observation window, availability condition, and inference-time admissibility rule.

# 6. EXISTING SOH, EOL AND RUL DEFINITIONS

The old pipeline combines two SOH definitions into one target column:

- CALCE CS2/CX2: capacity divided by fixed nominal capacity (about 1.10 Ah for CS2 and 1.35 Ah for CX2).
- CALCE A123, MIT and XJTU: capacity divided by the median of the first ten positive cycle values.

This is not a consistent reference policy.

The old RUL logic defines EOL as the first cycle with SOH <= 0.80, and RUL as EOL cycle minus current cycle when EOL is observed.

The forensic audit reports:

- 4,880 records with SOH > 1.30 are removed by a later model loading filter.
- 4,838 of these are attributed to XJTU Batch 6.
- Partial-voltage CALCE records may produce EOL at cycle 1–3.
- Batch-6 may produce an apparent EOL at cycle 2.
- Only 79/231 entries were reported with observed EOL under the old target rule.
- Approximately 72.3% of MIT entries were reported as right-censored under the old 80% relative-baseline criterion.
- Phase 2 allowed negative RUL targets in part of its training pipeline; Phase 3 later applied a nonnegative RUL filter.
- For records with fewer than ten cycles, the first-ten median effectively uses the entire short trajectory and is not an independent early-life reference.

A scientifically defensible target must distinguish:

- Manufacturer nominal capacity.
- Measured initial/reference capacity.
- Periodic diagnostic capacity.
- Partial-discharge throughput.
- Operational partial-cycle measurements.
- Capacity at declared cutoff voltage/current/temperature.
- A latent health quantity inferred between diagnostic measurements.
- Observed EOL.
- Right censoring due to study termination or missing future observations.

Do not treat Q/Q_initial as a universally valid SOH formula unless both values refer to comparable diagnostic measurements under a declared protocol.

# 7. EXISTING MODEL FAMILIES AND ENGINEERING

The project contains:

- Ridge and PCR.
- Tabular GRU.
- Curve encoder plus GRU hierarchical model.
- Domain multi-task model.
- Multimodal recurrent LSTM/GRU with 1D-CNN voltage-curve encoder.
- Gradient-reversal/domain-adversarial component.
- Heteroscedastic SOH/RUL heads.
- Monte Carlo dropout.
- Phase 4 partial-robust LSTM fine-tuning using synthetic voltage-prefix masks.
- Median/MAD OOD scoring.
- Split-conformal and grouped-cell conformal experiments.
- Selective prediction scaffolding.
- CPU/GPU, FP32, FP16, dynamic INT8, pruning, ONNX experiments.
- FastAPI/SQLite service scaffold.
- Shadow-pilot and telemetry intake templates.

The confirmatory recurrent CrossDomainRNN combines a CNN curve encoder with a single-layer 128-unit LSTM/GRU and multi-task output heads. Audit-reported parameter counts are about 147,655 for the LSTM and 117,703 for the GRU. A per-cycle curve has 128 points and the recurrent lookback is 32 cycles.

Known model evidence gaps:
- No same-preprocessing, same-test-population tabular-only recurrent ablation.
- No domain_weight=0 versus 0.03 controlled DANN ablation.
- No controlled test of the CNN curve encoder's marginal contribution.
- No complete gradient-boosted baseline comparison.
- No established Transformer/TCN/PatchTST baseline.
- Recurrent models pool the temporal sequence using the last hidden state.
- Do not call the mixed-source LSTM a foundation model automatically; the term requires a defensible pretraining/task/foundation-model argument.

# 8. EXISTING EXPERIMENTS AND REPORTED PERFORMANCE

The audit reports:

- 157 experiment directories in outputs.
- 95 Phase 3 research runs over five seeds (11, 22, 33, 44, 55).
- Five Phase 4 research runs.
- 15 LODO partial-telemetry runs across three held-out sources and five seeds.
- 116 registry entries inspected.
- 137 prediction files independently recalculated.
- 150 LODO partial summary rows compared.
- MAE/RMSE reports matched prediction files closely (maximum reported MAE difference about 3.9e-5 in audited records).
- Zero NaN predictions and zero duplicate (cell_id, cycle_index) pairs in examined predictions.
- Zero cell-ID overlaps in historical train/validation/test split records.
- Cell-level bootstrap is used by a research statistics helper, rather than treating individual cycles as independent.

These are positive experiment-bookkeeping findings. They do not repair source measurement or label validity.

## 8.1 Mixed-source SOH performance

Audit-reported historic Phase 2:
- Domain multi-task SOH MAE around 0.00915.
- Feature GRU SOH MAE around 0.00934.

Audit-reported five-seed Phase 3 foundation LSTM mean test MAE around 0.01253, range approximately 0.01073–0.01591.

The validation-selected Phase 3 seed 55 was reported:
- SOH MAE 0.01157.
- SOH RMSE 0.02262.
- R² 0.9659.

Phase 4 partial-robust LSTM seed 55 at full input was reported:
- SOH MAE 0.01069.
- SOH RMSE 0.02229.

These aggregate mixed-source values are confounded by source composition, label definitions, protocol distribution, and unequal source weights. The recurrent mixed test set was reported as three CALCE cells, 21 MIT cells and eight XJTU cells; MIT dominates the row count. Treat the old results as engineering evidence, not proof of generalization.

## 8.2 Leave-one-dataset-out performance

Audit-reported Phase 3 five-seed zero-shot results:

| Held-out source | Condition | Mean test SOH MAE | Interpretation |
|---|---|---:|---|
| CALCE | LSTM native | 0.3736 ± 0.0275 | Severe failure |
| CALCE | GRU native | 0.3539 ± 0.0348 | Severe failure |
| CALCE | LSTM relative-early | 0.2634 ± 0.0580 | Still weak; target/sample population differs |
| MIT | LSTM native | 0.0592 ± 0.0194 | Moderate under old semantics |
| MIT | LSTM no masks | 0.0537 ± 0.0302 | No evidence masks help |
| MIT | LSTM few-shot | 0.0238 ± 0.0014 | Adaptation result; inspect support/test rules |
| XJTU | LSTM native | 0.0816 ± 0.0018 | Limited transfer |
| XJTU | GRU native | 0.1088 ± 0.0080 | Worse than LSTM |
| XJTU | LSTM few-shot | 0.0787 ± 0.0027 | Small improvement |

The audit reports CALCE zero-shot neural results are worse than a lagged Ridge baseline, whose MAE was about 0.194. Cross-source LODO is confounded by label definitions and ingestion bugs. LODO validation uses non-target sources; the model selected by source-validation RMSE may not be the best target-domain model. On XJTU, GRU selection reportedly produced RUL MAE around 2,894 cycles.

Do not present old LODO as a clean cross-chemistry or cross-laboratory generalization experiment.

## 8.3 Partial telemetry

Audit-reported mixed-source frozen baseline SOH MAE:
- 100%: around 0.0116
- 75%: around 0.4831
- 50%: around 0.1880
- 25%: around 0.2512

Phase 4 partial-robust LSTM reportedly improved mixed partial-input MAE to about 0.03–0.05 across some fractions, but performance was non-monotonic.

Strict LODO partial-input results show weak generalization:
- CALCE partial-robust at 25%: about 0.3284.
- MIT partial-robust at 25%: about 0.0550.
- XJTU partial-robust at 25%: about 0.2243.

The old prefix implementation has formula and observation-window defects. These are not reliable baselines for a repaired method unless rerun under identical conditions.

## 8.4 Uncertainty and OOD

Audit-reported findings:
- Sequence split conformal at nominal 95% achieved mean test coverage around 89.18%.
- At nominal 90%, one sequence split condition yielded 80.07% overall; some MIT cells had much lower coverage.
- Cell-grouped maximum-residual conformal reached around 99.98% coverage but produced very wide intervals (mean width approximately 0.39–0.48 SOH).
- Pooled OOD threshold reportedly yielded zero TPR for held-out XJTU in one condition and about 0.00–0.07% TPR for some MIT/XJTU synthetic corruption tests.
- Selective prediction tables remained NOT_MEASURED placeholders.

Uncertainty, OOD, calibration, and abstention are mature fields. A new contribution must address a specific failure mechanism and be evaluated against strong methods.

## 8.5 Deployment

Audit-reported:
- LSTM: 147,655 parameters.
- FP32 serialized model around 583 KiB.
- FP16 around 294.4 KiB.
- CPU dynamic INT8 was 2.7–4.3 times slower than CPU FP32 in the measured laptop environment.
- The prior analytical MACs estimate was 4.51 million, while audit recalculation gave approximately 25.59 million per inference because the 32-step curve encoder workload was undercounted.
- ONNX exports exist but PyTorch-vs-ONNX numerical parity was not verified.
- Static INT8 and actual MCU/NPU boards were not tested.
- Phase 6 SQLite database was empty at audit time.
- Phase 6 registry points to stale exploratory checkpoints.
- Phase 7 had no OEM/field telemetry; no verified adapter from pack-level CAN fields to cycle-level features and voltage curves was established.

The user's available hardware is an ASUS TUF Windows laptop with Ryzen 7 7000-series CPU and NVIDIA RTX 3050 Laptop GPU (4 GB VRAM). Keep computational plans realistic; do not claim field or embedded validation from laptop timing.

---

# PART II — NEWEST MEASUREMENT-SEMANTICS AUDIT STATUS

# 9. WHY THE MEASUREMENT-SEMANTICS WORK CHANGES THE RESEARCH PLAN

The latest main branch includes a measurement-semantics v2 investigation. Its committed reports state:

- 100 raw archives/files inventoried.
- 3,107 archive members/files inventoried.
- 235 previously extracted parts traced.
- 235 candidate physical identities.
- Identity confidence UNRESOLVED for all 235.
- Gate 1: STOP_FOR_HUMAN_REVIEW.
- Gate 1.1: 1,960 members inspected, seven exact duplicate-content candidates, zero physical identities verified automatically; decision PENDING HUMAN REVIEW.
- Gate 2: 193,677 exploratory cycle-level records.
- Gate 2 status: EXPLORATORY_ONLY. Raw signal segmentation, cutoff attainment and capacity integration are not established from the v1 feature parts.
- No final v2 labels, cell splits, or model-training results were created.

The event classification summary reports:
- 141,097 UNKNOWN_REVIEW_REQUIRED.
- 30,580 PARTIAL_VOLTAGE_WINDOW.
- 11,577 FULL_REFERENCE_STANDARD.
- 8,424 DYNAMIC_DRIVE_PROFILE.
- 1,983 PARTIAL_RANDOM_WALK.
- 16 INITIAL_CAPACITY_CHARACTERIZATION.

These counts are exploratory classifications, not final verified labels. Source-specific reports are provisional. MIT is reported as entirely unknown/review-required at event level in the v2 exploratory report.

## 9.1 Required meaning

- An archive member is not proof of one independent physical cell.
- A workbook is not proof of one battery.
- A channel identifier is not automatically a cell identity.
- Similar file names do not prove continuity.
- Different file names do not prove independent cells.
- Different protocols may be applied to the same physical cell.
- A cycle may contain multiple measurement segments and purposes.
- A capacity-like number is not necessarily full reference capacity.
- A partial operational event must not silently become a complete-capacity SOH target.

Do not promote any identity to VERIFIED without source identifiers, official documentation, continuous acquisition evidence, or explicitly reviewed human evidence.

## 9.2 Mandatory research gates

**Gate A — physical identity and provenance**
- Establish which records can defensibly be attributed to a physical cell.
- Separate physical cell identity, test channel, archive group, protocol segment, and file continuation.
- Keep unresolved identities explicitly unresolved.
- Do not count unresolved candidate identities as independent cells in primary statistical inference.

**Gate B — measurement-event semantics**
- Distinguish full diagnostic capacity tests, partial discharge, partial voltage windows, dynamic drive events, charge, rest, pulse/characterization, impedance, and unknown events.
- Preserve source-specific text descriptions and original metadata.
- Validate cycle boundaries, current polarity, voltage cutoffs, timestamps, and capacity integration.
- A single cycle may contain multiple events/segments.

**Gate C — raw source restoration**
- Restore the original MIT Severson archive and verify its hashes and members before claiming raw-to-model reconstruction across all three sources.
- Keep historical parts immutable.

**Gate D — target and label definition**
- Define SOH relative to a defensible reference measurement condition.
- Do not silently combine nominal and first-ten-median definitions.
- Do not silently clip SOH or delete points above 1.30.
- Preserve right-censored cells as censored.

**Gate E — fixed evaluation design**
- Define independent cell, batch and protocol units before training.
- Use the correct split for the claimed generalization problem.
- Keep all target-test records untouched during model selection and adaptation.

The existing v1 model-ready dataset is not frozen as the primary research benchmark. The audit's data manifest states candidate/not-frozen status pending raw-source and protocol review.

---

# PART III — CLOSEST LITERATURE AND REQUIRED SYSTEMATIC REVIEW

# 10. MANDATORY CLOSE-NEIGHBOUR LITERATURE STARTING SET

The following publications are especially close to the problems in this project. Verify all bibliographic details and publication status at research execution time. Read full text and supplements. They are not an exhaustive bibliography.

## 10.1 Direct battery-level/cross-dataset SOH competitor

Oseji, P. and Pinsky, E., “Battery-Level and Cross-Dataset Generalization of Data-Driven Lithium-Ion Battery State-of-Health Estimation,” Journal of Experimental and Theoretical Analyses, 26 November 2026.
DOI: https://doi.org/10.3390/jeta4040040

The paper reports raw discharge-based SOH reconstruction, CALCE/NASA data, battery-level evaluation, feature admissibility, observation-window censoring, and cross-dataset transfer. It is exceptionally close.

Do not claim novelty for simply:
- Reconstructing SOH from raw discharge data.
- Using battery-level/leave-one-battery-out splits.
- Removing target-equivalent features.
- Censoring observations at a voltage crossing.
- Demonstrating performance degradation under cross-dataset shift.

Compare its exact measurement protocol, targets, equations, independent cells, source choices, model and conclusions with the candidate contribution.

## 10.2 Cross-condition reference-selection competitor

Chen, Y., Hou, Q., Liu, J., and Wang, Y., “Reference Selection for Cross-Condition Lithium-Ion Battery State-of-Health Estimation,” World Electric Vehicle Journal, 5 November 2026.
DOI: https://doi.org/10.3390/wevj17110582

The paper compares reference protocols using XJTU Batch-3 and Batch-4. It studies reference-free, single-reference and same-rate reference choices, plus alternative regressors and grouped uncertainty. Do not claim novelty merely for selecting a diagnostic reference, comparing first/reference cycles, or comparing same-rate and fixed-rate references.

## 10.3 Protocol-aware adaptation competitor

Ma, S. et al., “A Data-Aware Adaptive Gating Framework for Cross-Protocol State-of-Health Estimation of Electric Vehicle Lithium-Ion Batteries,” Journal of Energy Storage, 30 November 2026.
DOI: https://doi.org/10.1016/j.est.2026.123805

The paper reports discrepancy-driven gating for architecture/alignment choices and selective MK-MMD for cross-protocol SOH transfer. Do not claim novelty for merely adding a protocol discrepancy score, an adaptive gate, or conditional domain alignment.

## 10.4 Cross-chemistry SOH/RUL competitor

Tanveer, M. and Kim, H. S., “A Physics-Informed Generalizable Estimator for Cross-Chemistry State-of-Health and Remaining-Useful-Life Prognostics of Heterogeneous Lithium-Ion Cells,” Mathematics, 2 December 2026.
DOI: https://doi.org/10.3390/math14234424

The paper reports a compact recurrent estimator with charge-phase information and soft monotonicity/smoothness constraints. Read its complete formulation and validation. Cross-chemistry SOH/RUL, recurrent modelling, and generic soft monotonicity are not novelty claims by themselves.

## 10.5 Censor-aware RUL competitor

Zhu, M. et al., “Leakage-Resistant and Censor-Aware Evaluation of Capacity-Only Online Remaining-Useful-Life Prediction Across Heterogeneous Lithium-Ion Battery Protocols,” Batteries 2026, 12(11), 484.
DOI: https://doi.org/10.3390/batteries12110484

The paper reports leakage-resistant, censor-aware RUL evaluation across NASA, CALCE, HUST and MATR, including cell-disjoint validation and a frozen external test. It explicitly treats early termination without threshold crossing as right censoring. Do not claim novelty for merely fixing censoring, using cell-disjoint splits, or applying a standard survival loss.

## 10.6 Public-dataset SOH benchmark reproducibility review

Li, Q. and Wang, R., “Interpreting Public-Dataset SOH Benchmarks: A Systematic Review of Evaluation Protocols and Reproducibility Evidence,” Batteries 2026, 12(11), 462, 4 November 2026.
DOI: https://doi.org/10.3390/batteries12110462

This review maps 408 studies and examines target specification, physical evaluation relationships, preprocessing scope, leakage, metrics, aggregation and reproducibility. Do not position a generic checklist or reporting framework as the primary novel method.

## 10.7 Transfer-learning review

Wang, J. et al., “Transfer learning for state-of-health prognostics of lithium-ion batteries: A survey,” Journal of Energy Storage, 1 July 2026.
DOI: https://doi.org/10.1016/j.est.2026.122169

Use its taxonomy of instance-based, adversarial and parameter-transfer approaches. DANN, few-shot transfer and standard adaptation are established families.

## 10.8 XJTU source methodology and benchmark

Wang, F. et al., “Open access dataset, code library and benchmarking deep learning approaches for state-of-health estimation of lithium-ion batteries,” Journal of Energy Storage, 2024, 77, 109884.
DOI: https://doi.org/10.1016/j.est.2023.109884

Wang, F. et al., “Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis,” Nature Communications, 2024.
DOI: https://doi.org/10.1038/s41467-024-48779-z

Inspect original XJTU processing, partial-operation semantics, periodic diagnostic measurement descriptions, and interpolation logic.

## 10.9 MIT/Stanford original source

Severson, K. A. et al., “Data-driven prediction of battery cycle life before capacity degradation,” Nature Energy, 2019.
DOI: https://doi.org/10.1038/s41560-019-0356-8

Study original data generation, fast-charge policies, MAT structures, cell barcode, channel and protocol metadata. Do not treat batch index alone as physical identity.

# 11. SYSTEMATIC LITERATURE SEARCH REQUIREMENTS

Search across:
- IEEE Xplore.
- Scopus or Web of Science if available.
- Crossref.
- OpenAlex.
- Semantic Scholar.
- Google Scholar.
- ScienceDirect.
- SpringerLink.
- Nature Portfolio.
- Wiley.
- IOP.
- MDPI.
- Relevant preprint servers (clearly separate preprints from peer-reviewed work).
- Official dataset repositories and source-code repositories.

Search the following topic families with synonyms and citation chaining:

1. Battery SOH measurement and reference-capacity definitions.
2. Raw discharge-based SOH reconstruction.
3. Periodic diagnostic capacity tests.
4. Partial discharge capacity estimation.
5. Partial voltage-window SOH estimation.
6. Online SOH from incomplete measurements.
7. Measurement-process modelling and event-conditioned observation operators.
8. Multi-protocol battery degradation.
9. Cross-cell, cross-batch, cross-laboratory and cross-chemistry generalization.
10. Domain generalization and negative transfer for battery SOH.
11. Physics-informed health estimation.
12. State-space models, Bayesian filters and latent degradation processes.
13. Joint SOH/RUL estimation.
14. Right-censored battery lifetime and survival models.
15. Measurement uncertainty and calibration.
16. Grouped conformal prediction under distribution shift.
17. Selective prediction for prognostics.
18. Missing telemetry and irregular sampling.
19. Dynamic/drive-cycle battery health.
20. Temperature, C-rate and cutoff voltage effects.
21. Feature admissibility and target-equivalent leakage.
22. Sensor gain, offset, drift, sampling and measurement error.
23. Physical battery identity, repeated cells, channels and file continuity.
24. Sparse references and diagnostic scheduling.
25. Battery health under operational reference constraints.

For every query record:
- Exact search query.
- Database or platform.
- Search date.
- Search limits/filters.
- Hits screened when available.
- Inclusion/exclusion criteria.
- DOI and canonical source.
- Online date and issue date.
- Full-text/supplement inspected or not.
- Reason for inclusion/exclusion.

Deduplicate by DOI, title and version. Do not rely on search snippets.

Aim to identify 20–30 relevant primary studies if the literature supports that coverage. The closest-work comparison must deeply analyse the 10–15 most relevant papers. The goal is coverage and accuracy, not an arbitrary paper count.

---

# PART IV — RESEARCH HYPOTHESES TO INVESTIGATE, NOT PRE-APPROVE

# 12. LEADING CANDIDATE: EVENT-SEMANTICS-AWARE HEALTH ESTIMATION

The project-grounded research question to test first is:

**Can reference-capacity-based battery health be estimated reliably when heterogeneous datasets combine complete diagnostic discharges, partial operational discharges, dynamic profiles, and intermittent reference-capacity tests, and when the measurement process itself differs across protocols?**

Potential physical/statistical distinction:
- The battery has a latent degradation/health state.
- Each observed record is produced by a particular measurement event with a protocol, cutoff, current, temperature, duration, and observation window.
- A complete diagnostic discharge may provide a reference-capacity observation under a declared condition.
- A partial operational discharge does not directly provide the same target quantity.
- Partial observations may carry information about health, but their relationship to reference capacity depends on the measurement event and operating conditions.
- The estimator should model degradation separately from the observation process instead of treating all capacity-like values as interchangeable SOH labels.
- Sparse diagnostic measurements may anchor a latent health trajectory; operational measurements may inform the estimate with explicit observation uncertainty.

A generic conceptual state-space sketch is:

x(i,k+1) = f(x(i,k), u(i,k), delta_t(i,k); theta) + w(i,k)

y(i,k) = h(e(i,k))(x(i,k), u(i,k), c(i,k); phi_e) + v(i,k)

where:
- x(i,k): latent health state for physical cell i.
- e(i,k): measurement-event type.
- u(i,k): operating conditions such as current, voltage range, temperature and duration.
- c(i,k): event/cutoff metadata.
- y(i,k): actual observed measurement, not automatically reference capacity.
- f: degradation dynamics.
- h_e: event-specific observation operator.
- w and v: process and measurement uncertainty.

This is only a conceptual starting point, not a novel equation or predetermined architecture. The research agent must compare the formulation with prior observation models, state-space battery estimation, partial-cycle inference, reference selection and protocol adaptation.

Key scientific questions:
1. Can event types be established accurately from raw metadata and signals?
2. Can physical cell identity be established?
3. Are periodic diagnostic measurements adequate anchors?
4. Can protocol metadata explain enough of the variation in partial observations?
5. Is the observation process identifiable with the number and type of available batteries?
6. Is the formulation distinct from existing partial-capacity reconstruction and reference-selection literature?
7. Does it improve a well-defined reference-health target rather than learning source identity?
8. Does it generalize to an unseen protocol/source without target-test leakage?
9. How does uncertainty grow as the diagnostic reference becomes older or less reliable?

This direction must survive a strict novelty search. Oseji/Pinsky, Chen et al., XJTU diagnostic measurement work, state-space estimation and partial-cycle literature are close neighbours. If no meaningful distinction exists, reject the candidate.

# 13. ALTERNATIVE CANDIDATE A — CENSOR-AWARE DEGRADATION AND FAILURE-TIME MODELLING

The old data show substantial right censoring and inconsistent EOL records.

Investigate whether a joint longitudinal health/survival model can combine:
- Repeated health observations.
- Sparse diagnostic capacity.
- Right-censored lifetime.
- Event-specific measurement uncertainty.
- Protocol-dependent observation intervals.

However, censor-aware RUL is directly addressed by recent work, including Zhu et al. (2026). A standard Cox, Weibull, DeepSurv, discrete-time hazard, AFT, or survival loss is not novel by itself.

Proceed only if the new method resolves a distinct identifiability or observation-process problem and clearly outperforms appropriate survival baselines under fixed tests.

# 14. ALTERNATIVE CANDIDATE B — PROTOCOL-CONDITIONAL MEASUREMENT INVARIANCE

Investigate separation of actual battery health from:
- Chemistry.
- C-rate.
- Temperature.
- Voltage cutoff.
- Sampling interval.
- Partial/full measurement role.
- Sensor/tester differences.

But domain adaptation, DANN, MMD, invariant representation, adaptive gating, and few-shot transfer are mature. Ma et al. (2026) and the 2026 transfer-learning survey are close competitors.

The contribution must explain what existing alignment methods fail to represent and why an event/measurement-aware formulation is necessary.

# 15. ALTERNATIVE CANDIDATE C — REFERENCE-AGE- AND EVENT-CONDITIONAL UNCERTAINTY

Investigate uncertainty depending on:
- Whether a diagnostic anchor exists.
- Time/cycles since the last diagnostic event.
- Partial observation length.
- Protocol mismatch.
- Sensor drift/noise.
- Identity confidence.
- Reference measurement uncertainty.

Conformal prediction, group calibration, distribution-free uncertainty, OOD detection and abstention are established. A new method must solve a clear calibration failure and be compared against strong battery-specific and general baselines.

# 16. ALTERNATIVE CANDIDATE D — A VERIFIED MEASUREMENT/HEALTH DATA RESOURCE

A new dataset, data pipeline or benchmark may be valuable if it offers high-quality physical identity, raw provenance, event semantics, diagnostic references and corrected targets. However, a recent 2026 SOH benchmarking systematic review and Oseji/Pinsky paper directly compete with generic benchmark/audit contributions.

A corrected dataset or checklist alone may not satisfy the contribution threshold for IEEE TTE. A specialist data/resource venue may fit better if the core contribution is a data resource.

---

# PART V — NOVELTY ASSESSMENT AND KILL-TEST

# 17. CLOSEST-WORK COMPARISON MATRIX

For each viable candidate, compare at minimum:
- Exact citation/DOI.
- Peer-reviewed/preprint status.
- Publication and online dates.
- Dataset(s).
- Chemistry and cell format.
- Measurement protocol.
- SOH reference definition.
- Event semantics.
- Observation window.
- Feature admissibility.
- Physical identity handling.
- Model family.
- Mathematical contribution.
- Partial observation treatment.
- Diagnostic/reference event handling.
- Right-censoring method.
- Batch/protocol/source split.
- Calibration/uncertainty method.
- Ablations.
- Statistical strength.
- Results.
- Author-stated limitations.
- Exact overlap with BatteryAI candidate.
- Exact method/claim difference.
- Evidence needed to demonstrate distinct contribution.

Do not infer novelty from using different datasets, a new backbone, or a new acronym.

# 18. WHAT COUNTS AS SUBSTANTIVE NOVELTY

Potentially substantive only if supported by theory and controlled experiments:
- A measurement/observation formulation that resolves a real ambiguity not adequately handled by prior work.
- A new physical/statistical estimator with precise mathematical contribution and defensible assumptions.
- A principled method to use heterogeneous event observations without falsely treating them as equivalent capacity labels.
- A recognised failure-mode solution that generalizes beyond one dataset.
- A useful theory or analysis of identifiability, calibration, error propagation or generalization.
- An experiment-design or estimation method that meaningfully advances battery measurement and health monitoring.

Not sufficient alone:
- More layers or a Transformer.
- Attention added to LSTM.
- Standard DANN or MMD.
- Standard conformal prediction.
- A new optimizer, coefficient or routine loss.
- A new acronym around known modules.
- A standard combination of existing methods without mechanism and ablation.
- Better MAE on invalid labels or a filtered test population.
- Correcting bugs and presenting the corrections as an algorithmic contribution.

# 19. NOVELTY KILL-TEST

For each candidate, answer explicitly:

1. Which 3–5 papers are closest?
2. What exact equation, algorithmic step or experimental protocol is different?
3. Why is the difference scientifically important?
4. Could a reviewer call it a combination of known methods?
5. Is the required data available?
6. Are there enough verified independent batteries and protocols?
7. Is the effect identifiable from this dataset?
8. Can a simple baseline explain the improvement?
9. Does the claim survive leave-one-cell-out and leave-one-protocol/batch-out?
10. Does it survive matched-target and matched-population comparisons?
11. Does it survive negative controls and leakage checks?
12. What would falsify the hypothesis?
13. What is the minimum experiment that could disprove it?
14. Would the findings still be interesting if the method does not beat the strongest baseline?
15. Why does the problem matter to transportation electrification?

Assign one verdict:
- STRONG_CANDIDATE
- CONDITIONAL_CANDIDATE
- INCREMENTAL
- DUPLICATED
- NOT_IDENTIFIABLE
- NO_GO

Reject weak ideas, including your own suggestions.

# 20. RANK CANDIDATES WITH A TRANSPARENT RUBRIC

Use this as a decision aid, not an objective truth:

| Criterion | Suggested weight |
|---|---:|
| Novelty versus closest papers | 25% |
| Physical validity and identifiability | 20% |
| Data support and independent sample adequacy | 15% |
| Experimental falsifiability | 15% |
| Transportation/BMS relevance | 10% |
| Reproducibility and compute feasibility | 10% |
| Implementation burden | 5% |

Explain scores and confidence. Do not select a candidate merely because it scores well in a subjective table.

---

# PART VI — DATA AND METHOD READINESS

# 21. CREATE A DEFENSIBLE RESEARCH DATASET BEFORE NEW MODEL TRAINING

The old model-ready dataset must not be treated as final. Propose a separate versioned dataset (for example, Research Dataset v2) only after source gates are resolved.

Never overwrite v1 Parquet parts, labels, splits, checkpoints, outputs, or reports.

## 21.1 Physical identity and provenance manifest

For each candidate physical cell, record:
- Original source/archive/member.
- Archive/member checksum.
- Original barcode, serial, channel and batch where documented.
- Test equipment/channel identifiers.
- Protocol and protocol segment.
- First/last timestamps.
- File-continuation evidence.
- Duplicate/fingerprint evidence.
- Human-review status and rationale.
- Identity confidence.
- Whether it can count as an independent unit.

Keep unresolved records explicitly unresolved.

## 21.2 Event ontology

Develop a source-agnostic event schema while retaining original source-specific values/descriptions.

Possible types:
- Full diagnostic discharge.
- Partial discharge.
- Partial-voltage-window discharge.
- Dynamic/drive-cycle discharge.
- Charge.
- CC charge.
- CV charge.
- Rest/relaxation.
- Pulse/characterization.
- Impedance/EIS.
- Capacity reference/check.
- Unknown/unresolved.

A battery cycle can contain multiple events. Represent event/segment hierarchy where appropriate. Do not force a whole cycle into one simplistic category.

Preserve:
- Original description.
- Parsed event type.
- Classification confidence.
- Parser version.
- Source documentation.
- Manual override and reason.
- Event start/end.
- Current/voltage/temperature ranges.
- Cutoff condition.
- Sampling interval.
- Capacity integration method.
- Partial/full observation flag.
- Cell identity and provenance status.

## 21.3 Physical reference-capacity policy

Compare and distinguish:
- Manufacturer nominal capacity.
- Initial measured diagnostic capacity.
- Early diagnostic reference.
- Periodic reference capacity.
- Temperature-compensated reference.
- Same-rate reference.
- Protocol-matched reference.

A valid SOH target must state:
- Numerator.
- Denominator.
- Measurement conditions for both.
- Temperature/current conditions.
- Voltage cutoffs.
- Whether capacity is fully observed.
- Whether it is measured or interpolated/estimated.
- Reference uncertainty.
- Whether reference values are comparable through time.

Do not assume nominal, first-cycle, or first-ten-cycle median is universally correct.

## 21.4 Raw signal processing

For current/time capacity integration:
- Check current polarity and units.
- Verify time units and monotonicity.
- Separate charge/rest/discharge segments.
- Integrate only the intended event.
- Handle nonuniform sampling.
- Check missing samples and timestamp discontinuities.
- Reconcile tester-provided capacity with current integration.
- Validate against original source code and diagnostic records.
- Quantify integration error and uncertainty.

Never infer complete capacity from a partial integral without a validated reconstruction method.

## 21.5 Source-specific repairs to investigate

CALCE:
- Parse supported TXT/CSV data safely.
- Sort workbooks by parsed acquisition time/date.
- Reconstruct cycle offsets from defensible chronology.
- Separate cumulative counters from per-cycle capacity.
- Evaluate current integration as an alternative where appropriate.
- Verify CS2/CX2 partial voltage-window semantics.
- Resolve whether A123 folders represent independent physical batteries, channels, or test conditions.
- Consider other CALCE families only if relevant to the final scientific question.

MIT:
- Restore original archive and verify its four members.
- Validate MATLAB v7.3/HDF5 parser.
- Preserve barcode, channel, policy and batch metadata.
- Convert minutes to seconds where required.
- Align Qdlin with its correct voltage grid, not raw V by index.
- Reconstruct curves using source-defined semantics.
- Investigate zero IR as potentially missing/invalid.
- Examine formation/spike records and temperature anomalies.
- Verify different source termination thresholds.

XJTU:
- Use description fields and original MATLAB code to identify diagnostic reference cycles.
- Reconcile actual raw event spacing against official source documentation.
- Reconstruct reference-capacity interpolation only after verifying original algorithm and assumptions.
- Preserve partial operational cycles and diagnostic full-capacity tests separately.
- Investigate the isolated 4.6397 V maximum reported for one Batch-1 cell.
- Verify nominal capacity and EOL semantics from the source.

# 22. TARGET, DEGRADATION AND CENSORING POLICY

Investigate whether the target should be:
- Capacity-based SOH under a declared diagnostic reference condition.
- A latent reference-capacity state inferred between diagnostics.
- An operational capacity/usable-energy metric.
- A multi-target representation separating health and measurement condition.

Do not put distinct quantities into one scalar SOH label without mathematical justification.

EOL:
- Specify the threshold and persistence requirement.
- Distinguish observed crossing from interpolation.
- Account for noisy threshold recrossings.
- Distinguish right-censoring from failure.
- Record whether records end because of study completion, equipment issue, missing data, or true EOL.
- Never declare the last recorded cycle to be a failure unless the event occurred.

RUL:
- Report number of observed failures and number right-censored.
- Report point error only on a clearly specified eligible population.
- Use survival-aware methods if justified.
- Compare standard AFT, Cox, discrete hazard, and other relevant baselines.
- Report cell-level uncertainty and calibration.
- Never assign pseudo-RUL zero to a censored battery.

---

# PART VII — EXPERIMENTAL DESIGN THAT CAN WITHSTAND REVIEW

# 23. PREREGISTER CLAIMS BEFORE EXPERIMENTS

Write a protocol before confirmatory experiments. It must state:
- Hypothesis.
- Primary endpoint.
- Independent unit.
- Target.
- Train/validation/test populations.
- Allowed adaptation/support information.
- Prohibited information.
- Baselines.
- Statistical test.
- Minimum practically meaningful effect.
- Stopping and falsification conditions.
- Deviations from plan.

Separate exploratory development from confirmatory evaluation.

# 24. GENERALIZATION SETTINGS MUST NOT BE CONFLATED

Different experiments answer different questions:

1. Within-cell chronological prediction (known cell, future cycles).
2. Unseen-cell generalization within one protocol.
3. Leave-one-batch-out generalization.
4. Leave-one-protocol-out generalization.
5. Leave-one-source/laboratory-out generalization.
6. Cross-chemistry generalization.
7. Few-shot adaptation to a new cell or protocol.
8. Online updating with sparse diagnostic references.

Every split must record cell, batch, protocol, source, chronology and event composition.

For unseen-cell claims, no physical cell can occur in more than one set.

For unseen-protocol claims, no test protocol group can occur in train/validation.

Few-shot adaptation must use a declared support set, with a separate untouched future/test set. Do not use target-test data to select hyperparameters or calibrate a supposedly zero-shot model.

Random cell-hash splits may scatter replicate cells from the same protocol across splits. They cannot be the only evidence for unseen-protocol claims.

# 25. STRONG BASELINES

Assess, at minimum, the appropriateness of:
- Persistence/last diagnostic reference.
- Linear and robust linear regression.
- Ridge and PCR.
- Random forest.
- Gradient boosting (XGBoost, LightGBM, CatBoost or suitable available alternative).
- Support-vector regression.
- MLP.
- Existing GRU/LSTM.
- Tabular-only recurrent model.
- Curve-only model if physically admissible.
- Curve-plus-tabular model.
- Temporal convolutional model.
- Transformer only if sample size and hypothesis justify it.
- Established physics-informed or equivalent-circuit baselines where data permit.
- A simple protocol/reference-aware baseline without the proposed method.
- State-space or survival baselines if relevant.

All methods must use the same:
- Eligible physical cells.
- Target definition.
- Input window and causal boundary.
- Train/validation/test split.
- Model-selection policy.
- Tuning budget.
- Metric aggregation.

The Phase 2 Ridge/PCR models used contemporaneous features, unlike the recurrent models' prior-cycle windows. These are not automatically fair comparators. The research baseline helper added a lag but still needs same-population verification.

# 26. REQUIRED ABLATIONS IF COMPONENTS REMAIN IN THE PAPER

Run only the ablations relevant to the final hypothesis, but address these historic evidence gaps if the related components are claimed:

- Tabular-only vs curve-only vs tabular-plus-curve.
- No DANN vs DANN, with domain weight controlled.
- Protocol metadata removed vs included.
- Event type removed vs included.
- Diagnostic reference events removed vs included.
- Partial operational observations removed vs included.
- Reference policy variations.
- Feature family ablations.
- Corrected physical-time slopes vs index-based slopes.
- Corrected Qdlin/voltage alignment.
- Observation-window definition variants.
- Calibration approach variations.
- No uncertainty head vs uncertainty-aware.
- No adaptation vs few-shot adaptation.
- Leave-batch-out vs leave-cell-out.
- Source-held-out evaluation.
- Matched test-population comparisons across target definitions.

Ablations must isolate claims, not pad the paper.

# 27. METRICS AND STATISTICAL VALIDITY

SOH:
- MAE, RMSE, R² with appropriate interpretation.
- Per-cell and macro-cell metrics.
- Per-protocol and per-source breakdown.
- Worst-cell and worst-group outcomes.
- Error by degradation stage and observation window.
- Calibration/interval metrics where relevant.

RUL/survival:
- Number of observed EOL events.
- Number and fraction right-censored.
- Concordance index.
- Time-dependent AUC where justified.
- Integrated Brier score.
- Survival probability calibration.
- Horizon-specific errors if scientifically appropriate.
- No ordinary point-error metric on fabricated RUL targets.

Uncertainty:
- Nominal vs empirical coverage.
- Interval width.
- Per-cell/protocol coverage.
- Shift calibration.
- Risk-coverage curves.
- False positive/negative rates at a defined operating threshold.
- Calibration sample size and assumptions.
- Separate epistemic, aleatoric, measurement and reference uncertainty if modelled.

Statistics:
- Treat physical batteries as independent units only when identity is verified.
- Bootstrap whole cells or independent groups, not individual correlated cycles.
- Report paired cell-level differences.
- Use paired cell bootstrap, Wilcoxon/sign-flip tests or suitable inference with assumptions stated.
- Correct multiple comparisons where appropriate.
- Five seeds are not five independent battery populations.
- Report independent cells and protocol groups beside every aggregate.

# 28. ROBUSTNESS AND FALSIFICATION

For an event-aware method investigate:
- Different voltage cutoffs.
- Different discharge currents/rates.
- Partial duration.
- Partial voltage windows.
- Fixed time windows.
- Unequal sampling frequency.
- Current gain/offset errors.
- Voltage bias/noise.
- Temperature shifts.
- Missing channels.
- Sensor drift/stuck-at conditions.
- Missing or delayed diagnostic references.
- Event classification errors.
- Event classification uncertainty.
- Unseen batch/protocol/source.
- Different chemistries.
- Sparse early-life references.
- Longer times since last diagnostic anchor.

Define partial measurements physically:
- Fixed elapsed time.
- Fixed measured voltage interval.
- Fixed SOC interval only if SOC is independently known and valid.
- Protocol-specific fraction only when event semantics support equivalence.

Do not use the first 25% of an arbitrary 128-element curve array as a universal physical prefix. Historical curve construction is inconsistent across sources.

Negative controls:
- Shuffle event labels.
- Remove protocol metadata.
- Permute reference anchors within allowed units.
- Use an intentionally incorrect reference mapping.
- Test if the model can classify laboratory source without degradation-relevant signals.
- Compare against a source/protocol classifier.
- Confirm performance is not driven by missingness or identifiers.

---

# PART VIII — MATHEMATICAL FORMULATION REQUIREMENTS

# 29. DEFINE THE TASK BEFORE DESIGNING THE ARCHITECTURE

For each candidate, specify:
- Observed data.
- Latent state.
- Measurement/event process.
- Target.
- Assumptions.
- Identifiability conditions.
- Censoring mechanism.
- Noise model.
- Inference-time information boundary.
- Training objective.
- Evaluation target.

If an event-conditioned latent health model is selected, consider:
- Degradation state evolution on physical time or a justified cycle/throughput scale.
- Event-specific observation operators.
- Full diagnostic measurements as possible direct/near-direct anchors.
- Partial observations as informative but incomplete measurements.
- Separate measurement and reference uncertainty.
- Propagation of anchor uncertainty.

Do not assume capacity must decrease monotonically at every cycle. Temperature, rest, relaxation and measurement variation can cause apparent recoveries. Use only physically justified trend constraints.

# 30. REQUIRED MATHEMATICAL OUTPUTS

For each serious candidate, provide:
1. Complete notation table.
2. State/event/observation/prediction diagram.
3. Target definition.
4. Measurement/generative model.
5. Degradation dynamics.
6. Objective/loss.
7. Uncertainty model.
8. Training algorithm.
9. Inference algorithm.
10. Computational complexity.
11. Identifiability analysis.
12. Assumptions and limitations.
13. Any theorem/guarantee with proof, or explicitly state none is claimed.
14. Mapping from each term to real source variables.
15. Which terms require additional data.

Every equation must have physical or statistical meaning. Do not add equations to create an appearance of novelty.

# 31. COMPETING FORMULATIONS

Investigate at least three credible candidate methods before selecting one. For every candidate state:
- Central hypothesis.
- Physical mechanism.
- Mathematical contribution.
- Relationship to closest work.
- Data requirements.
- Failure modes.
- Decisive falsification experiment.
- Compute/implementation burden.
- Venue fit.

Select one central contribution. Do not combine several weak ideas into an over-complicated framework.

---

# PART IX — IEEE PUBLICATION STRATEGY

# 32. PRIMARY TARGET: IEEE TRANSACTIONS ON TRANSPORTATION ELECTRIFICATION

Official publication page:
https://www.ieee-pels.org/publications/transactions-on-transportation-electrification/

Check the current official scope, author instructions, article types, page limits, open-access policies and submission requirements at execution time.

The manuscript must show a clear transportation-electrification contribution. Generic laboratory-cell regression may not be sufficient.

Possible application framing, only if supported:
- Health estimation under operationally incomplete BMS telemetry.
- Diagnostic/reference scheduling or estimation under constrained BMS observation.
- Robustness to real operating protocols.
- Health-state uncertainty for battery-management decisions.

Do not claim vehicle, pack, OEM, fleet, warranty or safety validation without corresponding data and tests.

# 33. ASSESS ALTERNATIVE JOURNALS

Consider only if scientific scope fits:

**IEEE Transactions on Instrumentation and Measurement (TIM)** if the core novelty advances measurement, calibration, acquisition, signal interpretation or uncertainty. Its official author guidance warns that AI/regression papers whose main novelty belongs to another discipline may not fit.

- Scope: https://ieee-ims.org/publication/ieee-tim
- Author guidance: https://ieee-ims.org/publication/ieee-tim/information-authors

Other possibilities only if appropriate:
- IEEE Transactions on Industrial Electronics.
- IEEE Transactions on Industrial Informatics.
- A specialist electrochemical/battery journal.
- A data-resource venue if the contribution is predominantly a curated data resource.

Create a venue-fit matrix based on official current scope. Do not choose by impact factor alone.

# 34. IEEE MANUSCRIPT READINESS

Before manuscript writing:
- Novelty matrix complete.
- Research question frozen.
- Raw provenance and target policy resolved.
- Primary dataset version frozen.
- Confirmatory protocol preregistered.
- Baselines chosen.
- Main results reproduced.
- Statistical tests completed.
- Ablations complete.
- Limitations explicit.
- Data/code availability and third-party licenses checked.
- Figures reproducible.
- No unsupported deployment/safety claims.
- All claims traceable to immutable experiment artifacts.

Possible structure:
1. Introduction.
2. Related work and precise novelty distinction.
3. Measurement/task formulation.
4. Dataset provenance and event/target definitions.
5. Proposed method.
6. Experimental protocol and baselines.
7. Main results.
8. Ablations and robustness.
9. Uncertainty and failure analysis.
10. Transportation/BMS implications and limitations.
11. Conclusion.

Do not draft the manuscript before results are frozen.

---

# PART X — SEQUENTIAL EXECUTION AND REQUIRED OUTPUTS

# 35. STAGE 0 — PROJECT AND EVIDENCE SYNTHESIS

Prepare:
- Understanding of BatteryAI engineering and phases.
- Existing claims versus audit evidence.
- Exact unresolved issues.
- Data/code facts that require direct access.
- Historical metrics versus valid primary-paper evidence.
- Research opportunity map.

Do not code.

# 36. STAGE 1 — SYSTEMATIC LITERATURE REVIEW

Produce:
- Search protocol.
- Search logs.
- Deduplicated bibliography.
- Evidence extraction matrix.
- Thematic literature review.
- Deep closest-paper analyses.
- Novelty matrix.
- Gap analysis.
- Publication chronology/status.
- Papers that invalidate or weaken candidate claims.

Use citation manager export where possible.

# 37. STAGE 2 — CANDIDATE HYPOTHESES AND DECISION

Produce at least three candidates, rank them transparently, and apply the novelty kill-test.

Select one only if it survives. Do not ask the project owner to choose from a large list of equally weighted ideas; provide a clear evidence-based recommendation.

# 38. STAGE 3 — DATA REMEDIATION SPECIFICATION

Create a detailed plan for:
- MIT archive restoration.
- Identity review.
- Event classification.
- Raw signal parsing.
- Unit consistency.
- Capacity integration.
- Reference-capacity policy.
- SOH/EOL target reconstruction.
- Partial-event semantics.
- Feature admissibility.
- Censoring.
- Fixed test cohorts.
- Dataset freeze/provenance.

Propose a separate v2 pipeline and output directory. Preserve historical artifacts.

# 39. STAGE 4 — PREREGISTERED EXPERIMENT DESIGN

Produce:
- Research questions.
- Hypotheses.
- Primary/secondary endpoints.
- Independent units.
- Split design.
- Baseline matrix.
- Model selection protocol.
- Ablation/robustness plan.
- Statistical analysis.
- Negative controls.
- Stop/go criteria.
- Compute estimates.

# 40. STAGE 5 — MATHEMATICAL METHOD SPECIFICATION

Produce:
- Formal problem.
- Full equations.
- Pseudocode.
- Architecture only if warranted.
- Physical interpretation.
- Assumptions.
- Identifiability.
- Inference-time feature contract.
- Training/inference complexity.
- Data mapping.

# 41. STAGE 6 — IMPLEMENTATION BLUEPRINT

Only after the research owner approves the candidate, produce:
- Repository structure.
- Data versioning.
- Module design.
- Unit/integration tests.
- Baseline plan.
- Training/evaluation scripts.
- Configurations.
- Experiment registry.
- Reproducibility specification.
- RTX 3050 4 GB and CPU compute plan.

Do not launch expensive training until data and experiment gates pass.

# 42. STAGE 7 — INDEPENDENT REVIEW AND PUBLICATION DECISION

After results exist:
- Recompute metrics from predictions.
- Verify cell-level aggregation.
- Recheck labels and leakage.
- Recheck splits and source overlap.
- Run paired statistical comparisons.
- Review deviations from preregistration.
- Re-run novelty search to the actual submission date.
- Conduct reviewer-style assessment.
- Provide GO/NO-GO.
- Draft paper only after this.

# 43. REQUIRED OUTPUT DIRECTORY

Create a self-contained research programme directory:

RESEARCH_DEVELOPMENT/
  README.md
  00_PROJECT_AND_AUDIT_SYNTHESIS.md
  01_RESEARCH_QUESTION_CANDIDATES.md
  02_SYSTEMATIC_LITERATURE_SEARCH_PROTOCOL.md
  03_LITERATURE_SEARCH_LOG.csv
  04_DEDUPLICATED_BIBLIOGRAPHY.csv
  05_CLOSEST_WORK_DEEP_REVIEW.md
  06_NOVELTY_AND_OVERLAP_MATRIX.csv
  07_RESEARCH_GAP_ANALYSIS.md
  08_CANDIDATE_METHOD_COMPARISON.md
  09_GO_NO_GO_NOVELTY_DECISION.md
  10_DATA_REMEDIATION_AND_V2_DATASET_SPEC.md
  11_MEASUREMENT_EVENT_ONTOLOGY.md
  12_TARGET_AND_REFERENCE_CAPACITY_POLICY.md
  13_PROPOSED_MATHEMATICAL_FORMULATION.md
  14_IDENTIFIABILITY_AND_ASSUMPTIONS.md
  15_EXPERIMENT_PREREGISTRATION.md
  16_SPLIT_AND_BASELINE_PROTOCOL.md
  17_ABLATION_AND_ROBUSTNESS_PLAN.md
  18_STATISTICAL_ANALYSIS_PLAN.md
  19_IMPLEMENTATION_BLUEPRINT.md
  20_REPRODUCIBILITY_AND_DATA_VERSIONING_PLAN.md
  21_IEEE_JOURNAL_SCOPE_ASSESSMENT.md
  22_PAPER_OUTLINE_AND_CLAIM_BOUNDARIES.md
  23_RISKS_AND_FALSIFICATION_REGISTER.csv
  24_RESEARCH_EXECUTION_ROADMAP.md
  references/
    REFERENCES.bib
    REFERENCES.md
  figures/
    research_gap_map.png
    conceptual_method_diagram.png
    experiment_design.png

Add documents if necessary. Never create dummy experiment results. Cite all external factual claims. Mark each recommendation as literature-supported, dossier-reported, reasoned, or hypothetical.

---

# PART XI — STOP/GO GATES

# 44. GATE 1 — LITERATURE NOVELTY

GO only if the closest-work analysis demonstrates a material difference. Otherwise reformulate or reject.

# 45. GATE 2 — DATA IDENTIFIABILITY

GO only if enough independent physical cells, events, reference observations and protocols can be verified. If not, reduce the claim or seek more data.

# 46. GATE 3 — TARGET VALIDITY

GO only if the target has a defensible physical definition and does not mix incompatible references.

# 47. GATE 4 — EXPERIMENTAL VALIDITY

GO only if splits and information boundaries support the stated generalization claim, populations are matched and baselines are adequate.

# 48. GATE 5 — STATISTICAL SUFFICIENCY

GO only if independent batteries/protocol groups support uncertainty and inference. If not, disclose the limitation and seek additional data.

# 49. GATE 6 — REPRODUCIBILITY

GO only if dataset versions, source hashes, code, configurations, seeds, checkpoints, predictions and analysis scripts are traceable.

# 50. GATE 7 — IEEE FIT

GO only if the central contribution is relevant to transportation electrification and matches the selected journal's current scope.

A failed gate cannot be hidden in the manuscript.

---

# PART XII — FINAL RESEARCH AGENT RESPONSE

# 51. REQUIRED FINAL ANSWERS

The final research report must answer:

1. What is the strongest research problem supported by BatteryAI Systems?
2. Why is it scientifically and practically important?
3. What has the project already implemented?
4. What has the literature already solved?
5. Which exact papers are closest?
6. What is the precise difference from the closest work?
7. Is the proposed novelty strong, incremental, duplicated, or not identifiable?
8. Which raw data must be restored or reconstructed?
9. Which measurements, labels and features can be trusted, and under what conditions?
10. What is the mathematical formulation?
11. What are the primary and secondary hypotheses?
12. What is the experiment design?
13. What baselines and ablations are mandatory?
14. What result would falsify the contribution?
15. What are the data, sample-size, and reproducibility limitations?
16. Which IEEE journal is the best fit and why?
17. What is the minimum implementation plan?
18. What is the go/no-go recommendation?

Give one clear recommendation. Do not produce 20 equally attractive directions.

If none of the candidates is sufficiently novel for IEEE TTE using the available data, state that honestly and explain what additional data or different research scope is required.

---

# PART XIII — INITIAL QUESTION AND FINAL INSTRUCTION

# 52. WORKING RESEARCH QUESTION TO TEST FIRST

Begin by testing this question against the literature:

**How can reference-capacity-based battery health be estimated reliably when heterogeneous laboratory datasets mix full diagnostic measurements with partial operational discharge events, and when the measurement process itself changes across protocols?**

The intended scientific distinction is between:
- The underlying degradation state of a physical battery.
- The event/protocol that produced each observation.
- The capacity or voltage quantity actually measured during that event.
- The uncertainty involved in converting an operational observation into a reference-health estimate.

Investigate whether an event-conditioned latent-state/observation formulation is materially different from existing reference-selection, partial-cycle estimation, observation-window censoring, state-space filtering, and protocol-adaptive SOH work.

Do not decide in advance that a neural state-space model is the answer. The best solution may be a simpler statistical estimator, probabilistic observation model, hybrid physical/statistical method, or a scientifically justified NO-GO.

# 53. FINAL INSTRUCTION

Research deeply before coding. Read primary papers, dataset documentation, original processing code, supplementary methods, and the newest relevant literature available on the execution date.

Use this dossier as the complete initial project context. You have no local file access. Do not pretend otherwise. Where raw data or code is needed, identify the exact evidence and mark the item blocked until it is available.

Do not immediately generate code or train models.

Do not invent novelty.

Do not optimize MAE at the expense of physical validity.

Do not treat v1 model-ready data as a frozen scientific benchmark.

Do not convert the seven engineering phases into a paper by merely describing them.

The goal is one important, precisely defined, experimentally testable and genuinely differentiated scientific contribution—or an honest conclusion that the present project cannot yet support one.

Work sequentially, save all research outputs, cite external claims, maintain an evidence register, and distinguish verified facts, published knowledge, hypotheses and unresolved questions.

**The objective is a scientifically defensible paper capable of withstanding rigorous IEEE peer review, not simply a paper containing a new architecture and attractive performance tables.**

---

# REFERENCES AND SOURCE LINKS

Verify all bibliographic metadata, DOI resolution, publication status and current journal scope at execution time.

1. Oseji, P. and Pinsky, E. (2026), “Battery-Level and Cross-Dataset Generalization of Data-Driven Lithium-Ion Battery State-of-Health Estimation.” https://doi.org/10.3390/jeta4040040
2. Chen, Y. et al. (2026), “Reference Selection for Cross-Condition Lithium-Ion Battery State-of-Health Estimation.” https://doi.org/10.3390/wevj17110582
3. Ma, S. et al. (2026), “A Data-Aware Adaptive Gating Framework for Cross-Protocol State-of-Health Estimation of Electric Vehicle Lithium-Ion Batteries.” https://doi.org/10.1016/j.est.2026.123805
4. Tanveer, M. and Kim, H. S. (2026), “A Physics-Informed Generalizable Estimator for Cross-Chemistry State-of-Health and Remaining-Useful-Life Prognostics of Heterogeneous Lithium-Ion Cells.” https://doi.org/10.3390/math14234424
5. Zhu, M. et al. (2026), “Leakage-Resistant and Censor-Aware Evaluation of Capacity-Only Online Remaining-Useful-Life Prediction Across Heterogeneous Lithium-Ion Battery Protocols.” https://doi.org/10.3390/batteries12110484
6. Li, Q. and Wang, R. (2026), “Interpreting Public-Dataset SOH Benchmarks: A Systematic Review of Evaluation Protocols and Reproducibility Evidence.” https://doi.org/10.3390/batteries12110462
7. Wang, J. et al. (2026), “Transfer learning for state-of-health prognostics of lithium-ion batteries: A survey.” https://doi.org/10.1016/j.est.2026.122169
8. Wang, F. et al. (2024), “Open access dataset, code library and benchmarking deep learning approaches for state-of-health estimation of lithium-ion batteries.” https://doi.org/10.1016/j.est.2023.109884
9. Wang, F. et al. (2024), “Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis.” https://doi.org/10.1038/s41467-024-48779-z
10. Severson, K. A. et al. (2019), “Data-driven prediction of battery cycle life before capacity degradation.” https://doi.org/10.1038/s41560-019-0356-8
11. CALCE battery source documentation. https://calce.umd.edu/data
12. XJTU dataset documentation. https://wang-fujin.github.io/
13. XJTU official Zenodo dataset record. https://doi.org/10.5281/zenodo.10963339
14. MIT/Stanford original dataset portal. https://data.matr.io/1
15. IEEE Transactions on Transportation Electrification. https://www.ieee-pels.org/publications/transactions-on-transportation-electrification/
16. IEEE Transactions on Instrumentation and Measurement scope. https://ieee-ims.org/publication/ieee-tim
17. IEEE Transactions on Instrumentation and Measurement author guidance. https://ieee-ims.org/publication/ieee-tim/information-authors

This is a starting reference set, not an exhaustive review or a guarantee of novelty.
