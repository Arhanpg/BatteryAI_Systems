# Codex Master Implementation & Experiment Prompt
## BatteryAI Systems v2 — Event-Conditioned Latent-Health State-Space Estimation with Asynchronous Multi-Rate Diagnostic Anchoring (EC-SSM)

**Prepared from:** *BatteryAI Scientific Research Programme: Novelty Audit, Methodological Specification, and IEEE Publication Assessment.docx* (54 pages, supplied by project owner)  
**Repository:** https://github.com/Arhanpg/BatteryAI_Systems  
**Research baseline revision:** f830f7f9999e6782aaa595544f988d9527bde554 (main; confirm actual current HEAD before work)  
**Research direction:** CONDITIONAL GO, blocked until data gates A–E pass  
**Primary intended venue:** IEEE Transactions on Transportation Electrification (IEEE TTE), conditional on scientific results and venue fit  
**Execution target:** a reproducible, leakage-resistant, data-v2 research implementation and complete preregistered experiment programme  
**Hardware to support:** Ryzen 7 7000-series CPU, NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM; main EC-SSM should run CPU-only

---

# 0. NON-NEGOTIABLE MISSION AND ORDER OF OPERATIONS

You are Codex operating in the BatteryAI_Systems repository workspace. You have access to the repository workspace and may have access to some or all locally mounted raw data. Your first job is to establish what is actually available. Do not assume the raw datasets, canonical MIT archive, or all audit artifacts exist just because this prompt describes them.

Act as a principal scientific software engineer working with a sceptical battery prognostics research team. Your goal is to implement and rigorously test a new, compact, causal research candidate called:

**EC-SSM — Event-Conditioned Latent-Health State-Space Estimation with Asynchronous Multi-Rate Diagnostic Anchoring.**

This is a research hypothesis, not an established novel contribution. Do not presume it will work or be publishable. A hard falsification checkpoint is mandatory.

The intended scientific question is:

**Can a battery estimator track a canonical reference-capacity health state causally online when its observation stream mixes incomplete or dynamic operational events with sparse, potentially rate-mismatched full diagnostic check-ups, without treating partial operational throughput as full capacity and without training on non-causal offline interpolation pseudo-labels?**

The central proposed distinction is to separate:
1. The latent battery degradation/health dynamics.
2. The measurement event and protocol that generate an observation.
3. The actual physical quantity observed in that event.
4. The uncertainty due to process evolution, event measurement, diagnostic-rate mismatch, and parameter uncertainty.
5. The decision of when an additional diagnostic capacity check is worth scheduling.

Do not start by coding a large neural network. Start with evidence and data gates, establish a valid dataset, then implement a low-parameter statistical/state-space baseline, and only then run the full experiment suite.

**Hard rule:** No v2 model training, confirmatory experiment, or publication claim may proceed until all applicable data gates A–E pass. If a gate fails, implement diagnostics and report the blocker. Never fabricate a result or mark an experiment passed merely because its output file exists.

---

# 1. PROJECT CONTEXT — READ THIS BEFORE CHANGING ANYTHING

BatteryAI Systems was built through seven engineering phases:

- Phase 1: multi-source ETL, raw parsing, cleaning, SOH/EOL/RUL labels, 40 tabular features, 128-point voltage curves, and cell-level splits.
- Phase 2: Ridge, PCR, GRU, curve-temporal, and domain multi-task baselines.
- Phase 3: multi-source recurrent CrossDomainRNN, 1D CNN curve encoder, 128-unit LSTM/GRU, DANN/gradient reversal, heteroscedastic heads, MC dropout, mixed-source training, and leave-one-dataset-out experiments.
- Phase 4: synthetic voltage-prefix truncation, partial-robust LSTM fine-tuning, median/MAD OOD screening, conformal experiments, and abstention scaffolding.
- Phase 5: CPU/GPU/FP32/FP16/dynamic INT8, pruning, ONNX, latency, parameter and model-size studies.
- Phase 6: FastAPI model-routing scaffold and SQLite audit store.
- Phase 7: telemetry intake and shadow-pilot readiness package.

The historic v1 implementation must be preserved read-only. The accompanying research programme explicitly gives an unconditional NO-GO on submitting the historic v1 stack as the proposed scientific contribution. All v1 metrics are exploratory/engineering evidence only because upstream target, protocol, and measurement semantics are defective.

## 1.1 Historic v1 dataset and model summary

The prior Phase 1 model-ready dataset was reported to contain:
- 189,569 rows.
- 231 source-labelled cell entries: 35 CALCE, 141 MIT, 55 XJTU.
- 106 columns.
- 40 tabular features.
- A 128-point voltage curve.
- Mixed SOH definitions.
- RUL/EOL targets based on the first SOH <= 0.80 under a flawed target policy.

Historic reported metrics included:
- Phase 2 domain multi-task SOH MAE around 0.00915.
- Phase 2 feature GRU SOH MAE around 0.00934.
- Phase 3 five-seed recurrent test MAE around 0.01253.
- Phase 3 CALCE zero-shot LODO MAE around 0.3736.
- Phase 3 MIT zero-shot MAE around 0.0592.
- Phase 3 XJTU zero-shot MAE around 0.0816.
- Historical few-shot MIT MAE around 0.0238 (support/test separation requires source-code verification).
- Partial telemetry results had severe/non-monotonic failures.
- Sequence conformal and grouped conformal were miscalibrated or vacuous.
- OOD detection failed on some held-out source conditions.

Do not use any historic v1 metric as a primary paper result. Do not silently repair it in place. Keep all old data, splits, checkpoints, metrics, and outputs unchanged.

## 1.2 Repository baseline

The prior audit/research dossier was based on repository revision:
f830f7f9999e6782aaa595544f988d9527bde554

The owner may have pushed newer commits after this document was prepared. Before editing:
- Record actual branch and HEAD.
- Inspect git status.
- Inspect latest commits and diffs.
- Read README, AUDIT/README, the 23 principal AUDIT reports, measurement-semantics v2 docs, existing research plans, source code and configurations.
- Identify any work already implemented after the cited revision.
- Do not overwrite or duplicate completed work.
- Do not assume the proposed implementation directories do not already exist.
- If the actual HEAD differs, add a note to the run log and use the current repository state.

---

# 2. AUDITED DATASET FACTS AND KNOWN DEFECTS

The following are reported by the supplied research programme. Verify them from actual raw files and source code before using them.

## 2.1 CALCE — University of Maryland

Reported raw inventory:
- 91 ZIP archives.
- 2,153 archive members.
- Approximately 4.66 GB uncompressed.
- 43 CS2/CX2/A123 archives targeted by Phase 1.
- 48 other archive families not used by the historic Phase 1 parser (Capacity, Impedance, PLN, SOC, SP1/SP2/SP3 etc.).
- 1,390 Excel/CSV/TXT members in the targeted archive set.
- 955 Channel_* workbooks parsed by the existing audit.
- 39 CALCE Parquet cell-named parts in Phase 1, 35 entries in final model-ready data.
- Four skipped TXT/CSV source archives: CS2_21, CS2_8, CX2_31, CX2_4, with 383 reported text/CSV members.
- CALCE partial-window cells include CS2_5, CS2_6, CS2_24, CS2_25.
- Variable-current cells include CS2_3 and CS2_9.
- CS2/CX2 contain LCO cell families; nominal values reported around 1.10 Ah for CS2 and 1.35 Ah for CX2.
- Arbin Step_Index and cumulative Discharge_Capacity(Ah) semantics need reconstruction. Some counters accumulated across workbooks to implausible totals (reported up to about 14.1 Ah).
- Lexicographic date sorting misorders non-zero-padded date filenames.
- Sixteen A123 archive folders are short 2–6 cycle characterization/drive-profile records and must not be counted as 16 independent aging batteries without physical-identity evidence. The research programme classifies them as NON_AGING_CHARACTERIZATION and quarantines them from primary degradation fitting.
- Most CS2 cells lack useful temperature variation/temperature measurements for estimating a temperature response.

CALCE original source:
https://calce.umd.edu/data

CALCE remediation:
1. Inspect every raw archive/member.
2. Parse acquisition date/time from data, not filename lexicographic order.
3. Use Step_Index and current polarity to segment physical events.
4. Distinguish cumulative counters from per-event capacity.
5. Reconstruct discharge capacity from current/time where possible.
6. Reconcile integrated capacity with tester counters; flag >1% disagreement for human review.
7. Parse the four omitted TXT/CSV archives.
8. Separate full reference discharges, partial-window operation and variable-current protocols.
9. Quarantine A123 characterization folders unless authoritative source evidence proves a relevant aging cohort and physical identities.
10. Keep duplicate-content candidates separate from independent cell identity.

## 2.2 MIT/Stanford — Severson/Attia fast-charging data

Reported historic extraction:
- 141 cell parts.
- 117,729 rows.
- Four historic MATLAB source batches:
  - 2017-05-12_batchdata_updated_struct_errorcorrect.mat
  - 2018-02-20_batchdata_updated_struct_errorcorrect.mat
  - 2018-04-03_varcharge_batchdata_updated_struct_errorcorrect.mat
  - 2018-04-12_batchdata_updated_struct_errorcorrect.mat
- Canonical BatteryML/Severson 124-cell roster reportedly differs: 2017-05-12, 2017-06-30, 2018-04-12, plus a separate 2019-01-24 Attia et al. 2020 source in some expanded benchmark releases.
- The canonical approximately 8.37 GB archive was missing locally at the time of the audit; a truncated approximately 1.37 GB fragment was unreadable.
- Other archives in the same folder include unrelated datasets/tools and must not be confused with the canonical Severson dataset.
- LFP/graphite A123 APR18650M1A cells, nominal capacity around 1.10 Ah and nominal voltage around 3.3 V; source discharge test is reported as 4C to approximately 2.0 V.
- Historic code incorrectly labelled minutes as seconds.
- Historic Qdlin (fixed-grid interpolated capacity) was paired with variable-length raw voltage by truncation, creating invalid dQ/dV.
- The historic pipeline did not use MIT nominal capacity and used a first-ten-cycle median.
- MIT is not a natural mixed partial/full alternating protocol cohort in this research design. Use it mainly for controlled physical censoring and diagnostic-anchor sparsification after raw archive restoration.

Primary data portal:
https://data.matr.io/1

Primary paper:
Severson et al. (2019), https://doi.org/10.1038/s41560-019-0356-8

MIT requirements:
1. Restore source archives from official data portal or documented authorized source.
2. Verify archive hashes.
3. Reconcile the historic 141 roster with the canonical 124-cell roster and document all included/excluded batches.
4. Parse MATLAB v7.3/HDF5 structures with fixture tests.
5. Preserve barcode, batch, channel, policy and test metadata.
6. Convert time units correctly.
7. Align Qdlin only to its fixed 1,000-point 3.5–2.0 V interpolation grid; never index-truncate it against variable-length raw V.
8. Reconstruct raw measurement curves only when the source provides enough data.
9. Treat the native 4C discharge as a native reference condition for controlled MIT tests; do not assume this is the same canonical P0 as XJTU or CALCE.
10. Use synthetic censoring only as an explicitly labelled controlled ablation/benchmark, not as natural partial-cycle evidence.

## 2.3 XJTU — Xi'an Jiaotong University

Reported raw inventory:
- 55 MATLAB battery files.
- 27,642 cycle rows in historic model-ready data.
- Six experimental batches.
- LISHEN 18650 NCM/NMC, LiNi0.5Co0.2Mn0.3O2, nominal capacity around 2.0 Ah, nominal voltage around 3.6 V, voltage limits about 4.2 V and 2.5 V, sampling around 1 Hz.
- B1/B2/B3 are predominantly full-discharge data and include multiple C-rates/reference conditions.
- B4 has variable-rate partial operations and diagnostic capacity checks.
- B5 has random-walk/partial operations with periodic capacity checks.
- B6 has GEO satellite-style operational discharges with periodic 0.5C diagnostic full-capacity tests.
- Original MATLAB description fields include strings such as “[test capacity]”.
- The historical Phase 1 pipeline ignored event descriptions and treated all cycle-level capacity-like values as equivalent.
- The source preprocessing code reportedly uses “[test capacity]” descriptions and a capacity interpolation helper.
- Historic B6 first-ten-cycle median around 1.0675 Ah was contaminated by shallow operational records.
- Later filtering reportedly removed 4,838 of 8,404 B6 records with SOH > 1.30.
- Historic EOL logic marked B6 early failure incorrectly.
- One B1 record reportedly had a 4.6397 V voltage spike. Quarantine that event/cell segment pending raw inspection; do not simply clip it.

Primary source documentation:
https://wang-fujin.github.io/
Official Zenodo dataset:
https://doi.org/10.5281/zenodo.10963339

XJTU requirements:
1. Inspect all 55 raw MATLAB files.
2. Preserve all description strings verbatim.
3. Segment a cycle into multiple events if necessary.
4. Identify diagnostic reference capacity from source-defined text and full signal/cutoff evidence.
5. Confirm exact diagnostic cadence from every raw file; do not hardcode approximate cadence from a few samples.
6. Separate full diagnostics from operational partial/dynamic observations.
7. Preserve B4/B5/B6 protocol identities.
8. Reconstruct capacity using verified current polarity and time integration.
9. Verify the original MATLAB interpolation procedure but never use offline interpolation as primary online labels.
10. Use Batch 3 multi-rate data for cross-rate calibration only if the same physical cells truly have overlapping rates and sufficient diagnostic observations. Verify this; do not infer it.
11. Quarantine invalid voltage spike segments with full traceability.
12. Do not infer cell identity from MATLAB filenames alone.

## 2.4 Strongly recommended external cohorts

The research programme recommends augmenting the naturally mixed-event data with:
- NASA Randomized Battery Usage (reported 28 LCO 18650 cells, seven random-walk/temperature groups, periodic standardized reference discharges approximately every 50 cycles).
- Oxford Battery Degradation Dataset 1 (reported 8 pouch cells under Artemis EV drive profiles with periodic 1C checkups around every 100 cycles).

These are not guaranteed available locally and their count/protocol descriptions require direct verification. Download only from official sources, verify checksums, licenses, metadata and identity units, and do not redistribute restricted raw archives.

NASA/Oxford are recommended because BatteryAI's current three sources reportedly contain only about 30 naturally mixed-event candidate cells (24 XJTU B4–B6 plus six CALCE mixed-event candidates). If either external cohort is unavailable, report reduced evidence strength; do not silently substitute another cohort.

---

# 3. FIVE DATA GATES — BLOCK MODEL TRAINING UNTIL THEY PASS

No v2 model training, confirmatory experiment, or final research claim may proceed until the following gates are documented. Lightweight parser fixtures and diagnostic code may be developed while gates are blocked, but do not generate confirmatory results.

## Gate A — Physical identity and provenance

Create a physical provenance manifest that distinguishes:
- physical_cell_id
- source_family
- source_batch
- source_archive_id
- archive_member_id
- workbook_id
- MATLAB variable/index
- tester_channel_id
- protocol_group_id
- protocol_segment_id
- data acquisition timestamps
- file continuation/overlap evidence
- checksum and duplicate-content status
- identity confidence
- reviewer sign-off
- eligible_for_primary_inference

Physical identity must be VERIFIED only with:
- documented barcode/serial metadata,
- authoritative source schema,
- or strong continuous chronological/tester evidence reviewed by a human.

An archive member, channel, file, workbook, or test condition is not automatically one physical battery.

Keep UNRESOLVED identities out of primary cell-level inference. PROVISIONAL identities may be used only in explicitly exploratory analyses, never silently promoted.

The previous measurement-semantics v2 audit reported 235 candidate physical identities, all UNRESOLVED, and seven exact-duplicate-content candidates. Re-examine raw evidence; do not repeat that count as current truth without validation.

Deliver:
- data_v2/provenance_manifest.parquet
- data_v2/provenance_review.csv
- reports/gate_a_identity_report.md
- tests for unique verified identity and duplicate/continuation handling.

## Gate B — Measurement-event semantics

Implement a two-tier hierarchy:
- Cell
- Cycle/operation window
- Event segment(s) inside that cycle/window

Preserve original source descriptions and parsed event labels. Proposed unified event ontology:

| Code | Event class | Description |
|---:|---|---|
| 0 | DIAG_FULL_CANONICAL | Complete diagnostic discharge under the declared canonical reference condition |
| 1 | DIAG_FULL_NONCANONICAL | Complete diagnostic discharge at another rate and/or temperature |
| 2 | OP_PARTIAL_VOLTAGE | Partial discharge terminated at a higher voltage cutoff |
| 3 | OP_PARTIAL_DURATION | Fixed-duration or mission-scheduled partial discharge |
| 4 | OP_DYNAMIC_RANDOM | Dynamic/random-walk/drive-cycle discharge |
| 5 | CHARGE_CC | Constant-current charging segment; auxiliary only if admissible |
| 6 | CHARGE_CV | Constant-voltage charging segment; auxiliary only if admissible |
| 7 | REST_RELAXATION | Zero/near-zero-current rest segment; primarily affects dynamics |
| 99 | UNKNOWN_QUARANTINED | Unknown, malformed, non-aging, corrupted, or unresolved event |

**Ontology correction requirement:** The supplied report contains inconsistent event-code ranges in different tables (one table includes 0–7 and 99; another notation table says only 0–5). Standardize one ontology in code, config, schemas and reports. Record the correction. Do not mix cycle-level and event-level indices.

For each segment store:
- original event description
- parsed event code
- parser version
- classification confidence
- manual override and reason
- physical_cell_id
- protocol group
- start/end time
- sample interval statistics
- current/voltage/temperature extrema and summaries
- current polarity convention
- cutoff voltage and cutoff attainment
- charge/discharge direction
- integrated capacity and integration quality
- whether full reference measurement
- identity confidence
- quality flags

Unknown events must be quarantined from the primary observation likelihood, not converted to a guessed event.

Deliver:
- data_v2/event_segments.parquet
- data_v2/event_classification_review.csv
- reports/gate_b_event_semantics.md
- event-parser tests and manually reviewed golden fixtures.

## Gate C — Restore and reconcile raw sources

- Restore original MIT/Stanford MAT archives and verify all hashes.
- Resolve 124 canonical vs 141 historic extracted-cell discrepancy.
- Reparse CALCE source archives, including skipped TXT/CSV and Step_Index/cumulative-counter semantics.
- Reparse XJTU source descriptions, exact diagnostic cadence and raw signal quality.
- Record every include/exclude reason.
- Keep all raw files immutable.
- Use source-authorized downloads only.
- Do not add raw data, secrets, large checkpoints or restricted archives to Git.

Deliver:
- raw_sources_manifest.csv
- archive_member_manifest.csv
- parser reconciliation reports
- input hashes and source/license references.

## Gate D — Canonical reference target, EOL and censoring

A single universal capacity denominator across chemistries and incompatible test protocols is not automatically physically valid.

Define a declared reference protocol P0 for each source/chemistry/test family as justified by available bridge experiments. Record:
P0 = (I0 or C-rate0, Vmax0, Vmin0, T0, charge protocol if relevant, rest duration if relevant, measurement procedure).

Distinguish:
- manufacturer nominal capacity
- initial measured diagnostic capacity
- periodic canonical diagnostic capacity
- non-canonical full diagnostic capacity
- partial operational throughput
- dynamic profile observation
- model-estimated latent reference capacity

Target:
SOH_ref(i,k) = Q_ref(i,k) / Q_ref(i,0)
only where both numerator and denominator refer to the same declared reference protocol, or a validated rate/temperature calibration maps them to that condition with uncertainty.

Do not force incomparable chemistry-specific canonical capacities into a common absolute Ah target. For cross-chemistry comparisons, use well-defined normalized targets plus explicit calibration uncertainty, and state the limits of comparability.

Do not use a partial discharge capacity as a complete diagnostic capacity label.

Raw capacity reconstruction:
- verify current polarity per source
- convert time to seconds
- verify strictly positive time increments
- integrate only identified discharge segment
- compare with tester-provided capacity
- flag >1.0% difference for review (this threshold is a proposed QC gate; justify by source precision and sampling)
- verify voltage cutoff attained
- preserve integration quality and uncertainty

Candidate trapezoidal formula:
Q_seg(Ah) = (1/3600) * sum_j [ (I_dis,j + I_dis,j+1)/2 * (t_j+1 - t_j) ]

with I_dis defined using a source-verified current polarity. Test the sign convention using raw examples from each source. Never assume negative discharge current across all datasets.

EOL:
- primary EOL requires a declared threshold and persistence rule.
- The research programme proposes SOH_ref <= 0.80 for five consecutive canonical diagnostic observations, aligned with a recent benchmark.
- Interpret "five consecutive diagnostic observations", not five arbitrary event rows or all operational cycles.
- Keep alternate EOL sensitivity analyses separate.
- Termination codes: TRUE_EOL, STUDY_TERMINATION, EQUIPMENT_PAUSE, MISSING_DATA, OTHER.
- Preserve right-censored cells; never assign pseudo-RUL=0.

Deliver:
- data_v2/reference_targets.parquet
- data_v2/censoring_manifest.parquet
- reports/gate_d_target_policy.md
- reproducible label unit tests.

## Gate E — Fixed evaluation cohorts and splits

Freeze cell/batch/protocol manifests before fitting scalers, feature filters or model parameters.

- All split manifests must use verified physical_cell_id.
- Train/validation/test must be physically cell-disjoint for unseen-cell experiments.
- Protocol/batch holdouts must be fully disjoint when the claim requires it.
- No scaler or feature selector can fit on held-out test data.
- No target test labels in model selection, conformal calibration, event mapping, reference calibration, or few-shot adaptation.
- Few-shot support sets must be explicit and disjoint from future evaluation horizons.
- Do not call target-informed adaptation zero-shot.
- Save split manifest SHA256 and use the same eligible cohort for every baseline.

Deliver:
- data_v2/splits/*.json or parquet
- reports/gate_e_split_report.md
- tests proving zero cell/protocol overlap as applicable.

---

# 4. FEATURE ADMISSIBILITY CONTRACT

Retire the historic 40-feature vector and arbitrary 128-point curve from the primary v2 claim unless individual features are revalidated.

Every operational feature must satisfy:

1. Causal: calculated only from observations available at or before prediction time.
2. Physical window defined: fixed elapsed seconds or defined voltage interval, not array-index truncation.
3. Units normalized and explicit: s, Ah, V, V/s, A, C-rate, °C.
4. No target-equivalent leakage.
5. No full-discharge information for an online partial observation.
6. No future event, next cycle or end-of-life information.
7. No hidden source identity through missingness or constant fallback.
8. Stable and available across intended cohorts, or explicitly source-specific with model masking and limitations.

Potential indicators from the research programme:
- ΔQ over fixed voltage windows, e.g. [3.70, 3.60] V only where physically meaningful for the source and the interval is fully observed.
- local mean C-rate
- RMS current/current variation
- early ΔV over a fixed 180 s window
- fixed 600 s early observation
- duration over declared voltage crossing
- temperature only when actually measured
- partial-event capacity integral, clearly labelled partial rather than full capacity

Reject:
- full-discharge capacity or direct target equivalents as operational features
- full-discharge duration/energy where target leakage exists
- dV/dt slopes that encode reciprocal capacity/target scale
- slopes per sample index when physical time is available
- old qdlin_min and constant fallbacks
- old MIT Qdlin/raw-V index truncation
- arbitrary prefixes of incompatible 128-point arrays
- duplicated/near-constant missingness flags that reveal source identity.

Run a source-identity classifier on admissible features. It is a diagnostic, not a requirement that source classification be mathematically impossible. Report the result, analyze whether any remaining source signal is physically unavoidable, and test that prediction performance is not driven by a source shortcut.

---

# 5. MATHEMATICAL EC-SSM SPECIFICATION — PROPOSED MODEL TO AUDIT BEFORE IMPLEMENTATION

The report proposes a compact 3-state semi-parametric model. Implement only after a mathematical consistency review and a written notation/specification.

## 5.1 State

For each verified physical cell i and chronological event k:
x(i,k) = [q(i,k), r(i,k), eta(i,k)]^T

Candidate interpretation:
- q: canonical-reference capacity-like latent state (Ah).
- r: local irreversible fade-rate state per unit Ah throughput.
- eta: reversible rest/relaxation component (Ah).

**Important mathematical consistency check:** The supplied programme's proposed dynamics add Δη to q transitions while the canonical diagnostic observation is y=q+noise. The code must explicitly document whether q denotes (a) total currently deliverable canonical capacity including relaxation, or (b) irreversible baseline capacity with eta added by the observation operator. Both conventions can be valid if used consistently; they are not interchangeable. Derive and compare parameterization A and B, perform synthetic recovery tests, and select one before running real-data experiments. Never double-count eta or silently change the target meaning.

If q is total deliverable capacity:
q(i,k) = q(i,k-1)
          - softplus(r(i,k-1)) * ΔAh(i,k)
          - lambda_cal * sqrt(Δtau(i,k))
          + [eta(i,k) - eta(i,k-1)]
          + w_q(i,k)

r(i,k) = r(i,k-1)
          + beta_r^T s(u(i,k)) * ΔAh(i,k)
          + w_r(i,k)

eta(i,k) = exp(-ΔAh(i,k)/ell_rec) * eta(i,k-1)
           + alpha_rec * (1 - exp(-Δtau(i,k)/tau_rec))
           + w_eta(i,k)

with:
- softplus(r)=log(1+exp(r)) to constrain average irreversible fade positive.
- ΔAh: clearly defined cumulative absolute charge throughput between event k-1 and k; state whether charge+discharge throughput or discharge-only throughput, and keep definition consistent.
- Δtau: calendar rest/elapsed time in hours, with active operation separated from actual rest.
- s(u): small, pre-registered stress vector, e.g. squared C-rate, measured temperature deviation from a reference, and a defensible depth-of-discharge proxy.
- eta should be bounded/regularized if physically needed; do not use arbitrary clipping without a model.
- W(i,k) must be PSD and scale with elapsed throughput/time. Candidate:
W = diag(σ_q² ΔAh + σ_cal² Δtau, σ_r² ΔAh, σ_eta²)
but validate units and zero-increment behavior. Do not permit singular or negative covariance.

The report's dynamics are hypotheses. Test whether a calendar sqrt(Δtau) term and reversible relaxation state are identifiable and useful. Include ablations and synthetic recovery before real data.

## 5.2 Event-conditioned observation bank

Standardized event code and model operator:

- e=0: DIAG_FULL_CANONICAL. Direct noisy observation of Q_ref:
  y = q + v0, v0 ~ Normal(0, σ_diag,0²).
  Under the alternative state convention, adjust to q+eta consistently.

- e=1: DIAG_FULL_NONCANONICAL. Full diagnostic capacity at a different rate or temperature. Candidate local linear compensation:
  y = [1 + phi_I,1 (I - I0) + phi_T,1 (T - T0)] q
      + b1 (I - I0) + v1
  v1 variance = σ_diag,0² + σ_cal,1² (I-I0)².
  Audit whether using absolute current versus C-rate is appropriate. Across chemistries, C-rate is usually the more transferable covariate; do not fit a cross-chemistry absolute-A coefficient without physical basis.
  This linear form is only a local approximation. Compare it to a simpler offset-only calibration and a nonlinear but still low-dimensional calibration. Do not extrapolate beyond calibration support.
  If a cohort lacks same-cell rate bridges, declare rate parameters NOT_IDENTIFIABLE.

- e=2: OP_PARTIAL_VOLTAGE. The observed vector ψ contains only causal partial-window indicators such as ΔQ_[V1,V2], elapsed time, local C-rate, and cutoff metadata.
- e=3: OP_PARTIAL_DURATION. Fixed-time or mission-scheduled incomplete discharge indicators.
- e=4: OP_DYNAMIC_RANDOM. Dynamic/drive-profile indicators and current variability.
  Candidate generic operator:
  y(i,k) = [phi_e,0 + phi_e,1^T z(u,c)] q(i,k)
           + phi_e,2^T z(u,c) + v(e)
  log R_e(u,c) = gamma_e,0 + gamma_e,1 C_local
                + gamma_e,2 / max(ΔV_obs, epsilon_V)
                + gamma_e,3 σ_I
  This is a candidate basis only. Check identifiability, units and positivity. Add variance floors/ceilings; ensure R_e is symmetric positive definite. Do not use a near-zero window denominator or unbounded variance/precision.
- e=5: CHARGE_CC. Optional auxiliary observation only if a physically admissible and validated CC charge segment is available.
- e=6: CHARGE_CV. Optional auxiliary observation only if validated CV features are available.
- e=7: REST_RELAXATION. Usually changes transition dynamics; do not treat a rest segment as capacity label unless a validated voltage-relaxation likelihood is formulated.
- e=99: UNKNOWN_QUARANTINED. Exclude from primary likelihood and record reason.

For partial/dynamic events, the model should predict observed operational indicators, not pretend they are full capacity. These observations may update q through the event-specific likelihood only if their relationship to q is identifiable from cells with both diagnostic anchors and the relevant event types.

## 5.3 Intermittent-anchor marginal likelihood

Primary training must use observed diagnostic anchors and observed operational indicators, not offline-interpolated pseudo-labels.

Candidate innovation negative log-likelihood:
L(Theta) = sum over training cells i and observed events k:
  0.5 * [log det(S(i,k)) + nu(i,k)^T S(i,k)^(-1) nu(i,k)]
  + R(Theta)

where:
- nu = y - yhat predicted from past observations.
- S = H P_pred H^T + R_e.
- H = Jacobian of event observation h_e w.r.t. latent state.
- R(Theta) is a justified weakly informative prior/regularizer to prevent variance collapse and parameter non-identifiability.

Use an iterative training procedure:
1. Initialize transition parameters from training diagnostic trajectories.
2. Initialize cross-rate parameters only from verified same-cell multi-rate bridge data.
3. E-step: run forward EKF or UKF and backward RTS smoother on training cells only to obtain posterior moments and lag-one covariances.
4. M-step: update observation/dynamics parameters using expected complete-data likelihood, accounting for state posterior covariance to reduce errors-in-variables bias.
5. Iterate until convergence or a declared max iteration.
6. Use cell-disjoint inner validation for hyperparameters.
7. Compare multiple initialization seeds and inspect likelihood convergence.

Offline RTS smoothing is permitted only for training parameter estimation. For validation/test/online prediction, the prediction at event k must use observations up to k only. The implementation must separate:
- offline parameter learning,
- online causal filtering,
- optional offline post-hoc smoothing used only for analysis (never as the online estimate).

No future diagnostic anchors or interpolated future labels may affect online predictions.

## 5.4 Uncertainty decomposition

Report separate components:
1. Process/reference-age uncertainty accrued through W between diagnostic anchors.
2. Event measurement uncertainty R_e and its posterior update.
3. Diagnostic reference uncertainty, including noncanonical calibration uncertainty.
4. Parameter/epistemic uncertainty estimated by a whole-cell bootstrap ensemble.

Candidate whole-cell bootstrap ensemble: B=20 parameter fits, each resampled by verified physical cell. Treat 20 as a starting compute target, not a guaranteed sufficient ensemble. Evaluate convergence and interval stability.

Total predictive variance candidate:
Var_total = mean_b(P_b[0,0]) + Var_b(qhat_b)

Do not call Gaussian posterior intervals distribution-free. Assess calibration empirically on held-out cells and protocols. Include coverage, width, NLL, CRPS, PIT/rank diagnostics and failure cases.

## 5.5 Mahalanobis innovation gating

Candidate:
d_M² = innovation^T S^(-1) innovation.

A high d_M² may indicate corruption or distribution shift. Do not automatically discard every high-innovation observation; genuine degradation knees or new protocols may create large residuals. Compare:
- no gate,
- robust likelihood/heavy-tailed observation noise,
- soft down-weighting,
- hard chi-square gate.
Log all rejected/discounted events and reason. A gate must never hide a failure from reported metrics.

## 5.6 Riccati reference-age variance proposition

The supplied programme proposes a scalar local-linear Gaussian special case between diagnostic anchors:

p_m = (p_(m-1) + w) / [1 + I_op (p_(m-1) + w)]

where:
- w > 0 is process variance added per equal-throughput operational event.
- I_op = H_op² / R_op >= 0 is operational Fisher information.
- p_0 is anchor posterior variance.

If I_op=0, p_m=p_0+m w.

If I_op>0, a stationary variance solves:
I_op * p_inf² + I_op * w * p_inf - w = 0

so:
p_inf = 0.5 * [sqrt(w² + 4w/I_op) - w]

The report claims convergence to this fixed point and uses z_(1-alpha/2)*sqrt(p) versus a risk threshold to derive a maximum check-up interval.

**Mandatory proof/implementation checks:**
- Re-derive the information-form update from the scalar Kalman prediction and measurement equations.
- Check exact assumptions (constant w, constant I_op, equal event spacing, scalar linear-Gaussian model, no parameter uncertainty).
- Verify the fixed point and convergence numerically for edge cases I_op=0, very small I_op, and large I_op.
- Verify the inequality bound and diagnostic-anchor reset/update equation.
- Compare the scalar proposition to the full 3-state time-varying Riccati recursion.
- Clearly label the result as a local scalar bound, not a general theorem for nonlinear or arbitrary multi-event EC-SSM.
- Check whether event Fisher information comes from measured signal-to-noise and a validated observation operator rather than a manually chosen constant.
- Derive an exact first-passage/hitting index m* for the risk threshold or solve it numerically with a verified monotonic recursion.
- Test that predicted trigger spacing is not overconfident when the model is misspecified or a sudden degradation knee occurs.

No theoretical proposition may be included in a manuscript unless its derivation and numerical validation pass independent review.

---

# 6. RESEARCH HYPOTHESES AND PREREGISTRATION

Before confirmatory experiments, create a timestamped, version-controlled preregistration file with:
- hypotheses,
- primary/secondary endpoints,
- independent units,
- dataset version/hash,
- cohort and split manifests,
- allowed/prohibited information,
- baselines,
- ablations,
- metrics,
- statistical tests,
- multiple-comparison family,
- meaningful effect threshold,
- stop/go conditions,
- expected run count/seeds,
- planned deviations process.

## H1 — Primary estimation hypothesis

Across verified heterogeneous mixed-event cohorts, causal semi-parametric EC-SSM trained via intermittent-anchor marginal likelihood reduces battery-macro SOH MAE/RMSE on canonical reference capacity versus:
1. Last-Diagnostic Persistence + Linear Throughput Drift.
2. Age/Throughput-Only Linear Regression.
3. Single-Regime GPR-EKF ignoring event semantics.
4. Offline-Interpolated Local-Reference RF/LightGBM (reproduction comparator only; not a valid online method).

The supplied programme proposes a minimum meaningful gain of ≥0.25 percentage points absolute SOH MAE or ≥15% relative reduction, and paired whole-cell tests with Holm correction at alpha=0.05.

Do not tune this threshold after observing results. Choose the primary threshold with justification in the preregistration; report both absolute and relative changes. If the threshold is arbitrary or not practically justified, explain and revise it before testing.

## H2 — Reference-age uncertainty and BMS scheduling

Across increasing diagnostic-anchor intervals M in {5,10,25,50} events (and additional values where supported), EC-SSM posterior uncertainty should improve NLL/CRPS/coverage-width trade-off compared with:
- Constant-variance EKF.
- Static split conformal.
- Cell-grouped conformal.
- Last-anchor uncertainty baseline.

The supplied programme proposes ≥30% fewer full diagnostic check-ups at matched 95th-percentile SOH error versus fixed-interval scheduling. Treat this as a preregistered hypothesis to test, not a guaranteed outcome. Build a cost/risk Pareto curve and report trigger frequency, false triggers, missed-risk episodes and error at trigger time.

## H3 — Cross-protocol generalization

Test whether event-conditioned observation operators reduce protocol-shift degradation on unseen XJTU B5 random-walk and B6 GEO satellite cohorts and any eligible NASA/Oxford groups.

The supplied document proposes <3.0% battery-macro RMSE as a target. This is not automatically a justified acceptance threshold. Verify the metric scale, reference target, cohort and application rationale before freezing it. If retained, treat it as a secondary predeclared target.

## Hard stop/falsification conditions

The programme's original kill-test conditions must be implemented:
- If EC-SSM fails to beat both Age/Throughput-Only Linear and Last-Anchor Persistence+Drift on the primary verified XJTU B4–B6 cohort under predeclared inference, issue NO_GO.
- If shuffling event labels yields non-inferior results within the predeclared margin (the report proposes 0.10 pp SOH), the event-conditioned novelty mechanism is not demonstrated.
- If 90% empirical coverage falls below the predeclared floor under unseen protocol while intervals are wider than the constant-variance EKF, the uncertainty claim fails.
- If physical identity/event semantics/targets cannot be established, no primary test can be claimed.
- If a simple baseline performs as well, do not add complexity to force a win.

The minimum disproof experiment should occur before full implementation effort. A negative result may still support a negative identifiability paper, but likely changes the journal/claim strategy.

---

# 7. EXPERIMENTAL REGIMES — RUN AS DISTINCT STUDIES

Do not combine these regimes into one aggregate score. Each answers a different scientific question.

## R1 — Unseen-cell generalization on mixed-event protocols (LOCO)

Question: Can the method track a new physical cell within known mixed-event protocol families?

Primary local cohort:
- XJTU B4, B5, B6: 24 candidate cells (8 each), only after physical identities and event classes are verified.
- CALCE candidate mixed cells: CS2_3, CS2_5, CS2_6, CS2_9, CS2_24, CS2_25 (reported six; descriptive/auxiliary because protocol/temperature heterogeneity and sample power are limited).
- Optional NASA RW: reported 28 cells.
- Optional Oxford OBDD1: reported eight cells.

Protocol:
- Outer leave-one-physical-cell-out or stratified cell-group folds.
- No same physical battery across any split.
- All observations for held-out cell remain test-only except the explicitly available causal initialization/anchor support defined by the regime.
- Report results by source, chemistry, protocol group and event class.
- Do not weight every cycle equally. Primary aggregation is a macro-average over verified physical cells.

Run two conditions:
A. strict zero-shot filter initialization from training-derived population prior; no held-out cell fitting.
B. online anchoring only: allow declared diagnostic anchor events as they arrive, but no target-cell gradient training or test-set tuning.

If N=24 is verified, use cell-level paired comparisons. Do not assume 24 is adequate for every subgroup or all pairwise tests. Report exact test cohort and uncertainty. Only three XJTU batches may not provide enough independent protocol groups to support broad cross-protocol claims.

## R2 — Leave-one-protocol-out (LOPO) generalization

Questions:
- Train XJTU B1–B5, test B6 GEO satellite.
- Train XJTU B1–B4+B6, test B5 random walk.
- Optional NASA: train six eligible protocol groups, test the seventh, but verify exact dataset grouping and cohort first.
- Optional Oxford Artemis profile holdout.

For each:
- No test protocol data for hyperparameter tuning.
- Strict zero-shot and online anchor-only must be reported separately.
- Few-shot condition may be a separate secondary experiment with a predeclared support set of 1-cell or three diagnostic anchors, disjoint from future test horizon.
- Do not label support-informed adaptation as zero-shot.
- Because batch and protocol may be confounded, explicitly discuss this limitation. A batch holdout is not automatically proof of protocol-generalization independent of batch.
- Report B5 and B6 separately, not merely pooled.

## R3 — Controlled anchor sparsification and physical censoring

Purpose: quantify how estimation error and uncertainty grow when full reference checks become sparse and only an early operational window is observed.

Cohorts:
- Restored canonical MIT/Stanford cohort, expected 124-cell canonical set subject to roster verification.
- XJTU B1–B3, reported 31 full-discharge cells.
- Use cell-disjoint outer splits.
- Keep native protocol separate from synthetic censoring.

Anchor spacing:
M in {5,10,25,50,100,infinity}, where M must be defined unambiguously in diagnostic observations, operational events, cycles, Ah throughput, or calendar time. Report the primary spacing unit and an analysis in equivalent throughput/time when possible.

Physical censoring:
- fixed 180 seconds.
- fixed 600 seconds.
- fixed voltage interval where valid.
- source-specific physically measured windows.
- preserve complete full discharge as the reference/upper-information condition.

Critical:
- MIT has native full 4C discharges. Censoring them to 180/600s is a controlled synthetic-observation experiment, not natural mixed-event evidence.
- Do not slice a 128-point array.
- Recompute observation features directly from raw timestamped signals.
- Use only the past segment up to the cutoff.
- Verify exact cutoff/time reached and report incomplete-window cases.
- Do not use full-discharge dV/dt or features highly correlated with reciprocal capacity.

Compare:
- last diagnostic persistence
- persistence+drift
- event-conditioned EC-SSM
- pooled/single observation operator
- offline interpolation as a labelled non-causal benchmark only.

## R4 — Cross-laboratory and cross-chemistry transfer

Sources:
- XJTU NCM.
- CALCE LCO.
- MIT LFP.
- Optional NASA LCO.
- Optional Oxford pouch-cell chemistry after verification.

Separate three protocols:
A. strict zero-shot: only source-trained parameters and source-independent physical covariates; no target labels/anchors beyond declared initial state.
B. causal online anchoring: target diagnostic observations may update filter state, no parameter retraining.
C. declared few-shot adaptation: explicit support cells/anchors, disjoint from the future target test horizon.

Do not pool raw Ah or absolute capacity across chemistry without defensible calibration. Use source/chemistry-specific canonical protocols and report normalized health comparisons only where physically comparable. If target conditions cannot be bridged, mark NOT_IDENTIFIABLE and do not report cross-chemistry generalization.

## R5 — BMS diagnostic-trigger replay

Question: Does uncertainty-triggered scheduling reduce full capacity check-up overhead at the same health-estimation risk?

Replay held-out mixed-event and dynamic profiles. Compare:
- fixed diagnostic interval M=5,10,25,50 (with interval units explicitly stated).
- uncertainty trigger z*sigma_total > δ_risk.
- simple reference-age-only threshold.
- fixed maximum elapsed time/throughput guard.
- optional cost-sensitive trigger.

At each step, only use causal posterior mean/variance from past and current event data.

Evaluate:
- number of full diagnostic tests.
- fraction reduction versus fixed schedule.
- maximum/95th percentile SOH error.
- time spent above allowed uncertainty/risk.
- missed knee/rapid degradation detection.
- false trigger count.
- interval coverage.
- diagnostic test cost assumption.
- schedule stability and trigger cooldown.
- sensitivity to δ_risk and risk tolerance.
- no oracle knowledge of future knee or EOL.

The ≥30% check-up reduction is a hypothesis only. Plot a Pareto frontier of check-up count vs estimation risk. If the trigger saves tests only by tolerating materially higher errors, the scheduling claim fails.

---

# 8. NINE MANDATORY BASELINE GROUPS

Every baseline must use the same verified physical cells, target definition, causal input boundary, split, tuning budget, and battery-macro scoring. If a baseline is inherently non-causal/offline, mark it as such and do not compare it as an online competitor.

1. **Last-Diagnostic Persistence**
   - Hold the most recent verified diagnostic SOH/reference capacity between diagnostics.
   - No operational-event update.
   - Required floor baseline.

2. **Last-Diagnostic Persistence + Linear Throughput Drift**
   - Estimate fade slope from training/reference history only or a declared causal online estimator.
   - Propagate with accumulated throughput.
   - Avoid using future anchors.

3. **Age/Throughput-Only Linear and Ridge**
   - Inputs: cumulative throughput, equivalent full cycles if valid, elapsed calendar time, and admissible age covariates.
   - No event electrical observations.
   - Critical falsifier because age-only methods have outperformed electrical models under some variable-protocol settings.

4. **Lagged Tabular Ridge and Histogram Gradient Boosting / LightGBM**
   - Causal, fixed-window admissible features only.
   - Include diagnostic-only training and, as a clearly labelled offline comparator, offline-interpolated labels.
   - Ensure the lag is correct and the test set is identical.

5. **Local-Reference Random Forest**
   - Reproduce the nearest Chen et al.-style local reference/window baseline only where the source protocol supports it.
   - Keep it labelled as a distinct benchmark.
   - Do not use future diagnostic information for online comparison.

6. **Tabular-only GRU and Compact TCN**
   - Same event features, causal 32-event lookback only if the lookback is justified.
   - No old invalid curve input.
   - Do not assume deep models are beneficial on small verified-cell sample sizes.

7. **Single-Regime GPR-EKF**
   - Strong state-space comparator.
   - Use one pooled observation operator, ignoring event semantics.
   - Match process model/state dimension where possible.

8. **Multi-Model Fusion KF**
   - Reproduce a scenario-indexed regression plus constant-rate KF baseline inspired by prior work.
   - Keep the implementation transparent and causal.

9. **Static Split Conformal and Cell-Grouped Conformal**
   - Apply to the strongest valid discriminative regressor.
   - Use only calibration cells disjoint from train and test.
   - Report coverage and width by source/protocol.
   - Do not imply distribution-free coverage under arbitrary shift.

Additional required sanity baselines:
- constant training mean.
- per-cell last-reference baseline.
- non-parametric spline/interpolation only as an offline diagnostic comparator, never as online truth.
- direct canonical diagnostic-only filter.

All baseline model-selection choices must use inner cell-disjoint validation.

---

# 9. SEVEN TARGETED ABLATIONS

Run these only after the minimum disproof experiment passes. Each ablation should isolate one claimed mechanism.

1. **Intermittent-anchor marginal likelihood (EM) vs offline linear-interpolation training**
   - Compare identical train/test cells.
   - Offline interpolation must be clearly labelled non-causal/oracle-like and cannot be presented as online method.
   - Quantify error around non-linear degradation knees and delayed anchors.

2. **Event-conditioned bank vs pooled single-operator SSM**
   - Same latent dynamics.
   - Only observation operators/noise are changed.
   - Test whether explicit event semantics explain residuals and improve held-out performance.

3. **Rate-compensated noncanonical anchors vs uncorrected anchors**
   - Same training cells and anchors.
   - Test rate/temperature calibration.
   - Report support range and extrapolation failures.
   - If same-cell cross-rate data are absent, mark calibration NOT_IDENTIFIABLE and skip this ablation.

4. **Heteroscedastic R_e(u,c) vs homoscedastic constant R_e**
   - Compare NLL, CRPS, coverage-width, error, and residual diagnostics.
   - Avoid gaming uncertainty by making all intervals wider.

5. **Relaxation state eta included vs no relaxation/strict monotonic dynamics**
   - Test rest recovery and reversible response.
   - Validate against actual rest periods and repeated diagnostic conditions.
   - Do not impose impossible strict monotonicity if physical relaxation is evident.

6. **Operational + diagnostic fusion vs diagnostic-anchor-only filter**
   - Quantify the marginal value of operational observations.
   - Ensure partial event observations do not become false capacity labels.

7. **Semi-parametric EC-SSM (~28–45 parameters) vs compact neural-residual EC-SSM (~1,200–1,500 parameters)**
   - Only attempt the residual model if semi-parametric model is identifiable and the cohort size supports it.
   - Use strong shrinkage/priors and cell-level nested evaluation.
   - The neural-residual model is an ablation, not a default final architecture.

No unmotivated ablations. Do not tune each variant on the final outer test fold.

---

# 10. FOUR NEGATIVE CONTROLS

These are required to detect shortcut learning and false mechanism attribution.

1. **Event-label shuffle**
   - Shuffle event labels within each physical cell while preserving event count/distribution as appropriate.
   - Refit the event-conditioned model.
   - If performance is non-inferior within the pre-registered 0.10 percentage-point margin, the event-semantics mechanism is not demonstrated.

2. **Diagnostic-anchor derangement**
   - Permute diagnostic anchors across cells without fixed points, preserving approximate anchor-count distributions.
   - The model must degrade.
   - This is a negative control only; do not mistake it for a valid scientific model.

3. **Remove protocol covariates**
   - Remove event/protocol features from h_e and test whether event-conditioned mapping still explains observations.
   - Distinguish physically causal covariates from source-ID metadata.

4. **Source-identity shortcut audit**
   - Train a source/lab classifier on admissible features.
   - Inspect which features drive classification.
   - Test model performance after removal of source proxies/missingness artifacts.
   - Perfect source classification is not automatically a defect when chemistry/protocol differ, but it is evidence that source and physical domain are confounded. Explain which signals encode source and whether the health model relies on them.

---

# 11. PHYSICAL ROBUSTNESS AND STRESS-TEST MATRIX

Run on held-out cells/protocols after the clean minimum suite. Preserve the unperturbed baseline for paired comparisons.

| Perturbation | Required levels |
|---|---|
| Current gain error | ±2%, ±5% |
| Current offset bias | ±10 mA |
| Voltage noise/bias | ±5 mV, ±15 mV |
| Temperature shift | ±5 °C where temperature is measured |
| Sampling downsample | 1 Hz to 0.1 Hz and 0.05 Hz where original sampling allows |
| Missing/delayed diagnostic anchor | Drop selected anchor or delay observation by declared spacing |
| Event misclassification | 5%, 10%, 20%; test class-specific confusion, not only uniform random noise |
| Partial-window duration | 180 s, 600 s, defined voltage interval |
| Anchor interval | M in {5,10,25,50,100,infinity}, only where support exists |
| C-rate mismatch | Use measured bridge conditions; do not extrapolate outside support |
| Temperature mismatch | Only on cohorts with genuine measured temperature spread |
| Irregular event times | Use true timestamp deltas and simulated missingness consistent with source protocol |

For each perturbation:
- Log random seed and perturbation parameters.
- Apply to raw observations before feature extraction where physically appropriate.
- Do not add noise to final features when sensor noise should affect raw integration and event segmentation.
- Report per-cell and per-protocol degradation.
- Include recovery/abstention behaviour.
- Keep test transformations fixed and predeclared.

---

# 12. METRICS AND STATISTICAL INFERENCE

## 12.1 SOH estimation

Primary:
- Battery-macro MAE (primary aggregation).
- Battery-macro RMSE.
- Median per-cell MAE.
- Worst-cell error.
- Per-protocol and per-source error.

Secondary:
- R² (careful on small or low-range cell groups).
- Error vs reference age.
- Error vs event type.
- Error vs throughput.
- Error vs reference rate mismatch.
- Error around rapid degradation/knee regions.

Always report:
- number of verified independent physical cells
- number of protocol groups
- number of diagnostic anchors
- event counts by category
- target/reference protocol
- test cohort composition
- source of every prediction

Do not row-weight pooled results so that long MIT trajectories dominate.

## 12.2 Probabilistic accuracy and calibration

- Negative log likelihood.
- Continuous ranked probability score (CRPS).
- 90% and 95% empirical coverage.
- Mean and median interval width.
- Coverage by cell, protocol and reference-age bin.
- Calibration plot.
- PIT or probability-integral-transform/rank diagnostics.
- Risk-coverage curve for abstention only if abstention is implemented and measured.

A Gaussian state covariance is not a finite-sample distribution-free guarantee. State assumptions and empirical evidence.

## 12.3 BMS scheduling

- diagnostic count saved relative to fixed schedule
- count/time/throughput cost
- maximum and 95th-percentile absolute SOH error
- missed high-risk intervals
- false triggers
- time spent above risk threshold
- risk-cost Pareto curve

## 12.4 RUL

RUL is secondary and should not be the primary novelty. Preserve right censoring. If survival analysis is included:
- observed EOL count
- censored count
- C-index
- time-dependent AUC where appropriate
- integrated Brier score
- survival calibration
- horizon-specific results

Do not compute ordinary RUL MAE for cells without observed EOL.

## 12.5 Statistics

- Unit of inference: verified physical cell, or a justified higher-level independent group.
- Bootstrap whole physical cells, never individual correlated event rows as if independent.
- Paired cell-level differences.
- Exact two-sided Wilcoxon signed-rank/sign-flip tests where assumptions apply.
- 10,000 whole-cell bootstrap resamples for 95% CIs where computationally practical.
- Holm-Bonferroni correction over a preregistered family of baseline comparisons.
- Five random seeds measure optimizer/model stability, not independent battery population size.
- Report the number of exact paired cells per comparison.
- Report effect size and uncertainty, not p-value alone.
- Conduct power/sample-size sensitivity using actual cell-level variability from training/validation, not final test outcomes.

The supplied report notes that N=3 and N=4 cannot produce p<0.05 in exact two-sided paired nonparametric tests even if every paired effect has the same sign (minimum p-values 0.25 and 0.125 respectively). N=6 is marginal; N=8 is a minimal single-protocol fold. Validate every exact p-value calculation independently.

Important limitation: XJTU B4/B5/B6 have only three batch/protocol groups. Twenty-four cells do not equal twenty-four independent protocol environments. Do not claim a broad population-level protocol-generalization theorem from only three batches.

---

# 13. IMPLEMENTATION ARCHITECTURE — KEEP V1 IMMUTABLE

Create an isolated v2 research path. Adapt if equivalent folders already exist; do not overwrite them.

Suggested structure:

~~~text
src_v2/
  ingest/
    common.py
    xjtu_mat.py
    calce_arbin_cadex.py
    mit_hdf5.py
    nasa_rw.py
    oxford_obdd1.py
    identity.py
    segmentation.py
    event_ontology.py
    capacity_integration.py
    target_policy.py
    feature_admissibility.py
  models/
    ec_ssm.py
    state_dynamics.py
    observation_bank.py
    kalman.py
    ekf.py
    ukf.py
    rts_smoother.py
    intermittent_anchor_em.py
    uncertainty.py
    innovation_gate.py
    diagnostic_scheduler.py
  baselines/
    persistence.py
    persistence_drift.py
    age_throughput.py
    ridge.py
    hgb_lightgbm.py
    local_reference_rf.py
    gru_tcn.py
    gpr_ekf.py
    multimodel_kf.py
    conformal.py
  eval/
    splits.py
    metrics.py
    cell_aggregation.py
    bootstrap.py
    hypothesis_tests.py
    regimes.py
    robustness.py
    negative_controls.py
    scheduling_replay.py
  registry/
    experiment_registry.py
    manifests.py
    hashing.py

data_v2/
  raw_manifests/
  provenance_manifest.parquet
  event_segments.parquet
  diagnostic_anchors.parquet
  operational_observations.parquet
  reference_targets.parquet
  admissible_features.parquet
  censoring_manifest.parquet
  splits/

configs_v2/
  data.yaml
  event_ontology.yaml
  target_policy.yaml
  ec_ssm.yaml
  baselines.yaml
  experiment_r1.yaml
  experiment_r2.yaml
  experiment_r3.yaml
  experiment_r4.yaml
  experiment_r5.yaml
  ablations.yaml
  robustness.yaml
  statistics.yaml

tests_v2/
  test_identity.py
  test_event_segmentation.py
  test_unit_conventions.py
  test_capacity_integration.py
  test_reference_targets.py
  test_feature_causality.py
  test_split_integrity.py
  test_state_dynamics.py
  test_observation_bank.py
  test_kalman_numerics.py
  test_em_recovery.py
  test_prefix_invariance.py
  test_uncertainty.py
  test_scheduler.py
  test_reproducibility.py
  fixtures/

outputs_v2/
  registry.sqlite
  runs/
  predictions/
  metrics/
  bootstrap/
  figures/
  logs/

RESEARCH_DEVELOPMENT/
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
  23_RISKS_AND_FALSIFICATION_REGISTER.csv
  24_RESEARCH_EXECUTION_ROADMAP.md
~~~

Use Python packaging, type hints, structured logging, small composable functions, deterministic configs, and tests. Avoid monolithic notebooks as the only record.

Dependencies should be minimal and CPU-compatible: NumPy, SciPy, pandas/pyarrow, scikit-learn, h5py/scipy.io where suitable, statsmodels if needed, PyTorch only for optional neural residual/GRU/TCN baseline. Do not require GPU for main EC-SSM.

---

# 14. REQUIRED NUMERICAL AND SOFTWARE TESTS

No result counts as valid until its required tests pass.

## 14.1 Data ingestion tests

- Test every parser on small source-specific golden fixtures.
- Test corrupted/truncated archives.
- Test duplicate content vs separate physical cells.
- Test date sorting with non-zero-padded names.
- Test MATLAB v7.3 references and nested structures.
- Test event descriptions and multiple events per cycle.
- Test missing timestamps and non-monotonic timestamps.
- Test current polarity with known discharge examples.
- Test charge/discharge separation.
- Test unit conversion.
- Test cutoff detection.
- Test capacity integration.

## 14.2 Capacity integration test

Implement trapezoidal integration with:
- source-configured polarity convention
- strict time units in seconds
- current in amperes
- capacity in Ah
- positive Δt only
- explicit handling of duplicate timestamps
- segmentation by event boundaries
- quality flags for gaps and unusual sampling.

Cross-check integrated complete discharge capacity against verified full-discharge references. The supplied programme proposes a ≤1% discrepancy gate; justify precision and tolerances from source resolution. Values beyond tolerance must be flagged for human review, not automatically force-corrected.

## 14.3 Feature and causality tests

- Every feature must have units, formula and observation boundary.
- Mutating any future sample/event k'>k must leave the online prediction at k bit-identical.
- Future diagnostic anchors must not affect past predictions.
- No end-of-life or future lifetime field may enter the feature tensor.
- No full-discharge capacity may enter an operational partial-event feature.
- All physical slopes must use seconds or a justified physical independent variable, not array index.
- A 128-point curve prefix must never be used unless its physical x-axis and interpolation semantics are identical and documented.

## 14.4 Split tests

- No physical_cell_id overlap between train/validation/test in unseen-cell experiments.
- No protocol group overlap in LOPO outer test.
- No fit of scaler/feature selector on held-out data.
- No calibration/test overlap.
- Support-set identities and time windows must be disjoint from future test horizon.
- Split manifests must be deterministic, hashed and immutable.

## 14.5 State-space numerical tests

- State values remain in physically valid ranges.
- Covariance is symmetric.
- Covariance is positive definite or positive semidefinite as mathematically expected.
- Joseph covariance update remains stable.
- Compare Joseph update against equivalent standard update in well-conditioned synthetic cases.
- Run at least 10,000 synthetic updates with random valid event sequences.
- Test zero elapsed time/throughput edge cases.
- Test very long reference-age intervals.
- Test no-anchor sequences.
- Test diagnostic anchor updates and covariance reset.
- Test near-singular observation matrices and use stable solves/Cholesky where appropriate.
- No explicit matrix inverse if a stable linear solve can be used.
- Add jitter only with logged magnitude and justified conditions.

## 14.6 Synthetic parameter-recovery tests

Before real data, generate synthetic cells with known:
- degradation dynamics
- rest recovery
- diagnostic noise
- noncanonical rate bias
- partial-event observation operators
- heteroscedastic variance
- intermittent anchor cadence
- missing events/censoring

Check whether EM recovers the parameters within declared tolerance and whether confidence/intervals behave correctly. Include:
- identifiable same-cell bridge case
- no bridge / non-identifiable case
- too few anchors
- narrow degradation range
- event-label noise
- misspecified observation operator

The implementation must detect or report non-identifiability instead of returning precise-looking parameters.

## 14.7 Reproducibility tests

- Deterministic run from fixed seed/config.
- Same manifests and Git commit produce identical deterministic predictions within numerical tolerance.
- Registry stores dataset hash, config hash, code commit, seed, model parameters and prediction artifact path.
- Independent script can recalculate metrics from saved predictions.

---

# 15. EXPERIMENT REGISTRY AND ARTIFACT TRACEABILITY

Use an immutable SQLite registry or equivalent transaction-safe registry under outputs_v2.

Every experiment must record:
- experiment_id
- created timestamp UTC
- branch and Git commit SHA
- dirty git status snapshot
- dataset version
- raw archive SHA256 manifest
- event/identity manifest hashes
- target policy hash
- split manifest hash
- config hash
- model/baseline/version
- seed
- fold / regime
- support-set identity if few-shot
- command line
- environment/version manifest
- run status
- convergence status
- warnings/errors
- prediction file hash
- per-cell metrics path
- aggregate metrics path
- analysis script commit/hash

Do not overwrite a run. New configs create new run IDs. Keep a full run log.

Raw data and large model binaries must not be committed to Git unless there is explicit authorization and licensing clearance. Commit source, configs, manifests, summaries, and small reproducible examples only.

---

# 16. CODEX EXECUTION SEQUENCE

Follow this sequence exactly. Work in small verified batches and update the run log.

## Stage 0 — Repository and report review

1. Record current branch, HEAD, git status and last 20 commits.
2. Read README and all current AUDIT principal reports.
3. Read measurement-semantics v2 reports and existing research-development docs.
4. Inspect all relevant v1 parser, feature, label, model, split, metrics and experiment scripts.
5. Check whether any v2 code already exists.
6. Create a baseline snapshot report with path/line references.
7. Create a list of exact raw files present/missing.
8. Do not edit or run expensive experiments.

Deliver:
- RESEARCH_DEVELOPMENT/00_IMPLEMENTATION_BASELINE.md
- RESEARCH_DEVELOPMENT/00_LOCAL_DATA_AVAILABILITY.md

## Stage 1 — Data gates and raw parsers

1. Implement non-destructive hash manifests and raw archive enumeration.
2. Complete Gate A identity evidence review.
3. Implement Gate B event schema and segmentation.
4. Restore MIT canonical data for Gate C, or explicitly mark blocked.
5. Reconstruct reference labels under Gate D.
6. Freeze Gate E splits.
7. Build test fixtures and parser tests.

If Gate A or C remains blocked:
- Do not launch training.
- Complete all feasible parser/test work.
- Record exactly which evidence is missing.
- Recommend the minimum human/data action needed.
- Do not invent synthetic identities or raw labels to bypass a gate.

Deliver each gate report and machine-readable manifests.

## Stage 2 — Synthetic model validation

Before real data:
1. Implement candidate state dynamics.
2. Resolve q/eta parameterization.
3. Implement each event observation operator.
4. Implement covariance/noise constraints.
5. Implement EKF/UKF forward filter.
6. Implement RTS smoother for training E-step only.
7. Implement EM/M-step.
8. Implement stable likelihood and priors.
9. Implement bootstrap parameter uncertainty.
10. Implement Riccati recurrence and proposition tests.
11. Run synthetic parameter recovery/identifiability tests.
12. Test prefix invariance.

Do not use real test labels or outcomes to tune equations.

Deliver:
- model unit tests
- synthetic recovery results
- identifiability report
- mathematical consistency review.

## Stage 3 — Minimum disproof experiment (hard checkpoint)

Only if data Gates A–E pass for the XJTU mixed-event cohort:

Primary minimum cohort:
- XJTU B4–B6, reported 24 candidate mixed-event cells (verify physical identity and event labels).
- Cell-disjoint evaluation.
- Report 8-cell batch-specific results and 24-cell macro results.
- Keep the three protocol groups visible.

Anchor spacing:
- M={10,25,50} as defined in the preregistration; report alternative throughput/time spacing only if support exists.

Primary comparisons:
1. Last-Diagnostic Persistence + Linear Throughput Drift.
2. Age/Throughput-Only Linear.
3. Single-Regime GPR-EKF.
4. Local-Reference RF.
5. EC-SSM.

Primary outputs:
- battery-macro SOH MAE/RMSE
- per-cell errors
- per-batch results
- NLL/CRPS and calibration
- reference-age curves
- diagnostic interval curves
- paired whole-cell CI and p-values
- event-label shuffle negative control
- training convergence and likelihood trace.

**Hard checkpoint:**
If EC-SSM fails to beat both Age/Throughput-Only Linear and Persistence+Drift by the preregistered practical margin with the required statistical evidence, stop the IEEE TTE algorithm-development branch. Do not add neural complexity to force an improvement. Consider whether a negative identifiability study is worthwhile and recommend a more suitable venue if necessary.

If p<0.05 is unattainable due to verified sample count or ties, report that honestly; do not relax the alpha or pretend a paired test was significant. A practical effect without significance may support a conditional research result, but it does not satisfy the predefined confirmatory claim.

Deliver:
- RESEARCH_DEVELOPMENT/25_MINIMUM_DISPROOF_REPORT.md
- outputs_v2/metrics/minimum_disproof.csv
- plots and per-cell predictions.

## Stage 4 — Full confirmatory suite R1–R5

Only if the minimum disproof checkpoint passes:
- Run R1 unseen-cell LOCO.
- Run R2 LOPO.
- Run R3 anchor sparsification and physical censoring.
- Run R4 cross-lab/chemistry transfer.
- Run R5 BMS scheduling replay.

Do not pool regimes into a single leaderboard.

Use five seeds only where stochastic optimization/model components exist. A deterministic EC-SSM does not need artificial seeds; use different initializations/bootstrap cells as appropriate and report parameter sensitivity.

## Stage 5 — Baselines and ablations

Run all nine baseline groups with matched conditions and all seven relevant ablations. Store identical split/target metadata for each run.

## Stage 6 — Robustness and negative controls

Run all required physical perturbation levels and four negative controls. Preserve the original held-out cohort and predictions.

## Stage 7 — Independent evaluation audit

Create a separate, fresh analysis entry point that:
- Reads immutable prediction files.
- Recalculates all metrics from y_true and y_pred.
- Recreates battery-macro aggregates.
- Recomputes whole-cell bootstrap intervals.
- Recomputes exact paired tests and Holm correction.
- Checks every test cell and protocol identity.
- Verifies no future leakage.
- Verifies all runs use frozen target/split hashes.
- Generates the final figures from recorded outputs only.
- Writes an independent audit report.

Do not allow the training script to be the only source of final metric reporting.

## Stage 8 — Research readiness decision

Issue one of:
- STRONG_GO_FOR_IEEE_TTE_DRAFT
- CONDITIONAL_GO_WITH_LIMITED_CLAIMS
- NO_GO_FOR_ECSSM
- DATA_GATES_BLOCKED
- NEGATIVE_IDENTIFIABILITY_RESULT

State exactly why. Do not draft the manuscript automatically.

---

# 17. REQUIRED FIGURES AND TABLES

Generate figures only from real verified outputs:

1. Raw-to-event-to-reference target lineage diagram.
2. Event ontology and multi-event measurement timeline.
3. Example raw current/voltage/time traces with event boundaries.
4. Diagnostic anchors versus partial operational observations.
5. Canonical reference-capacity trajectory with online estimates and uncertainty.
6. Error versus reference age.
7. Error/coverage versus anchor interval M.
8. R1 per-cell and per-batch paired comparisons.
9. R2 unseen protocol comparison.
10. R3 censoring duration/anchor sparsification heatmap.
11. R4 zero-shot vs online anchoring vs few-shot.
12. R5 BMS cost/risk Pareto curve.
13. Uncertainty calibration and interval width.
14. Ablation effect sizes.
15. Robustness under current/voltage/temperature/sampling/event noise.
16. Negative control comparison.
17. Runtime/parameter/memory table if method/deployment cost is claimed.

Every table must state:
- physical cell N
- protocol group count
- event count
- number of reference anchors
- target definition
- split regime
- aggregation method
- confidence interval/statistical test.

Do not create decorative plots from dummy, example, or randomly generated results and then save them under final experiment figures. Synthetic data plots must be explicitly labelled synthetic validation.

---

# 18. IMPLEMENTATION AND COMPUTE REQUIREMENTS

The primary EC-SSM is a 3-state/low-parameter method and should run on CPU. GPU is not necessary. Use NumPy/SciPy first; PyTorch only for neural residual and deep baselines.

The report estimates:
- EC-SSM roughly 28–45 global parameters.
- Optional neural-residual EC-SSM roughly 1,200–1,500 parameters.
- Tabular GRU/TCN around 35,000 parameters.
- Historic CrossDomainRNN around 147,655 parameters.
- GPU peak estimates around 356–372 MB for small models, but verify actual runtime and do not trust unmeasured estimates.

The report's claimed <500 FLOPs and <2 KiB RAM for EC-SSM must be measured and audited. Do not repeat this claim without actual calculation and memory tests. Include matrix operations, covariance storage, event vector dimensions, parameters and batch size.

Avoid CUDA initialization for the CPU main suite. Use a single deterministic data pipeline. Set thread limits if BLAS oversubscribes. Record wall-clock time, CPU, RAM, GPU, package versions and hardware.

---

# 19. FINAL REQUIRED DELIVERABLES

At the end of each stage, create reports and machine-readable artifacts. At minimum:

**Research/data**
- Gate A identity report and provenance manifest.
- Gate B event-semantics report and event_segments.parquet.
- Gate C raw restore/hash reconciliation.
- Gate D target/EOL/censoring policy and target manifest.
- Gate E split report and frozen manifests.
- Feature admissibility register.

**Model**
- EC-SSM mathematical specification.
- Synthetic parameter recovery report.
- EM convergence/identifiability report.
- Riccati derivation and numerical verification.
- Model implementation and type/unit tests.

**Experiments**
- Preregistration.
- Minimum disproof report.
- R1–R5 reports.
- Nine-baseline comparison matrix.
- Seven-ablation matrix.
- Robustness matrix.
- Four negative control report.
- Statistical analysis report.

**Reproducibility**
- Experiment registry.
- Environment lock/version manifest.
- Config hashes.
- Dataset/input hashes.
- Prediction parquet files.
- Independent metric recomputation.
- Git commit links.

**Final research decision**
- Claim boundaries.
- Novelty recheck against literature available on the date.
- IEEE TTE fit.
- GO/NO-GO report.

---

# 20. GIT AND SAFETY RULES

1. Never modify v1 directories or historic outputs.
2. Work on a dedicated branch, e.g. research/ec-ssm-v2, unless one already exists.
3. Do not force-push.
4. Do not automatically merge a PR.
5. Do not use git add -A blindly.
6. Inspect the staged diff before commit.
7. Never add raw datasets, passwords, keys, restricted files, personal data, large checkpoints, or binaries without explicit owner approval.
8. Commit source, tests, small fixtures, configs, manifests, reports and reproducible analysis code.
9. If raw files are local-only, save their hashes and licensed download instructions, not the raw files.
10. Before push, run tests, lint/type checks, and check the git diff.
11. Do not claim an experiment is complete unless the registry has a completed run, immutable predictions, metrics, config/data hashes and a passing validation report.
12. If network, raw-data access, or human review blocks a task, report it accurately and continue only with independent tasks that do not bypass the gate.

Suggested commit messages:
- "Add EC-SSM v2 data provenance and event ontology"
- "Implement EC-SSM state-space core and synthetic recovery tests"
- "Add preregistered EC-SSM baseline and experiment harness"
- "Add R1-R5 EC-SSM research experiments and reports"

---

# 21. CODEX FIRST RESPONSE AND PROGRESS REPORT FORMAT

Before making code changes, return:
1. Current repo branch, HEAD and dirty status.
2. Which research programme and audit files were inspected.
3. Which v2 directories/code already exist.
4. Exact raw dataset files found/missing.
5. Current Gate A–E status based on actual workspace evidence.
6. Any mathematical inconsistencies discovered in EC-SSM.
7. The precise next implementation step.
8. Any human action required.

During execution, update a persistent:
RESEARCH_DEVELOPMENT/CODEX_EXECUTION_LOG.md

For every stage record:
- start/end timestamps UTC
- files changed
- commands executed
- tests and outcomes
- data gate status
- warnings/errors
- decision
- next step

Do not stop after generating a plan. Implement the feasible stages. But do not cross a blocked data gate.

# 22. FINAL SCIENTIFIC STANDARD

The intended paper is not a re-description of seven engineering phases. It must establish an important problem, distinguish it from the closest 2024–2026 literature, and prove the claimed benefit with verified raw measurement events, causal inputs, matched populations, appropriate baselines, whole-cell statistics, negative controls and robust failure analysis.

The central novelty hazard is that EKF, RTS smoothing, EM, heteroscedastic regression, event classification, and diagnostic scheduling are all established tools. A generic stack of these parts is not enough.

The EC-SSM contribution can only be credible if it demonstrates a specific, mathematically defensible advance in the joint treatment of:
- heterogeneous measurement-event observation operators,
- asynchronous multi-rate diagnostic anchoring,
- causal online latent health inference without offline pseudo-label interpolation,
- reference-age uncertainty,
- and a useful BMS check-up scheduling decision.

If these elements do not jointly create a measurable and identifiable benefit beyond persistence, age/throughput-only models, single-regime EKF, local-reference methods and prior state-space filters, stop and report NO-GO.

**The goal is an auditable, reproducible and falsifiable scientific method, not a forced positive result.**
