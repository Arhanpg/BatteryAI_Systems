# Codex Execution Log — BatteryAI Systems v2 (EC-SSM)

All work strictly preserves historic v1 code/data/checkpoints/outputs (`phase1`–`phase7`, `outputs/`, `reports/`, `AUDIT/`) read-only.

---

## Stage 0 — Repository, Manual Review Discovery & Raw Availability Audit

- **Start UTC:** 2026-12-04T18:04:00Z
- **End UTC:** 2026-12-04T18:18:00Z
- **Branch / Commit:** Created isolated v2 branch `research/ec-ssm-v2` from `origin/main` (`3f2cc6c9a8c9a4d0cbaaf5ec77fba40f4e4698ae`, preserving prompt baseline `f830f7f` / `cb8ca81` and pre-existing working-tree files).
- **Files Changed / Created:**
  - [`RESEARCH_DEVELOPMENT/00_IMPLEMENTATION_BASELINE.md`](00_IMPLEMENTATION_BASELINE.md)
  - [`RESEARCH_DEVELOPMENT/00_LOCAL_DATA_AVAILABILITY.md`](00_LOCAL_DATA_AVAILABILITY.md)
  - [`RESEARCH_DEVELOPMENT/CODEX_EXECUTION_LOG.md`](CODEX_EXECUTION_LOG.md)
- **Commands & Inspections Executed:**
  - Git ref, log, status, and `f830f7f` vs `cb8ca81` vs `origin/main` inspection (`git diff --stat cb8ca81..origin/main` confirmed only `research/prompts/*.md` added after `f830f7f`).
  - Read-only inspection of `outputs/research/measurement_semantics_v2/` (`gate1_1`, `gate1_2`, `identity_review_*`, `calce_workbook_metadata.csv`, `xjtu_matlab_metadata.csv`, `mit_matlab_metadata.csv`, `duplicate_content_audit.csv`, `continuation_candidate_audit.csv`) and `outputs/research/data_integrity/final_audit/` (`final_cell_inclusion_manifest.csv`, `xjtu_batch6_review.csv`, `a123_inclusion_decisions.csv`, `calce_reconstruction.csv`, `high_soh_outlier_review.csv`).
  - Direct raw inspection of XJTU `.mat` batches 1–6 + `Codes/*.m` + `Data Introduction-English.pdf` and CALCE Arbin `.xlsx`/`.xls`/`.txt` members across `CS2`, `CX2`, `A123`.
  - Baseline unit tests: `python -m unittest discover -s tests -p "test_measurement_semantics*.py" -v`.
- **Tests & Outcomes:** 14/14 existing Gate 1/1.2/2 tests passed (`0.016s`).
- **Data Gate Status:**
  - `Gate A`: `STOP_FOR_HUMAN_REVIEW` (`235` unresolved candidates pending formal verification).
  - `Gate B`: `EXPLORATORY_ONLY` (raw XJTU/CALCE signal conventions verified; unified `src_v2` event segmenter pending).
  - `Gate C`: XJTU (`55` cells) & CALCE (`91` ZIPs) intact; **MIT canonical `archive.zip` MISSING** (truncated `2018-02-20` fragment in `work/` unreadable); **NASA RW & Oxford OBDD1 missing locally**.
  - `Gate D / E`: Pending Stage 1 construction.
- **Warnings / Mathematical & Data Anomalies Logged:**
  - Verified Section 5 math issues: ontology `0–5` vs `0–7, 99` mismatch; `q` vs `eta` covariance off-diagonal coupling; `sqrt(dtau)` subadditivity vs `Delta sqrt(tau)`; zero-increment covariance PSD edge case; `I - I0` vs C-rate units; rationalized Riccati fixed-point stability.
  - Verified `identity_evidence.py` line 29 matches `Test_Time(s)` as `Date_Time`.
- **Decision:** Proceed to Stage 1 — perform complete manual human-verification audit of ALL review items (`identity_review_decisions.csv`, 37 `final_audit` cells, duplicate logs, continuations) grounded directly in primary raw evidence, and implement `src_v2` Gates A–E + golden parser tests for verified XJTU and CALCE cohorts (while strictly blocking MIT/NASA/Oxford from confirmatory training).
- **Next Step:** Execute Stage 1 Step 1: produce `RESEARCH_DEVELOPMENT/01_MANUAL_VERIFICATION_DOSSIER.md`, apply explicit verified Gate 1.2 human decisions via `identity_review.py` (keeping MIT `UNRESOLVED`), and build `src_v2/ingest/` + `data_v2/` Gate A–E manifests and parsers.

---

## Stages 1–8 — Full Gate Verification, Stage 3 Disproof, Confirmatory Runs, Figures & Independent Audit

- **Completed UTC:** 2026-12-04T20:46:00Z
- **Stage 1 & Manual Verification (`DONE`):**
  - Exported and applied all `235` explicit human-verified Gate 1.2 decisions via `research.measurement_semantics.identity_review --apply` (`0` validation issues, `55` XJTU VERIFIED, `19` CALCE eligible CS2/CX2 VERIFIED, `44` CALCE A123/rate-sweep/Cadex QUARANTINED/REJECTED, `141` MIT marked `UNRESOLVED` pending missing `archive.zip`).
  - Executed `src_v2.ingest.build_v2_dataset`: ingested `95,028` verified events across XJTU (`55` cells, `38,248` events) and CALCE (`23` Arbin archives, `56,780` events) under unified ontology `{0..7, 99}`; `0` diagnostic anchors exceeded `1%` trapezoidal QC tolerance; Stage 1 Gate A–E summary & reports written (`stage1_gate_summary.json`, `10_DATA_REMEDIATION_AND_V2_DATASET_SPEC.md`, `11_*`, `12_*`, `reports/gate_a..e`).
- **Stage 2 (`DONE`):**
  - Implemented `src_v2/models/` (`state_dynamics.py`, `observation_bank.py`, `ekf.py`, `rts_smoother.py`, `innovation_gate.py`, `intermittent_anchor_em.py`, `diagnostic_scheduler.py`, `ec_ssm.py`, and pure-scalar `_fast_em_kernels.py`) with learned `r0_prior`, Convention A/B covariance consistency, time-partition-invariant `Delta sqrt(tau)`, piecewise C-rate bridge hinge, and rationalized Riccati fixed point.
  - Verified synthetic recovery, 10,000-step Joseph/PSD parity, strict future-prefix invariance, and Riccati bounds (`outputs_v2/synthetic_validation/stage2_synthetic_validation.json`).
- **Stage 3 Minimum Disproof Checkpoint (`DONE` — Verdict: `GO_TO_STAGE_4`):**
  - Built `src_v2/registry/sqlite_registry.py`, `src_v2/baselines/` (all 9 baseline families), and causal `src_v2/eval/` (`data_adapter.py`, `metrics.py`, `bootstrap.py`, `hypothesis_tests.py`).
  - Audited & resolved pre-Stage 3 tabular diagnostic-row feature leak (`op_duration_s`/`op_v_end_v` masked via lag-1 operational row), `r0_prior` learning, and protocol-matched causal observables (`op_q_partial_ah` for `e=2`, `op_dq_vwin_ah` for `e in {3,4}`).
  - Stage 3 Verdict on XJTU B4–B6 (`N=24`): **`GO_TO_STAGE_4`** (`ec_ssm` beats `persistence_drift` & `age_throughput_linear` in MAE & NLL under Regime B, beats `single_regime_gpr_ekf` at `p_holm <= 0.0001`, and degrades cleanly on `op_shuffle`, while explicitly logging Regime A open-loop drift).
- **Stages 4–6 (`DONE`):**
  - `R1` (`N=24`, 12 models incl. Cell-Grouped Conformal): `ec_ssm` (`0.01115 Ah` MAE, `-2.808` NLL, `98.9%` PICP) beats GRU/TCN/GPR-EKF/Fusion-KF/Persistence-Drift statistically (`p_holm <= 0.0060`) and retains negative calibrated NLL (`-2.278`) under `thin=4` where tabular HGB (`+1.228`), RF (`+2.200`), and linear (`+0.214`) lose interval calibration.
  - `R2 LOPO` (unseen Batch-5 RW & Batch-6 GEO): `ec_ssm` ranks **#1 overall** (`0.01519 Ah` MAE, `-2.606` NLL, `p_holm <= 0.0076` against every baseline).
  - Partial `R3` (XJTU B1–B3 only; MIT blocked) & `R4` (normalized SOH CALCE $\to$ XJTU Regime B: `1.17% SOH MAE`).
  - `R5` closed-loop scheduling Pareto dominates equal-budget uniform/random policies (`51.9%` savings at `0.0329` P95 error vs `0.0360` uniform / `0.0404` random); `S0..S5` stress matrix stays in `0.0112..0.0149 Ah`; Ablations `A1..A7` and Negative Controls `N1..N4` all behave as hypothesized; 6 figures generated under `outputs_v2/figures/*.png`.
- **Stage 7–8 (`DONE`):**
  - Independent verification auditor (`src_v2/eval/independent_audit.py`) checked `735` prediction parquets, `0` leak violations, `0` fold overlaps, and `3.99e-17` MAE recompute parity -> **`PASS`**.
  - Final readiness decision issued in `RESEARCH_DEVELOPMENT/26_RESEARCH_READINESS_DECISION.md` (`CONDITIONAL GO`).


