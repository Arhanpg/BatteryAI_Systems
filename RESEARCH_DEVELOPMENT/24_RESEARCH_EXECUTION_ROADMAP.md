# EC-SSM v2 Execution Roadmap & Stage Gate Status

| Stage | Objective | Key Deliverables | Status |
| :---: | :--- | :--- | :---: |
| **Stage 0** | Baseline lock, raw data audit & ALL manual review verifications | `00_IMPLEMENTATION_BASELINE.md`, `00_LOCAL_DATA_AVAILABILITY.md`, `01_MANUAL_VERIFICATION_DOSSIER.md` | **DONE** |
| **Stage 1** | Raw Gate A-E ingestion (`XJTU` 55 cells + `CALCE`), unified `{0..7,99}` ontology, frozen splits & Gate 1.2 `--apply` (`235` rows) | `src_v2/ingest/*`, `src_v2/eval/splits.py`, `data_v2/*.parquet`, `10_DATA_REMEDIATION_*`, `11_*`, `12_*`, `reports/gate_a..e`, `tests_v2/test_gate_ingestion.py` (`7/7 OK`) | **DONE** |
| **Stage 2** | EC-SSM core EKF/RTS/EM + fast pure-scalar kernel + Riccati bound + synthetic identifiability verification | `src_v2/models/*`, `13_PROPOSED_MATHEMATICAL_FORMULATION.md`, `14_IDENTIFIABILITY_AND_ASSUMPTIONS.md`, `tests_v2/test_ec_ssm_synthetic.py` (`4/4 OK`), `outputs_v2/synthetic_validation/` | **DONE** |
| **Stage 3** | Registry, 9 baseline groups, preregistration & Minimum Disproof Checkpoint (`XJTU B4-B6`, `N=24`) | `src_v2/registry/*`, `src_v2/baselines/*`, `15..20_*.md`, `25_MINIMUM_DISPROOF_REPORT.md` (**Verdict: `GO_TO_STAGE_4`**) | **DONE** |
| **Stage 4** | Confirmatory benchmarks (`R1`, `R2`, partial `R3`, cross-chemistry `R4`) with 10k cell bootstrap & Holm-Bonferroni | `outputs_v2/metrics/r1..r4*.csv`, `outputs_v2/predictions/*.parquet`, `16_RESULTS_R1_R4.md` | **DONE** |
| **Stage 5** | Active diagnostic check-up scheduler (`R5` closed-loop Pareto) & physical stress-test robustness matrix (`S0..S5`) | `outputs_v2/metrics/r5_scheduling_pareto.csv`, `stress_test_matrix.csv`, `17_ACTIVE_SCHEDULING_AND_ROBUSTNESS.md` | **DONE** |
| **Stage 6** | Full Ablations (`A1..A7`), Negative Controls (`N1..N4`), & 6 Publication Figures (`outputs_v2/figures/*.png`) | `outputs_v2/metrics/ablations*.csv`, `negative_controls*.csv`, `18_ABLATIONS_AND_NEGATIVE_CONTROLS.md`, `fig1..fig6.png` | **DONE** |
| **Stage 7** | Independent read-only prediction/metric/bootstrap/leakage audit across all 735 `outputs_v2/` parquets | `src_v2/eval/independent_audit.py`, `21_INDEPENDENT_AUDIT_REPORT.md` (**`PASS`**) | **DONE** |
| **Stage 8** | Final IEEE TTE readiness decision, `CODEX_EXECUTION_LOG.md`, full tests & clean `research/ec-ssm-v2` git milestone | `26_RESEARCH_READINESS_DECISION.md`, `CODEX_EXECUTION_LOG.md` | **DONE** |
