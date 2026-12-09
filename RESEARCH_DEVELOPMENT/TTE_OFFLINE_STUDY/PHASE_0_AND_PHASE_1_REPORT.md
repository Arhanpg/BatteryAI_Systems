# Phase 0 & Phase 1 Completion Report (Audit, Protocol Freeze, & Reproducibility)

**Branch:** `research/tte-offline-strengthening` (created from `f35ac41`)  
**Frozen Config Hash (`TTE_EXPERIMENT_CONFIG.json`):** `0aae56585c7cb06b2cfeb31839663819c3dcdaeabcbefa00268f3bdd9f5e7e79`  
**Phase 0 Disposition:** **PASS**  
**Phase 1 Disposition:** **PASS WITH LIMITATIONS** *(MIT raw `archive.zip` deleted externally on disk; deterministic Layer B -> C rebuild verified bit-exact)*

---

## 1. Scientific Purpose
Establish an unpooled, leak-free, preregistered protocol (Phase 0) and verify dataset provenance, licences, SHA-256 checksums, unit integrity, causal fill, and cell-disjoint splits across all 5 existing cohorts (`JU325`, `MIT`, `NASA`, `XJTU`, `CALCE` = `417` cells, `24,126` epochs) before running the corrected multi-estimator/multi-policy matrix (Phase 2).

---

## 2. Inspection of Existing Implementation & Split/Leakage Controls
Before writing code, we audited the prior `f35ac41` pipeline (`run_confirmatory_all.py`, `risk_constrained_scheduler.py`, `estimators_v2.py`, `manifest_and_data.py`, `additional_cohorts.py`, `mit_cleaned_445mb.py`, `AUDIT/`).

### What Is Already Verified Reliable
- Strictly causal feature loading (`_causal_fill`), MIT spike/zero-IR remediation (`a2_mit_cleaned.parquet`), NASA fresh-EIS timestamp gating (`797 / 1,965`), JU325 3-repeat RPT precision extraction, fold-local XJTU Batch-3 bridging, SHA-256 cell seeding, and the physical fade blind guard + joint path-crossing MK-RCS scheduler.
- Prior confirmatory metrics under `outputs_v2/a2_confirmatory_metrics/*` remain completely unmodified for direct comparison in Phases 2–6.

### What Must Be Repaired in Later Phases (Documented in `TTE_STUDY_PROTOCOL.md`)
1. **Test-Fold Leakage in Random Comparator (Phase 2):** `src_v2/scheduling_v2/run_confirmatory_all.py:152–155` sets `random_full_prob` and `random_quick_prob` from `mkr_res` computed on held-out outer test cells `te_sub`. Phase 2 must replace this with inner training/validation action frequencies (`random_train_calibrated`) and `>=30` random seeds.
2. **Primary Matrix & Metric Disaggregation (Phase 2):** Present full `4 estimators × 5 primary policies × 5 cohorts` separated cleanly between estimator SOH/coverage/risk metrics and scheduling outcomes, with cell-level bootstrap CIs (`>=3,000`) and Holm-Bonferroni correction.
3. **Cost Sensitivity & Pareto Frontiers (Phase 3):** Re-run scheduler selection & evaluation across $c_{\mathrm{FS}} \in \{4, 8, 12, 20, 30\}$ and test multipliers $m_{\mathrm{test}} \in \{0.5, 1.0, 2.0\}$ against predeclared `< 1%` and `< 2%` false-safe targets.
4. **Uncertainty Calibration, Named Failure Dissections, & Cross-Cohort Ablations (Phase 4):** Assess threshold-crossing reliability curves & Brier scores, run training-only calibration, explain `MIT ec_ssm` (`0.1427` vs `UNC 0.0821`, `2018-02-20`) and `XJTU` (`0.0811` vs `myopic VOI 0.0675`), and quantify ablations A–G beyond JU325.
5. **External Public WLTP Pack Case Study (Phase 5):** Audit `doi:10.34810/DATA2395` separately with an explicit capacity-label feasibility gate before any replay.

---

## 3. Exact Files Modified / Created in Phase 0 & Phase 1
- **Configs:**
  - `configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json` (new frozen protocol config)
- **Source Code (`src_v2/tte_experiments/`):**
  - `src_v2/tte_experiments/__init__.py`
  - `src_v2/tte_experiments/phase1_data_audit.py` (with `--check-mit-remote` live HTTP HEAD verifier and `MIT Standford` disk/folder inventory)
- **Tests (`tests_v2/`):**
  - `tests_v2/test_tte_phase1_reproducibility.py`
- **Derived Phase 1 Audit Artifacts (`outputs_v2/tte_experiments/phase_1_data_audit/`):**
  - `data_manifest.json`
  - `sha256_manifest.csv` (`20` indexed files with SHA-256 hashes & licences)
  - `reproducibility_audit_results.json` (`all_automated_checks_passed = true`)
  - `mit_raw_reconstruction_audit.json`
- **Reports (`RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY/`):**
  - `MANUAL_VERIFICATION_REGISTER.md` (in-session cell-by-cell, PDF, ZIP, HTTP HEAD, and exclusion reconciliation register)
  - `TTE_STUDY_PROTOCOL.md`
  - `TTE_PRIMARY_HYPOTHESES.md`
  - `TTE_METRIC_DEFINITIONS.md`
  - `DATA_PROVENANCE_AND_LICENCES.md`
  - `MIT_RAW_RECONSTRUCTION_REPORT.md`
  - `DATA_PIPELINE_REPRODUCIBILITY_REPORT.md`
  - `PHASE_0_AND_PHASE_1_REPORT.md` (this report)

*(Zero prior `outputs_v2/a2_confirmatory_*` files or `data_v2/*.parquet` files were overwritten or deleted.)*

---

## 4. Verification Results & Prior-Baseline Comparison (Redo 2026-12-09)
- **Prior Baseline State (`AUDIT/19_REPRODUCIBILITY_AND_PROVENANCE_AUDIT.md` & `A2_CONFIRMATORY_AUDIT_AND_GATE1_2.md`):** Raw MIT `archive.zip` was absent, `final_cell_inclusion_manifest.csv` still held `37` legacy `PENDING_SOURCE_SEMANTIC_REVIEW` entries, and no consolidated manual reconciliation register recorded exact drop lists (`JU325` `189->180`, `NASA` `34->23`, `CALCE` `CX2_32`).
- **Current Redone Phase 0/1 State (Verified 2026-12-09):**
  - **Manual Verification (`MANUAL_VERIFICATION_REGISTER.md`):** Inspected all 7 files inside `D:\Battery datasett\MIT Standford\` (confirming `ju325`, `8jnr5/M50T`, `ML_SOC_Estimation`, `COBRAPRO`, and 3 PDFs), reconciled all excluded cells (`9` JU325, `11` NASA, `CALCE:CX2_32` with only `9` valid `>0.1 Ah` anchors, `16` A123, `4` Cadex, `4` rate-sweep), and confirmed via live `HEAD` requests that all 4 `data.matr.io/1` endpoints return **`200 OK`** (`10.87 GB` total; currently blocked locally only by `2.42 GiB` free space on `D:`).
  - `phase1_data_audit.py --check-mit-remote`: **`all_automated_checks_passed = true`** across all `5` cohorts (`417` cells, `24,126` epochs), `0` duplicate keys, strict monotonic steps, non-negative post-EIS ages (`797` fresh EIS, `67` `-1` pre-EIS sentinels), and bit-exact in-memory rebuilds of `JU325`, `NASA`, and Layer B -> C `MIT`.
  - Unit & Raw Suites: Executed post-edit across `tests_v2` and `tests.test_measurement_semantics_gate12_raw` (results logged in run output and commit).

---

## 5. Unresolved Issues & Phase 2 Go/No-Go Recommendation
- **Unresolved Issue (MIT Raw Layer A):** `D:\Battery datasett\MIT Standford\archive.zip` (`8.37 GB`, 4 Severson `.mat` files) remains absent on disk (truncated `1.37 GB` fragment in `work/`). Re-downloading via the verified `data.matr.io/1` CC BY 4.0 endpoints is optional if full raw Layer A -> B re-extraction is desired later, and this Layer B -> C continuity boundary is permanently disclosed.
- **Unresolved Methodological Issues (Target of Phase 2–6):** Held-out random comparator oracle matching, estimator-separated metric tables, cost sweeps, calibration & failure dissections, and WLTP pack ingestion have not yet been executed (by design, held for Phases 2–6).
- **Recommendation:** **PROCEED TO PHASE 2.** Phase 0 and Phase 1 exit gates are satisfied (`all_automated_checks_passed = true`, `31 + 6` tests passing, protocol frozen with SHA-256 checksums, and MIT Layer B -> C limitation documented transparently). Phase 2 can begin immediately on `research/tte-offline-strengthening`.
