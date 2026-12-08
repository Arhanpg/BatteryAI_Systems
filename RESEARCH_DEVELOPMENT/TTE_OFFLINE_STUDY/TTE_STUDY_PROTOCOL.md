# IEEE TTE Offline Research Strengthening Study Protocol (Phase 0 Freeze)

**Protocol ID:** `TTE_OFFLINE_STRENGTHENING_V1_2026_12_08`  
**Branch:** `research/tte-offline-strengthening` (created from `f35ac41`)  
**Frozen Config File:** [TTE_EXPERIMENT_CONFIG.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json)

---

## 1. Repository Audit: What Is Currently Reliable vs. What Must Be Repaired

### 1.1 Components Verified Reliable Today (Retained & Preserved Intact)
1. **Strictly Causal Trajectory Loaders & Schema** (`src_v2/scheduling_v2/manifest_and_data.py`, `src_v2/ingest/additional_cohorts.py`, `src_v2/ingest/mit_cleaned_445mb.py`):
   - Zero future-horizon normalization (`_causal_fill` forward-fills only from prior timesteps).
   - MIT `13` discharge spikes (`>1.08`) quarantined and `5,976` `IR == 0` rows masked with `ir_available=False`; `*_duration_s` corrected to minutes (`*_duration_min`); all `18` prohibited leakage columns stripped.
   - NASA EIS timestamps reconstructed via `_parse_nasa_time`, gating quick actions strictly on `eis_fresh_at_step` (`797 / 1,965` = `40.56%` fresh).
   - JU325 3-repeat RPT precision floor (`RPT0.2C_0/1/2`), `RPT_HighC_0/1/2`, and `Res_SS_0/1/2` extracted deterministically from local `ju325-osfstorage-archive.zip`.
   - XJTU Batch-3 multi-rate bridge is fit fold-locally on outer training folds only (`build_xjtu_calce_trajectories_for_split`).
2. **Core Algorithmic Building Blocks** (`estimators_v2.py`, `risk_constrained_scheduler.py`, `sil_controller_v2.py`):
   - Deterministic 256-pt QMC `joint_path_crossing_risk` across 6 knee hazard models, CVaR shortfall, primal-dual $\lambda_t$ risk-budget updates, physical fade blind guard, and SHA-256 `stable_cell_seed`.
   - Unit & causality regression suites (`tests_v2`: `27/27` OK; `tests.test_measurement_semantics_gate12_raw`: `6/6` OK).
3. **Prior Results Archive (`outputs_v2/a2_confirmatory_metrics/*`):** Preserved completely untouched as historical comparator baseline.

### 1.2 Mandatory Repairs Before Manuscript Drafting (Phases 1–6)
1. **CRITICAL LEAKAGE FIX (`run_confirmatory_all.py:152–155` -> Phase 2):**
   - **Verified Bug:** The current confirmatory runner evaluates `mkr_rcs` on held-out outer test trajectories `te_sub`, computes `mean_full` and `mean_quick` on `te_sub`, and passes those held-out test frequencies into `random_matched_budget`!
   - **Mandatory Fix (Phase 2):** Inside each outer fold, estimate $\hat{p}_a = \frac{\text{count}(\text{inner val picks } a)}{\text{eligible inner val steps}}$ strictly on inner training/validation cells **before** touching outer test cells, apply cohort action availability masks, and evaluate across **$\ge 30$ seeds** per cell.
2. **Incomplete Main 4 × 5 × 5 Reporting -> Phase 2:**
   - Separate estimator SOH/coverage/width/Brier quality metrics cleanly from downstream 5-policy scheduling tables across all 4 estimators × 5 primary policies × 5 cohorts (identifying `fixed_time` honestly as estimator-independent where appropriate).
3. **MIT Raw Provenance Gap -> Documented Honestly in Phase 1:**
   - Raw `MIT Standford/archive.zip` (`8.37 GB`, 4 `.mat` files) is externally missing on disk; `a2_mit_cleaned.parquet` rebuilds bit-for-bit from Layer B (`outputs/phase1/model_ready_all_sources.parquet` & `parts/MIT/`). Any claim of MIT raw reconstruction must document both Layer B->C reproducibility and Layer A->B blockage until raw `.mat` files are restored.
4. **Cost Sensitivity & True Pareto Frontiers -> Phase 3:**
   - Re-run inner-calibrated selection + untouched test evaluation across $c_{\mathrm{FS}} \in \{4, 8, 12, 20, 30\}$ and test-cost multipliers $m_{\mathrm{test}} \in \{0.5, 1.0, 2.0\}$ plus full/quick ratio shifts; construct non-dominated Pareto frontiers against predeclared `1%` (`< 0.01`) and `2%` (`< 0.02`) false-safe reference targets.
5. **Calibration & Named Failure Explanations -> Phase 4:**
   - Diagnose below-nominal IPW coverage, compute threshold-crossing reliability curves + Brier scores, run training-only conformal/probability calibration, dissect why `uncertainty_threshold` beat `ec_ssm` MK-RCS on `MIT` (`0.0821` vs `0.1427`, incl. `2018-02-20`) and why `myopic_1step_voi` beat `MK-RCS` on `XJTU` (`0.0675` vs `0.0811`), and run controlled cross-cohort ablations A–G.
6. **External Pack-Level Automotive Validation -> Phase 5:**
   - Ingest public CORA WLTP 36-cell, 3-branch pack dataset (`doi:10.34810/DATA2395`) into `src_v2/pack_validation/wltp_pack_loader.py`; perform feasibility gate before any retrospective replay (never invent cell capacities from branch current).

---

## 2. Dataset & Split Protocol (Strictly Unpooled)

| Cohort | Cells | Decision Epochs | $h_{\text{crit}}$ | Permitted Actions | Cohort Provenance Status |
| --- | ---: | ---: | ---: | --- | --- |
| `JU325_JOULE_RPT` | 180 | 9,306 | **0.80** | `defer`, `res_check`, `quick_test`, `full_rpt` | Local ZIP verified intact |
| `MIT_CHARGE_QUICK` | 141 | 8,052 | **0.80** | `defer`, `quick_test`, `full_rpt` | Audited derivative (raw `archive.zip` absent locally) |
| `NASA_PCOE` | 23 | 1,965 | **0.80** | `defer`, `quick_test` (if fresh EIS), `full_rpt` | Local ZIP verified intact |
| `XJTU_NCM` | 55 | 3,618 | **0.85** | `defer`, `full_rpt` (passive free) | Local ZIPs verified intact (`0.85` margin cohort) |
| `CALCE_LCO` | 18 | 1,185 | **0.80** | `defer`, `full_rpt` (passive free) | Local ZIPs verified intact (`N=18` small cohort) |
| **Total (Never Pooled)** | **417** | **24,126** | **0.80 / 0.85** | Cohort-specific | Five independent cell-level evaluations |

---

## 3. Anti-Leakage Rules & Validation Classification
- **Zero Outer Test Peeking:** Hyperparameters (`horizon_H`, `risk_epsilon`), conformal calibration multipliers, `FairBaselineParams` thresholds (`sigma_threshold`, `optimised_risk_threshold`, `fixed_ah_period`), Batch-3 XJTU rate bridges, and `random_train_calibrated` action probabilities MUST be fit/estimated exclusively inside each outer training fold (`tr_sub`).
- **Explicit Evidence Boundaries:** Retrospective offline cell replay $\neq$ software-in-the-loop (SIL) timing benchmark $\neq$ public single-pack test-bench telemetry $\neq$ physical E2W/EV hardware BMS or field validation. No formal convergence/safety proof or OEM/field claim will be made without direct mathematical proof or physical telemetry.
