# Stage 2/3 Preregistration: Experimental Protocol & Primary Endpoints (FROZEN)

**Status:** FROZEN strictly prior to Stage 3–6 real-data evaluation (`RESEARCH_DEVELOPMENT/`)  
**Hardware Target:** AMD Ryzen 7 7000-series CPU (main EC-SSM), NVIDIA RTX 3050 Laptop GPU 4 GB (optional PyTorch baselines)  
**Bootstrap Seed:** `42`, `10,000` whole-cell resamples  
**Primary Venue Integrity Standard:** Zero non-causal interpolation pseudo-labels, zero held-out anchor peeking (`predicted_before_anchor=True`), full negative-control disclosure, and mandatory Stage 3 hard kill-switch.

---

## 1. Preregistered Confirmatory Hypotheses

- **H1 (Mixed-Protocol Operational Utility Under Regime B):** On verified XJTU B4–B6 (`N=24`), causal `EC-SSM` (`before_anchor` evaluation) reduces cell-equal-weighted diagnostic `MAE (Ah)` AND `Gaussian NLL` relative to **both** `Persistence+Drift` and `Age/Throughput-Only Linear` (`Ridge`), AND relative to `Single-Regime GPR-EKF`, at $p_{\text{Holm}} < 0.05$.
- **H2 (Protocol Shift & Bridge Generalization, R2 LOPO):** Across Leave-One-Protocol-Out folds on XJTU (`Batch-1..Batch-6`, `N=55`), when a same-cell bridge (`Batch-3`) is present in training, `EC-SSM` predicts non-canonical `Batch-6` ($0.5\,\mathrm{C}$) canonical capacity (`P0_XJTU`) more accurately than naive unbridged models and beats single-regime operational assumptions when transferring across B4/B5/B6.
- **H3 (Sparse-Anchor Gain Under Thinning, M-Cadence Scan):** Thinning held-out diagnostic updates (`thin_anchor_every_n in {1, 2, 4}`) widens the performance advantage of `EC-SSM` (via `e in {2,3,4}` operational assimilation) over pure diagnostic `Persistence+Drift`.
- **H4 (Probabilistic Calibration vs Conformal & Neural):** Whole-cell bootstrap + EKF predictive intervals achieve closer-to-nominal `95% PICP` and lower `CRPS / Gaussian NLL` than `Single-Regime GPR-EKF`, homoscedastic `Tabular GRU/TCN`, and unconditional fixed-width variance, while competing cleanly with `Cell-Grouped Conformal`.
- **H5 (Active Diagnostic Scheduling Pareto Frontier, R5):** Causal threshold scheduling $z_\alpha \sigma_k > \delta_{\text{risk}}$ reduces diagnostic check-up frequency by $\ge 30\%$ while keeping $>95\%$ diagnostic compliance within target tolerance $\delta_{\text{risk}}$, outperforming equal-budget uniform/random thinning.

---

## 2. Primary & Secondary Endpoints (Per-Cell Equal Weighting)

All held-out metrics are computed **strictly** at verified diagnostic events ($e \in \{0, 1\}$) using predictions generated **before observing `y_k`** (`predicted_before_anchor=True`), aggregated per physical cell first so long cells never dominate short cells:
- **Primary Point Endpoint:** `cell_mean_mae_ah` (plus `cell_median_mae_ah`, `cell_mean_soh_mae_pct` on normalized scale).
- **Primary Probabilistic Endpoint:** `cell_mean_nll` (Gaussian NLL), `cell_mean_crps_ah`.
- **Calibration Endpoints:** `pooled_cov95` (`95% PICP`), `pooled_width95_ah` (`PINAW`), `pooled_is95`, `pit_ece`.

---

## 3. Experimental Runs Matrix (R1–R5) & Local Cohort Scope

| Suite | Scope & Cells | Honest Availability Status | Regimes Tested |
| :--- | :--- | :--- | :--- |
| **Stage 3 (Minimum Disproof)** | XJTU B4–B6 4-fold stratified CV (`N=24`) | **READY** (local raw `.mat` verified) | Regime A (zero-shot) + Regime B (causal anchor, `thin in {1, 2, 4}`) |
| **R1 (Mixed Protocol Confirmatory)** | XJTU B4–B6 4-fold CV (`N=24`), all 9 baseline groups | **READY** | Regime A + Regime B + `thin in {1, 2, 4}` |
| **R2 (Leave-One-Protocol-Out)** | XJTU `Batch-1..Batch-6` (`N=55`), 6 LOPO folds | **READY** | Regime A + Regime B (bridge check on B6) |
| **R3 (Right-Censoring Early Horizon)** | XJTU `Batch-1..Batch-3` truncated at `N_cut in {50, 100, 150}` events | **PARTIAL (`XJTU READY`; MIT `BLOCKED`)** | Causal online + post-cutoff extrapolation |
| **R4 (Cross-Lab & Chemistry Transfer)** | XJTU NCM523 (`2.0 Ah`) $\leftrightarrow$ CALCE CS2/CX2 LCO (`1.10/1.35 Ah`), normalized SOH | **PARTIAL (`XJTU+CALCE READY`; NASA/Oxford `MISSING`)** | Zero-shot (`Regime A`) + few-anchor (`Regime B`, first $K=3$ anchors) |
| **R5 (Active Scheduling Pareto)** | Held-out XJTU B4–B6 causal online streams | **READY** | Uniform vs Random vs Uncertainty Trigger ($z\sigma_k > \delta$) |

---

## 4. Mandatory Baselines, Ablations (A1–A7), & Negative Controls (N1–N4)

- **Baselines (All 9 Groups):** (1) `persistence`, (2) `persistence_drift`, (3) `age_throughput_linear`, (4) `lagged_tabular_ridge` & `lagged_tabular_hgb` (+ strictly labeled `offline_interp_comparator`), (5) `local_ref_rf`, (6) `tabular_gru` & `tabular_tcn`, (7) `single_regime_gpr_ekf`, (8) `multi_model_fusion_kf`, (9) `cell_grouped_conformal`.
- **Mandatory Ablations (R1 + R2):**
  - `A1_no_op_update`: disable `e in {2,3,4}` updates (`q` advances by dynamics + anchors only — tests whether operational assimilation helps!).
  - `A2_no_eta`: disable transient relaxation state (`include_eta=False`).
  - `A3_homoscedastic_re`: constant operational variance $R_e$ vs heteroscedastic $\log R_e(\mathbf{u})$.
  - `A4_bilinear_rate_bridge`: enable `phi_c1` vs offset-only `b_c1` on `e=1`.
  - `A5_gate_mode`: `soft_huber` vs `hard_chi2` vs `student_t` vs `none`.
  - `A6_convention_a`: Convention A exact pushforward covariance vs Convention B default.
  - `A7_neural_residual`: `ECSSMNeuralResidual` compact GRU correction on top of EC-SSM.
- **Mandatory Negative Controls:**
  - `N1_op_covariate_shuffle`: randomly permute operational rows within held-out cells (`q_partial / dv`) — if `EC-SSM` uses true operational information, performance MUST degrade toward/below `A1_no_op_update`.
  - `N2_cross_cell_label_shuffle`: permute cell IDs / anchors in training EM — must destroy generalization.
  - `N3_chronological_reversal`: run reversed causal time steps on held-out sequences — verifies arrow-of-time & asymmetric fade monotonicity.
  - `N4_missing_bridge_b6`: hold out `Batch-3` AND `Batch-1/2/4/5` ($e=0$), verify `rate_bridge_identifiable == False` triggers cleanly.

---

## 5. Stage 3 Hard Falsification Decision Rule (`GO` vs `NO_GO`)

Before Stage 4 runs:
- If under Regime B on XJTU B4–B6 (`N=24`) with all 4 folds complete:
  1. `EC-SSM` fails to outperform BOTH `persistence_drift` AND `age_throughput_linear` in `cell_mean_mae_ah` (even at sparser anchors `thin=2`), **OR**
  2. `EC-SSM` (`full`) fails to beat or match `A1_no_op_update` across mixed protocols (meaning operational updates add noise rather than valid state corrections under XJTU B4–B6 covariates),
  then the programme **MUST halt progression on the full operational-update claim**, classify the hypothesis accurately (`NO_GO` or scoped to `Regime B dynamics + rate bridge only`), and document the negative finding rather than adding post-hoc neural capacity.
