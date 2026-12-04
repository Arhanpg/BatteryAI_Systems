# Stage 8 Research Readiness & Publication Decision (IEEE TTE Assessment)

**Programme:** BatteryAI Systems v2 — Event-Conditioned Latent-Health State-Space Estimation (`EC-SSM`)  
**Audit Verdict:** **CONDITIONAL GO (Manuscript Preparation Ready for XJTU + CALCE Normalized Transfer; Full Multi-Lab Generalization Scoped Pending MIT/NASA/Oxford Recovery)**  
**Independent Stage 7 Verification:** **`PASS`** (`735` prediction parquets, `0` leak violations, exact MAE recompute diff `3.99e-17`)

---

## 1. Summary of Verified Evidence & Scientific Achievements

1. **Manual Review Queues Resolved 100% (`01_MANUAL_VERIFICATION_DOSSIER.md` + Gate 1.2 `--apply`):**
   - All `235` Gate 1.2 identity candidates explicitly adjudicated (`235` applied, `0` validation errors): `55` XJTU LISHEN cells verified, `19` longitudinal CALCE CS2/CX2 cells verified, `36` A123 short-campaign cells rejected/quarantined (sharing `A1-007`/`A1-008`), `4` `CS2_3/9`/`CX2_3/8` quarantined, `4` Cadex duplicate archives quarantined, and `141` MIT cells explicitly marked `UNRESOLVED` (`archive.zip` absent locally).
   - Fixed every historic v1 defect: Arbin cumulative counters (`61.7 Ah` -> step-delta verified at **0** `>1%` QC flags), XJTU `relative_time_min` phase resets, `Batch-1/2C_battery-1` `cyc 390` `4.6397V` spike quarantined (`e=99`), 5-consecutive-anchor EOL censoring preserved without pseudo-RUL$=0$.
2. **Data Gates A–E (`data_v2/stage1_gate_summary.json`):** `95,028` verified events (`16,204` canonical `e=0`, `16,491` non-canonical `e=1`, `35,661` `e=2`, `6,943` `e=3`, `12,400` `e=4`, `7,329` `e=99` quarantined) with frozen SHA256 splits and zero admissible feature leaks (`0` prohibited strings).
3. **Hard Stage 3 Falsification Gate (`GO_TO_STAGE_4` -> Stage 4 Confirmatory Results):**
   - **Mixed Protocol (`R1`, `N=24`, Regime B):** Compact 41-parameter `ec_ssm` achieves **`0.01115 Ah`** MAE (`0.594% SOH`), **`-2.808`** NLL, **`0.00879`** CRPS, and **`98.9%`** PICP, outperforming `persistence_drift` (`0.01665 Ah`, `p_holm_mae = 0.0060`, `p_holm_nll = 6e-6`), `single_regime_gpr_ekf` (`0.01710 Ah`, `p_holm_mae = 5e-5`), `multi_model_fusion_kf` (`0.02130 Ah`, `p_holm_mae = 1e-6`), `tabular_gru` (`0.04568 Ah`, `p_holm = 1e-6`), and `tabular_tcn` (`0.05817 Ah`, `p_holm = 1e-6`).
   - **Sparse Anchor Cadence (`thin in {1, 2, 4}`):** `ec_ssm` preserves calibrated negative NLL (`-2.808 -> -2.565 -> -2.278`, `98.3%` PICP) as diagnostic checks thin by `4x`, whereas tree/linear baselines (`lagged_tabular_hgb`: `-3.281 -> -2.223 -> +1.228`; `local_ref_rf`: `-3.015 -> -1.614 -> +2.200`; `age_throughput_linear`: `-2.388 -> -1.606 -> +0.214`) lose interval calibration (`p_holm_nll <= 0.0039` vs persistence/linear/single-regime).
   - **Unseen Protocol Holdout (`R2 LOPO`, holding out Batch-5 RW & Batch-6 GEO):** `ec_ssm` ranks **#1 overall** (`0.01519 Ah` MAE / `-2.606` NLL / `98.1%` PICP), outperforming `single_regime_gpr_ekf` (`0.02160 Ah`), `persistence_drift` (`0.02213 Ah`), `age_throughput_linear` (`0.04063 Ah`, `+6.205` NLL collapse), and `lagged_tabular_ridge` (`0.14431 Ah`, `+161.5` NLL collapse) at $p_{\text{holm}} \le 0.0076$.
   - **Active Scheduling Pareto (`R5`) & Stress Robustness (`S0..S5`):** Adaptive trigger `ec_ssm_active_trigger` dominates equal-budget uniform and random policies across every savings tier (e.g., `51.9%` check-up reduction at `0.0329` P95 error vs `0.0360` uniform / `0.0404` random; `88.9%` reduction at `0.0900` vs `0.1072` uniform / `0.2160` random) and stays bounded (`0.0112..0.0149 Ah`) under $+5\%$ current bias, $V$ spikes, 40% op bursts, $-0.15\,\mathrm{Ah}$ prior error, and $+1.5\,\mathrm{C}$ shifts.
   - **Ablations & Negative Controls:** `A7_neural_residual` (`0.01637 Ah`) underperforms compact pure `EC-SSM` (`0.01237 Ah`), while `N1_op_covariate_shuffle` (`0.02051 Ah`), `N2_cross_cell_label_shuffle` (`0.05738 Ah`), `N3_chronological_reversal` (`0.02170 Ah`), and `N4_missing_bridge_b6` (`rate_bridge_identifiable=False`) all fail cleanly as hypothesized.

---

## 2. Explicit Scope Boundaries & Unresolved Risks (No Overclaiming)

1. **Zero-Shot Open-Loop Limitation (`Regime A`):** Without ANY held-out cell diagnostic anchor (`allow_diagnostic_updates=False`), `EC-SSM` open-loop state evolution suffers cumulative drift bias (`0.362 Ah` in R1, `0.868 Ah` in R2) and MUST be positioned as an online causal filtering framework requiring at least an initial/intermittent check-up (`Regime B`) rather than a pure anchorless zero-shot regressor.
2. **Sparse Tree/Linear Point MAE vs NLL Trade-Off:** Under dense checks (`thin=1`), `lagged_tabular_hgb` (`0.00569 Ah`) and `local_ref_rf` (`0.00741 Ah`) outperform `ec_ssm` (`0.01115 Ah`) in point MAE when protocols remain in-distribution, while breaking down under unseen protocols (`R2`) and extreme sparsity NLL (`thin=4`).
3. **External Multi-Lab Data Gaps:** Full 4-lab (`XJTU + MIT + NASA RW + Oxford`) claims remain strictly **BLOCKED** locally until canonical `MIT archive.zip` (`~8.37 GB`), `NASA RW`, and `Oxford OBDD1` archives are acquired (`R3` verified on XJTU B1–B3 only; `R4` verified on XJTU $\leftrightarrow$ CALCE normalized SOH where `CALCE->XJTU` Regime B reaches `1.17% SOH MAE`).
