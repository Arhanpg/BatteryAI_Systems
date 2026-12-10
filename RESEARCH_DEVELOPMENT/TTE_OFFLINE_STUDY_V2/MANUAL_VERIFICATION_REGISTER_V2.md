# Manual Inspection & Verification Register — Version 2 Strengthening Programme

**Branch:** `research/tte-v2-regime-aware` (branched from permanent v1 freeze `v1-tte-offline-baseline` at `bcd98c8`)  
**Verification Scope:** Direct in-session code inspection, visual inspection of all five V2 figures, row-level CSV/parquet validation across Stages 0–6, line-ending byte verification (`CRLF` vs `LF`), and manual external dataset audits (`Zenodo 20132842`, `TUMFTM/electric-vehicle-uds-dataset`, `HoraceLiu1010` 300-EV repo).  
**Method Scope Disclaimer:** All checks below document direct human-verified digital software, numerical output, visual plot, and public dataset inspection — **not** physical battery cycler, hardware-in-the-loop (HIL), or automotive ECU hardware qualification.

---

## 1. Visual & Quantitative Figure Inspection Log

| Figure File | Visual Inspection Check Performed | Key Findings Confirmed Visually & Numerically |
|---|---|---|
| [`FIG_1_SYSTEM_ARCHITECTURE_V2.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_6_manuscript/FIG_1_SYSTEM_ARCHITECTURE_V2.png) | Inspected rendered `300 dpi` image via `read_file` twice; refined box padding (`pad=0.006`) and arrow anchor coordinates so router arrows between Box 3, Branches A–C, and Box 5 terminate cleanly outside borders with zero clipping or text overlap | Confirms causal prefix boundary, zero-leakage inner-validation zone, zero dataset-ID rule routing, and EV dwell / supervisory SIL feedback loop |
| [`STAGE_2_V2_MATRIX_AND_PARETO.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_2_matrix/STAGE_2_V2_MATRIX_AND_PARETO.png) | Inspected cost comparison bars (`Val-Static`, `MK-RCS v1`, `MK-RCS v2`) and unpooled cohort Effort-vs-FS Pareto frontiers (`EC-SSM`) | Confirms `MIT ec_ssm` reduction (`0.1427 -> 0.0519` at `0.09%` FS, `17.89 h` on Pareto frontier), `JU325` preservation (`0.1513` vs `0.1528`), and `CALCE` high effort (`99.75 h`) on small $N=18$ cohort |
| [`STAGE_3_ABLATIONS_AND_ROBUSTNESS.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_3_robustness/STAGE_3_ABLATIONS_AND_ROBUSTNESS.png) | Inspected A–H ablation delta panel, shift-holdout panel, degradation curve panel, and 13-cost-scenario heatmap | Visually confirms `NASA 24°C` OOD drop (`1.743 -> 0.278` cost), `MIT` noise/delay resilience, and the real `quick_unavailable_0pct` fallback spike (`0.170 -> 0.563` on `JU325`) |
| [`STAGE_4_EV_OPERATIONAL_ECONOMICS.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_4_ev_ops/STAGE_4_EV_OPERATIONAL_ECONOMICS.png) | Inspected empirical `TUMFTM` dwell fit bars, high-utilization `Scenario C` total operational cost comparison, and break-even downtime curves | Confirms `3 min / 15 min` checks fit `63.8%–85.2%` of empirical parking stops vs `40.6%` mean for `3.5 h` full RPT; cross-checked every table cell against `EV_OPERATIONAL_SCENARIO_RESULTS.csv` (reconciling earlier summary table typos on `JU325/MIT/NASA` unavail hours) |
| [`STAGE_5_MULTIPACK_AND_SIL.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_5_multipack_sil/STAGE_5_MULTIPACK_AND_SIL.png) | Inspected 6-Pack Lab (`0.85`) and 15-Pack Field (`0.90`) LOPO comparison panels + host-CPU SIL latency percentiles; reconciled `0.8769` `EC-SSM Fixed-T` value against `MULTI_PACK_LOPO_SUMMARY.csv` | Confirms `6-Pack kalman_drift` `#1` win (`0.0716`, `0.00%` FS), `15-Pack ec_ssm` `#1` win (`0.3024`, `0.00%` FS), and `P99 = 17.12–19.09 ms <= 50 ms` supervisory SLA |

---

## 2. Code, Data & Defect Resolution Audits Executed In-Session

1. **Passive `EC-SSM` vs `Kalman Drift` Mathematical Equivalence & Active Divergence (Stage 0):**
   - Verified across all **417 v1 cells** (`max |diff MAE| = 3.33e-16`), exact matching open-loop step trajectories (`passive_trace_max_mean_diff = 1.94e-16`), independent covariance propagation (`125/417` differ in `coverage_95`, median `|diff W95| = 0.0788`), and closed-loop divergence under active diagnostics (`NASA:B0056` step mean divergence up to `0.2576`).
   - Verified shadowed `LinearKalmanDriftV2.fit()` duplicate definition removed cleanly in [`estimators_v2.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/estimators_v2.py) with `< 1e-15` exact preservation across all `8,340` preserved v1 rows in Stage 2.
2. **Zero Dataset-ID Hardcoding & Bimodal Temperature OOD Bug Catch (Stage 1):**
   - Verified via AST & source-string scan in [`test_tte_v2_stage1_scheduler.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage1_scheduler.py) that `regime_scheduler.py` contains zero dataset identifiers (`JU325`, `MIT`, `NASA`, `XJTU`, `CALCE`, `ZENODO`, `CORA`).
   - Manually caught a quantile-interpolation pitfall during NASA `4°C + 43°C -> 24°C` development (`[q10, q90]` interpolated `23.5°C` as in-distribution despite zero `24°C` training samples); replaced with empirical `1°C` histogram bin support (`pop_bins`), cleanly eliminating the `13.7%` FS holdout failure (`1.743 -> 0.278` cost, `0.4%` FS).
3. **External Multi-Pack Audit (`DOI: 10.5281/zenodo.20132842`, 22 -> 21 Packs):**
   - Inspected all `22` streamed pack archives (`ZENODO_20132842_22PACK_AUDIT.csv`): **explicitly excluded `FIELD:Pack_13`** (`retained=False`) after verifying initial capacity rows `0..4` in `pack_capacity_#13.csv` are `NaN`, blocking causal `t=0` reference normalization.
   - Verified quarantine of `22–55` corrupted `<=0.15 SOH` zero rows per field pack prior to causal thinning (`45` decision epochs/pack), while retaining separate thresholds (`0.85` Lab vs `0.90` Field) and documenting that Field `Pack_Capacity` reflects weakest-cell-limited grid records rather than controlled cycler RPTs.
4. **Honest Non-Wins & Stress Boundary Documentation:**
   - Recorded `quick_unavailable_0pct` fallback boundary (`JU325: 0.170 -> 0.563, 3.91% FS`), `MIT 2018-02-20 ec_ssm` shift (`0.511` vs `UNC 0.175`), `JU325 matern_gpr` Holm loss (`+0.0315` vs `Val-Static`, `p=0.0079`), `XJTU kalman/gbdt` slight non-significant lag vs `v1`, and MIT Layer A `.mat` local disk absence (`2.42 GiB` free vs `10.12 GiB` HTTP-200 remote archive).
5. **Cross-OS SHA-256 & Line-Ending Parity Fix (Stage 0 + Stage 6):**
   - Enforced `.gitattributes` `eol=lf` and explicit `newline="\n"` across both `FROZEN_PUBLICATION_MANIFEST.json` (`90` files) and `FROZEN_V2_PUBLICATION_MANIFEST.json`, verified via unit assertions checking zero `\r\n` bytes in all tracked text/CSV/JSON/MD/PY/TEX files.
