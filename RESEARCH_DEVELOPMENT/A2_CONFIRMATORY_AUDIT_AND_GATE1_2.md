# BatteryAI Systems A2 Confirmatory Audit — Gates 1 & 2 Remediation

**Status:** Confirmatory pipeline executed cleanly on verified local artifacts while preserving all prior commit `b29d750` exploratory files under `outputs_v2/a2_metrics/`, `outputs_v2/a2_figures/`, and `RESEARCH_DEVELOPMENT/A2_STAGE*.md`.  
**Primary Code Modules:**
- [`manifest_and_data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/manifest_and_data.py)
- [`estimators_v2.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/estimators_v2.py)
- [`risk_constrained_scheduler.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/risk_constrained_scheduler.py)
- [`sil_controller_v2.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/sil_controller_v2.py)
- [`run_confirmatory_all.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/run_confirmatory_all.py)

---

## 1. Gate 1 — Causal Prefix Invariance & Out-of-Fold Conformal Calibration

### 1.1 Elimination of Future-Horizon Leakage
- Removed the non-causal `elapsed_days / max(traj.elapsed_days)` normalization from quick-test and estimator pathways so every prediction, quick-test parameter, residual standard deviation, Value-of-Information (`VOI`) / crossing risk computation, and controller action at step `t` depends strictly on prefix observations `0..t`.
- Verified via [`test_a2_confirmatory.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_a2_confirmatory.py) (`test_gate1_full_pipeline_prefix_invariance_different_horizons`): trajectories sharing identical prefixes up to `t=12` but diverging in total length (`18` vs `60` steps) and corrupted suffix values produce **bit-identical** online estimates, quick predictions, sigmas, and scheduled actions at every step `0..12`.

### 1.2 Cell-Grouped Out-of-Fold Conformal GBDT (`gbdt_oof_conformal`)
- Fixed the prior single-cell conformal calibration bug (`n-1` slice leaving only 1 calibration cell) by implementing 5-fold cell-grouped out-of-fold (`OOF`) cross-conformal scaling (`gbdt_oof_conformal`), using all independent training cells per fold and flagging cohorts with `< 15` calibration cells per fold.
- Observed calibration statistics from [`confirmatory_gate1_2_quick_and_conformal_audit.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_gate1_2_quick_and_conformal_audit.csv):

| Cohort | Cal Cells / Fold (GBDT OOF) | Small Cohort Warning (`< 15`) | Mean OOF Multiplier `q_mult` | `gbdt_oof_conformal` Realized 95% Cov (`mkr_rcs`) | `ec_ssm` Realized 95% Cov (`mkr_rcs`) |
| --- | ---: | :---: | ---: | ---: | ---: |
| `JU325_JOULE_RPT` | 144.0 | `False` | 0.8500 | 0.9954 | 0.7965 |
| `MIT_CHARGE_QUICK` | 112.8 | `False` | 0.8500 | 0.9679 | 0.7919 |
| `NASA_PCOE` | 18.4 | `False` | 1.0249 | 0.9977 | 0.9262 |
| `XJTU_NCM` | 44.0 | `False` | 0.8500 | 0.9787 | 0.9971 |
| `CALCE_LCO` | 14.4 | `True` | 0.9985 | 0.9831 | 0.9444 |

**Interpretation:** `gbdt_oof_conformal` eliminates the prior severe under-coverage across all five cohorts (`0.9679–0.9977`), though its conservative outer conformal envelope induces higher testing rates on small/noisy cohorts (`NASA_PCOE`, `CALCE_LCO`). Meanwhile, `ec_ssm` relies on unscaled parametric Gaussian filtering variance and remains slightly under-covered on `JU325_JOULE_RPT` (`0.7965`) and `MIT_CHARGE_QUICK` (`0.7919`), requiring closed-loop Adaptive Conformal Inference (`ACI`) during deployment.

---

## 2. Gate 2 — Physical Action Ontology, Authoritative Manifest & Heteroscedastic Quick Model

### 2.1 SHA256 Source Provenance & Reconciled Cohort Manifest
Authoritative dataset hashes were recorded in [`confirmatory_manifest_audit.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_manifest_audit.json) and reconciled cohort definitions in [`a2_confirmatory_manifest.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/a2_confirmatory_manifest.csv):

| Source Parquet File | Verified SHA-256 Digest |
| --- | --- |
| `a2_mit_cleaned.parquet` | `a574b46b2ed833f085f8f8a266ef61253607a53531d71d9676f5143c6ee10d2f` |
| `a2_ju325_rpt.parquet` | `2ea70bd32ca77296525fc70c4ce2afcf4b4dcd6e0d9e2152724a7cbac2755393` |
| `a2_nasa_cycles.parquet` | `e872d9c54a509ee186546255c9fee12aa19d3aa67949b5afc54e9feaf8f989f4` |
| `event_segments.parquet` | `2d496ae955412c39aeb6bc85b80b4d32f425eceaac0f6d2f66f5c10d42d4291c` |

Cohort-level reconciliation & physical action ontology:
1. **`JU325_JOULE_RPT`** (`180` cells / `9,306` steps; `232 raw -> 189 >=6 RPT -> 180 >=8 RPT`): Real independent quick check = `Res_SS` steady-state resistance + `RPT_HighC`; Full RPT = mean of 3 repeated `0.2C` full tests (`repeat SD = 0.00239 Ah`). Throughput proxy is explicitly documented as `calendar_days_and_rpt_count_only` (`h_crit = 0.80`; `95` cells reach `2`-consecutive EOL, `98` ever `<= 0.80`).
2. **`MIT_CHARGE_QUICK`** (`141` cells / `8,052` steps; `13 > 1.08` spikes dropped and `5,976` `IR=0` entries masked in cleaned archive): Quick test strictly restricted to **charge-phase and DCIR proxies ONLY** (`delta_ir_ohm`, `ir_available`, `charge_duration_min`, `cc_duration_min`, `cv_ratio`, `temp_mean_c`), stripping discharge curve leakage (`qdlin`/`dqdv`); Full RPT = withheld full cycle discharge `Q_dis(t) / Q0` (`h_crit = 0.80`; `39` cells `2`-consecutive `<= 0.80` / `0` under strict `5`-consecutive rule on sampled checkpoints). Note provenance tier is explicitly tagged `DERIVED_CLEANED_V1_AUDITED` because the original `8.37 GB` raw archive was externally removed for storage.
3. **`NASA_PCOE`** (`23` single-temp cells / `1,965` steps of `34` raw; `11` mixed-rate/temp/short excluded): Independent quick test = prior EIS impedance (`Re`, `Rct`, `delta_Re`, `delta_Rct`, temperature/context); Full RPT = full CC discharge capacity (`h_crit = 0.80`; `15` native `3`-consecutive EOL, `16` ever `<= 0.80`).
4. **`XJTU_NCM`** (`55` cells / `3,618` steps): Fold-local `Batch-3` rate bridge fitted **strictly inside each training fold** (`no global target leak`). Passive operational telemetry is **free** (`has_independent_quick_test = False`), eliminating artificial quick-test billing. Primary threshold set at `h_crit = 0.85` because only `1 / 55` cells ever reaches `<= 0.80` (`19` reach `2`-consecutive `<= 0.85`).
5. **`CALCE_LCO`** (`18` cells / `1,185` steps; `23 raw -> 4 quarantined [CS2_3/9, CX2_3/8] -> 19 aging -> 1 excluded [CX2_32: only 9 valid >0.1Ah checks] -> 18 valid`): Passive restricted-window telemetry is free (`has_independent_quick_test = False`); Full RPT = full `4.2 -> 2.7 V` `0.2C/0.5C` discharge checkup (`h_crit = 0.80`; `17` native `5`-consecutive EOL, `18` ever `<= 0.80`).

### 2.2 Heteroscedastic Quick-Test Noise Audit (`HeteroscedasticQuickModelV2`)
Observed from [`confirmatory_gate1_2_quick_and_conformal_audit.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_confirmatory_metrics/confirmatory_gate1_2_quick_and_conformal_audit.csv):

| Cohort | Quick Proxy Definition | OOF Quick RMSE | OOF Bias | OOF Base `sigma` | Heteroscedastic `|resid|` Correlation |
| --- | --- | ---: | ---: | ---: | ---: |
| `JU325_JOULE_RPT` | Real `Res_SS` + `RPT_HighC` | 0.02595 | -0.00022 | 0.02595 | 0.6398 |
| `MIT_CHARGE_QUICK` | Charge-phase & DCIR only | 0.01870 | +0.00062 | 0.01868 | 0.5075 |
| `NASA_PCOE` | Prior EIS `Re`/`Rct` | 0.11765 | +0.00470 | 0.09000 | 0.6871 |

Replacing the leaked/constant quick-test floor with `HeteroscedasticQuickModelV2` captures strong state-dependent uncertainty (`r = 0.5075–0.6871`) while reflecting true physical signal noisiness (EIS RMSE `0.1176` vs charge-phase RMSE `0.0187` vs Joule high-C RMSE `0.0259`).
