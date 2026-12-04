# Phase 18: Deployment, Edge Compression & Benchmark Audit (Phases 5–7 & MCU Analysis)

**Primary Evidence Sources:**
- [`phase5/run.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase5/run.py), [`phase6/bootstrap.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase6/bootstrap.py), [`phase6/app.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase6/app.py), [`phase7/run.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase7/run.py)
- [`research/deployment/analyze_embedded_model.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/deployment/analyze_embedded_model.py), [`evaluate_quantization.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/deployment/evaluate_quantization.py), [`export_selected_model.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/deployment/export_selected_model.py), [`run_telemetry_replay.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/deployment/run_telemetry_replay.py)
- [`outputs/phase5_research/seed11/comparison.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase5_research/seed11/comparison.csv), [`outputs/phase_mcu/final/embedded_resource_analysis.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase_mcu/final/embedded_resource_analysis.json), [`quantization.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase_mcu/final/quantization.json), [`telemetry_replay.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase_mcu/final/telemetry_replay.json), [`outputs/phase7/shadow_pilot_report.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/phase7/shadow_pilot_report.json)

---

## 1. Phase 5 Input Data Defect & Double Scaling (`VERIFIED_DEFECT`, HIGH)

- `phase5/run.py:24,156` defaults `--data` to `phase5/Document from Arhan Ghosarwade.csv` (`296.56 MB`), whose features are already pre-scaled (~z-score scale, 4-decimal rounded `raw_voltage_curve_128`).
- Calling `prepare_mixed(args.data)` fits a **second** `RobustScalerNumpy` and feeds checkpoints trained on unscaled-then-robust-scaled `model_ready_all_sources.parquet`.
- **Direct observed effect:**
  - `foundation_lstm` CPU/GPU FP32 test SOH MAE degrades from **`0.01157`** (Phase 3 on Parquet, `foundation_selection.json`) to **`0.01423`** (`comparison.csv` seed 11; `0.01376` in Phase 5 exploratory seed 42).
  - `partial_robust_lstm` CPU/GPU FP32 test SOH MAE degrades from **`0.01069`** (Phase 4 on Parquet) to **`0.01349`** (`comparison.csv` seed 11).

## 2. Deployment Variant Benchmarks (`comparison.csv`, `quantization.json`, `telemetry_replay.json`)

| Candidate & Variant | Size (KiB) | Parameters | SOH MAE | SOH RMSE | RUL MAE (cyc) | Mean / p50 Latency (ms) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `partial_robust_lstm` GPU FP32 (`cuda`) | `582.7` | `147,655` | `0.01349` | `0.02498` | `60.89` | `1.698` | Host RTX 3050; double-scaled input |
| `partial_robust_lstm` CPU FP32 | `583.0` | `147,655` | `0.01349` | `0.02497` | `60.88` | `1.685` | Host CPU; forward-pass only |
| `partial_robust_lstm` GPU FP16 (`cuda`) | `294.4` (`-49.5%`) | `147,655` | `0.01352` | `0.02499` | `60.89` | `1.434` | Selected in `phase5_research` |
| `partial_robust_lstm` CPU Dynamic INT8 | `188.7` (`-67.6%`) | `147,655` | `0.01525` | `0.02770` | `60.95` | **`4.623`** | **2.74x slower** than CPU FP32! |
| `partial_robust_lstm` CPU FP32 Pruned | `583.0` (`0%`) | `147,655` | `0.01620` | `0.02623` | `98.94` | `2.168` | Only ~5.6% total zeros; LSTM untouched |
| `foundation_lstm` GPU FP16 (`cuda`) | `294.4` | `147,655` | `0.01420` | `0.02512` | `59.55` | `1.233` | Selected in exploratory (`0.01376` MAE, `0.86 ms`) |
| `foundation_lstm` CPU Dynamic INT8 | `188.7` | `147,655` | `0.01608` | `0.02818` | `60.22` | **`5.735`** | **3.20x slower** than CPU FP32! |
| `phase_mcu/final` Parquet FP32 vs DynINT8 | `582.8` vs `188.4` | `147,655` | `0.01289` vs `0.01411` | `0.02505` vs `0.02679` | — | `1.010` vs **`4.319`** (`p50`) | On Parquet (`quantization.json`); `4.28x` slower |
| `phase_mcu/final` Replay (`2,000` seq) | — | — | — | — | — | `1.271` mean (`1.232` p50) | Single-sample CPU sequence replay only |

## 3. MCU / Embedded Claims & Analytical Accounting Bugs

1. **Analytical MACs Undercount Bug (`research/deployment/analyze_embedded_model.py:11` — `VERIFIED_DEFECT`, HIGH):**
   - Computes `conv = (32*5*128) + (64*32*5*64)` = `675,840`, omitting the **`lookback=32` multiplier** on `CurveCycleEncoder` (`CurveCycleEncoder.forward` processes `(batch * 32, 1, 128)`), as well as only counting single-step curve FC instead of `32 * 4,096`.
   - Verified directly against `foundation_lstm_selected.pt` in [`deep_checks_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/deep_checks_summary.json) (`n_feat_ckpt = 40`, `param_count = 147,655`): actual inference MACs are **`25,588,512`** vs reported **`4,510,496`** (**`5.6731x`** higher — `82.37%` of true compute omitted!).
2. **ONNX Export & Verification Gaps (`VERIFIED_DEFECT`, MEDIUM):**
   - `phase_mcu/final/export_compatibility.json` records `onnx_export: "SUCCESS"` for `phase_mcu/final/selected_lstm.onnx` (with `.onnx.data` external weights); inspecting `selected_lstm.onnx` directly shows `features: [1, 32, 40]`, `curves: [1, 32, 128]`, and ONNX **opset `18`** (even though `export_selected_model.py:12` passes `opset_version=17`), **with zero `onnxruntime` numerical parity verification** recorded against PyTorch FP32.
   - `static_int8` was **NOT_ATTEMPTED** (`quantization.json:30`), leaving CMSIS-NN / TFLite Micro / MCU static integer deployability untested (`NOT_TESTED`).
3. **Host-Only Benchmarks (`VERIFIED_FACT`):** All latencies (`0.86–5.74 ms`) were measured on a Windows laptop (CPU + RTX 3050) for **model forward pass only** (excluding feature extraction, resampling, `RobustScalerNumpy`, MC dropout 20x cost — which multiplies online latency by ~20x if uncertainty is required!).

## 4. Phase 6 Service & Phase 7 Shadow Pilot Readiness Audit

1. **FastAPI Service (`phase6/app.py`, `battery_intelligence.db`):**
   - SQLite tables `telemetry_events` and `predictions` currently hold **0 rows** (`runtime tested = False` beyond schema/bootstrap).
   - `model_registry.json` points to **stale exploratory checkpoints** (`outputs/phase3/foundation_mixed_lstm/...`, `outputs/phase4/partial_robust_lstm.pt`), not `phase3_research`/`phase4_research`.
   - Incomplete-telemetry inference sets all 30 `CURVE_DEPENDENT` features to `0.0` instead of calling `voltage_prefix_features()` (inconsistent with Phase 4 training).
2. **Phase 7 Shadow Pilot (`outputs/phase7/shadow_pilot_report.json`):**
   - Uses exploratory Phase 4/5 outputs (`21,017` test sequences across `32` lab cells — zero real OEM/fleet telemetry!).
   - Action breakdown: `HEALTHY__CONTINUE_MONITORING`: `17,273` (`82.2%`), `MANUAL_REVIEW__UNCERTAINTY_HIGH`: `3,290` (`15.7%`), `MONITOR_DEGRADATION`: `307` (`1.5%`), `ABSTAIN__CALIBRATION_REQUIRED`: `147` (`0.7%`).
   - `pilot_data_contract.json` defines pack-level CAN fields (`pack_nominal_kwh`, `odometer_km`, `soc_pct`) with **no adapter** bridging pack-level CAN to Phase 1's 40 cycle-level features + 128-point curve.
