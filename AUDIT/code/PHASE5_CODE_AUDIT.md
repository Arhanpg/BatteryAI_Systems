# Code Audit: Phase 5 (`phase5/run.py`, `run_phase5.py`)

## 1. `phase5/run.py` (236 lines) & `run_phase5.py` (4 lines)
- **Purpose:** Benchmarks frozen `foundation_lstm` and `partial_robust_lstm` checkpoints across CPU FP32, CPU dynamic INT8, 30% unstructured L1 magnitude pruning, GPU FP32, GPU FP16, and ONNX export (opset 18).
- **CRITICAL DEFECT (`VERIFIED_DEFECT`, HIGH) — Input Data Bug (`L24, L156`):**
  - Line 24 sets `PHASE5_CSV = ROOT / "phase5" / "Document from Arhan Ghosarwade.csv"` (296.56 MB).
  - Line 156 sets `--data` default to `PHASE5_CSV if PHASE5_CSV.exists() else DATA`.
  - As verified in Phase 0, `Document from Arhan Ghosarwade.csv` has **pre-scaled and ~4-decimal-rounded features** (`voltage_mean = -0.5356` vs `3.1687` in Phase 1 `model_ready_all_sources.parquet`; `discharge_capacity_ah = 5.5859` vs `3.2826`) and **4-decimal-rounded `raw_voltage_curve_128`**!
  - `phase5/run.py:163` calls `prepare_mixed(args.data)`, which fits a **second** `RobustScalerNumpy` on the already-scaled CSV, and evaluates Phase 3/4 checkpoints (which were trained on unscaled-then-train-scaled Phase 1 Parquet)!
  - **Impact:** In `outputs/phase5_research/seed11/comparison.csv`, double-scaling degrades `foundation_lstm` FP32/FP16 test SOH MAE from `0.01157` (`Phase 3` on Parquet) to **`0.01423` / `0.01420`** (`1.42%`; exploratory Phase 5 seed 42 reported `0.01376` / `1.38%`), and `partial_robust_lstm` from `0.01069` (`Phase 4` on Parquet) to **`0.01349` / `0.01352`**! (Exact quantitative breakdown in Phase 18.)
- **Other Findings:**
  1. `benchmark()` (L47–61): Properly uses `torch.inference_mode()`, warmup (`warmup=25`), and `torch.cuda.synchronize(dev)` before/after timing on CUDA. Measures **model forward pass only** (`model(x, curve)` on pre-materialized tensors in RAM/VRAM), excluding DataLoader, CSV parsing, imputation, and scaling!
  2. `state_bytes()` (L43–44): Measures `torch.save(model.state_dict(), BytesIO)` in bytes (includes Python pickle/zip archive metadata, not raw parameter footprint).
  3. `dynamic_int8()` (L97–101): Uses `fbgemm` backend on CPU for `{nn.LSTM, nn.Linear}` (`Conv1d` remains FP32).
  4. `prune_copy()` (L104–112): Applies `l1_unstructured` (`amount=0.30`) only to `nn.Conv1d` and `nn.Linear`, leaving the `nn.LSTM` (the vast majority of the 147,655 parameters!) completely unpruned — resulting in ~5.6% overall zero fraction.
  5. `export_onnx()` (L122–130): Exports `InferenceWrapper` with `opset_version=18` and dynamic batch axis, producing external `.onnx.data` sidecars (~539 KB) because PyTorch's dynamo/opset-18 exporter externalizes weights by default. Does **not** verify exported ONNX numerical parity via `onnxruntime`!
  6. `PHASE3` / `PHASE4` defaults (L22–23): Point to exploratory `outputs/phase3/foundation_mixed_lstm` and `outputs/phase4/`, though `run_final_research.ps1` overrides them via `--foundation` and `--partial-robust`.
