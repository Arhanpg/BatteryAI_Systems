# Phase 2 - controlled battery-health model suite

Phase 2 trains four progressively stronger models from the Phase 1 model-ready
dataset. It is intentionally an experiment suite, not a single LSTM script.

## Data and leakage contract

- Input: `../outputs/phase1/model_ready_all_sources.parquet`.
- Each temporal sample contains **only earlier cycles**; the target is the next cycle.
- Imputation, robust scaling, feature selection, PCA, and regime thresholds are fitted
  on training cells only.
- A cell appears in exactly one split. `leave-one-source-out` experiments never train
  on the held-out source.
- RUL loss/metrics use only rows where EOL was observed; missing RUL is never imputed.
- Current Phase 1 contains a 128-point raw *voltage* curve. The hierarchical models
  combine that curve with engineered current/temperature/resistance features. They
  do not claim an unavailable aligned raw V/I/T tensor.

## Models

1. `ridge` - engineered-feature Ridge regression.
2. `pcr` - PCA fitted on training features + Ridge head. The baseline implementation uses NumPy so it remains runnable even when a Windows policy blocks compiled scientific extensions.
3. `gru` - 32-cycle feature-history GRU for SOH.
4. `hierarchical` - CNN voltage-curve encoder + contextual features + GRU, with SOH
   and masked RUL heads.
5. `domain_mtl` - headline model: hierarchical encoder, gradient-reversal domain
   alignment, SOH/RUL heteroscedastic heads, degradation-regime head, and MC-dropout
   uncertainty estimates.

## Install

```powershell
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe -m pip install -r requirements-phase2.txt
```

## Smoke check (no training)

```powershell
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe run_phase2.py --model ridge --dry-run
```

## Mixed-source benchmark

```powershell
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe run_phase2.py --model all --experiment mixed --epochs 35 --batch-size 128
```

## Strict cross-source generalization

Run each held-out domain separately. These are the decisive research experiments.

```powershell
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe run_phase2.py --model domain_mtl --experiment leave-one-source-out --holdout-source XJTU --epochs 50
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe run_phase2.py --model domain_mtl --experiment leave-one-source-out --holdout-source MIT --epochs 50
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe run_phase2.py --model domain_mtl --experiment leave-one-source-out --holdout-source CALCE --epochs 50
```

Results are written to `../outputs/phase2/<experiment>/<model>/` with configuration,
training history, predictions, metrics, and checkpoints. The runner selects CUDA when
PyTorch can access it; otherwise it uses CPU and records that fact in `config.json`.

## Interpretation rule

Do not choose a winner from the mixed-source score alone. Compare mixed-source,
leave-one-source-out, RUL-masked metrics, prediction-interval coverage, interval width,
and runtime before deciding which model advances to Phase 5 compression.
