# Phase 3 - cross-domain adaptation

Phase 3 addresses the Phase 2 finding that lab-source performance does not transfer
reliably to an unseen battery programme. It provides a direct **LSTM vs GRU**
comparison, train-only RUL log normalization, DANN-style source alignment,
heteroscedastic uncertainty, conformal interval calibration, and a cell-disjoint
few-shot adaptation simulation.

`zero_shot` is the honest no-target-label test. `few_shot` is a separate simulation
of a customer pilot: 20% of held-out-source cells provide labelled adaptation data;
the remaining held-out cells are never used for fitting or evaluation selection.
It is not a claim that an OEM can deploy with no telemetry labels.

The runner uses CUDA automatically when `torch.cuda.is_available()` is true.

## Preflight

Run from `D:\Battery datasett\EV_ACCELERATOR_PROJECT`:

```powershell
$py = 'D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'
& $py -B -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The final value must be `True` before expecting RTX 3050 acceleration. The
currently installed `+cpu` PyTorch build is valid for functional checks but
cannot access the GPU.

## Required experiments

Run LSTM and GRU with no held-out-source labels first (zero-shot), then repeat
the same runs with the cell-disjoint 20% few-shot calibration simulation:

```powershell
& $py -B .\run_phase3.py --model lstm --holdout-source XJTU --mode zero_shot --epochs 50 --batch-size 128
& $py -B .\run_phase3.py --model gru  --holdout-source XJTU --mode zero_shot --epochs 50 --batch-size 128
& $py -B .\run_phase3.py --model lstm --holdout-source XJTU --mode few_shot  --epochs 50 --adapt-epochs 12 --batch-size 128
& $py -B .\run_phase3.py --model gru  --holdout-source XJTU --mode few_shot  --epochs 50 --adapt-epochs 12 --batch-size 128
```

Repeat the four commands after changing `XJTU` to `MIT` and `CALCE`. Every run
writes `config.json`, `base_best.pt`, `final.pt`, `history.csv`,
`metrics.json`, and `test_predictions.csv` to `outputs/phase3/`.

## Interpretation

Few-shot is a customer-pilot simulation, not a claim of universal performance.
Only its adaptation-cell labels are used for fine tuning; its test cells remain
strictly unseen. Select a deployment candidate only if it improves or matches
zero-shot SOH while also substantially improving calibrated interval coverage.

## Phase 3.5 — all-source LSTM foundation checkpoint

After the LODO experiments, build the mixed-source LSTM checkpoint:

```powershell
& $py -B .\run_phase3_foundation.py --dry-run
& $py -B .\run_phase3_foundation.py --epochs 50 --batch-size 128
```

It trains on Phase 1 `train` cells from CALCE, MIT and XJTU, validates on their
cell-disjoint validation cells, and reports once on untouched test cells. It
uses 40 inference-time physical features plus the 128-point voltage curve, not
labels, IDs, or every CSV column. Outputs are in
`outputs/phase3/foundation_mixed_lstm/`.
