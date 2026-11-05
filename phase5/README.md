# Phase 5 — accelerator-aware deployment benchmark

Run from `D:\Battery datasett\EV_ACCELERATOR_PROJECT`:

```powershell
$py = 'D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'
& $py -B -m pip install -r .\requirements-phase5.txt
& $py -B .\run_phase5.py --dry-run
& $py -B .\run_phase5.py --foundation .\outputs\phase3\foundation_mixed_lstm\foundation_lstm_selected.pt --partial-robust .\outputs\phase4_research\seed11\partial_robust_lstm.pt --online-iterations 250 --fleet-iterations 100 --eval-batch-size 256 --seed 11
```

The final command uses `Document from Arhan Ghosarwade.csv` as its default
evaluation source. It benchmarks both LSTM checkpoints on CPU FP32, CPU dynamic
INT8, GPU FP32, GPU FP16, and a 30% magnitude-pruned ablation. Every variant is
evaluated over the complete untouched Phase 1 test sequence set. The main result
is `outputs/phase5_research/seed11/comparison.csv`, which compares SOH/RUL accuracy, model size,
latency, throughput, and size reduction side by side. ONNX export runs when
`onnx` and `onnxscript` are installed. This laptop benchmark is not a claim of
MCU/NPU performance, power use, or TensorRT INT8 performance. Unstructured
pruning is intentionally reported as a negative sparsity result: it does not
shrink a dense serialized model or guarantee dense-kernel acceleration. No
structured-pruning claim is made without an architecture-recompiled and
retrained model measured on a target runtime.
