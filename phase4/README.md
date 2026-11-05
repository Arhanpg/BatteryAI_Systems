# Phase 4 — partial telemetry and safety decision layer

Phase 4 starts from a frozen Phase 3 mixed-source LSTM. It evaluates a
**voltage-only partial-cycle surrogate**: voltage-derived features are
recomputed from every observed curve prefix, while current/time/full-cycle
features are masked because their raw traces are unavailable. It additionally
reports public held-out-source OOD AUROC/TPR/FPR, uncertainty-aware actions, and
fault-signature outputs. It does not claim OEM partial-charge validation, safety
certification, or component-level diagnosis.

From `D:\Battery datasett\EV_ACCELERATOR_PROJECT`:

```powershell
$py = 'D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'
& $py -B .\run_phase4.py --dry-run
& $py -B .\run_phase4.py --epochs 20 --batch-size 128 --seed 11
```

If the RTX 3050 reports an out-of-memory error, lower only `--batch-size` to 64.
Outputs are seed-separated under `outputs/phase4_research/`. Run all five fixed
seeds before quoting a paper result.
