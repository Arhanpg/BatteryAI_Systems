# Phase 4 — partial telemetry and safety decision layer

Phase 4 starts from the frozen Phase 3 mixed-source LSTM. It evaluates a
conservative partial-telemetry proxy, fine-tunes an augmentation-trained LSTM,
calculates an OOD score, and writes uncertainty-aware action and fault-signature
outputs. It does not claim safety certification or component-level diagnosis.

From `D:\Battery datasett\EV_ACCELERATOR_PROJECT`:

```powershell
$py = 'D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'
& $py -B .\run_phase4.py --dry-run
& $py -B .\run_phase4.py --epochs 20 --batch-size 128
```

If the RTX 3050 reports an out-of-memory error, lower only `--batch-size` to 64.
Outputs are written to `outputs/phase4/`.
