# Exact research execution order

Run each block from the project root in a persistent PowerShell terminal. Do not run two GPU training blocks simultaneously.

```powershell
cd 'D:\Battery datasett\EV_ACCELERATOR_PROJECT'
$py = 'D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'
& $py -m pip install -r .\requirements-phase3.txt
& $py -m pip install -r .\requirements-phase5.txt
```

## 0. Mandatory repository and data gate

```powershell
& $py -B .\research\audit_repository.py --data-root 'D:\Battery datasett'
& $py -B .\research\audit_dataset.py
& $py -B .\research\audit_raw_sources.py
& $py -B .\research\validate_dataset.py
& $py -B .\research\build_experiment_registry.py
& $py -B .\research\verify_research.py
```

Proceed only when `outputs\research\data_integrity\validation_gate.json` is `CONDITIONAL_PASS` or `PASS`. A conditional pass means documented scientific review conditions remain; do not silently discard them.

## 1. Label audit (CPU, a few minutes)

```powershell
& $py -B .\research\audit_labels.py
```

Read `outputs\research\label_audit\label_audit.json`. The current audit already establishes that CALCE must be treated as a label-harmonisation sensitivity question.

## 2. Primary cross-source study (GPU; long)

This is the preregistered 60-run grid: 3 held-out sources × zero/few-shot × LSTM/GRU × 5 seeds. It selects checkpoints on validation RMSE and writes 1,000-repeat cell-bootstrap CIs.

```powershell
& $py -B .\research\run_phase3_multiseed.py --resume --epochs 50 --batch-size 128 --bootstrap-repeats 1000
& $py -B .\research\summarize_phase3_research.py --required-seeds 5
```

## 3. Exact-split feature baselines (CPU; moderate)

```powershell
foreach ($source in 'CALCE','MIT','XJTU') {
  & $py -B .\research\run_feature_baselines.py --holdout-source $source --bootstrap-repeats 1000
}
```

## 4. Controlled sensitivity studies (GPU; long)

This repeats only zero-shot LSTM for two questions: source leakage through availability masks and CALCE label definition. It is deliberately separate from the primary table.

```powershell
& $py -B .\research\run_sensitivity.py --epochs 50 --batch-size 128 --bootstrap-repeats 1000
& $py -B .\research\summarize_phase3_research.py --required-seeds 5
```

## 5. Validation-selected all-source foundation + corrected partial-cycle study (GPU; long)

```powershell
& $py -B .\research\run_foundation_multiseed.py --epochs 50 --batch-size 128 --bootstrap-repeats 1000
& $py -B .\research\select_foundation.py
```

```powershell
# Automatically reads outputs\research\foundation_selection.json.
& $py -B .\research\run_phase4_multiseed.py --resume --epochs 20 --batch-size 128 --bootstrap-repeats 1000
& $py -B .\research\select_phase4.py
```

Phase 4 is a voltage-only partial-cycle surrogate, not a generic partial-telemetry or OEM claim. Its OOD metric is public held-out-source screening only.

## 6. Systems benchmark (after model choice is frozen)

Choose the Phase 4 seed using its **validation** history, not its test output. Set the corresponding path, then run:

```powershell
$foundation = (Get-Content .\outputs\research\foundation_selection.json -Raw | ConvertFrom-Json).selected.checkpoint
$partial = (Get-Content .\outputs\research\phase4_selection.json -Raw | ConvertFrom-Json).selected.checkpoint
& $py -B .\run_phase5.py --foundation $foundation --partial-robust $partial --seed 11 --online-iterations 250 --fleet-iterations 100 --eval-batch-size 256
```

The final comparison is `outputs\phase5_research\seed11\comparison.csv`. Treat unstructured pruning as a negative result; do not claim NPU/MCU, power, structured pruning, or GPU INT8 without measuring those exact targets.

## 7. Pre-paper checks

```powershell
& $py -B .\research\summarize_phase3_research.py --required-seeds 5
Get-Content .\outputs\research\phase3_summary\README.md
Get-Content .\outputs\research\foundation_selection.json
```

Do not write the final paper until every primary condition has five seeds and the summary files say so.

If the laptop turns off, run the same command again. `--resume` checks for a
matching metrics/config/checkpoint/prediction set and skips complete runs; it
does not silently treat a half-written output directory as complete.

## 8. Publication tables and decision report

```powershell
& $py -B .\research\build_publication_tables.py
& $py -B .\research\generate_decision_report.py
```

Tables are written to `outputs\research\publication\final\`. Any unmeasured study is labeled `NOT_MEASURED`; it must not be represented as an achieved result.

## 9. Commit and push after successful runs

```powershell
git status
git add -A
git commit -m "Add research-grade evaluation protocol and final experiment results"
git lfs install
git lfs push origin main
git push origin main
git status -sb
```

The final status must not show `ahead`. If Git LFS stalls again, retry `git lfs push origin main` from a stable unrestricted network; it resumes already uploaded objects.
