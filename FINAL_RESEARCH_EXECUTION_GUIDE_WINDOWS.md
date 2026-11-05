# Final research execution guide — Windows / RTX 3050

Run PowerShell from the repository root. The launcher derives project paths and logs each stage under `logs/`.

```powershell
cd 'D:\Battery datasett\EV_ACCELERATOR_PROJECT'
Set-ExecutionPolicy -Scope Process Bypass
```

## 1. Audit and data gate

```powershell
.\scripts\run_final_research.ps1 -DataRoot 'D:\Battery datasett' -AuditOnly
```

Proceed only if `outputs\research\data_integrity\validation_gate.json` says `CONDITIONAL_PASS` or `PASS`. `CONDITIONAL_PASS` means documented scientific review flags remain; it is not a clean-slate production claim.

## 2. Complete/reproduce primary benchmark

```powershell
.\scripts\run_final_research.ps1 -DataRoot 'D:\Battery datasett' -RunBenchmark -Resume -Epochs 50 -BatchSize 128 -BootstrapRepeats 1000
```

Never run another GPU training process concurrently. If 4 GB VRAM produces OOM, rerun with `-BatchSize 64`; this is a distinct recorded configuration.

## 3. Reliability study

```powershell
.\scripts\run_final_research.ps1 -DataRoot 'D:\Battery datasett' -RunReliability -Resume -BatchSize 128 -BootstrapRepeats 1000
```

## 4. Deployment benchmark

```powershell
.\scripts\run_final_research.ps1 -DataRoot 'D:\Battery datasett' -RunDeployment
```

This is laptop CPU/GPU deployment evidence. It is not an MCU, NPU, energy, or vehicle BMS measurement.

## 5. Verify data availability after a clone

```powershell
git lfs install
git lfs pull
git lfs ls-files --size
Get-Item .\outputs\phase1\model_ready_all_sources.csv
```

A tiny LFS pointer is not a valid dataset. Use `research\audit_repository.py` to verify local availability before running any experiment.
