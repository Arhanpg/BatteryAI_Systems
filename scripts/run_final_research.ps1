[CmdletBinding()]
param(
    [switch]$AuditOnly,
    [switch]$DataValidationOnly,
    [switch]$RunBenchmark,
    [switch]$RunReliability,
    [switch]$RunDeployment,
    [switch]$RunNewValidation,
    [switch]$Resume,
    [string]$DataRoot = (Split-Path -Parent $PSScriptRoot),
    [int]$Epochs = 50,
    [int]$BatchSize = 128,
    [int]$BootstrapRepeats = 1000
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $DataRoot 'EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'
if (!(Test-Path $Python)) { throw "Python environment not found: $Python. Pass -DataRoot 'D:\Battery datasett'." }
$LogDir = Join-Path $ProjectRoot 'logs'; New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location $ProjectRoot

function Invoke-ResearchStep([string]$Name, [scriptblock]$Action) {
    $log = Join-Path $LogDir ("{0}_{1}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'), $Name)
    Write-Host "[$(Get-Date -Format s)] Starting $Name; log: $log"
    & $Action *>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "$Name failed. See $log" }
    Write-Host "[$(Get-Date -Format s)] Completed $Name"
}

if ($AuditOnly -or $DataValidationOnly -or (!$RunBenchmark -and !$RunReliability -and !$RunDeployment)) {
    Invoke-ResearchStep 'repository_audit' { & $Python -u -B .\research\audit_repository.py --data-root $DataRoot }
    Invoke-ResearchStep 'dataset_audit' { & $Python -u -B .\research\audit_dataset.py }
    Invoke-ResearchStep 'dataset_gate' { & $Python -u -B .\research\validate_dataset.py }
    Invoke-ResearchStep 'experiment_registry' { & $Python -u -B .\research\build_experiment_registry.py }
    if ($AuditOnly -or $DataValidationOnly) { exit 0 }
}

if ($RunBenchmark) {
    $resumeFlag = if ($Resume) { '--resume' } else { '--no-resume' }
    Invoke-ResearchStep 'phase3_primary' { & $Python -u -B .\research\run_phase3_multiseed.py $resumeFlag --epochs $Epochs --batch-size $BatchSize --bootstrap-repeats $BootstrapRepeats }
    Invoke-ResearchStep 'phase3_summary' { & $Python -u -B .\research\summarize_phase3_research.py --required-seeds 5 }
    foreach ($source in 'CALCE','MIT','XJTU') { Invoke-ResearchStep "baseline_$source" { & $Python -u -B .\research\run_feature_baselines.py --holdout-source $source --bootstrap-repeats $BootstrapRepeats } }
}

if ($RunReliability) {
    Invoke-ResearchStep 'phase4_reliability' { & $Python -u -B .\research\run_phase4_multiseed.py --resume --epochs 20 --batch-size $BatchSize --bootstrap-repeats $BootstrapRepeats }
    Invoke-ResearchStep 'phase4_selection' { & $Python -u -B .\research\select_phase4.py }
}

if ($RunDeployment) {
    $foundation = (Get-Content .\outputs\research\foundation_selection.json -Raw | ConvertFrom-Json).selected.checkpoint
    $partial = (Get-Content .\outputs\research\phase4_selection.json -Raw | ConvertFrom-Json).selected.checkpoint
    Invoke-ResearchStep 'phase5_deployment' { & $Python -u -B .\run_phase5.py --foundation $foundation --partial-robust $partial --seed 11 --eval-batch-size 256 }
}

if ($RunNewValidation) {
    $foundation = (Get-Content .\outputs\research\foundation_selection.json -Raw | ConvertFrom-Json).selected.checkpoint
    Invoke-ResearchStep 'final_data_audit' { & $Python -u -B .\research\data_quality\finalize_data_audit.py }
    Invoke-ResearchStep 'provenance_audit' { & $Python -u -B .\research\verify_run_provenance.py }
    Invoke-ResearchStep 'lodo_partial_telemetry' { & $Python -u -B .\research\run_lodo_partial_telemetry.py --epochs $Epochs --batch-size $BatchSize --bootstrap-repeats $BootstrapRepeats --resume }
    Invoke-ResearchStep 'grouped_conformal' { & $Python -u -B .\research\evaluation\evaluate_grouped_conformal.py --checkpoint $foundation }
    Invoke-ResearchStep 'prediction_partitions' { & $Python -u -B .\research\evaluation\generate_prediction_partitions.py --checkpoint $foundation }
    Invoke-ResearchStep 'selective_prediction' { & $Python -u -B .\research\evaluation\run_selective_prediction.py --validation-predictions .\outputs\research\reliability\prediction_partitions\validation_predictions.csv --test-predictions .\outputs\research\reliability\prediction_partitions\test_predictions.csv }
    Invoke-ResearchStep 'within_source_ood' { & $Python -u -B .\research\evaluation\run_within_source_ood.py }
    Invoke-ResearchStep 'embedded_analysis' { & $Python -u -B .\research\deployment\analyze_embedded_model.py --checkpoint $foundation }
    Invoke-ResearchStep 'export_compatibility' { & $Python -u -B .\research\deployment\export_selected_model.py --checkpoint $foundation }
    Invoke-ResearchStep 'quantization_proxy' { & $Python -u -B .\research\deployment\evaluate_quantization.py --checkpoint $foundation }
    Invoke-ResearchStep 'telemetry_replay' { & $Python -u -B .\research\deployment\run_telemetry_replay.py --checkpoint $foundation }
}

Invoke-ResearchStep 'experiment_registry_final' { & $Python -u -B .\research\build_experiment_registry.py }
