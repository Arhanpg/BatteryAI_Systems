[CmdletBinding()]
param(
    [switch]$AuditOnly,
    [switch]$DataValidationOnly,
    [switch]$RunBenchmark,
    [switch]$RunReliability,
    [switch]$RunDeployment,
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

Invoke-ResearchStep 'experiment_registry_final' { & $Python -u -B .\research\build_experiment_registry.py }
