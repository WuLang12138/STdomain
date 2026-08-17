param(
    [ValidateSet('minimal','standard','full')]
    [string]$Level = 'minimal'
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Conda = 'D:\Anaconda\Scripts\conda.exe'
if (-not (Test-Path -LiteralPath $Conda)) { throw "Conda executable missing: $Conda" }
$Active = Get-Content -LiteralPath (Join-Path $ProjectRoot 'state\active_environment.json') | ConvertFrom-Json
$EnvironmentName = if ($Active.name) { $Active.name } elseif ($Active.environment) { $Active.environment } else { 'sidmgf_repro' }
function Run-Python([string]$Script) {
    & $Conda run -n $EnvironmentName python (Join-Path $ProjectRoot $Script)
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Script" }
}
Push-Location -LiteralPath $ProjectRoot
try {
    Run-Python 'scripts\00_preflight.py'
    Run-Python 'scripts\05_validate_data.py'
    Run-Python 'scripts\12_run_repo_default.py'
    Run-Python 'scripts\13_run_paper_description.py'
    Run-Python 'scripts\14_run_paper_target.py'
    Run-Python 'scripts\17_run_seed_stability.py'
    if ($Level -in @('standard','full')) {
        Run-Python 'scripts\21_run_all_dlpfc.py'
        Run-Python 'scripts\22_run_standard_datasets.py'
        Run-Python 'scripts\23_suspicious_high_ari_audit.py'
        Run-Python 'scripts\15_run_baselines.py'
        Run-Python 'scripts\16_run_ablations.py'
        Run-Python 'scripts\17_run_sensitivity.py'
    }
    if ($Level -eq 'full') {
        Run-Python 'scripts\24_run_unlabeled.py'
        Run-Python 'scripts\25_repair_provenance.py'
        Run-Python 'scripts\26_stereo_marker_validation.py'
    }
    Run-Python 'scripts\18_generate_figures.py'
    Run-Python 'scripts\19_quality_control.py'
    Run-Python 'scripts\20_generate_report.py'
} finally { Pop-Location }
