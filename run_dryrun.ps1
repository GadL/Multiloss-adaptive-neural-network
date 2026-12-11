$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PythonExe = $null
$PythonPrefixArgs = @()
if (Get-Command python -ErrorAction SilentlyContinue) {
	$PythonExe = "python"
} elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
	$PythonExe = "python3"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
	$PythonExe = "py"
	$PythonPrefixArgs = @("-3")
} else {
	throw "No Python interpreter found in PATH. Install Python 3.8+ and reopen PowerShell."
}

& $PythonExe @PythonPrefixArgs -m pip install -r requirements.txt
& $PythonExe @PythonPrefixArgs run_experiments.py --output-dir outputs_dryrun_1of10 --particles 40 --steps 100 --epochs 100 --runs-per-config 1 --extra-runs-if-overlap 1 --workers 4 --se-target 0.05 --stability-window 3 --se-slope-target 0.01 --hidden-dim 24 --progress-every 8 --sim-seed 20261104 --train-seed 20261104 --instance-id dryrun_ps1
& $PythonExe @PythonPrefixArgs analyze_results.py --results-csv outputs_dryrun_1of10/experiment_results.csv --output-dir outputs_dryrun_1of10/analysis

Write-Host "Dry run complete: $ScriptDir\outputs_dryrun_1of10"
