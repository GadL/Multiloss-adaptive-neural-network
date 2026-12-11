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
& $PythonExe @PythonPrefixArgs run_experiments.py --output-dir outputs_full --particles 400 --steps 1000 --epochs 140 --runs-per-config 10 --extra-runs-if-overlap 10 --workers 8 --se-target 0.02 --stability-window 5 --se-slope-target 0.0025 --hidden-dim 24 --progress-every 25 --lr 0.01 --dt 0.01 --sim-seed 20261104 --train-seed 20261104 --instance-id full_ps1
& $PythonExe @PythonPrefixArgs analyze_results.py --results-csv outputs_full/experiment_results.csv --output-dir outputs_full/analysis

Write-Host "Full run complete: $ScriptDir\outputs_full"
