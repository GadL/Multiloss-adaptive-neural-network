param(
    [string]$OutputDir = "outputs_repeat_bt_cyclic_adaptive_20261107",
    [double]$CiZ = 2.053748910631823,
    [double]$EtaTargetHours = 24.0,
    [int]$WorkerThreads = 4,
    [string]$InstancePrefix = "repeat_bt_ca",
    [int]$BurstHourLocal = 22,
    [int]$ActiveFreshMinutes = 120,
    [double]$ScaleSafetyFactor = 1.15,
    [int]$MaxAddsPerCycle = 0,
    [int]$HighConcurrencyThreshold = 12,
    [int]$SharedMergeEveryLow = 4,
    [int]$SharedMergeEveryHigh = 8,
    [int]$MinActiveFloor = 20,
    [int]$FloorMaxAddsPerCycle = 0,
    [int]$StaleLockMinutes = 20,
    [int]$StaleLockHardMinutes = 120,
    [int]$PerformanceLookbackRows = 6,
    [double]$MinHealthyDropPerHour = 0.0,
    [int]$HurtCapAdds = 4,
    [switch]$FloorOnly
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$resultsCsv = Join-Path $projectRoot "$OutputDir\experiment_results_live.csv"
$historyCsv = Join-Path $projectRoot "$OutputDir\autoscale_history.csv"
$stateJson = Join-Path $projectRoot "$OutputDir\autoscale_state.json"

if (-not (Test-Path $resultsCsv)) {
    throw "Missing results CSV: $resultsCsv"
}

$pyCode = @'
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

results_csv = Path(sys.argv[1])
ci_z = float(sys.argv[2])

vals = defaultdict(list)
with results_csv.open("r", newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        cfg = row.get("config")
        prof = row.get("init_weight_profile")
        bt = row.get("best_total")
        if not cfg or not prof or bt in (None, ""):
            continue
        try:
            vals[(cfg, prof)].append(float(bt))
        except ValueError:
            continue

rows = []
for key, arr in vals.items():
    n = len(arr)
    if n < 2:
        continue
    mean = sum(arr) / n
    var = sum((x - mean) ** 2 for x in arr) / (n - 1)
    se = math.sqrt(var / n)
    ci = ci_z * se
    rows.append((key, mean - ci, mean + ci))

pairs = 0
for i in range(len(rows)):
    _, l1, h1 = rows[i]
    for j in range(i + 1, len(rows)):
        _, l2, h2 = rows[j]
        if max(l1, l2) <= min(h1, h2):
            pairs += 1

print(pairs)
'@

$tmpPy = Join-Path $env:TEMP "cp_overlap_pairs_calc.py"
$pyCode | Out-File -FilePath $tmpPy -Encoding ascii
$overlapPairs = [int]((& python $tmpPy $resultsCsv $CiZ).Trim())
$now = Get-Date

if (-not (Test-Path $historyCsv)) {
    "timestamp_iso,overlap_pairs,eta_hours_est,action" | Out-File -FilePath $historyCsv -Encoding ascii
}

$state = @{}
if (Test-Path $stateJson) {
    try {
        $loaded = Get-Content $stateJson -Raw | ConvertFrom-Json
        if ($null -ne $loaded) {
            $state = @{}
            foreach ($p in $loaded.PSObject.Properties) {
                $state[$p.Name] = $p.Value
            }
        }
    } catch {
        $state = @{}
    }
}

$etaHours = [double]::PositiveInfinity
if (Test-Path $historyCsv) {
    $hist = Import-Csv $historyCsv
    if ($hist.Count -gt 0) {
        $last = $hist[-1]
        try {
            $lastPairs = [double]$last.overlap_pairs
            $lastTime = [datetime]::Parse($last.timestamp_iso)
            $dtHours = ($now - $lastTime).TotalHours
            if ($dtHours -gt 0 -and $lastPairs -gt $overlapPairs) {
                $ratePerHour = ($lastPairs - $overlapPairs) / $dtHours
                if ($ratePerHour -gt 0) {
                    $etaHours = $overlapPairs / $ratePerHour
                }
            }
        } catch {
            $etaHours = [double]::PositiveInfinity
        }
    }
}

$performanceHurting = $false
if (Test-Path $historyCsv) {
    try {
        $histPerf = Import-Csv $historyCsv
        $needRows = [math]::Max(2, $PerformanceLookbackRows + 1)
        if ($histPerf.Count -ge $needRows) {
            $recent = $histPerf | Select-Object -Last $needRows
            $first = $recent[0]
            $last = $recent[-1]
            $t0 = [datetime]::Parse($first.timestamp_iso)
            $t1 = [datetime]::Parse($last.timestamp_iso)
            $p0 = [double]$first.overlap_pairs
            $p1 = [double]$last.overlap_pairs
            $dtH = ($t1 - $t0).TotalHours
            if ($dtH -gt 0) {
                $dropPerHour = ($p0 - $p1) / $dtH
                if ($dropPerHour -lt $MinHealthyDropPerHour) {
                    $performanceHurting = $true
                }
            }
        }
    } catch {
        $performanceHurting = $false
    }
}

function Limit-Adds([int]$desired, [int]$configuredCap, [bool]$isHurting, [int]$hurtCap) {
    $baseDesired = [math]::Max(0, $desired)
    if ($isHurting) {
        return [math]::Min($baseDesired, [math]::Max(1, $hurtCap))
    }
    if ($configuredCap -le 0) {
        return $baseDesired
    }
    return [math]::Min($baseDesired, [math]::Max(1, $configuredCap))
}

$action = "none"
$outDirPath = Join-Path $projectRoot $OutputDir
$existing = Get-ChildItem $outDirPath -Filter "progress_log__${InstancePrefix}*.csv" -ErrorAction SilentlyContinue

# Process-level liveness is more reliable than file mtime for deciding whether workers are active.
$runExperimentProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object {
        $_.Name -match "python|py" -and
        $_.CommandLine -match "run_experiments.py" -and
        ($_.CommandLine -match [regex]::Escape($OutputDir) -or $_.CommandLine -match [regex]::Escape((Join-Path $projectRoot $OutputDir)))
    }
$activeProcCount = @($runExperimentProcs).Count

# Remove stale lock files. Hard-stale locks are removed regardless of process count.
$staleLocksRemoved = @()
$lockFiles = Get-ChildItem $outDirPath -Filter "*.lock" -ErrorAction SilentlyContinue
foreach ($lf in $lockFiles) {
    $ageMin = ($now - $lf.LastWriteTime).TotalMinutes
    $removeSoft = ($activeProcCount -eq 0 -and $ageMin -ge [math]::Max(1, $StaleLockMinutes))
    $removeHard = ($ageMin -ge [math]::Max(1, $StaleLockHardMinutes))
    if ($removeSoft -or $removeHard) {
        try {
            Remove-Item $lf.FullName -Force -ErrorAction Stop
            $staleLocksRemoved += $lf.Name
        } catch {
            # Continue even if a lock cannot be removed.
        }
    }
}

$maxId = 0
foreach ($item in $existing) {
    $name = $item.BaseName
    if ($name -eq "progress_log__${InstancePrefix}") {
        if ($maxId -lt 1) { $maxId = 1 }
    } elseif ($name -match "^progress_log__${InstancePrefix}_(\d+)$") {
        $n = [int]$Matches[1]
        if ($n -gt $maxId) { $maxId = $n }
    }
}

function New-RunnerArgs([string]$instanceId, [int]$sharedMergeEvery) {
    return @(
        "run_experiments.py",
        "--output-dir", $OutputDir,
        "--resume",
        "--instance-id", $instanceId,
        "--workers", "$WorkerThreads",
        "--progress-every", "25",
        "--checkpoint-every", "5",
        "--shared-merge-every", "$sharedMergeEvery",
        "--skip-shared-weight-history",
        "--sim-seed", "20261107",
        "--train-seed", "20261107",
        "--include-binary-ternary-cyclic",
        "--include-binary-ternary-adaptive",
        "--runs-per-config", "10",
        "--extra-runs-if-overlap", "10",
        "--epochs", "140",
        "--lr", "0.01",
        "--init-scale", "0.05",
        "--hidden-dim", "24",
        "--hidden-layers", "4",
        "--validation-fraction", "0.3",
        "--particles", "400",
        "--steps", "1000",
        "--dt", "0.01",
        "--bx", "0.0",
        "--by", "0.0",
        "--bz", "1.0",
        "--ci-z", "$CiZ",
        "--se-target", "0.02",
        "--stability-window", "5",
        "--se-slope-target", "0.0025"
    )
}

function Start-Runner([string]$instanceId, [int]$sharedMergeEvery) {
    $args = New-RunnerArgs $instanceId $sharedMergeEvery
    Start-Process -FilePath "python" -ArgumentList $args -WorkingDirectory $projectRoot -WindowStyle Hidden
}

$cutoff = $now.AddMinutes(-1 * [math]::Abs($ActiveFreshMinutes))
$recentLogCount = ($existing | Where-Object { $_.LastWriteTime -ge $cutoff }).Count
$activeCount = $activeProcCount
$sharedMergeEvery = if ($activeCount -ge $HighConcurrencyThreshold) { $SharedMergeEveryHigh } else { $SharedMergeEveryLow }
$todayKey = $now.ToString("yyyy-MM-dd")
$burstDoneToday = ($state.ContainsKey("last_burst_date") -and [string]$state["last_burst_date"] -eq $todayKey)
$didBurst = $false
$didFloorLaunch = $false

if ($activeCount -lt $MinActiveFloor) {
    $need = $MinActiveFloor - $activeCount
    $toLaunch = Limit-Adds -desired ([math]::Max(1, $need)) -configuredCap $FloorMaxAddsPerCycle -isHurting $performanceHurting -hurtCap $HurtCapAdds
    $launched = @()
    for ($i = 0; $i -lt $toLaunch; $i++) {
        $maxId += 1
        $newId = "${InstancePrefix}_$maxId"
        Start-Runner $newId $sharedMergeEvery
        $launched += $newId
    }
    $action = "floor_add:$($launched.Count):merge${sharedMergeEvery}:$($launched -join '|')"
    $activeCount += $toLaunch
    $didFloorLaunch = $true
}

if ((-not $FloorOnly) -and (-not $didFloorLaunch) -and ($now.Hour -ge $BurstHourLocal) -and (-not $burstDoneToday) -and (-not [double]::IsInfinity($etaHours)) -and ($etaHours -gt $EtaTargetHours)) {
    $safeActive = [math]::Max(1, $activeCount)
    $targetTotal = [int][math]::Ceiling(($etaHours / $EtaTargetHours) * $safeActive)
    $extraNeeded = [math]::Max(0, $targetTotal - $safeActive)

    if ($extraNeeded -gt 0) {
        $launched = @()
        $toLaunch = Limit-Adds -desired ([math]::Max(1, $extraNeeded)) -configuredCap $MaxAddsPerCycle -isHurting $performanceHurting -hurtCap $HurtCapAdds
        for ($i = 0; $i -lt $toLaunch; $i++) {
            $maxId += 1
            $newId = "${InstancePrefix}_$maxId"
            Start-Runner $newId $sharedMergeEvery
            $launched += $newId
        }
        $action = "burst_add:$($launched.Count):merge${sharedMergeEvery}:$($launched -join '|')"
    } else {
        $action = "burst:none_needed"
    }

    $state["last_burst_date"] = $todayKey
    $state["last_burst_eta_hours"] = if ([double]::IsInfinity($etaHours)) { "inf" } else { [string]::Format("{0:F2}", $etaHours) }
    $state["last_burst_active_count"] = "$activeCount"
    $didBurst = $true
}

if ((-not $FloorOnly) -and (-not $didFloorLaunch) -and ($etaHours -ge $EtaTargetHours -or [double]::IsInfinity($etaHours)) -and (-not $didBurst)) {
    if ([double]::IsInfinity($etaHours)) {
        if ($activeCount -le 0) {
            $toLaunch = Limit-Adds -desired 6 -configuredCap $MaxAddsPerCycle -isHurting $performanceHurting -hurtCap $HurtCapAdds
        } else {
            $toLaunch = Limit-Adds -desired 4 -configuredCap $MaxAddsPerCycle -isHurting $performanceHurting -hurtCap $HurtCapAdds
        }
    } else {
        $safeActive = [math]::Max(1, $activeCount)
        $targetTotal = [int][math]::Ceiling(($etaHours / $EtaTargetHours) * $safeActive * [math]::Max(1.0, $ScaleSafetyFactor))
        $extraNeeded = [math]::Max(1, $targetTotal - $safeActive)
        $toLaunch = Limit-Adds -desired $extraNeeded -configuredCap $MaxAddsPerCycle -isHurting $performanceHurting -hurtCap $HurtCapAdds
    }

    $launched = @()
    for ($i = 0; $i -lt $toLaunch; $i++) {
        $maxId += 1
        $newId = "${InstancePrefix}_$maxId"
        Start-Runner $newId $sharedMergeEvery
        $launched += $newId
    }
    $action = "scale_add:$($launched.Count):merge${sharedMergeEvery}:$($launched -join '|')"
}

if ($FloorOnly -and (-not $didFloorLaunch)) {
    $action = "floor_ok:active${activeCount}"
}

if ($staleLocksRemoved.Count -gt 0) {
    $lockTag = "lock_cleanup:$($staleLocksRemoved.Count)"
    if ($action -eq "none") {
        $action = $lockTag
    } else {
        $action = "$action|$lockTag"
    }
}

if ($performanceHurting) {
    if ($action -eq "none") {
        $action = "perf_hurt_cap:$HurtCapAdds"
    } else {
        $action = "$action|perf_hurt_cap:$HurtCapAdds"
    }
}

$etaText = if ([double]::IsInfinity($etaHours)) { "inf" } else { [string]::Format("{0:F2}", $etaHours) }
"{0},{1},{2},{3}" -f $now.ToString("o"), $overlapPairs, $etaText, $action | Out-File -FilePath $historyCsv -Append -Encoding ascii
($state | ConvertTo-Json) | Out-File -FilePath $stateJson -Encoding ascii
Write-Output ("overlap_pairs={0} eta_hours_est={1} action={2}" -f $overlapPairs, $etaText, $action)
