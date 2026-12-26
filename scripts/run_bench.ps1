<#
.SYNOPSIS
  Standardized HPCG benchmark runner enforcing unified measurement protocol.
.DESCRIPTION
  Runs xhpcg.exe across specified thread counts and repeat counts, verifies all 4 V&V checks
  per run, archives raw HPCG-Benchmark_3.1_*.txt reports, records environment metadata, and
  generates raw + aggregated summary CSVs via scripts/parse_hpcg.py.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [string]$Variant = "v0_ref",
    [int]$Nx = 104,
    [int]$Ny = 104,
    [int]$Nz = 104,
    [int]$RuntimeSec = 30,
    [int]$Repeats = 3,
    [string]$Threads = "1,8,16,24",
    [string]$OutDir = "bench_out\hpcg_bench",
    [string]$ArchiveDir = "",
    [switch]$AppendToExistingCsv
)

$ErrorActionPreference = "Stop"

[int[]]$ThreadList = @($Threads -split "[,\s;]+" | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ })
if ($ThreadList.Count -eq 0) {
    throw "Threads list cannot be empty (got '$Threads')."
}
foreach ($t in $ThreadList) {
    if ($t -lt 1 -or $t -gt 1024) {
        throw "Invalid thread count '$t' parsed from '$Threads' (expected 1..1024)."
    }
}

foreach ($d in @($Nx, $Ny, $Nz)) {
    if ($d -lt 16 -or ($d % 8) -ne 0) {
        throw "Grid dimensions must be >= 16 and multiples of 8 (got ${Nx}x${Ny}x${Nz})."
    }
}
if ($RuntimeSec -le 0) {
    throw "RuntimeSec must be > 0 (passing 0 enables quickPath and invalidates timing)."
}
if ($Repeats -lt 1) {
    throw "Repeats must be >= 1."
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }
$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
$ResolvedArchiveDir = if ([string]::IsNullOrWhiteSpace($ArchiveDir)) { "" } elseif ([System.IO.Path]::IsPathRooted($ArchiveDir)) { $ArchiveDir } else { Join-Path $RepoRoot $ArchiveDir }
$ExePath = Join-Path $ResolvedBuildDir "xhpcg.exe"
$ParserPath = Join-Path $PSScriptRoot "parse_hpcg.py"

foreach ($tool in @("python", "git", "g++")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' was not found on PATH."
    }
}
if (-not (Test-Path $ExePath)) {
    throw "Executable not found: $ExePath. Run scripts/build.ps1 first."
}

$RawReportsDir = Join-Path $ResolvedOutDir "raw_reports"
$ScratchDir = Join-Path $ResolvedOutDir "scratch"
New-Item -ItemType Directory -Force -Path $RawReportsDir, $ScratchDir | Out-Null

$RawCsvPath = Join-Path $ResolvedOutDir "raw_runs.csv"
$SummaryCsvPath = Join-Path $ResolvedOutDir "summary.csv"
if ($AppendToExistingCsv -and (Test-Path $RawCsvPath)) {
    $existingRows = Import-Csv $RawCsvPath
    foreach ($t in $ThreadList) {
        $dup = $existingRows | Where-Object {
            $_.variant -eq $Variant -and [int]$_.nx -eq $Nx -and [int]$_.ny -eq $Ny -and
            [int]$_.nz -eq $Nz -and [int]$_.runtime_arg_sec -eq $RuntimeSec -and [int]$_.threads -eq $t
        }
        if ($dup) {
            Write-Warning "Existing rows already present in $RawCsvPath for variant=$Variant grid=${Nx}x${Ny}x${Nz} rt=$RuntimeSec threads=$t; appending will add extra samples."
        }
    }
} elseif ((-not $AppendToExistingCsv) -and (Test-Path $RawCsvPath)) {
    Remove-Item -Force $RawCsvPath
}

# Collect reproducible metadata
$gitCommit = ((& git -C $RepoRoot rev-parse --short HEAD) -join "").Trim()
if ($LASTEXITCODE -ne 0) { throw "Failed to query git commit." }
$gitBranch = ((& git -C $RepoRoot rev-parse --abbrev-ref HEAD) -join "").Trim()
$gitStatusShort = @(& git -C $RepoRoot status --short)
$gitDirty = ($gitStatusShort.Count -gt 0)
$gppVer = ((& g++ --version | Select-Object -First 1) -join "").Trim()
$powerScheme = ((& powercfg /getactivescheme) -join " ").Trim()
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
$acPlugged = if ($battery) { ($battery.BatteryStatus -eq 2) } else { $true }
$powerReg = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes" -ErrorAction SilentlyContinue
$overlayAc = if ($powerReg -and $powerReg.ActiveOverlayAcPowerScheme) { [string]$powerReg.ActiveOverlayAcPowerScheme } else { "" }

$compileCmd = ""
$compileDb = Join-Path $ResolvedBuildDir "compile_commands.json"
if (Test-Path $compileDb) {
    $entries = Get-Content -Raw -Encoding UTF8 $compileDb | ConvertFrom-Json
    $spmvEntry = $entries | Where-Object { $_.file -like "*ComputeSPMV.cpp" } | Select-Object -First 1
    if ($spmvEntry) { $compileCmd = $spmvEntry.command }
}

$meta = [ordered]@{
    timestamp            = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssK")
    variant              = $Variant
    git_commit           = $gitCommit
    git_branch           = $gitBranch
    git_dirty            = $gitDirty
    grid                 = "${Nx}x${Ny}x${Nz}"
    runtime_arg_sec      = $RuntimeSec
    repeats              = $Repeats
    threads_list         = $ThreadList
    compiler             = $gppVer
    compile_cmd_spmv     = $compileCmd
    ac_plugged           = $acPlugged
    power_scheme         = $powerScheme
    power_overlay_ac     = $overlayAc
    openmp_affinity_note = "MinGW-w64 libgomp (winpthreads) does not support OMP_PROC_BIND/OMP_PLACES; unset to avoid ignored warnings."
}
$MetaPath = Join-Path $ResolvedOutDir ("metadata_" + $Variant + ".json")
$metaJson = $meta | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($MetaPath, $metaJson + "`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Host "=== Standardized HPCG Benchmark ==="
Write-Host "Variant  : $Variant (commit $gitCommit on $gitBranch, dirty=$gitDirty)"
Write-Host "Grid     : ${Nx}x${Ny}x${Nz} | --rt=${RuntimeSec}s | Repeats=$Repeats | Threads=$($ThreadList -join ',')"
Write-Host "Power    : ac_plugged=$acPlugged | $powerScheme | overlay_ac='$overlayAc'"
Write-Host "OutDir   : $ResolvedOutDir"

# Save and sanitize OpenMP env vars (MinGW libgomp does not support affinity vars)
$savedOmpThreads = $env:OMP_NUM_THREADS
$savedOmpBind = $env:OMP_PROC_BIND
$savedOmpPlaces = $env:OMP_PLACES
Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue

$SavedReportPaths = New-Object System.Collections.Generic.List[string]

try {
    foreach ($t in $ThreadList) {
        for ($r = 1; $r -le $Repeats; $r++) {
            $runSubDir = Join-Path $ScratchDir ("${Variant}_t${t}_r${r}")
            if (Test-Path $runSubDir) {
                Remove-Item -Recurse -Force $runSubDir
            }
            New-Item -ItemType Directory -Force -Path $runSubDir | Out-Null

            $env:OMP_NUM_THREADS = "$t"
            $ts = Get-Date -Format "yyyy-MM-ddTHH:mm:ss"
            Write-Host "`n[$ts] Running $Variant | threads=$t | repeat=$r/$Repeats ..."

            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            Push-Location $runSubDir
            try {
                & $ExePath $Nx $Ny $Nz "--rt=$RuntimeSec"
                $exitCode = $LASTEXITCODE
            } finally {
                Pop-Location
            }
            $sw.Stop()

            if ($exitCode -ne 0) {
                throw "xhpcg.exe failed with exit code $exitCode (variant=$Variant, threads=$t, repeat=$r)."
            }

            $report = Get-ChildItem -Path $runSubDir -Filter "HPCG-Benchmark_*.txt" | Select-Object -First 1
            if (-not $report) {
                throw "No HPCG-Benchmark_*.txt found in $runSubDir."
            }

            $savedName = "${Variant}_${Nx}x${Ny}x${Nz}_rt${RuntimeSec}_t${t}_r${r}.txt"
            $savedPath = Join-Path $RawReportsDir $savedName
            Copy-Item -Force $report.FullName $savedPath
            $SavedReportPaths.Add($savedPath)

            & python $ParserPath `
                --report $savedPath `
                --check-vv `
                --append-csv $RawCsvPath `
                --timestamp $ts `
                --variant $Variant `
                --git-commit $gitCommit `
                --runtime-arg $RuntimeSec `
                --repeat $r `
                --wall-sec $sw.Elapsed.TotalSeconds

            if ($LASTEXITCODE -ne 0) {
                throw "V&V check or CSV append failed for $savedName."
            }
        }
    }
} finally {
    if ($null -ne $savedOmpThreads) { $env:OMP_NUM_THREADS = $savedOmpThreads } else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    if ($null -ne $savedOmpBind) { $env:OMP_PROC_BIND = $savedOmpBind } else { Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue }
    if ($null -ne $savedOmpPlaces) { $env:OMP_PLACES = $savedOmpPlaces } else { Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue }
}

& python $ParserPath `
    --summarize-csv $RawCsvPath `
    --out-summary $SummaryCsvPath `
    --baseline-variant "v0_ref" `
    --baseline-threads 1
if ($LASTEXITCODE -ne 0) {
    throw "Failed to summarize CSV."
}

if (-not [string]::IsNullOrWhiteSpace($ResolvedArchiveDir)) {
    New-Item -ItemType Directory -Force -Path $ResolvedArchiveDir | Out-Null
    Copy-Item -Force $RawCsvPath (Join-Path $ResolvedArchiveDir "raw_runs.csv")
    Copy-Item -Force $SummaryCsvPath (Join-Path $ResolvedArchiveDir "summary.csv")
    Copy-Item -Force $MetaPath (Join-Path $ResolvedArchiveDir (Split-Path -Leaf $MetaPath))
    $ArchiveRawDir = Join-Path $ResolvedArchiveDir "raw_reports"
    New-Item -ItemType Directory -Force -Path $ArchiveRawDir | Out-Null
    foreach ($p in $SavedReportPaths) {
        Copy-Item -Force $p $ArchiveRawDir
    }
    Write-Host "`nArchived raw reports and CSVs to: $ResolvedArchiveDir"
}

Write-Host "`nDone! Raw CSV: $RawCsvPath | Summary CSV: $SummaryCsvPath"
