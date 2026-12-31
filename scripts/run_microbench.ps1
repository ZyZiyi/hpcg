<#
.SYNOPSIS
  Master reproducible runner for the Step 3 standalone microbenchmark suite.
.DESCRIPTION
  Runs stream_triad, fp64_peak, and all spmv_bench modes (sparsity, powerlaw,
  ws_sweep, scaling, cpi, mtx) with Win32 EcoQoS disabling, explicit hybrid-CPU
  affinity masks (P-only 0x00FFFF, E-only 0xFF0000, Hybrid 0xFFFFFF), cooldowns,
  and metadata_step3.json recording.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build_bench",
    [string]$OutDir = "bench_out\step3_microbench",
    [string]$DataDir = "data\suitesparse",
    [string]$Suites = "all",
    [int]$CooldownSec = 3,
    [int]$Warmup = 5,
    [int]$Samples = 30,
    [long]$TargetNnz = 20000000,
    [double]$TargetMs = 15.0,
    [double]$PeakTargetMs = 35.0
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }
$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
$ResolvedDataDir = if ([System.IO.Path]::IsPathRooted($DataDir)) { $DataDir } else { Join-Path $RepoRoot $DataDir }

$StreamExe = Join-Path $ResolvedBuildDir "stream_triad.exe"
$PeakExe = Join-Path $ResolvedBuildDir "fp64_peak.exe"
$SpmvExe = Join-Path $ResolvedBuildDir "spmv_bench.exe"

foreach ($exe in @($StreamExe, $PeakExe, $SpmvExe)) {
    if (-not (Test-Path $exe)) {
        throw "Required binary not found: $exe. Run scripts/build_bench.ps1 first."
    }
}

$ValidSuites = @("stream", "fp64_peak", "sparsity", "powerlaw", "ws_sweep", "scaling", "cpi", "mtx")
if ($Suites.Trim().ToLowerInvariant() -eq "all") {
    $SelectedSuites = $ValidSuites
} else {
    $SelectedSuites = @($Suites -split "[,\s;]+" | Where-Object { $_ -ne "" } | ForEach-Object { $_.ToLowerInvariant() })
    foreach ($s in $SelectedSuites) {
        if ($s -notin $ValidSuites) {
            throw "Unknown suite '$s'. Valid suites: all, $($ValidSuites -join ', ')"
        }
    }
}

if (-not $SelectedSuites.Count -or $Warmup -lt 0 -or $Samples -lt 1 -or $CooldownSec -lt 0 -or
    $TargetNnz -lt 1 -or $TargetMs -le 0 -or $PeakTargetMs -le 0) {
    throw "Check Suites, Warmup, Samples, CooldownSec, TargetNnz, TargetMs and PeakTargetMs."
}
if ("mtx" -in $SelectedSuites) {
    $mtxFiles = @(Get-ChildItem -LiteralPath $ResolvedDataDir -Recurse -File -Filter "*.mtx" | Sort-Object Name)
    if (-not $mtxFiles.Count) {
        throw "No .mtx files under '$ResolvedDataDir'. Run scripts/download_suitesparse.ps1 first."
    }
    if ($DataDir -eq "data\suitesparse") {
        & (Join-Path $PSScriptRoot "download_suitesparse.ps1") -VerifyOnly
        $mtxFiles = @("G3_circuit","pwtk","wiki-Talk") | ForEach-Object {
            Get-Item -LiteralPath (Join-Path $ResolvedDataDir "$_\$_.mtx")
        }
    }
}

New-Item -ItemType Directory -Force -Path $ResolvedOutDir | Out-Null

# Topology masks matching Intel Core i7-14650HX (8P+8E)
$MaskPOnly  = "0x00FFFF"
$MaskEOnly  = "0xFF0000"
$MaskHybrid = "0xFFFFFF"

# Record reproducible environment metadata
$gitCommit = ((& git -C $RepoRoot rev-parse --short HEAD) -join "").Trim()
$gitBranch = ((& git -C $RepoRoot rev-parse --abbrev-ref HEAD) -join "").Trim()
$gitDirty = ((@(& git -C $RepoRoot status --short)).Count -gt 0)
$gppVer = ((& g++ --version | Select-Object -First 1) -join "").Trim()
$powerScheme = ((& powercfg /getactivescheme) -join " ").Trim()
$acPlugged = $null
try {
    $battery = Get-CimInstance Win32_Battery -ErrorAction Stop | Select-Object -First 1
    if ($battery) { $acPlugged = ($battery.BatteryStatus -eq 2) }
} catch {
    Write-Warning "Battery status unavailable. Recording ac_plugged=null."
}
$powerReg = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes" -ErrorAction SilentlyContinue
$overlayAc = if ($powerReg -and $powerReg.ActiveOverlayAcPowerScheme) { [string]$powerReg.ActiveOverlayAcPowerScheme } else { "" }

$meta = [ordered]@{
    timestamp       = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssK")
    git_commit      = $gitCommit
    git_branch      = $gitBranch
    git_dirty       = $gitDirty
    compiler        = $gppVer
    compile_flags   = "-O3 -march=native -fopenmp -DNDEBUG -Wall -Wextra -Werror -std=c++17"
    ac_plugged      = $acPlugged
    power_scheme    = $powerScheme
    power_overlay_ac = $overlayAc
    suites          = $SelectedSuites
    warmup          = $Warmup
    samples         = $Samples
    target_nnz      = $TargetNnz
    target_ms       = $TargetMs
    peak_target_ms  = $PeakTargetMs
    cooldown_sec    = $CooldownSec
    masks           = [ordered]@{
        p_only = $MaskPOnly
        e_only = $MaskEOnly
        hybrid = $MaskHybrid
    }
}
$MetaPath = Join-Path $ResolvedOutDir "metadata_step3.json"
[System.IO.File]::WriteAllText($MetaPath, ($meta | ConvertTo-Json -Depth 4) + "`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Host "=== Step 3 Master Microbenchmark Suite ==="
Write-Host "Suites : $($SelectedSuites -join ', ')"
Write-Host "OutDir : $ResolvedOutDir"
Write-Host "Power  : ac_plugged=$acPlugged | $powerScheme | overlay_ac='$overlayAc'"
Write-Host "Params : warmup=$Warmup samples=$Samples target_nnz=$TargetNnz cooldown=${CooldownSec}s"

$savedBind = $env:OMP_PROC_BIND
$savedPlaces = $env:OMP_PLACES
Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue

function Invoke-BenchStep {
    param([string]$Exe, [string[]]$ArgList, [string]$Desc)
    $ts = Get-Date -Format "yyyy-MM-ddTHH:mm:ss"
    Write-Host "`n[$ts] $Desc"
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($Desc) with exit code $LASTEXITCODE."
    }
    if ($CooldownSec -gt 0) {
        Start-Sleep -Seconds $CooldownSec
    }
}

try {
    if ("stream" -in $SelectedSuites) {
        $levelsCsv = Join-Path $ResolvedOutDir "stream_levels.csv"
        $sweepCsv = Join-Path $ResolvedOutDir "stream_sweep.csv"
        foreach ($f in @($levelsCsv, $sweepCsv)) {
            if (Test-Path $f) { Remove-Item -Force -LiteralPath $f }
        }
        $streamLevelsConfigs = @(
            @{ T = 1;  Pin = "none"; Mask = $MaskPOnly },
            @{ T = 8;  Pin = "none"; Mask = $MaskPOnly },
            @{ T = 16; Pin = "none"; Mask = $MaskHybrid },
            @{ T = 24; Pin = "none"; Mask = $MaskHybrid }
        )
        foreach ($c in $streamLevelsConfigs) {
            Invoke-BenchStep -Exe $StreamExe -Desc "STREAM levels T=$($c.T) mask=$($c.Mask) pin=$($c.Pin)" -ArgList @(
                "--mode", "levels",
                "--threads", "$($c.T)",
                "--pin", $c.Pin,
                "--affinity-hex", $c.Mask,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $levelsCsv
            )
        }
        foreach ($c in @(
            @{ T = 1;  Pin = "none"; Mask = $MaskPOnly },
            @{ T = 16; Pin = "none"; Mask = $MaskHybrid }
        )) {
            Invoke-BenchStep -Exe $StreamExe -Desc "STREAM sweep T=$($c.T) mask=$($c.Mask) pin=$($c.Pin)" -ArgList @(
                "--mode", "sweep",
                "--threads", "$($c.T)",
                "--pin", $c.Pin,
                "--affinity-hex", $c.Mask,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $sweepCsv
            )
        }
    }

    if ("fp64_peak" -in $SelectedSuites) {
        $peakCsv = Join-Path $ResolvedOutDir "fp64_peak.csv"
        if (Test-Path $peakCsv) { Remove-Item -Force -LiteralPath $peakCsv }
        $peakConfigs = @(
            @{ Label = "1T_P";       T = 1;  Pin = "none"; Mask = $MaskPOnly },
            @{ Label = "8T_P_only";  T = 8;  Pin = "none"; Mask = $MaskPOnly },
            @{ Label = "16T_P_smt";  T = 16; Pin = "none"; Mask = $MaskPOnly },
            @{ Label = "8T_E_only";  T = 8;  Pin = "none"; Mask = $MaskEOnly },
            @{ Label = "16T_Hybrid"; T = 16; Pin = "none"; Mask = $MaskHybrid },
            @{ Label = "24T_Hybrid"; T = 24; Pin = "none"; Mask = $MaskHybrid }
        )
        foreach ($c in $peakConfigs) {
            Invoke-BenchStep -Exe $PeakExe -Desc "FP64 Peak $($c.Label) T=$($c.T) mask=$($c.Mask) pin=$($c.Pin)" -ArgList @(
                "--label", $c.Label,
                "--threads", "$($c.T)",
                "--pin", $c.Pin,
                "--affinity-hex", $c.Mask,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$PeakTargetMs",
                "--csv", $peakCsv
            )
        }
    }

    if ("sparsity" -in $SelectedSuites) {
        $spCsv = Join-Path $ResolvedOutDir "sparsity.csv"
        if (Test-Path $spCsv) { Remove-Item -Force -LiteralPath $spCsv }
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV sparsity 1T P-only (v1,v2)" -ArgList @(
            "--mode", "sparsity",
            "--pattern", "both",
            "--target-nnz", "$TargetNnz",
            "--kernels", "v1_scalar,v2_avx2",
            "--threads", "1",
            "--affinity-hex", $MaskPOnly,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $spCsv
        )
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV sparsity 16T Hybrid (v3,v4,v5)" -ArgList @(
            "--mode", "sparsity",
            "--pattern", "both",
            "--target-nnz", "$TargetNnz",
            "--kernels", "v3_omp_static,v4_omp_nnz_dyn,v5_sell4_static",
            "--threads", "16",
            "--pin", "none",
            "--affinity-hex", $MaskHybrid,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $spCsv
        )
    }

    if ("powerlaw" -in $SelectedSuites) {
        $plCsv = Join-Path $ResolvedOutDir "powerlaw.csv"
        if (Test-Path $plCsv) { Remove-Item -Force -LiteralPath $plCsv }
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV powerlaw 1T (v1,v2)" -ArgList @(
            "--mode", "powerlaw",
            "--target-nnz", "$TargetNnz",
            "--kernels", "v1_scalar,v2_avx2",
            "--threads", "1",
            "--affinity-hex", $MaskPOnly,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $plCsv
        )
        foreach ($t in @(16, 24)) {
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV powerlaw ${t}T Hybrid" -ArgList @(
                "--mode", "powerlaw",
                "--target-nnz", "$TargetNnz",
                "--kernels", "v3_omp_static,v3b_omp_guided,v4a_omp_nnz_static,v4_omp_nnz_dyn",
                "--threads", "$t",
                "--pin", "none",
                "--affinity-hex", $MaskHybrid,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $plCsv
            )
        }
    }

    if ("ws_sweep" -in $SelectedSuites) {
        $wsCsv = Join-Path $ResolvedOutDir "ws_sweep.csv"
        if (Test-Path $wsCsv) { Remove-Item -Force -LiteralPath $wsCsv }
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV ws_sweep 1T P-only (v1,v2)" -ArgList @(
            "--mode", "ws_sweep",
            "--pattern", "both",
            "--kernels", "v1_scalar,v2_avx2",
            "--threads", "1",
            "--affinity-hex", $MaskPOnly,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $wsCsv
        )
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV ws_sweep 16T Hybrid (v3,v4)" -ArgList @(
            "--mode", "ws_sweep",
            "--pattern", "both",
            "--kernels", "v3_omp_static,v4_omp_nnz_dyn",
            "--threads", "16",
            "--pin", "none",
            "--affinity-hex", $MaskHybrid,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $wsCsv
        )
    }

    if ("scaling" -in $SelectedSuites) {
        $scCsv = Join-Path $ResolvedOutDir "scaling.csv"
        if (Test-Path $scCsv) { Remove-Item -Force -LiteralPath $scCsv }
        # Hybrid sweep (OS Thread Director, pin=none)
        foreach ($t in @(1, 2, 4, 8, 12, 16, 24)) {
            $klist = if ($t -eq 1) { "v1_scalar,v2_avx2,v3_omp_static,v3b_omp_guided,v4a_omp_nnz_static,v4_omp_nnz_dyn" } else { "v3_omp_static,v3b_omp_guided,v4a_omp_nnz_static,v4_omp_nnz_dyn" }
            $mask = if ($t -eq 1) { $MaskPOnly } else { $MaskHybrid }
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV scaling Hybrid T=$t mask=$mask" -ArgList @(
                "--mode", "scaling",
                "--target-nnz", "$TargetNnz",
                "--kernels", $klist,
                "--threads", "$t",
                "--pin", "none",
                "--affinity-hex", $mask,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $scCsv
            )
        }
        # P-only sweep (0x00FFFF, pin=none)
        foreach ($t in @(2, 4, 8, 16)) {
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV scaling P-only T=$t mask=$MaskPOnly" -ArgList @(
                "--mode", "scaling",
                "--target-nnz", "$TargetNnz",
                "--kernels", "v3_omp_static,v4a_omp_nnz_static,v4_omp_nnz_dyn",
                "--threads", "$t",
                "--pin", "none",
                "--affinity-hex", $MaskPOnly,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $scCsv
            )
        }
        # E-only sweep (0xFF0000, pin=none)
        foreach ($t in @(1, 2, 4, 8)) {
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV scaling E-only T=$t mask=$MaskEOnly" -ArgList @(
                "--mode", "scaling",
                "--target-nnz", "$TargetNnz",
                "--kernels", "v3_omp_static,v4a_omp_nnz_static,v4_omp_nnz_dyn",
                "--threads", "$t",
                "--pin", "none",
                "--affinity-hex", $MaskEOnly,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $scCsv
            )
        }
        # Hard-pinned 8P+8E comparison (16T pcore_phys) to echo Step 2 straggler finding
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV scaling Hybrid-Pinned T=16 mask=$MaskHybrid" -ArgList @(
            "--mode", "scaling",
            "--target-nnz", "$TargetNnz",
            "--kernels", "v3_omp_static,v4_omp_nnz_dyn",
            "--threads", "16",
            "--pin", "pcore_phys",
            "--affinity-hex", $MaskHybrid,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $scCsv
        )
    }

    if ("cpi" -in $SelectedSuites) {
        $cpiCsv = Join-Path $ResolvedOutDir "cpi.csv"
        if (Test-Path $cpiCsv) { Remove-Item -Force -LiteralPath $cpiCsv }
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV CPI 1T P-only" -ArgList @(
            "--mode", "cpi",
            "--pattern", "both",
            "--kernels", "v0_ref_2d,v1_scalar,v2_avx2,v3_omp_static,v4_omp_nnz_dyn",
            "--threads", "1",
            "--affinity-hex", $MaskPOnly,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $cpiCsv
        )
        Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV CPI 16T Hybrid" -ArgList @(
            "--mode", "cpi",
            "--pattern", "both",
            "--kernels", "v0_ref_2d,v3_omp_static,v4_omp_nnz_dyn",
            "--threads", "16",
            "--pin", "none",
            "--affinity-hex", $MaskHybrid,
            "--warmup", "$Warmup",
            "--samples", "$Samples",
            "--target-ms", "$TargetMs",
            "--csv", $cpiCsv
        )
    }

    if ("mtx" -in $SelectedSuites) {
        $mtxCsv = Join-Path $ResolvedOutDir "mtx.csv"
        if (Test-Path $mtxCsv) { Remove-Item -Force -LiteralPath $mtxCsv }
        foreach ($mf in $mtxFiles) {
            $mName = $mf.BaseName
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV MTX $mName 1T P-only (v1,v2)" -ArgList @(
                "--mode", "mtx",
                "--mtx", $mf.FullName,
                "--mtx-name", $mName,
                "--kernels", "v1_scalar,v2_avx2",
                "--threads", "1",
                "--pin", "none",
                "--affinity-hex", $MaskPOnly,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $mtxCsv
            )
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV MTX $mName 16T Hybrid (all parallel + sell4)" -ArgList @(
                "--mode", "mtx",
                "--mtx", $mf.FullName,
                "--mtx-name", $mName,
                "--kernels", "v3_omp_static,v3b_omp_guided,v4a_omp_nnz_static,v4_omp_nnz_dyn,v5_sell4_static,v5_sell4_dyn",
                "--threads", "16",
                "--pin", "none",
                "--affinity-hex", $MaskHybrid,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $mtxCsv
            )
            Invoke-BenchStep -Exe $SpmvExe -Desc "SpMV MTX $mName 24T Hybrid (parallel + sell4)" -ArgList @(
                "--mode", "mtx",
                "--mtx", $mf.FullName,
                "--mtx-name", $mName,
                "--kernels", "v3_omp_static,v3b_omp_guided,v4a_omp_nnz_static,v4_omp_nnz_dyn,v5_sell4_static,v5_sell4_dyn",
                "--threads", "24",
                "--pin", "none",
                "--affinity-hex", $MaskHybrid,
                "--warmup", "$Warmup",
                "--samples", "$Samples",
                "--target-ms", "$TargetMs",
                "--csv", $mtxCsv
            )
        }
    }
} finally {
    if ($null -ne $savedBind) { $env:OMP_PROC_BIND = $savedBind } else { Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue }
    if ($null -ne $savedPlaces) { $env:OMP_PLACES = $savedPlaces } else { Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue }
}

Write-Host "`nStep 3 microbenchmark suite completed. Results saved under: $ResolvedOutDir"
