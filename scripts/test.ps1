<#
.SYNOPSIS
  Quick automated V&V correctness test for HPCG on Windows (32x32x32, 1T & 4T).
.DESCRIPTION
  Verifies all 4 HPCG V&V checks (Spectral Convergence, Symmetry, Iteration Count, Reproducibility)
  and final VALID status via scripts/parse_hpcg.py --check-vv.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [int]$Nx = 32,
    [int]$Ny = 32,
    [int]$Nz = 32,
    [int]$RuntimeSec = 2,
    [string]$Threads = "1,4",
    [string]$WorkDir = ""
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
    throw "RuntimeSec must be > 0 to avoid silently entering quickPath mode."
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }
$ExePath = Join-Path $ResolvedBuildDir "xhpcg.exe"
$ParserPath = Join-Path $PSScriptRoot "parse_hpcg.py"

if (-not (Get-Command "python" -ErrorAction SilentlyContinue)) {
    throw "Required tool 'python' was not found on PATH."
}
if (-not (Test-Path $ExePath)) {
    throw "Executable not found: $ExePath. Run scripts/build.ps1 first."
}

$ResolvedWorkDir = if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $normBuildPath = [System.IO.Path]::GetFullPath($ResolvedBuildDir).ToLowerInvariant()
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $hashBytes = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($normBuildPath))
        $shortHash = ([System.BitConverter]::ToString($hashBytes, 0, 4) -replace '-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
    $buildTag = (Split-Path -Leaf $ResolvedBuildDir) -replace '[^A-Za-z0-9_.-]', '_'
    Join-Path $RepoRoot ("bench_out\test_vv_" + $buildTag + "_" + $shortHash)
} elseif ([System.IO.Path]::IsPathRooted($WorkDir)) {
    $WorkDir
} else {
    Join-Path $RepoRoot $WorkDir
}
New-Item -ItemType Directory -Force -Path $ResolvedWorkDir | Out-Null

# Save and sanitize OpenMP env vars (MinGW libgomp does not support affinity vars)
$savedOmpThreads = $env:OMP_NUM_THREADS
$savedOmpBind = $env:OMP_PROC_BIND
$savedOmpPlaces = $env:OMP_PLACES
Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue

Write-Host "=== HPCG V&V Correctness Test (${Nx}x${Ny}x${Nz}, --rt=${RuntimeSec}) ==="

try {
    foreach ($t in $ThreadList) {
        $runDir = Join-Path $ResolvedWorkDir ("t" + $t)
        if (Test-Path -LiteralPath $runDir) {
            $runDir = Join-Path $ResolvedWorkDir ("t" + $t + "_" + [guid]::NewGuid().ToString("N"))
        }
        New-Item -ItemType Directory -Force -Path $runDir | Out-Null

        $env:OMP_NUM_THREADS = "$t"
        Write-Host "Running V&V test with OMP_NUM_THREADS=$t ..."

        Push-Location $runDir
        try {
            & $ExePath $Nx $Ny $Nz "--rt=$RuntimeSec"
            $exitCode = $LASTEXITCODE
        } finally {
            Pop-Location
        }

        if ($exitCode -ne 0) {
            throw "xhpcg.exe exited with code $exitCode for threads=$t."
        }

        $report = Get-ChildItem -Path $runDir -Filter "HPCG-Benchmark_*.txt" | Select-Object -First 1
        if (-not $report) {
            throw "No HPCG-Benchmark_*.txt generated in $runDir."
        }

        & python $ParserPath --report $report.FullName --check-vv --expect-threads $t --expect-grid $Nx $Ny $Nz
        if ($LASTEXITCODE -ne 0) {
            throw "V&V check FAILED for threads=$t (see $($report.FullName))."
        }
    }
} finally {
    if ($null -ne $savedOmpThreads) { $env:OMP_NUM_THREADS = $savedOmpThreads } else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    if ($null -ne $savedOmpBind) { $env:OMP_PROC_BIND = $savedOmpBind } else { Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue }
    if ($null -ne $savedOmpPlaces) { $env:OMP_PLACES = $savedOmpPlaces } else { Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue }
}

Write-Host "ALL V&V TESTS PASSED!"
