<#
.SYNOPSIS
  Build HPCG (xhpcg.exe) on Windows with MinGW-w64 GCC + CMake + Ninja.
.DESCRIPTION
  Enforces a unified build baseline across variants:
  - Uses Ninja generator and Release optimization (-O3 -DNDEBUG) + -march=native.
  - Passes -DCMAKE_POLICY_VERSION_MINIMUM=3.5 for CMake 4.x compatibility with upstream CMakeLists.txt.
  - Enables OpenMP (-DHPCG_ENABLE_OPENMP=ON) so src/mytimer.cpp uses omp_get_wtime() on Windows MinGW;
    single-threaded baselines are isolated strictly via OMP_NUM_THREADS=1 at runtime.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [string]$Variant = "v0_ref",
    [string]$BaseCxxFlags = "-march=native",
    [string]$ExtraCxxFlags = "",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }

foreach ($tool in @("cmake", "ninja", "g++")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' was not found on PATH. Ensure MinGW-w64 bin/ is on PATH."
    }
}

$gppVer = (& g++ --version | Select-Object -First 1)
$cmakeVer = (& cmake --version | Select-Object -First 1)
$ninjaVer = (& ninja --version | Select-Object -First 1)

Write-Host "=== HPCG Unified Build ==="
Write-Host "RepoRoot : $RepoRoot"
Write-Host "BuildDir : $ResolvedBuildDir"
Write-Host "Variant  : $Variant"
Write-Host "Compiler : $gppVer"
Write-Host "CMake    : $cmakeVer | Ninja $ninjaVer"

# Map variant identifier to optional compile-time macro (v0_ref keeps upstream sources untouched)
$variantMacro = switch ($Variant) {
    "v0_ref"            { "" }
    "v1_csr"            { "-DHPCG_SPMV_VARIANT=1" }
    "v2_csr_simd"       { "-DHPCG_SPMV_VARIANT=2" }
    "v3_csr_omp_static" { "-DHPCG_SPMV_VARIANT=3" }
    "v4_csr_omp_bal"    { "-DHPCG_SPMV_VARIANT=4" }
    default             { throw "Unknown Variant '$Variant'. Expected: v0_ref, v1_csr, v2_csr_simd, v3_csr_omp_static, v4_csr_omp_bal." }
}

$flagParts = @($BaseCxxFlags, $variantMacro, $ExtraCxxFlags) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
$cxxFlags = ($flagParts -join " ").Trim()

if ($Clean -and (Test-Path -LiteralPath $ResolvedBuildDir)) {
    $normRepo = [System.IO.Path]::GetFullPath($RepoRoot).TrimEnd('\', '/')
    $normBuild = [System.IO.Path]::GetFullPath($ResolvedBuildDir).TrimEnd('\', '/')
    $rootDrive = [System.IO.Path]::GetPathRoot($normBuild).TrimEnd('\', '/')
    if ($normBuild -ieq $normRepo -or $normBuild -ieq $rootDrive) {
        throw "Refusing to clean unsafe BuildDir '$ResolvedBuildDir'."
    }
    $dir = Get-Item -LiteralPath $normBuild -Force
    if (-not $dir.PSIsContainer -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Refusing to clean a file or linked directory '$normBuild'."
    }
    if (Get-ChildItem -LiteralPath $normBuild -Force | Select-Object -First 1) {
        $cache = Join-Path $normBuild 'CMakeCache.txt'
        $cacheHome = 'CMAKE_HOME_DIRECTORY:INTERNAL=' + $normRepo.Replace('\','/')
        $build = 'CMAKE_CACHEFILE_DIR:INTERNAL=' + $normBuild.Replace('\','/')
        if (-not (Test-Path -LiteralPath $cache -PathType Leaf)) {
            throw "No CMakeCache.txt in non-empty directory '$normBuild'. Use a new BuildDir."
        }
        $cacheLines = Get-Content -LiteralPath $cache -Encoding UTF8
        if ($cacheHome -notin $cacheLines -or $build -notin $cacheLines) {
            throw "Refusing to clean an unrelated CMake directory '$normBuild'."
        }
    }
    Write-Host "Cleaning build directory: $normBuild"
    Remove-Item -Recurse -Force -LiteralPath $normBuild
}

$cmakeArgs = @(
    "-G", "Ninja",
    "-S", $RepoRoot,
    "-B", $ResolvedBuildDir,
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CXX_FLAGS=$cxxFlags",
    "-DHPCG_ENABLE_MPI=OFF",
    "-DHPCG_ENABLE_OPENMP=ON",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
)

Write-Host "Configuring CMake with CXX_FLAGS='$cxxFlags' ..."
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE."
}

Write-Host "Building xhpcg.exe ..."
& cmake --build $ResolvedBuildDir
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE."
}

$exePath = Join-Path $ResolvedBuildDir "xhpcg.exe"
if (-not (Test-Path $exePath)) {
    throw "Build reported success, but '$exePath' was not found."
}

$compileDb = Join-Path $ResolvedBuildDir "compile_commands.json"
if (Test-Path $compileDb) {
    $entries = Get-Content -Raw -Encoding UTF8 $compileDb | ConvertFrom-Json
    $spmvEntry = $entries | Where-Object { $_.file -like "*ComputeSPMV.cpp" } | Select-Object -First 1
    if ($spmvEntry) {
        Write-Host "Exact SpMV Compile Command:"
        Write-Host "  $($spmvEntry.command)"
    }
}

Write-Host "Build succeeded: $exePath"
