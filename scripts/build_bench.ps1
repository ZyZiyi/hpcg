<#
.SYNOPSIS
  Build the Step 3 standalone microbenchmark suite on Windows (MinGW-w64 g++).
.DESCRIPTION
  Compiles stream_triad.exe, fp64_peak.exe, and spmv_bench.exe into build_bench\
  with unified flags: -O3 -march=native -fopenmp -DNDEBUG -Wall -Wextra -Werror -std=c++17.
  With -CheckAsm, also dumps assembly (.s) for fp64_peak and spmv_bench and asserts
  pure register-resident vfmadd231pd, scalar vmulsd/vaddsd, and AVX2 gather codegen.
#>
[CmdletBinding()]
param(
    [string]$OutDir = "build_bench",
    [switch]$CheckAsm,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
$BenchDir = Join-Path $RepoRoot "bench"

if (-not (Get-Command "g++" -ErrorAction SilentlyContinue)) {
    throw "Required tool 'g++' was not found on PATH. Ensure MinGW-w64 bin/ is on PATH."
}

$gppVer = ((& g++ --version | Select-Object -First 1) -join "").Trim()

New-Item -ItemType Directory -Force -Path $ResolvedOutDir | Out-Null

$CommonFlags = @("-O3", "-march=native", "-fopenmp", "-DNDEBUG", "-Wall", "-Wextra", "-Werror", "-std=c++17")
$Targets = @(
    @{ Name = "stream_triad"; Src = (Join-Path $BenchDir "stream_triad.cpp"); Exe = (Join-Path $ResolvedOutDir "stream_triad.exe") },
    @{ Name = "fp64_peak";    Src = (Join-Path $BenchDir "fp64_peak.cpp");    Exe = (Join-Path $ResolvedOutDir "fp64_peak.exe") },
    @{ Name = "spmv_bench";   Src = (Join-Path $BenchDir "spmv_bench.cpp");   Exe = (Join-Path $ResolvedOutDir "spmv_bench.exe") }
)

if ($Clean) {
    # This directory can also hold an independently compiled official STREAM.
    foreach ($t in $Targets) {
        foreach ($file in @($t.Exe, (Join-Path $ResolvedOutDir ("asm\" + $t.Name + ".s")))) {
            if (Test-Path -LiteralPath $file -PathType Leaf) {
                Remove-Item -LiteralPath $file -Force
            }
        }
    }
}

Write-Host "=== Step 3 Microbenchmark Build ==="
Write-Host "Compiler : $gppVer"
Write-Host "OutDir   : $ResolvedOutDir"
Write-Host "Flags    : $($CommonFlags -join ' ')"

foreach ($t in $Targets) {
    Write-Host "`nBuilding $($t.Name).exe ..."
    $argsList = @($CommonFlags) + @($t.Src, "-o", $t.Exe)
    & g++ @argsList
    if ($LASTEXITCODE -ne 0) {
        throw "Compilation failed for $($t.Name) (exit code $LASTEXITCODE)."
    }
    if (-not (Test-Path $t.Exe)) {
        throw "Expected binary not found after build: $($t.Exe)"
    }
    $item = Get-Item $t.Exe
    Write-Host ("  OK: {0} ({1:N0} bytes)" -f $item.FullName, $item.Length)
}

if ($CheckAsm) {
    $AsmDir = Join-Path $ResolvedOutDir "asm"
    New-Item -ItemType Directory -Force -Path $AsmDir | Out-Null
    Write-Host "`n=== Assembly Verification (-S) ==="

    $AsmTargets = @(
        @{ Name = "fp64_peak";  Src = (Join-Path $BenchDir "fp64_peak.cpp");  Asm = (Join-Path $AsmDir "fp64_peak.s") },
        @{ Name = "spmv_bench"; Src = (Join-Path $BenchDir "spmv_bench.cpp"); Asm = (Join-Path $AsmDir "spmv_bench.s") }
    )

    foreach ($at in $AsmTargets) {
        $asmArgs = @("-O3", "-march=native", "-fopenmp", "-DNDEBUG", "-std=c++17", "-S", $at.Src, "-o", $at.Asm)
        & g++ @asmArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Assembly dump failed for $($at.Name) (exit code $LASTEXITCODE)."
        }
        Write-Host "  Dumped: $($at.Asm)"
    }

    # Helper: extract assembly lines for a mangled function matching regex
    function Get-AsmFunctionBlock {
        param([string[]]$Lines, [string]$Pattern)
        $start = -1
        for ($i = 0; $i -lt $Lines.Count; $i++) {
            if ($Lines[$i] -match $Pattern -and $Lines[$i] -match ':\s*$') {
                $start = $i
                break
            }
        }
        if ($start -lt 0) {
            return @()
        }
        $block = New-Object System.Collections.Generic.List[string]
        for ($j = $start; $j -lt $Lines.Count; $j++) {
            $ln = $Lines[$j]
            $block.Add($ln)
            if ($j -gt $start -and ($ln -match '^\s*\.seh_endproc' -or $ln -match '^\s*\.size\s+')) {
                break
            }
        }
        return $block.ToArray()
    }

    # 1) Verify fp64_peak inner loop: >= 48 vfmadd231pd and zero stack/memory traffic in loop
    $fpLines = Get-Content -Path (Join-Path $AsmDir "fp64_peak.s")
    $fpBlock = Get-AsmFunctionBlock -Lines $fpLines -Pattern 'fp64_peak_kernel'
    if ($fpBlock.Count -eq 0) {
        throw "ASM check failed: could not locate fp64_peak_kernel in fp64_peak.s"
    }
    $fpFmaCount = 0
    $fpMemOps = New-Object System.Collections.Generic.List[string]
    $inLoop = $false
    $loopFma = 0
    for ($i = 0; $i -lt $fpBlock.Count; $i++) {
        $ln = $fpBlock[$i]
        if ($ln -match '^\.L\d+:\s*$') {
            $inLoop = $true
            $loopFma = 0
            $fpMemOps.Clear()
        } elseif ($inLoop) {
            if ($ln -match '\bvfmadd231pd\b') {
                $loopFma++
                $fpFmaCount++
            }
            if ($ln -match '\(%rsp\)|\(%rbp\)|\b(vmov|vadd|vmul|vfmadd).*\(%r') {
                $fpMemOps.Add($ln.Trim())
            }
            if ($ln -match '^\s*(jne|jg|jge|jl|jle|jb|ja)\s+\.L\d+') {
                if ($loopFma -ge 48) {
                    break
                }
                $inLoop = $false
            }
        }
    }
    if ($loopFma -lt 48) {
        throw "ASM check failed: fp64_peak_kernel hot loop has $loopFma vfmadd231pd (expected >= 48)."
    }
    if ($fpMemOps.Count -gt 0) {
        throw "ASM check failed: fp64_peak_kernel hot loop contains memory/spill ops: $($fpMemOps -join '; ')"
    }
    Write-Host "  PASS fp64_peak: hot loop has $loopFma vfmadd231pd instructions, 0 memory/spill ops."

    # 2) Verify spmv_bench.s: scalar kernel, AVX2 gather kernel, SELL-4 gather kernel
    $spLines = Get-Content -Path (Join-Path $AsmDir "spmv_bench.s")

    $scalarBlock = Get-AsmFunctionBlock -Lines $spLines -Pattern 'spmv_csr_scalar'
    if ($scalarBlock.Count -eq 0) {
        throw "ASM check failed: could not locate spmv_csr_scalar in spmv_bench.s"
    }
    $scalarText = ($scalarBlock -join "`n")
    if ($scalarText -notmatch '\bvmulsd\b' -or $scalarText -notmatch '\bvaddsd\b') {
        throw "ASM check failed: spmv_csr_scalar missing vmulsd or vaddsd."
    }
    if ($scalarText -match '\bvgatherdpd\b|\bvfmadd') {
        throw "ASM check failed: spmv_csr_scalar unexpectedly contains vector gather/FMA instructions."
    }
    Write-Host "  PASS spmv_csr_scalar: emits vmulsd + vaddsd, zero vgatherdpd/vfmadd."

    $spText = ($spLines -join "`n")
    $csrGatherCount = ([regex]::Matches($spText, '\bvgatherdpd\b')).Count
    $csrFmaCount = ([regex]::Matches($spText, '\bvfmadd231pd\b')).Count
    if ($csrGatherCount -lt 2 -or $csrFmaCount -lt 2) {
        throw "ASM check failed: spmv_bench.s missing expected vgatherdpd ($csrGatherCount) / vfmadd231pd ($csrFmaCount)."
    }

    # A whole-file count alone could pass using only the SELL-4 instructions.
    foreach ($kernel in @('spmv_csr_avx2_omp_static', 'spmv_csr_avx2_omp_nnz_dynamic')) {
        $body = (Get-AsmFunctionBlock -Lines $spLines -Pattern ($kernel + '.*omp_fn')) -join "`n"
        if ($body -notmatch '\bvgatherdpd\b' -or $body -notmatch '\bvfmadd231pd\b') {
            throw "ASM check failed: $kernel missing vgatherdpd or vfmadd231pd."
        }
    }

    # Check SELL-4 OpenMP outlined functions specifically
    $sell4Blocks = @()
    for ($i = 0; $i -lt $spLines.Count; $i++) {
        if ($spLines[$i] -match 'spmv_sell4.*omp_fn' -and $spLines[$i] -match ':\s*$') {
            $b = New-Object System.Collections.Generic.List[string]
            for ($j = $i; $j -lt $spLines.Count; $j++) {
                $b.Add($spLines[$j])
                if ($j -gt $i -and $spLines[$j] -match '^\s*\.seh_endproc') { break }
            }
            $sell4Blocks += ($b -join "`n")
        }
    }
    if ($sell4Blocks.Count -eq 0) {
        # Fallback: check non-outlined sell4 function
        $sell4Fn = Get-AsmFunctionBlock -Lines $spLines -Pattern 'spmv_sell4'
        if ($sell4Fn.Count -gt 0) {
            $sell4Blocks += ($sell4Fn -join "`n")
        }
    }
    $sell4Joined = ($sell4Blocks -join "`n")
    if ($sell4Blocks.Count -eq 0) {
        throw "ASM check failed: could not locate any spmv_sell4 code block in spmv_bench.s"
    }
    if ($sell4Joined -notmatch '\bvgatherdpd\b' -or $sell4Joined -notmatch '\bvfmadd231pd\b') {
        throw "ASM check failed: spmv_sell4 missing vgatherdpd or vfmadd231pd."
    }
    Write-Host "  PASS spmv_bench: total vgatherdpd=$csrGatherCount, vfmadd231pd=$csrFmaCount (CSR AVX2 + SELL-4 verified)."
}

Write-Host "`nAll Step 3 binaries built successfully."
