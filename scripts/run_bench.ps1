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
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Variant = "v0_ref",
    [int]$Nx = 104,
    [int]$Ny = 104,
    [int]$Nz = 104,
    [int]$RuntimeSec = 30,
    [int]$Repeats = 3,
    [string]$Threads = "1,8,16,24",
    [string]$OutDir = "bench_out\hpcg_bench",
    [string]$ArchiveDir = "",
    [switch]$AppendToExistingCsv,
    [switch]$NoDisableEcoQoS,
    [switch]$NoPinSingleThreadPCore,
    [string]$AffinityMaskHex = "",
    [string]$PinPolicy = "",
    [int]$CooldownSec = 0
)

$ErrorActionPreference = "Stop"

$DisableEcoQoS = -not $NoDisableEcoQoS.IsPresent
$PinSingleThreadPCore = -not $NoPinSingleThreadPCore.IsPresent

if (-not ("Win32BenchCtlV3" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class Win32BenchCtlV3 {
    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_POWER_THROTTLING_STATE {
        public uint Version;
        public uint ControlMask;
        public uint StateMask;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetProcessInformation(
        IntPtr hProcess,
        int ProcessInformationClass,
        ref PROCESS_POWER_THROTTLING_STATE ProcessInformation,
        uint ProcessInformationSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetLogicalProcessorInformationEx(
        int RelationshipType,
        IntPtr Buffer,
        ref uint ReturnedLength);

    public static bool DisableEcoQoS(IntPtr hProcess) {
        var state = new PROCESS_POWER_THROTTLING_STATE {
            Version = 1,
            ControlMask = 1, // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            StateMask = 0    // Disable EcoQoS power throttling
        };
        return SetProcessInformation(hProcess, 4, ref state, (uint)Marshal.SizeOf(state));
    }

    // Dynamically builds the processor-group-0 bitmask of all highest-EfficiencyClass cores (P-cores on hybrid CPUs).
    public static ulong GetPCoreAffinityMask() {
        uint len = 0;
        GetLogicalProcessorInformationEx(0, IntPtr.Zero, ref len); // RelationProcessorCore = 0
        if (len == 0) return 0UL;
        IntPtr buf = Marshal.AllocHGlobal((int)len);
        try {
            if (!GetLogicalProcessorInformationEx(0, buf, ref len)) return 0UL;
            byte maxEff = 0;
            int offset = 0;
            while (offset + 48 <= (int)len) {
                int rel = Marshal.ReadInt32(buf, offset);
                int size = Marshal.ReadInt32(buf, offset + 4);
                if (size < 48 || offset + size > (int)len) break;
                if (rel == 0) {
                    ushort groupCount = (ushort)Marshal.ReadInt16(buf, offset + 30);
                    ushort group = (ushort)Marshal.ReadInt16(buf, offset + 40);
                    if (groupCount > 0 && group == 0) {
                        byte effClass = Marshal.ReadByte(buf, offset + 9);
                        if (effClass > maxEff) maxEff = effClass;
                    }
                }
                offset += size;
            }
            ulong mask = 0UL;
            offset = 0;
            while (offset + 48 <= (int)len) {
                int rel = Marshal.ReadInt32(buf, offset);
                int size = Marshal.ReadInt32(buf, offset + 4);
                if (size < 48 || offset + size > (int)len) break;
                if (rel == 0) {
                    ushort groupCount = (ushort)Marshal.ReadInt16(buf, offset + 30);
                    ushort group = (ushort)Marshal.ReadInt16(buf, offset + 40);
                    byte effClass = Marshal.ReadByte(buf, offset + 9);
                    ulong coreMask = unchecked((ulong)Marshal.ReadInt64(buf, offset + 32));
                    if (groupCount > 0 && group == 0 && effClass == maxEff) {
                        mask |= coreMask;
                    }
                }
                offset += size;
            }
            return mask;
        } finally {
            Marshal.FreeHGlobal(buf);
        }
    }

    public static IntPtr MaskToIntPtr(ulong mask) {
        return new IntPtr(unchecked((long)mask));
    }
}
"@
}

[UInt64]$DetectedPCoreMask = [Win32BenchCtlV3]::GetPCoreAffinityMask()
if ($DetectedPCoreMask -eq [UInt64]0) {
    $DetectedPCoreMask = [UInt64]1
}

[UInt64]$ExplicitAffinityMask = [UInt64]0
if (-not [string]::IsNullOrWhiteSpace($AffinityMaskHex)) {
    $cleanHex = ($AffinityMaskHex.Trim() -replace '^0[xX]', '')
    $ExplicitAffinityMask = [Convert]::ToUInt64($cleanHex, 16)
    if ($ExplicitAffinityMask -eq [UInt64]0) {
        throw "Invalid AffinityMaskHex '$AffinityMaskHex' (must be non-zero hex mask, e.g. '0xFFFF' or '0xFF0000')."
    }
}
if ($CooldownSec -lt 0) {
    throw "CooldownSec must be >= 0."
}

$NormalizedPinPolicy = $PinPolicy.Trim().ToLowerInvariant()
if ($NormalizedPinPolicy -notin @("", "none", "pcore_phys", "pcore_smt", "compact")) {
    throw "Invalid PinPolicy '$PinPolicy'. Expected: '', 'none', 'pcore_phys', 'pcore_smt', or 'compact'."
}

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
if (($ThreadList | Sort-Object -Unique | Measure-Object).Count -ne $ThreadList.Count) {
    throw "Duplicate thread counts would overwrite raw reports."
}
$compileCmd = ""
$compileDb = Join-Path $ResolvedBuildDir "compile_commands.json"
if (Test-Path -LiteralPath $compileDb) {
    $entries = Get-Content -Raw -Encoding UTF8 -LiteralPath $compileDb | ConvertFrom-Json
    $spmvEntry = $entries | Where-Object { $_.file -like "*ComputeSPMV.cpp" } | Select-Object -First 1
    if ($spmvEntry) { $compileCmd = $spmvEntry.command }
}
if ($Variant -match '^v([0-4])_') {
    $requested = [int]$Matches[1]
    $compiled = if ($compileCmd -match '-DHPCG_SPMV_VARIANT=(\d+)\b') { [int]$Matches[1] } else { 0 }
    if (-not $compileCmd -or $compiled -ne $requested) {
        throw "Cannot verify $Variant in $compileDb. Rebuild the matching variant first."
    }
}
if ($Variant -match '^v[34]_pin_(.+)$' -and $Matches[1] -ne $NormalizedPinPolicy) {
    throw "Variant label '$Variant' does not match PinPolicy '$NormalizedPinPolicy'."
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
            throw "Duplicate run for $Variant at ${t}T would overwrite reports. Use a fresh OutDir."
        }
    }
} elseif ((-not $AppendToExistingCsv) -and (Test-Path $RawCsvPath)) {
    Remove-Item -LiteralPath $RawCsvPath -Force
}

# Collect reproducible metadata
$gitCommit = ((& git -C $RepoRoot rev-parse --short HEAD) -join "").Trim()
if ($LASTEXITCODE -ne 0) { throw "Failed to query git commit." }
$gitBranch = ((& git -C $RepoRoot rev-parse --abbrev-ref HEAD) -join "").Trim()
$gitStatusShort = @(& git -C $RepoRoot status --short)
$gitDirty = ($gitStatusShort.Count -gt 0)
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

$pCoreHex = "0x" + $DetectedPCoreMask.ToString("X")
$affinityPolicyDesc = if ($ExplicitAffinityMask -ne [UInt64]0) {
    "explicit:0x" + $ExplicitAffinityMask.ToString("X")
} elseif ($PinSingleThreadPCore) {
    "auto (1T->P-cores $pCoreHex, MT->all)"
} else {
    "os_default"
}

$meta = [ordered]@{
    timestamp               = (Get-Date -Format "yyyy-MM-ddTHH:mm:ssK")
    variant                 = $Variant
    git_commit              = $gitCommit
    git_branch              = $gitBranch
    git_dirty               = $gitDirty
    grid                    = "${Nx}x${Ny}x${Nz}"
    runtime_arg_sec         = $RuntimeSec
    repeats                 = $Repeats
    threads_list            = $ThreadList
    compiler                = $gppVer
    compile_cmd_spmv        = $compileCmd
    ac_plugged              = $acPlugged
    power_scheme            = $powerScheme
    power_overlay_ac        = $overlayAc
    disable_eco_qos         = $DisableEcoQoS
    pin_single_thread_pcore = $PinSingleThreadPCore
    detected_pcore_mask     = $pCoreHex
    cpu_affinity_policy     = $affinityPolicyDesc
    spmv_pin_policy         = if ($NormalizedPinPolicy -eq "") { "default" } else { $NormalizedPinPolicy }
    cooldown_sec            = $CooldownSec
    openmp_affinity_note    = "MinGW-w64 libgomp (winpthreads) does not support OMP_PROC_BIND/OMP_PLACES; unset to avoid ignored warnings. Hybrid-CPU stability uses Win32 SetProcessInformation(DisableEcoQoS) and dynamic P-core mask via GetLogicalProcessorInformationEx."
}
$MetaPath = Join-Path $ResolvedOutDir ("metadata_" + $Variant + ".json")
$metaJson = $meta | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($MetaPath, $metaJson + "`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Host "=== Standardized HPCG Benchmark ==="
Write-Host "Variant  : $Variant (commit $gitCommit on $gitBranch, dirty=$gitDirty)"
Write-Host "Grid     : ${Nx}x${Ny}x${Nz} | --rt=${RuntimeSec}s | Repeats=$Repeats | Threads=$($ThreadList -join ',')"
Write-Host "Power    : ac_plugged=$acPlugged | $powerScheme | overlay_ac='$overlayAc'"
Write-Host "SchedCtl : DisableEcoQoS=$DisableEcoQoS | Affinity=$affinityPolicyDesc | PinPolicy=$(if ($NormalizedPinPolicy -eq '') { 'default' } else { $NormalizedPinPolicy })"
Write-Host "OutDir   : $ResolvedOutDir"

# Save and sanitize OpenMP env vars (MinGW libgomp does not support affinity vars)
$savedOmpThreads = $env:OMP_NUM_THREADS
$savedOmpBind = $env:OMP_PROC_BIND
$savedOmpPlaces = $env:OMP_PLACES
$savedPinPolicy = $env:SPMV_PIN_POLICY
Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue
if ($NormalizedPinPolicy -ne "") {
    $env:SPMV_PIN_POLICY = $NormalizedPinPolicy
} else {
    Remove-Item Env:SPMV_PIN_POLICY -ErrorAction SilentlyContinue
}

$SavedReportPaths = New-Object System.Collections.Generic.List[string]

try {
    foreach ($t in $ThreadList) {
        for ($r = 1; $r -le $Repeats; $r++) {
            $runSubDir = Join-Path $ScratchDir ("${Variant}_t${t}_r${r}")
            if (Test-Path -LiteralPath $runSubDir) {
                $runSubDir += "_" + [guid]::NewGuid().ToString("N")
            }
            New-Item -ItemType Directory -Force -Path $runSubDir | Out-Null

            $env:OMP_NUM_THREADS = "$t"
            $ts = Get-Date -Format "yyyy-MM-ddTHH:mm:ss"
            Write-Host "`n[$ts] Running $Variant | threads=$t | repeat=$r/$Repeats ..."

            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = $ExePath
            $psi.Arguments = "$Nx $Ny $Nz --rt=$RuntimeSec"
            $psi.WorkingDirectory = $runSubDir
            $psi.UseShellExecute = $false

            $proc = [System.Diagnostics.Process]::Start($psi)
            try {
                if ($DisableEcoQoS) {
                    $ecoOk = [Win32BenchCtlV3]::DisableEcoQoS($proc.Handle)
                    if (-not $ecoOk) {
                        Write-Warning "Win32 DisableEcoQoS returned false for PID $($proc.Id)."
                    }
                }
                if ($ExplicitAffinityMask -ne [UInt64]0) {
                    $proc.ProcessorAffinity = [Win32BenchCtlV3]::MaskToIntPtr($ExplicitAffinityMask)
                } elseif ($PinSingleThreadPCore -and $t -eq 1) {
                    $proc.ProcessorAffinity = [Win32BenchCtlV3]::MaskToIntPtr($DetectedPCoreMask)
                }
                $proc.WaitForExit()
                $exitCode = $proc.ExitCode
            } finally {
                $proc.Dispose()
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
                --expect-threads $t --expect-grid $Nx $Ny $Nz `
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
            if ($CooldownSec -gt 0) {
                Start-Sleep -Seconds $CooldownSec
            }
        }
    }
} finally {
    if ($null -ne $savedOmpThreads) { $env:OMP_NUM_THREADS = $savedOmpThreads } else { Remove-Item Env:OMP_NUM_THREADS -ErrorAction SilentlyContinue }
    if ($null -ne $savedOmpBind) { $env:OMP_PROC_BIND = $savedOmpBind } else { Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue }
    if ($null -ne $savedOmpPlaces) { $env:OMP_PLACES = $savedOmpPlaces } else { Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue }
    if ($null -ne $savedPinPolicy) { $env:SPMV_PIN_POLICY = $savedPinPolicy } else { Remove-Item Env:SPMV_PIN_POLICY -ErrorAction SilentlyContinue }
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
