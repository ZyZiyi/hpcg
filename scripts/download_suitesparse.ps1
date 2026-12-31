<#
.SYNOPSIS
  Download and extract SuiteSparse Matrix Collection (.mtx) files.
.DESCRIPTION
  Downloads .tar.gz archives (default: AMD/G3_circuit, Boeing/pwtk, SNAP/wiki-Talk),
  auto-detects the Windows system proxy for curl.exe (with Invoke-WebRequest fallback),
  extracts the primary <Name>.mtx into data\suitesparse\<Name>\<Name>.mtx, and logs
  file size and SHA256. Checks the three course matrices against docs/data_sources.md.
#>
[CmdletBinding()]
param(
    [string]$Matrices = "AMD/G3_circuit,Boeing/pwtk,SNAP/wiki-Talk",
    [string]$DataDir = "data\suitesparse",
    [switch]$VerifyOnly,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedDataDir = if ([System.IO.Path]::IsPathRooted($DataDir)) { $DataDir } else { Join-Path $RepoRoot $DataDir }
if ($VerifyOnly -and $Force) { throw "VerifyOnly and Force are mutually exclusive." }
if (-not $VerifyOnly) { New-Item -ItemType Directory -Force -Path $ResolvedDataDir | Out-Null }

$MatrixList = @($Matrices -split "[,\s;]+" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if ($MatrixList.Count -eq 0) {
    throw "Matrices list cannot be empty."
}

$HasCurl = $null -ne (Get-Command "curl.exe" -ErrorAction SilentlyContinue)
$ExpectedMtxHashes = @{
    "AMD/G3_circuit" = "CCAF9972EBE3F24731CEC7295F281BDCA59F31CB084663EF1011F0194A26A101"
    "Boeing/pwtk"    = "B96F7A0D851DDD65D6A833DCD13F32BAD39A273018E00163B890500316F48DFA"
    "SNAP/wiki-Talk" = "6C7F3C21BBA142109FEE12D5304C90D80D29464E3C6167A06251EC8D1538F7E7"
}

function Get-CheckedMatrixHash([string]$Matrix, [string]$File) {
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $File).Hash
    if (-not $ExpectedMtxHashes.ContainsKey($Matrix)) {
        Write-Warning "No reference SHA256 for $Matrix. Reporting hash only."
    } elseif ($hash -ne $ExpectedMtxHashes[$Matrix]) {
        throw "SHA256 mismatch for $Matrix at '$File': expected $($ExpectedMtxHashes[$Matrix]), got $hash."
    }
    return $hash
}

$SysProxy = [System.Net.WebRequest]::GetSystemWebProxy()

foreach ($spec in $MatrixList) {
    $parts = $spec.Trim() -split "/"
    if ($spec -notmatch '^[a-z0-9_-][a-z0-9_.-]*/[a-z0-9_-][a-z0-9_.-]*$') {
        throw "Invalid matrix spec '$spec' (expected Group/Name, e.g. AMD/G3_circuit)."
    }
    $group = $parts[0]
    $name = $parts[1]
    $targetDir = Join-Path $ResolvedDataDir $name
    $targetMtx = Join-Path $targetDir ($name + ".mtx")
    $archivePath = Join-Path $targetDir ($name + ".tar.gz")
    $url = "https://suitesparse-collection-website.herokuapp.com/MM/$group/$name.tar.gz"

    if ($VerifyOnly -and -not (Test-Path -LiteralPath $targetMtx -PathType Leaf)) {
        throw "Missing $targetMtx. Run scripts/download_suitesparse.ps1 first."
    }
    if (-not $VerifyOnly) { New-Item -ItemType Directory -Force -Path $targetDir | Out-Null }

    if ((Test-Path $targetMtx) -and (-not $Force)) {
        $info = Get-Item $targetMtx
        $hash = Get-CheckedMatrixHash $spec $targetMtx
        Write-Host ("[SKIP] {0}: already exists ({1:N0} bytes, SHA256={2})" -f $spec, $info.Length, $hash)
        continue
    }

    if (-not (Get-Command "tar.exe" -ErrorAction SilentlyContinue)) {
        throw "Required tool 'tar.exe' was not found on PATH."
    }
    Write-Host "`n[DOWNLOAD] $spec from $url ..."
    $uriObj = [System.Uri]$url
    $proxyUri = $SysProxy.GetProxy($uriObj)
    $useProxy = ($null -ne $proxyUri -and (-not $SysProxy.IsBypassed($uriObj)) -and ($proxyUri.AbsoluteUri -ne $uriObj.AbsoluteUri))

    $downloaded = $false
    if ($HasCurl) {
        $curlArgs = @("-f", "-L", "--retry", "3", "--connect-timeout", "20", "-o", $archivePath)
        if ($useProxy) {
            Write-Host "  Using system proxy: $($proxyUri.AbsoluteUri)"
            $curlArgs += @("-x", $proxyUri.AbsoluteUri)
        }
        $curlArgs += $url
        & curl.exe @curlArgs
        if ($LASTEXITCODE -eq 0 -and (Test-Path $archivePath)) {
            $downloaded = $true
        } else {
            Write-Warning "curl.exe failed (exit code $LASTEXITCODE) for $spec; trying Invoke-WebRequest fallback..."
        }
    }

    if (-not $downloaded) {
        try {
            $iwrParams = @{
                Uri             = $url
                OutFile         = $archivePath
                UseBasicParsing = $true
                TimeoutSec      = 300
            }
            if ($useProxy) {
                $iwrParams["Proxy"] = $proxyUri.AbsoluteUri
            }
            Invoke-WebRequest @iwrParams
            if (Test-Path $archivePath) {
                $downloaded = $true
            }
        } catch {
            Write-Error "Failed to download $spec from $url : $($_.Exception.Message)"
            throw
        }
    }

    $tarInfo = Get-Item $archivePath
    $tarHash = (Get-FileHash -Algorithm SHA256 -Path $archivePath).Hash
    Write-Host ("  Archive: {0:N0} bytes | SHA256={1}" -f $tarInfo.Length, $tarHash)

    $extractTmp = Join-Path $targetDir ("_extract_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $extractTmp | Out-Null

    & tar.exe -xzf $archivePath -C $extractTmp
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe extraction failed for $archivePath (exit code $LASTEXITCODE)."
    }

    $foundMtx = Get-ChildItem -Path $extractTmp -Recurse -Filter ($name + ".mtx") | Select-Object -First 1
    if (-not $foundMtx) {
        $foundMtx = Get-ChildItem -Path $extractTmp -Recurse -Filter "*.mtx" | Sort-Object Length -Descending | Select-Object -First 1
    }
    if (-not $foundMtx) {
        throw "No .mtx file found inside archive $archivePath."
    }

    # Verify before replacing an existing copy, including when -Force is used.
    $mtxHash = Get-CheckedMatrixHash $spec $foundMtx.FullName
    Move-Item -Force -LiteralPath $foundMtx.FullName -Destination $targetMtx
    Remove-Item -Recurse -Force -LiteralPath $extractTmp

    $mtxInfo = Get-Item $targetMtx
    Write-Host ("  [OK] Extracted: {0} ({1:N0} bytes | SHA256={2})" -f $targetMtx, $mtxInfo.Length, $mtxHash)
}

Write-Host "`nSuiteSparse download complete."
