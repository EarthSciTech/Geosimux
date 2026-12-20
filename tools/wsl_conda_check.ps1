<#
Geosimux: launcher for tools/wsl_conda_check.sh.

Run from PowerShell in the repository root:

    powershell -ExecutionPolicy Bypass -File tools\wsl_conda_check.ps1

It first checks that WSL has a Linux distribution installed (the WSL platform alone is not
enough), then runs the bash script inside the default distribution. Logs: build\wsl_check\.
#>
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root "build\wsl_check"
New-Item -ItemType Directory -Force $out | Out-Null
$distros = (wsl.exe --list --quiet 2>$null) -replace "`0", "" | Where-Object { $_.Trim() -ne "" }
if (-not $distros) {
    $msg = "WSL has no Linux distribution installed. Run 'wsl --install -d Ubuntu-24.04', finish the first-start prompt (create a Linux user), then rerun this script."
    $msg | Out-File (Join-Path $out "summary.txt") -Encoding utf8
    Write-Host $msg -ForegroundColor Red
    exit 1
}
Write-Host "WSL distributions: $($distros -join ', ')"
wsl.exe bash tools/wsl_conda_check.sh 2>&1 | Tee-Object -FilePath (Join-Path $out "launcher.log")
exit $LASTEXITCODE
