param([switch]$SkipData)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP = Join-Path $PSScriptRoot "cache/tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot "cache/pip"
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
if (-not (Test-Path "$PSScriptRoot/.venv/Scripts/python.exe")) { python -m venv "$PSScriptRoot/.venv" }
& "$PSScriptRoot/.venv/Scripts/python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }
& "$PSScriptRoot/.venv/Scripts/python.exe" -m pip install -r "$PSScriptRoot/requirements.txt" -c "$PSScriptRoot/requirements-lock.txt"
if ($LASTEXITCODE -ne 0) { throw "Dependency install failed" }
if ($SkipData) { return }
& "$PSScriptRoot/.venv/Scripts/python.exe" "$PSScriptRoot/scripts/download_data.py"
if ($LASTEXITCODE -ne 0) { throw "Dataset download failed" }
