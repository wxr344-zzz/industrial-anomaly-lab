$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:TORCH_HOME = Join-Path $PSScriptRoot "cache/torch"
$env:HF_HOME = Join-Path $PSScriptRoot "cache/huggingface"
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot "cache/matplotlib"
& "$PSScriptRoot/.venv/Scripts/python.exe" "$PSScriptRoot/scripts/experiment.py" --model both
if ($LASTEXITCODE -ne 0) { throw "Training failed. Check the error above." }
