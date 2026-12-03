$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:TORCH_HOME = Join-Path $PSScriptRoot "cache/torch"
$env:HF_HOME = Join-Path $PSScriptRoot "cache/huggingface"
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot "cache/matplotlib"
& "$PSScriptRoot/.venv/Scripts/python.exe" -m streamlit run "$PSScriptRoot/app.py" --server.address 127.0.0.1 --server.port 8501
