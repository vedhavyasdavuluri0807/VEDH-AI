# Setup isolated Python virtual environment and install dependencies for VEDH-AI
param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment in .venv..."
    python -m venv .venv
}

$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

if ($CpuOnly) {
    & $py -m pip install torch numpy pytest
} else {
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "CUDA 12.6 wheel unavailable; falling back to default PyPI torch."
        & $py -m pip install torch
    }
    & $py -m pip install numpy pytest
}

& $py main.py info --config configs/default.json

