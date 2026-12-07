# ApexSearch Automated Setup Script for Windows (CUDA + uv/venv)
$ErrorActionPreference = "Stop"

Write-Host "=== ApexSearch Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Host "Creating .venv with uv..." -ForegroundColor Yellow
        uv venv .venv --python 3.11
    } else {
        Write-Host "Creating .venv with python -m venv..." -ForegroundColor Yellow
        python -m venv .venv
    }
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "Installing CUDA-enabled PyTorch (for NVIDIA GPU acceleration)..." -ForegroundColor Yellow
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $VenvPython torch --index-url https://download.pytorch.org/whl/cu124
    Write-Host "Installing ApexSearch dependencies..." -ForegroundColor Yellow
    uv pip install --python $VenvPython -r requirements.txt
    uv pip install --python $VenvPython -e . --no-deps
} else {
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    & $VenvPython -m pip install -r requirements.txt
    & $VenvPython -m pip install -e . --no-deps
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (edit .env to add API keys if desired)." -ForegroundColor Green
}

Write-Host "Checking detected hardware..." -ForegroundColor Cyan
& $VenvPython -m apexsearch hardware

Write-Host "Indexing initial local knowledge_base/..." -ForegroundColor Cyan
& $VenvPython -m apexsearch index

Write-Host "`nSetup complete! Run .\run.ps1 to launch the Web UI." -ForegroundColor Green
