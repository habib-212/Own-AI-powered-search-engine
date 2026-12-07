# Launch ApexSearch Web UI & API Server
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Virtual environment not found. Running setup.ps1 first..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "setup.ps1")
}

Write-Host "Starting ApexSearch at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& $VenvPython -m apexsearch serve
