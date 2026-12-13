$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment python not found at '$VenvPy'. Create .venv and install dependencies first."
    exit 1
}

try {
    $null = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 2 -UseBasicParsing
} catch {
    Write-Error "Ollama server is not answering on http://127.0.0.1:11434. Start it first with .\scripts\start_ollama_gpu.ps1."
    exit 1
}

Write-Host "REMINDER: Close Chrome and your IDE before running live llama3.1 to free shared RAM."
& $VenvPy (Join-Path $RepoRoot "scripts\live_smoke.py") @args
exit $LASTEXITCODE
