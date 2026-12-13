$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment python not found at '$VenvPy'. Create .venv and install dependencies first."
    exit 1
}

& $VenvPy -m evals.retrieval_eval @args
exit $LASTEXITCODE
