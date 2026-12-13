# Starts a single local Ollama server with Intel Iris Xe Vulkan GPU offload
# for this process only (does not modify User/Machine environment variables),
# and tees server output to logs/ollama_server.log.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

$alreadyRunning = $false
try {
    $null = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 2 -UseBasicParsing
    $alreadyRunning = $true
} catch {
    $alreadyRunning = $false
}

if ($alreadyRunning) {
    Write-Host "Ollama server is already running on http://127.0.0.1:11434. Reusing existing instance."
    exit 0
}

$LogDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "ollama_server.log"

$env:OLLAMA_IGPU_ENABLE = "1"
$env:OLLAMA_VULKAN = "1"

Write-Host "Starting Ollama with OLLAMA_IGPU_ENABLE=1 and OLLAMA_VULKAN=1 (process-local), teeing to $LogFile..."
& ollama serve 2>&1 | Tee-Object -FilePath $LogFile
