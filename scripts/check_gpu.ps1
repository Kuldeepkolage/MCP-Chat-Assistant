# Verifies Ollama GPU placement, RAM usage, and Vulkan/Iris Xe log evidence.

$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "=== ollama ps ==="
$psOut = & ollama ps 2>&1 | Out-String
Write-Host $psOut

Write-Host "=== Host RAM ==="
$os = Get-CimInstance Win32_OperatingSystem
$totalGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$freeGB  = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$usedGB  = [math]::Round($totalGB - $freeGB, 2)
Write-Host ("Total: {0} GB | Used: {1} GB | Available: {2} GB" -f $totalGB, $usedGB, $freeGB)

$candidateLogs = @(
    (Join-Path $RepoRoot "logs\ollama_server.log"),
    (Join-Path $env:LOCALAPPDATA "Ollama\server.log")
) | Where-Object { Test-Path $_ }

$hasVulkanDll = $false
$hasIrisXe    = $false
$hasOffload   = $false

foreach ($logPath in $candidateLogs) {
    Write-Host "=== Ollama Log Check ($logPath) ==="
    $tail = Get-Content $logPath -Tail 500 -ErrorAction SilentlyContinue
    if ($tail | Select-String -Pattern "ggml-vulkan\.dll" -Quiet) { $hasVulkanDll = $true }
    if ($tail | Select-String -Pattern "Iris\(R\) Xe|library=Vulkan" -Quiet) { $hasIrisXe = $true }
    if ($tail | Select-String -Pattern "offloaded 33/33 layers" -Quiet) { $hasOffload = $true }
}

Write-Host "ggml-vulkan.dll found: $hasVulkanDll"
Write-Host "Iris Xe / Vulkan detected: $hasIrisXe"
Write-Host "offloaded 33/33 layers found: $hasOffload"

$modelLoaded = ($psOut -match "llama3\.1")
$psGpu = ($psOut -match "100%\s+GPU")
Write-Host "ollama ps shows 100% GPU: $psGpu"

if (-not $modelLoaded) {
    Write-Host "RESULT: WARN (no model currently loaded in ollama ps)"
    exit 0
}

if ($psGpu -and $hasVulkanDll -and $hasIrisXe -and $hasOffload) {
    Write-Host "RESULT: PASS"
    exit 0
} else {
    Write-Host "RESULT: FAIL"
    exit 1
}
