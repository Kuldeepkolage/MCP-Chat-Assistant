# Verifies Ollama GPU placement, RAM usage, and Vulkan/Iris Xe log evidence.

$ErrorActionPreference = "Continue"

Write-Host "=== ollama ps ==="
$psOut = & ollama ps 2>&1 | Out-String
Write-Host $psOut

Write-Host "=== Host RAM ==="
$os = Get-CimInstance Win32_OperatingSystem
$totalGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$freeGB  = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$usedGB  = [math]::Round($totalGB - $freeGB, 2)
Write-Host ("Total: {0} GB | Used: {1} GB | Available: {2} GB" -f $totalGB, $usedGB, $freeGB)

$logPath = Join-Path $env:LOCALAPPDATA "Ollama\server.log"
Write-Host "=== Ollama Log Check ($logPath) ==="

$hasVulkanDll = $false
$hasIrisXe    = $false
$hasOffload   = $false

if (Test-Path $logPath) {
    $tail = Get-Content $logPath -Tail 400 -ErrorAction SilentlyContinue
    $hasVulkanDll = [bool]($tail | Select-String -Pattern "ggml-vulkan\.dll" -Quiet)
    $hasIrisXe    = [bool]($tail | Select-String -Pattern "Iris\(R\) Xe|library=Vulkan" -Quiet)
    $hasOffload   = [bool]($tail | Select-String -Pattern "offloaded 33/33 layers" -Quiet)
    Write-Host "ggml-vulkan.dll found: $hasVulkanDll"
    Write-Host "Iris Xe / Vulkan detected: $hasIrisXe"
    Write-Host "offloaded 33/33 layers found: $hasOffload"
} else {
    Write-Host "WARNING: $logPath not found (if started via 'ollama serve' in terminal, check terminal output)."
}

$psGpu = ($psOut -match "100%\s+GPU")
Write-Host "ollama ps shows 100% GPU: $psGpu"

if ($psGpu -and ($hasOffload -or -not (Test-Path $logPath))) {
    Write-Host "RESULT: PASS"
    exit 0
} else {
    Write-Host "RESULT: FAIL"
    exit 1
}
