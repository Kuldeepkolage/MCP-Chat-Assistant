# Read-only RAM report: total, used, available RAM and the 15 largest processes by working set.
# Does not kill, stop, or modify any process.

$ErrorActionPreference = "Stop"

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class RamInfo {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    public class MEMORYSTATUSEX {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
        public MEMORYSTATUSEX() {
            this.dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
        }
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GlobalMemoryStatusEx([In, Out] MEMORYSTATUSEX lpBuffer);
}
"@

$mem = New-Object RamInfo+MEMORYSTATUSEX
if (-not [RamInfo]::GlobalMemoryStatusEx($mem)) {
    throw "GlobalMemoryStatusEx failed."
}

$gb = 1024 * 1024 * 1024
$totalGb = [math]::Round($mem.ullTotalPhys / $gb, 2)
$availGb = [math]::Round($mem.ullAvailPhys / $gb, 2)
$usedGb = [math]::Round($totalGb - $availGb, 2)

Write-Host "Host RAM: Total=$totalGb GB | Used=$usedGb GB | Available=$availGb GB"
if ($availGb -lt 8.0) {
    Write-Host "WARNING: Available RAM is below 8.00 GB. Loading llama3.1 needs ~6.7 GB; close Chrome/IDE before running live smoke."
}

Write-Host ""
Write-Host "Top 15 Processes by Working Set:"
Get-Process |
    Sort-Object -Property WorkingSet64 -Descending |
    Select-Object -First 15 `
        @{Name = "ProcessName"; Expression = { $_.ProcessName } }, `
        @{Name = "PID"; Expression = { $_.Id } }, `
        @{Name = "WorkingSet_MB"; Expression = { [math]::Round($_.WorkingSet64 / 1MB, 1) } } |
    Format-Table -AutoSize
