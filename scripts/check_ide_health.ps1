[CmdletBinding()]
param(
    [double]$WarnRamPct = 78.0,
    [double]$MaxRamPct = 85.0,
    [string]$JobsDir = "",
    [switch]$Json
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($JobsDir)) {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $JobsDir = Join-Path $repoRoot "data\runtime\guarded_jobs"
}

if (-not ("IdeHealthWin32" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class IdeHealthWin32 {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    public struct MEMORYSTATUSEX {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    public static MEMORYSTATUSEX ReadMemory() {
        var st = new MEMORYSTATUSEX();
        st.dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
        if (!GlobalMemoryStatusEx(ref st)) {
            throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        }
        return st;
    }
}
"@
}

$mem = [IdeHealthWin32]::ReadMemory()
$totalGb = [math]::Round($mem.ullTotalPhys / 1GB, 2)
$availGb = [math]::Round($mem.ullAvailPhys / 1GB, 2)
$usedPct = [math]::Round((($mem.ullTotalPhys - $mem.ullAvailPhys) * 100.0) / $mem.ullTotalPhys, 1)

$allProcs = Get-Process -ErrorAction SilentlyContinue
$idePatterns = @("antigravity", "language_server", "pylance", "omnisharp", "roslyn")
$ideProcs = @()
foreach ($p in $allProcs) {
    $nameLow = $p.ProcessName.ToLowerInvariant()
    $matched = $false
    foreach ($pat in $idePatterns) {
        if ($nameLow -like "*$pat*") { $matched = $true; break }
    }
    if ($matched) {
        $resp = $true
        try { $resp = [bool]$p.Responding } catch { $resp = $true }
        $ideProcs += [pscustomobject]@{
            name = $p.ProcessName
            pid = $p.Id
            rss_mb = [math]::Round($p.WorkingSet64 / 1MB, 1)
            responding = $resp
        }
    }
}

$topProcs = @(
    $allProcs |
    Sort-Object WorkingSet64 -Descending |
    Select-Object -First 6 |
    ForEach-Object {
        [pscustomobject]@{
            name = $_.ProcessName
            pid = $_.Id
            rss_mb = [math]::Round($_.WorkingSet64 / 1MB, 1)
        }
    }
)

$activeJobs = @()
if (Test-Path -LiteralPath $JobsDir) {
    foreach ($jf in (Get-ChildItem -LiteralPath $JobsDir -Filter "*.json" -ErrorAction SilentlyContinue)) {
        try {
            $meta = Get-Content -LiteralPath $jf.FullName -Raw | ConvertFrom-Json
            $alive = $false
            $rssMb = 0.0
            if ($meta.pid) {
                $gp = Get-Process -Id ([int]$meta.pid) -ErrorAction SilentlyContinue
                if ($gp) {
                    $alive = $true
                    $rssMb = [math]::Round($gp.WorkingSet64 / 1MB, 1)
                }
            }
            if ($alive -or $meta.status -eq "running") {
                $activeJobs += [pscustomobject]@{
                    job_id = $meta.job_id
                    pid = $meta.pid
                    alive = $alive
                    status = $meta.status
                    rss_mb = $rssMb
                    started_at_utc = $meta.started_at_utc
                    command = $meta.command
                    log_path = $meta.log_path
                }
            }
        } catch {}
    }
}

$ideUnresponsive = @($ideProcs | Where-Object { -not $_.responding }).Count
$ramStatus = if ($usedPct -ge $MaxRamPct) { "RED" } elseif ($usedPct -ge $WarnRamPct) { "YELLOW" } else { "GREEN" }
$safeToStart = ($ramStatus -ne "RED") -and ($ideUnresponsive -eq 0)

$report = [pscustomobject]@{
    timestamp_utc = [DateTime]::UtcNow.ToString("o")
    status = if ($safeToStart) { $ramStatus } else { "BLOCKED" }
    safe_to_start = $safeToStart
    ram = [pscustomobject]@{
        used_pct = $usedPct
        free_gb = $availGb
        total_gb = $totalGb
        warn_pct = $WarnRamPct
        max_pct = $MaxRamPct
    }
    ide_processes = $ideProcs
    ide_unresponsive_count = $ideUnresponsive
    active_guarded_jobs = $activeJobs
    top_memory_processes = $topProcs
}

if ($Json) {
    $report | ConvertTo-Json -Depth 6
} else {
    Write-Host ("IDE Health: {0} | safe_to_start={1} | RAM: {2}% used ({3} GB free / {4} GB total, max={5}%)" -f `
        $report.status, $safeToStart, $usedPct, $availGb, $totalGb, $MaxRamPct)
    Write-Host ("IDE / Language Server processes: {0} found ({1} unresponsive)" -f $ideProcs.Count, $ideUnresponsive)
    if ($ideProcs.Count -gt 0) {
        $ideProcs | Format-Table -AutoSize | Out-String | Write-Host
    }
    Write-Host "Top 6 RAM consumers:"
    $topProcs | Format-Table -AutoSize | Out-String | Write-Host
    if ($activeJobs.Count -gt 0) {
        Write-Host "Tracked guarded jobs:"
        $activeJobs | Format-Table job_id, pid, alive, status, rss_mb -AutoSize | Out-String | Write-Host
    }
}

if (-not $safeToStart) { exit 2 }
exit 0
