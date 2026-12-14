[CmdletBinding()]
param(
    [string]$JobId = "",
    [switch]$All,
    [string]$JobsDir = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($JobsDir)) {
    $JobsDir = Join-Path $repoRoot "data\runtime\guarded_jobs"
}

if (-not $All -and [string]::IsNullOrWhiteSpace($JobId)) {
    Write-Error "Specify -JobId <id> or -All."
    exit 1
}

if (-not (Test-Path -LiteralPath $JobsDir)) {
    Write-Host "No guarded jobs directory found at $JobsDir."
    exit 0
}

function Stop-SafePid {
    param([int]$TargetPid)
    if ($TargetPid -le 0) { return $false }
    $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    $nameLow = $proc.ProcessName.ToLowerInvariant()
    if ($nameLow -like "*antigravity*" -or $nameLow -like "*language_server*") {
        throw "Refusing to stop protected IDE/language-server process PID=$TargetPid ($($proc.ProcessName))"
    }
    & taskkill.exe /PID $TargetPid /T /F 2>&1 | Out-Null
    return $true
}

$targets = @()
if ($All) {
    $targets = @(Get-ChildItem -LiteralPath $JobsDir -Filter "*.json" -ErrorAction SilentlyContinue)
} else {
    $candidate = Join-Path $JobsDir "$JobId.json"
    if (Test-Path -LiteralPath $candidate) {
        $targets = @(Get-Item -LiteralPath $candidate)
    } else {
        Write-Error "Guarded job '$JobId' not found at $candidate."
        exit 1
    }
}

$summary = @()
foreach ($jf in $targets) {
    $meta = Get-Content -LiteralPath $jf.FullName -Raw | ConvertFrom-Json
    $killedWorker = $false
    $killedWatchdog = $false
    if ($meta.watchdog_pid) {
        $killedWatchdog = Stop-SafePid -TargetPid ([int]$meta.watchdog_pid)
    }
    if ($meta.pid) {
        $killedWorker = Stop-SafePid -TargetPid ([int]$meta.pid)
    }
    $map = @{}
    foreach ($prop in $meta.PSObject.Properties) { $map[$prop.Name] = $prop.Value }
    if ($killedWorker -or $map["status"] -eq "running") {
        $map["status"] = if ($killedWorker) { "killed_by_operator" } else { "exited" }
        $map["ended_at_utc"] = [DateTime]::UtcNow.ToString("o")
        $map["updated_at_utc"] = [DateTime]::UtcNow.ToString("o")
        $tmp = "$($jf.FullName).tmp"
        ($map | ConvertTo-Json -Depth 6) | Set-Content -LiteralPath $tmp -Encoding UTF8
        Move-Item -LiteralPath $tmp -Destination $jf.FullName -Force
    }
    $summary += [pscustomobject]@{
        job_id = $meta.job_id
        pid = $meta.pid
        killed_worker = $killedWorker
        killed_watchdog = $killedWatchdog
        final_status = $map["status"]
    }
}

$summary | ConvertTo-Json -Depth 4
exit 0
