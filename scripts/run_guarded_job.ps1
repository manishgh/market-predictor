[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$FilePath,
    [string]$Arguments = "",
    [string]$WorkingDirectory = "",
    [string]$JobName = "job",
    [double]$MaxRamPct = 85.0,
    [double]$MaxRssMb = 3072.0,
    [int]$PollSeconds = 3,
    [int]$MaxConsecutiveBreaches = 2,
    [string]$JobsDir = "",
    [switch]$NoWatchdog,
    [switch]$InternalWatchdogMode,
    [string]$InternalJobFile = ""
)

$ErrorActionPreference = "Stop"

$scriptsDir = $PSScriptRoot
$repoRoot = Split-Path -Parent $scriptsDir
if ([string]::IsNullOrWhiteSpace($JobsDir)) {
    $JobsDir = Join-Path $repoRoot "data\runtime\guarded_jobs"
}
if ([string]::IsNullOrWhiteSpace($WorkingDirectory)) {
    $WorkingDirectory = $repoRoot
}
$healthScript = Join-Path $scriptsDir "check_ide_health.ps1"

function Update-JobJson {
    param([string]$Path, [hashtable]$Patch)
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $raw = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    $map = @{}
    foreach ($prop in $raw.PSObject.Properties) { $map[$prop.Name] = $prop.Value }
    foreach ($k in $Patch.Keys) { $map[$k] = $Patch[$k] }
    $map["updated_at_utc"] = [DateTime]::UtcNow.ToString("o")
    $tmp = "$Path.tmp"
    ($map | ConvertTo-Json -Depth 6) | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Invoke-TreeKill {
    param([int]$TargetPid)
    $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if (-not $proc) { return }
    $nameLow = $proc.ProcessName.ToLowerInvariant()
    if ($nameLow -like "*antigravity*" -or $nameLow -like "*language_server*") {
        throw "Refusing to terminate protected IDE/language-server process PID=$TargetPid ($($proc.ProcessName))"
    }
    & taskkill.exe /PID $TargetPid /T /F 2>&1 | Out-Null
}

# ---- Internal detached watchdog mode ----
if ($InternalWatchdogMode) {
    if ([string]::IsNullOrWhiteSpace($InternalJobFile) -or -not (Test-Path -LiteralPath $InternalJobFile)) {
        exit 0
    }
    $meta = Get-Content -LiteralPath $InternalJobFile -Raw | ConvertFrom-Json
    $workerPid = [int]$meta.pid
    $ramLimit = [double]$meta.max_ram_pct
    $rssLimit = [double]$meta.max_rss_mb
    $breaches = 0
    while ($true) {
        Start-Sleep -Seconds ([math]::Max(1, $PollSeconds))
        $proc = Get-Process -Id $workerPid -ErrorAction SilentlyContinue
        if (-not $proc) {
            $cur = Get-Content -LiteralPath $InternalJobFile -Raw | ConvertFrom-Json
            if ($cur.status -eq "running") {
                Update-JobJson -Path $InternalJobFile -Patch @{
                    status = "exited"
                    ended_at_utc = [DateTime]::UtcNow.ToString("o")
                }
            }
            exit 0
        }
        $workerRssMb = [math]::Round($proc.WorkingSet64 / 1MB, 1)
        $healthOut = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $healthScript -MaxRamPct $ramLimit -JobsDir $JobsDir -Json 2>$null
        $health = $null
        try { $health = ($healthOut | Out-String) | ConvertFrom-Json } catch {}
        $ramUsed = if ($health) { [double]$health.ram.used_pct } else { 0.0 }
        $ideBad = if ($health) { [int]$health.ide_unresponsive_count } else { 0 }

        $reason = $null
        if ($workerRssMb -ge $rssLimit) {
            $reason = "killed_rss_guard"
        } elseif ($ramUsed -ge $ramLimit) {
            $reason = "killed_ram_guard"
        } elseif ($ideBad -gt 0) {
            $reason = "killed_ide_unresponsive"
        }

        if ($reason) {
            $breaches++
            if ($breaches -ge $MaxConsecutiveBreaches) {
                Invoke-TreeKill -TargetPid $workerPid
                Update-JobJson -Path $InternalJobFile -Patch @{
                    status = $reason
                    kill_reason = ("{0}: host_ram={1}% (limit={2}%), worker_rss={3}MB (limit={4}MB), ide_unresponsive={5}" -f `
                        $reason, $ramUsed, $ramLimit, $workerRssMb, $rssLimit, $ideBad)
                    ended_at_utc = [DateTime]::UtcNow.ToString("o")
                }
                exit 0
            }
        } else {
            $breaches = 0
        }
    }
}

# ---- Pre-flight IDE & host headroom check ----
$preOut = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $healthScript -MaxRamPct $MaxRamPct -JobsDir $JobsDir -Json
$preRc = $LASTEXITCODE
if ($preRc -ne 0) {
    Write-Error "Refusing to launch external job '$JobName': host RAM or IDE headroom check failed.`n$($preOut | Out-String)"
    exit 2
}

New-Item -ItemType Directory -Force -Path $JobsDir | Out-Null
$safeName = ($JobName -replace '[^a-zA-Z0-9_-]', '_')
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$shortGuid = ([Guid]::NewGuid().ToString("N")).Substring(0, 6)
$jobId = "${safeName}_${stamp}_${shortGuid}"
$jobFile = Join-Path $JobsDir "$jobId.json"
$stdoutLog = Join-Path $JobsDir "$jobId.out.log"
$stderrLog = Join-Path $JobsDir "$jobId.err.log"

$startParams = @{
    FilePath = $FilePath
    WorkingDirectory = $WorkingDirectory
    WindowStyle = "Hidden"
    RedirectStandardOutput = $stdoutLog
    RedirectStandardError = $stderrLog
    PassThru = $true
}
if (-not [string]::IsNullOrWhiteSpace($Arguments)) {
    $startParams["ArgumentList"] = $Arguments
}

$worker = Start-Process @startParams
try {
    $worker.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal
} catch {}

$watchdogPid = $null
$record = [ordered]@{
    job_id = $jobId
    job_name = $JobName
    pid = $worker.Id
    watchdog_pid = $null
    command = ("{0} {1}" -f $FilePath, $Arguments).Trim()
    working_directory = $WorkingDirectory
    stdout_log = $stdoutLog
    stderr_log = $stderrLog
    log_path = $stdoutLog
    status = "running"
    priority = "BelowNormal"
    max_ram_pct = $MaxRamPct
    max_rss_mb = $MaxRssMb
    started_at_utc = [DateTime]::UtcNow.ToString("o")
    updated_at_utc = [DateTime]::UtcNow.ToString("o")
}
($record | ConvertTo-Json -Depth 6) | Set-Content -LiteralPath $jobFile -Encoding UTF8

if (-not $NoWatchdog) {
    $wdArgs = @(
        "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", "`"$PSCommandPath`"",
        "-FilePath", "`"watchdog`"",
        "-InternalWatchdogMode",
        "-InternalJobFile", "`"$jobFile`"",
        "-JobsDir", "`"$JobsDir`"",
        "-PollSeconds", "$PollSeconds",
        "-MaxConsecutiveBreaches", "$MaxConsecutiveBreaches"
    ) -join " "
    $wd = Start-Process -FilePath "powershell.exe" -ArgumentList $wdArgs -WindowStyle Hidden -PassThru
    try { $wd.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal } catch {}
    $watchdogPid = $wd.Id
    Update-JobJson -Path $jobFile -Patch @{ watchdog_pid = $watchdogPid }
}

$result = [pscustomobject]@{
    job_id = $jobId
    pid = $worker.Id
    watchdog_pid = $watchdogPid
    status = "running"
    stdout_log = $stdoutLog
    stderr_log = $stderrLog
    job_file = $jobFile
    kill_command = ("powershell -NoProfile -ExecutionPolicy Bypass -File `"{0}`" -JobId {1}" -f (Join-Path $scriptsDir "stop_guarded_job.ps1"), $jobId)
}
$result | ConvertTo-Json -Depth 4
exit 0
