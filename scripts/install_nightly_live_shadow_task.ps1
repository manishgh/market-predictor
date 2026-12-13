[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$ProjectDir = "",
    [ValidatePattern('^([01][0-9]|2[0-3]):[0-5][0-9]$')][string]$At = "22:45"
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($ProjectDir)) {
    $ProjectDir = Split-Path -Parent $PSScriptRoot
}
$root = (Resolve-Path -LiteralPath $ProjectDir).Path
$runner = Join-Path $root "scripts\run_nightly_live_shadow.ps1"
foreach ($required in @(
    $runner,
    (Join-Path $root ".venv\Scripts\python.exe"),
    (Join-Path $root "configs\runs\free_data_collectors.toml"),
    (Join-Path $root "configs\runs\midcap_liquid.toml"),
    (Join-Path $root "configs\runs\sp500_two_signal.toml"),
    (Join-Path $root "configs\runs\exclusions.toml")
)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Cannot install nightly live shadow task; missing file: $required"
    }
}

$taskName = "MarketPredictorNightlyLiveShadow"
$existing = @(Get-ScheduledTask | Where-Object { $_.TaskName -eq $taskName -and $_.TaskPath -eq "\" })
foreach ($task in $existing) {
    if ($task.State -eq "Running") {
        throw "Stop the existing $taskName job before updating its schedule."
    }
}

if ($PSCmdlet.ShouldProcess($root, "Install nightly 3-cohort live shadow scoring task ($taskName at $At)")) {
    $backup = Join-Path $root ("data\runtime\scheduler_migrations\" + (Get-Date -Format "yyyyMMddTHHmmss"))
    New-Item -ItemType Directory -Path $backup -Force | Out-Null
    foreach ($task in $existing) {
        Export-ScheduledTask -TaskName $task.TaskName -TaskPath $task.TaskPath |
            Out-File -LiteralPath (Join-Path $backup ($task.TaskName + ".xml")) -Encoding utf8
    }

    $arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$runner`" -ProjectDir `"$root`""
    $action = New-ScheduledTaskAction `
        -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
        -Argument $arguments `
        -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $At
    $settings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -MultipleInstances IgnoreNew `
        -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 20) `
        -ExecutionTimeLimit (New-TimeSpan -Hours 2)
    $principal = New-ScheduledTaskPrincipal `
        -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive `
        -RunLevel Limited

    Register-ScheduledTask `
        -TaskName $taskName `
        -TaskPath "\" `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Principal $principal `
        -Description "Nightly free-feeds refresh and SHA-256 three-cohort live shadow snapshot (sp500, midcap_liquid, catalyst_earnings; research_only=true, actionable=false)." `
        -Force | Out-Null

    $installed = Get-ScheduledTask -TaskName $taskName -TaskPath "\"
    if ($installed.Actions[0].Arguments -ne $action.Arguments) {
        throw "New task verification failed."
    }
    Write-Output "Installed $taskName (Mon-Fri at $At local time). Backup: $backup"
}
