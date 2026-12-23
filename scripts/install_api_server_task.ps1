[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$ProjectDir = ""
)

# Keeps the read-only prediction API running on 127.0.0.1:8000 for trading_flow's pages.
$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($ProjectDir)) {
    $ProjectDir = Split-Path -Parent $PSScriptRoot
}
$root = (Resolve-Path -LiteralPath $ProjectDir).Path
$runner = Join-Path $root "scripts\start_api_server.ps1"
foreach ($required in @($runner, (Join-Path $root ".venv\Scripts\python.exe"))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Cannot install the API server task; missing file: $required"
    }
}

$taskName = "MarketPredictorApiServer"
$existing = Get-ScheduledTask -TaskName $taskName -TaskPath "\" -ErrorAction SilentlyContinue
if ($existing -and $existing.State -eq "Running") {
    throw "Stop the existing $taskName task before replacing it."
}

if ($PSCmdlet.ShouldProcess($root, "Install the prediction API task ($taskName, at sign-in)")) {
    $user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $logDir = Join-Path $root "data\runtime\api_logs"
    $action = New-ScheduledTaskAction `
        -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
        -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$runner`" -ProjectDir `"$root`" -LogDir `"$logDir`"" `
        -WorkingDirectory $root
    # The second trigger starts the server again within five minutes if it ever stops; IgnoreNew skips it while it runs.
    $triggers = @(
        (New-ScheduledTaskTrigger -AtLogOn -User $user),
        (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5))
    )
    $settings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero)
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask `
        -TaskName $taskName `
        -TaskPath "\" `
        -Action $action `
        -Trigger $triggers `
        -Settings $settings `
        -Principal $principal `
        -Description "Read-only prediction API on 127.0.0.1:8000 (research_only=true, actionable=false). It reads saved files and places no orders." `
        -Force | Out-Null
    Write-Output "Installed $taskName (at sign-in, checked every 5 minutes). Logs: $logDir"
}
