[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Mandatory)][string]$ProjectDir,
    [Parameter(Mandatory)][string]$PythonExe,
    [Parameter(Mandatory)][string]$RosterRoot,
    [Parameter(Mandatory)][string]$TradingFlowDb,
    [Parameter(Mandatory)][string]$D3Signoff,
    [Parameter(Mandatory)][string]$OutputDir,
    [Parameter(Mandatory)][string]$LeasePath,
    [Parameter(Mandatory)][ValidateRange(1, 100000)][int]$MaxRequestsPerMinute
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ProjectDir).ProviderPath
$python = (Resolve-Path -LiteralPath $PythonExe).ProviderPath
$roster = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RosterRoot)
$db = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($TradingFlowDb)
$signoff = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($D3Signoff)
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
$lease = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($LeasePath)
$runner = Join-Path $root 'scripts\run_preclose_capture_task.ps1'
$module = Join-Path $root 'src\market_predictor\catalyst_model_lab\preclose_capture_task.py'
$powerShell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'

foreach ($file in @($python, $runner, $module, $powerShell)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Cannot install the capture task. Missing file: $file"
    }
}
foreach ($file in @($db, $signoff, $lease)) {
    if (Test-Path -LiteralPath $file -PathType Container) {
        throw "Cannot install the capture task. Expected file path: $file"
    }
}
if ((Test-Path -LiteralPath $output -PathType Leaf) -or $output.TrimEnd('\') -ieq $roster.TrimEnd('\')) {
    throw "Capture output must be a directory distinct from the roster task output."
}

function Quote-TaskArgument([string]$Value) {
    '"' + ($Value -replace '(\\+)$', '$1$1') + '"'
}

$arguments = @(
    '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-ExecutionPolicy', 'Bypass',
    '-File', (Quote-TaskArgument $runner),
    '-ProjectDir', (Quote-TaskArgument $root),
    '-PythonExe', (Quote-TaskArgument $python),
    '-RosterRoot', (Quote-TaskArgument $roster),
    '-TradingFlowDb', (Quote-TaskArgument $db),
    '-D3Signoff', (Quote-TaskArgument $signoff),
    '-OutputDir', (Quote-TaskArgument $output),
    '-LeasePath', (Quote-TaskArgument $lease),
    '-MaxRequestsPerMinute', $MaxRequestsPerMinute
) -join ' '

# Close minus ten minutes and a post-close audit for each summer/winter regular
# and early close. The Python entry point makes the XNYS calendar authoritative.
$utcSlots = @('16:50', '17:10', '17:50', '18:10', '19:50', '20:10', '20:50', '21:10')
$triggers = foreach ($slot in $utcSlots) {
    @"
    <CalendarTrigger>
      <StartBoundary>2024-01-01T${slot}:00Z</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByWeek>
        <WeeksInterval>1</WeeksInterval>
        <DaysOfWeek><Monday/><Tuesday/><Wednesday/><Thursday/><Friday/></DaysOfWeek>
      </ScheduleByWeek>
    </CalendarTrigger>
"@
}
$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$taskName = 'MarketPredictorCatalystEarningsPreCloseCapture'
$commandXml = [System.Security.SecurityElement]::Escape($powerShell)
$argumentsXml = [System.Security.SecurityElement]::Escape($arguments)
$workingDirXml = [System.Security.SecurityElement]::Escape($root)
$taskXml = @"
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Record guarded closing OPRA/SIP data and coverage for scheduled S&amp;P 500 earnings.</Description>
  </RegistrationInfo>
  <Triggers>
$($triggers -join [Environment]::NewLine)
  </Triggers>
  <Principals>
    <Principal id="CaptureUser">
      <UserId>$sid</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <WakeToRun>true</WakeToRun>
    <ExecutionTimeLimit>PT16M</ExecutionTimeLimit>
  </Settings>
  <Actions Context="CaptureUser">
    <Exec>
      <Command>$commandXml</Command>
      <Arguments>$argumentsXml</Arguments>
      <WorkingDirectory>$workingDirXml</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
[xml]$definition = $taskXml

if ($PSCmdlet.ShouldProcess("\$taskName", 'Register the guarded XNYS pre-close collector')) {
    $scheduler = New-Object -ComObject 'Schedule.Service'
    $scheduler.Connect()
    $folder = $scheduler.GetFolder('\')
    # TASK_CREATE (2), TASK_LOGON_INTERACTIVE_TOKEN (3).
    $task = $folder.RegisterTask($taskName, $definition.OuterXml, 2, $sid, $null, 3, $null)
    if ($task.Definition.Actions.Count -ne 1 -or
        $task.Definition.Actions.Item(1).Arguments -cne $arguments -or
        $task.Definition.Triggers.Count -ne $utcSlots.Count) {
        throw "Task registration verification failed. Inspect \$taskName."
    }
    Write-Output "Installed \$taskName for the current Windows user. UTC slots: $($utcSlots -join ', ')."
    $derivedStatus = Join-Path (Split-Path -Parent $lease) 'derived_preclose_capture\scheduler'
    Write-Output "The current user must be signed in. Derived capture status directory: $derivedStatus"
}
