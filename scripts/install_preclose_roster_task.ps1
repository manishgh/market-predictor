[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Mandatory)][string]$ProjectDir,
    [Parameter(Mandatory)][string]$PythonExe,
    [Parameter(Mandatory)][string]$DataRoot,
    [Parameter(Mandatory)][string]$TradingFlowRoot,
    [Parameter(Mandatory)][string]$OutputDir,
    [ValidateRange(1, 20)][int]$MaximumPages = 12
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ProjectDir).ProviderPath
$python = (Resolve-Path -LiteralPath $PythonExe).ProviderPath
$data = (Resolve-Path -LiteralPath $DataRoot).ProviderPath
$tradingFlow = (Resolve-Path -LiteralPath $TradingFlowRoot).ProviderPath
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
$runner = Join-Path $root 'scripts\run_preclose_roster_task.ps1'
$module = Join-Path $root 'src\market_predictor\catalyst_model_lab\preclose_roster_task.py'
$powerShell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'

foreach ($file in @($python, $runner, $module, $powerShell)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Cannot install the roster task. Missing file: $file"
    }
}
foreach ($directory in @($root, $data, $tradingFlow)) {
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) {
        throw "Cannot install the roster task. Expected directory: $directory"
    }
}
if (Test-Path -LiteralPath $output -PathType Leaf) {
    throw "Cannot install the roster task. Output path is a file: $output"
}

function Quote-TaskArgument([string]$Value) {
    # Double terminal backslashes before the Windows command-line closing quote.
    '"' + ($Value -replace '(\\+)$', '$1$1') + '"'
}

$arguments = @(
    '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-ExecutionPolicy', 'Bypass',
    '-File', (Quote-TaskArgument $runner),
    '-ProjectDir', (Quote-TaskArgument $root),
    '-PythonExe', (Quote-TaskArgument $python),
    '-DataRoot', (Quote-TaskArgument $data),
    '-TradingFlowRoot', (Quote-TaskArgument $tradingFlow),
    '-OutputDir', (Quote-TaskArgument $output),
    '-MaximumPages', $MaximumPages
) -join ' '

# The recurring triggers use fixed UTC slots. The runner resolves each actual XNYS close,
# so unused slots do no acquisition on holidays, early closes, or DST changes.
$utcSlots = @('16:00', '16:30', '17:00', '17:30', '19:00', '19:30', '20:00', '20:30')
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
$taskName = 'MarketPredictorCatalystRosterPreClose'
$commandXml = [System.Security.SecurityElement]::Escape($powerShell)
$argumentsXml = [System.Security.SecurityElement]::Escape($arguments)
$workingDirXml = [System.Security.SecurityElement]::Escape($root)
$taskXml = @"
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Run the Catalyst Lab public S&amp;P 500 roster check for the next XNYS session before the D2 freeze.</Description>
  </RegistrationInfo>
  <Triggers>
$($triggers -join [Environment]::NewLine)
  </Triggers>
  <Principals>
    <Principal id="RosterUser">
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
    <ExecutionTimeLimit>PT25M</ExecutionTimeLimit>
  </Settings>
  <Actions Context="RosterUser">
    <Exec>
      <Command>$commandXml</Command>
      <Arguments>$argumentsXml</Arguments>
      <WorkingDirectory>$workingDirXml</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
[xml]$definition = $taskXml

if ($PSCmdlet.ShouldProcess("\$taskName", 'Register the roster-only XNYS pre-close task')) {
    $scheduler = New-Object -ComObject 'Schedule.Service'
    $scheduler.Connect()
    $folder = $scheduler.GetFolder('\')
    # TASK_CREATE (2), TASK_LOGON_INTERACTIVE_TOKEN (3). An existing
    # registration with this name makes the call fail without changing it.
    $task = $folder.RegisterTask($taskName, $definition.OuterXml, 2, $sid, $null, 3, $null)
    $installed = $task.Definition
    if ($installed.Actions.Count -ne 1 -or
        $installed.Actions.Item(1).Arguments -cne $arguments -or
        $installed.Triggers.Count -ne $utcSlots.Count) {
        throw "Task registration verification failed. Inspect \$taskName."
    }
    Write-Output "Installed \$taskName for the current Windows user. UTC slots: $($utcSlots -join ', ')."
    Write-Output "The current user must be signed in. Status directory: $output\scheduler"
}
