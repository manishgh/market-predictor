[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ProjectDir,
    [Parameter(Mandatory)][string]$PythonExe,
    [Parameter(Mandatory)][string]$RosterRoot,
    [Parameter(Mandatory)][string]$TradingFlowDb,
    [Parameter(Mandatory)][string]$D3Signoff,
    [Parameter(Mandatory)][string]$OutputDir,
    [Parameter(Mandatory)][string]$LeasePath,
    [Parameter(Mandatory)][ValidateRange(1, 100000)][int]$MaxRequestsPerMinute,
    [ValidateSet('derived_only', 'raw_w6')][string]$CaptureMode = 'derived_only'
)

$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = Join-Path $ProjectDir 'src'
$arguments = @(
    '-B', '-P', '-m', 'market_predictor.catalyst_model_lab.preclose_capture_task',
    '--roster-root', $RosterRoot, '--tradingflow-db', $TradingFlowDb,
    '--d3-signoff', $D3Signoff, '--output-dir', $OutputDir, '--lease-path', $LeasePath,
    '--max-requests-per-minute', $MaxRequestsPerMinute, '--capture-mode', $CaptureMode
)
Push-Location -LiteralPath $ProjectDir
try {
    & $PythonExe @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
