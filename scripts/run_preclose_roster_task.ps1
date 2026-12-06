[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ProjectDir,
    [Parameter(Mandatory)][string]$PythonExe,
    [Parameter(Mandatory)][string]$DataRoot,
    [Parameter(Mandatory)][string]$TradingFlowRoot,
    [Parameter(Mandatory)][string]$OutputDir,
    [ValidateRange(1, 20)][int]$MaximumPages = 12,
    [switch]$Manual
)

$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = Join-Path $ProjectDir 'src'
$arguments = @(
    '-B', '-P', '-m', 'market_predictor.catalyst_model_lab.preclose_roster_task',
    '--data-root', $DataRoot, '--trading-flow-root', $TradingFlowRoot,
    '--output-dir', $OutputDir, '--maximum-pages', $MaximumPages
)
if ($Manual) { $arguments += '--manual' }

& $PythonExe @arguments
exit $LASTEXITCODE
