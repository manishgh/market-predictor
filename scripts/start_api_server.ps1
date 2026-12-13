[CmdletBinding()]
param(
    [string]$ProjectDir = "",
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($ProjectDir)) {
    $ProjectDir = Split-Path -Parent $PSScriptRoot
}
$root = (Resolve-Path -LiteralPath $ProjectDir).Path
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project Python is missing: $python"
}

Push-Location -LiteralPath $root
try {
    & $python -B -m uvicorn market_predictor.api:create_app --factory --host $HostAddress --port $Port
} finally {
    Pop-Location
}
