[CmdletBinding()]
param(
    [string]$ProjectDir = "",
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 8000,
    [string]$LogDir = ""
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
    if ([string]::IsNullOrWhiteSpace($LogDir)) {
        & $python -B -m uvicorn market_predictor.api:create_app --factory --host $HostAddress --port $Port
    } else {
        # The background task has no console: starts, stops and errors go to one file a day, without a line per request.
        New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
        $log = Join-Path (Resolve-Path -LiteralPath $LogDir).Path ("api_server_{0}.log" -f (Get-Date -Format "yyyyMMdd"))
        & cmd.exe /c "`"`"$python`" -B -m uvicorn market_predictor.api:create_app --factory --host $HostAddress --port $Port --no-access-log >> `"$log`" 2>&1`""
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
