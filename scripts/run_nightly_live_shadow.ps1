[CmdletBinding()]
param(
    [string]$ProjectDir = "",
    [string]$FreeFeedsConfig = "configs/runs/free_data_collectors.toml",
    [string]$MidcapConfig = "configs/runs/midcap_liquid.toml",
    [string]$ExclusionsConfig = "configs/runs/exclusions.toml",
    [string]$OutputDir,
    [string]$DecisionDate,
    [switch]$SkipCollect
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

foreach ($cfgPath in @($FreeFeedsConfig, $MidcapConfig, $ExclusionsConfig)) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $cfgPath) -PathType Leaf)) {
        throw "Required run configuration is missing: $cfgPath"
    }
}

$logDir = Join-Path $root "data\runtime\shadow_logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("nightly_live_shadow_{0}_{1}.log" -f (Get-Date -Format "yyyyMMddTHHmmss"), $PID)
$exitCode = 0

Push-Location -LiteralPath $root
try {
    $ErrorActionPreference = "Continue"

    function Invoke-WithShadowRetry {
        param([string[]]$Arguments)
        $busyAttempt = 1
        $memoryAttempt = 1
        while ($true) {
            $stamp = [DateTime]::UtcNow.ToString("o")
            "[$stamp] EXEC: $python $($Arguments -join ' ')" | Tee-Object -FilePath $log -Append | Write-Host
            $outLines = & $python @Arguments 2>&1
            $childExitCode = $LASTEXITCODE
            $outLines | Tee-Object -FilePath $log -Append | Write-Host
            $joined = ($outLines | Out-String)
            if ($childExitCode -eq 75 -and $busyAttempt -lt 30 -and
                $joined -match 'owns the workspace lease|"status"\s*:\s*"busy"') {
                $busyAttempt++
                Start-Sleep -Seconds 60
                continue
            }
            if ($childExitCode -eq 75 -and $memoryAttempt -lt 4 -and
                $joined -match 'memory guard stopped|"status"\s*:\s*"paused_memory(?:_pressure)?"') {
                $memoryAttempt++
                Start-Sleep -Seconds 20
                continue
            }
            return [int]$childExitCode
        }
    }

    if (-not $SkipCollect) {
        $collectArgs = @("-B", "-m", "market_predictor.collection.free_feeds", "--config", (Join-Path $root $FreeFeedsConfig))
        $collectRc = Invoke-WithShadowRetry -Arguments $collectArgs
        if ($collectRc -ne 0) {
            $exitCode = $collectRc
        }
    }

    if ($exitCode -eq 0) {
        $shadowArgs = @(
            "-B", "-m", "market_predictor.commands.live_shadow",
            "--midcap-config", (Join-Path $root $MidcapConfig),
            "--exclusions-config", (Join-Path $root $ExclusionsConfig)
        )
        if ($OutputDir) { $shadowArgs += @("--output-dir", $OutputDir) }
        if ($DecisionDate) { $shadowArgs += @("--decision-date", $DecisionDate) }

        # Exit code 2 means "STOPPED": an input is stale or missing, nothing was saved, and the log says why.
        $shadowRc = Invoke-WithShadowRetry -Arguments $shadowArgs
        if ($shadowRc -ne 0) { $exitCode = $shadowRc }
    }

    if ($exitCode -eq 0 -and -not $OutputDir) {
        # Display-only outlook for the API. If it stops, the log says why; the snapshot above stays valid.
        $outlookArgs = @("-B", "-m", "market_predictor.commands.stock_outlook")
        if ($DecisionDate) { $outlookArgs += @("--decision-date", $DecisionDate) }
        $null = Invoke-WithShadowRetry -Arguments $outlookArgs
    }
} finally {
    $ErrorActionPreference = "Stop"
    Pop-Location
}
exit $exitCode
