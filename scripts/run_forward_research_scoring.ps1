[CmdletBinding()]
param(
    [string]$ProjectDir = (Split-Path -Parent $PSScriptRoot),
    [string]$DataRoot,
    [string]$AsOfDate = "latest",
    [string]$ForwardDir = "data\research\research_lane\forward_records_prospective",
    [ValidateRange(1, 1000)][int]$CatalystTopK = 100
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath $ProjectDir).Path
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project Python is missing: $python"
}

$bundleRoot = if ($DataRoot) { (Resolve-Path -LiteralPath $DataRoot).Path } else { $root }
$bundleManifest = Join-Path $bundleRoot "data\research\research_lane\models\mid_small_beta_neutral_sec_xgb\_manifest.json"
if (-not (Test-Path -LiteralPath $bundleManifest -PathType Leaf)) {
    throw "Persisted SEC catalyst XGBoost bundle manifest is missing: $bundleManifest"
}

$logDir = Join-Path $root "data\runtime\forward_logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("forward_scoring_{0}_{1}.log" -f (Get-Date -Format "yyyyMMddTHHmmss"), $PID)
$exitCode = 0

$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

Push-Location -LiteralPath $root
try {
    # Invoke the configured environment directly; never depend on shell activation.
    # Windows PowerShell 5.1 treats native stderr as ErrorRecord objects; preserve $LASTEXITCODE.
    $ErrorActionPreference = "Continue"

    function Invoke-WithMemoryGuardRetry {
        param([string[]]$Arguments)
        $childExitCode = 1
        $memoryAttempt = 1
        $busyAttempt = 1
        while ($true) {
            $outLines = & $python @Arguments 2>&1
            $childExitCode = $LASTEXITCODE
            $outLines | Tee-Object -FilePath $log -Append | Write-Host
            if ($childExitCode -eq 0) { break }
            $joined = ($outLines | Out-String)
            if ($childExitCode -eq 75 -and $busyAttempt -lt 30 -and $joined -match "owns the workspace lease") {
                $busyAttempt++
                Start-Sleep -Seconds 60
                continue
            }
            if ($memoryAttempt -lt 4 -and $joined -match "memory guard stopped") {
                $memoryAttempt++
                Start-Sleep -Seconds 20
                continue
            }
            break
        }
        return [int]$childExitCode
    }

    $refreshArgs = @(
        "-B", "-m", "market_predictor.research_cli",
        "refresh-live-research-authorities",
        "--root", $root,
        "--as-of-date", $AsOfDate
    )
    if ($DataRoot) { $refreshArgs += @("--data-root", $DataRoot) }

    $refreshExitCode = Invoke-WithMemoryGuardRetry -Arguments $refreshArgs
    if ($refreshExitCode -ne 0) { $exitCode = $refreshExitCode }

    $recordArgs = @(
        "-B", "-m", "market_predictor.research_cli",
        "record-forward-research-scores",
        "--root", $root,
        "--as-of-date", $AsOfDate,
        "--output-dir", $ForwardDir,
        "--live-prospective",
        "--catalyst-top-k", "$CatalystTopK",
        "--skip-existing"
    )
    if ($DataRoot) { $recordArgs += @("--data-root", $DataRoot) }

    if ($refreshExitCode -eq 0) {
        $childExitCode = Invoke-WithMemoryGuardRetry -Arguments $recordArgs
        if ($childExitCode -ne 0) { $exitCode = $childExitCode }

        if ($childExitCode -eq 0) {
            $evalArgs = @(
                "-B", "-m", "market_predictor.research_cli",
                "evaluate-forward-research-scores",
                "--root", $root,
                "--as-of-date", $AsOfDate,
                "--forward-dir", $ForwardDir
            )
            if ($DataRoot) { $evalArgs += @("--data-root", $DataRoot) }

            $evalExitCode = Invoke-WithMemoryGuardRetry -Arguments $evalArgs
            if ($evalExitCode -ne 0) { $exitCode = $evalExitCode }
        }
    }
    # Grade published shortlists even if today's broad recorder failed. A new list
    # requires an independently verified same-session publication before its entry.
    if ($AsOfDate -eq "latest" -and $ForwardDir -eq "data\research\research_lane\forward_records_prospective") {
        $shortlistArgs = @("-B", "-m", "market_predictor.research_lane.shortlist_forward", "--root", $root)
        if ($DataRoot) { $shortlistArgs += @("--data-root", $DataRoot) }
        $shortlistCode = Invoke-WithMemoryGuardRetry -Arguments $shortlistArgs
        if ($shortlistCode -ne 0) { $exitCode = $shortlistCode }
        $paperRun = Join-Path (Split-Path -Parent $root) "trading_flow\data\paper-experiment\sector-five-20261127\run.json"
        if (-not $DataRoot -and (Test-Path -LiteralPath $paperRun -PathType Leaf)) {
            $auditArgs = @("-B", "-m", "market_predictor.research_lane.paper_entry_audit", "--run-file", $paperRun)
            $auditCode = Invoke-WithMemoryGuardRetry -Arguments $auditArgs
            if ($auditCode -ne 0) { $exitCode = $auditCode }
        }
    }
} finally {
    $ErrorActionPreference = "Stop"
    Pop-Location
}
exit $exitCode
