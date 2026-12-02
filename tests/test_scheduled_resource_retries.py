"""Exercise scheduler retry functions without starting collectors or waiting."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script,helper", [
    ("run_forward_research_scoring.ps1", "Invoke-WithMemoryGuardRetry"),
    ("run_swing_data_collection.ps1", "Invoke-WithCollectionRetry"),
])
@pytest.mark.parametrize("mode,expected_calls,expected_exit,delay", [
    ("busy_once", 2, 0, 60),
    ("busy_forever", 30, 75, 60),
    ("memory_once", 2, 0, 20),
    ("source_failure", 1, 2, None),
])
def test_bounded_resource_retries(
    tmp_path: Path, script: str, helper: str, mode: str, expected_calls: int, expected_exit: int, delay: int | None,
) -> None:
    shell = shutil.which("powershell.exe")
    if shell is None:
        pytest.skip("Windows scheduler adapter")
    source = str(ROOT / "scripts" / script).replace("'", "''")
    log = str(tmp_path / "retry.log").replace("'", "''")
    command = f"""
$tokens=$null
$errors=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile('{source}',[ref]$tokens,[ref]$errors)
$fn=$ast.Find({{param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq '{helper}'}},$true)
Invoke-Expression $fn.Extent.Text
$script:calls=0
$script:delays=@()
function Start-Sleep {{param([int]$Seconds) $script:delays += $Seconds}}
function Invoke-FixtureChild {{
    $script:calls++
    $global:LASTEXITCODE=0
    if ('{mode}' -eq 'source_failure') {{ $global:LASTEXITCODE=2; Write-Output 'source failed'; return }}
    if ('{mode}' -eq 'busy_forever' -or ('{mode}' -eq 'busy_once' -and $script:calls -eq 1)) {{
        $global:LASTEXITCODE=75
        Write-Output 'another heavy market-predictor job owns the workspace lease'
        return
    }}
    if ('{mode}' -eq 'memory_once' -and $script:calls -eq 1) {{
        $global:LASTEXITCODE=75
        Write-Output 'memory guard stopped fixture: system memory 90.1% used'
    }}
}}
$python='Invoke-FixtureChild'
$log='{log}'
$code={helper} -Arguments @('fixture')
@{{code=$code;calls=$script:calls;delays=@($script:delays)}} | ConvertTo-Json -Compress
"""
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(result.stdout.splitlines()[-1])
    assert observed["calls"] == expected_calls
    assert observed["code"] == expected_exit
    assert observed["delays"] == ([] if delay is None else [delay] * (expected_calls - 1))
