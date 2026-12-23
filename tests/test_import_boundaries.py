"""Which package may use which. Lower layers must not reach up, and the HTTP API must start without ML libraries."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
MAY_NOT_IMPORT = {
    "core": {"sources", "collection", "catalysts", "features", "modeling", "cohorts", "evaluation", "research_api", "commands", "swing"},
    "sources": {"collection", "catalysts", "features", "modeling", "cohorts", "evaluation", "research_api", "commands", "swing"},
    "catalysts": {"collection", "features", "modeling", "cohorts", "evaluation", "research_api", "commands", "swing"},
    "features": {"collection", "modeling", "cohorts", "evaluation", "research_api", "commands", "swing"},
    "modeling": {"sources", "collection", "cohorts", "evaluation", "research_api", "commands", "swing"},
    "collection": {"modeling", "cohorts", "evaluation", "research_api", "commands", "swing"},
    "cohorts": {"sources", "collection", "evaluation", "research_api", "commands", "swing"},
    "evaluation": {"sources", "collection", "research_api", "commands", "swing"},
    "research_api": {"sources", "collection", "evaluation", "commands", "swing"},
}


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return {name.split(".")[1] for name in found if name.startswith("market_predictor.")}


@pytest.mark.parametrize("package", sorted(MAY_NOT_IMPORT))
def test_package_does_not_reach_up(package: str) -> None:
    broken = {
        path.name: bad
        for path in (SOURCE / "market_predictor" / package).rglob("*.py")
        if (bad := _imports(path) & MAY_NOT_IMPORT[package])
    }
    assert not broken


def test_api_starts_without_ml_libraries() -> None:
    code = "import sys, market_predictor.api; print(sorted({'sklearn','xgboost','joblib','torch'} & set(sys.modules)))"
    env = {"PYTHONPATH": str(SOURCE), "PATH": ""}
    if "SYSTEMROOT" in os.environ:  # Windows cannot load its network library without it.
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert result.stdout.strip() == "[]"
