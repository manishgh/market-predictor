"""Production installs only what the API needs, and every locked package is pinned by hash."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
DEVELOPMENT_ONLY = {"hatchling", "httpx", "mypy", "pip-audit", "pip-licenses", "pytest", "ruff", "uv"}


def _name(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower()


def _locked(name: str) -> dict[str, str]:
    text = (ROOT / "requirements" / name).read_text(encoding="utf-8")
    blocks = re.split(r"^(?=[a-z0-9][a-z0-9._-]*==)", text, flags=re.MULTILINE)[1:]
    return {block.split("==", 1)[0]: block for block in blocks}


def test_build_backend_is_pinned_and_there_is_one_extra() -> None:
    assert PROJECT["build-system"] == {"requires": ["hatchling==1.31.0"], "build-backend": "hatchling.build"}
    assert set(PROJECT["project"]["optional-dependencies"]) == {"dev"}


def test_locks_match_the_declared_dependencies() -> None:
    runtime = {_name(item) for item in PROJECT["project"]["dependencies"]}
    production, development = _locked("production.lock"), _locked("development.lock")
    assert runtime <= set(production) <= set(development)
    assert not DEVELOPMENT_ONLY & set(production)
    assert DEVELOPMENT_ONLY <= set(development)


@pytest.mark.parametrize("name", ["production.lock", "development.lock"])
def test_every_locked_package_has_a_hash(name: str) -> None:
    assert all("--hash=sha256:" in block for block in _locked(name).values())
