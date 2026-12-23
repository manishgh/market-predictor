"""Append-only JSONL trial log: code identity, input SHA-256s, settings, and headline metrics."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_identity(root: Path) -> dict[str, Any]:
    """Current commit and whether tracked or untracked files differ from it (None when git is unavailable)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def append_trial(
    log_path: Path,
    *,
    root: Path,
    command: str,
    output: Path,
    input_sha256: dict[str, str],
    settings: dict[str, Any],
    headline: dict[str, Any],
) -> dict[str, Any]:
    """Append one immutable JSONL run record and return the written payload."""
    record = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "command": command,
        "output": output.as_posix(),
        "code": git_identity(root),
        "inputs": input_sha256,
        "settings": settings,
        "headline": headline,
        "label_kind": "research label (provider split- and dividend-adjusted prices)",
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return record


def count_experiments(log_path: Path, judged_now: Iterable[str] = ()) -> int:
    """Different ideas tried so far. Repeating a run adds nothing; each judged strategy counts once."""
    tried = {("judge-strategies", name) for name in judged_now}
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            if run["command"] == "reconcile-strategies":
                continue  # explains an earlier result; nothing is chosen from it
            if run["command"] in {"judge-strategies", "judge-reserved-period"}:
                tried |= {("judge-strategies", name) for name in run["headline"]}
            else:
                tried.add((run["command"], json.dumps(run["settings"], sort_keys=True)))
    return len(tried)


__all__ = ["append_trial", "count_experiments", "git_identity"]
