"""JSON, text, and atomic artifact I/O utilities."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from market_predictor.core.errors import DataReadinessError


def read_json_object(path: Path, label: str = "JSON object") -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataReadinessError(f"{label} is unreadable: {path}") from exc
    if not isinstance(value, dict):
        raise DataReadinessError(f"{label} must be a JSON object")
    # Ensuring keys are strings for strict typing
    return {str(key): item for key, item in value.items()}


def write_json_object(path: Path, value: dict[str, Any] | Any) -> None:
    if path.exists():
        raise FileExistsError(f"immutable artifact already exists: {path}")
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON object via a sibling temp file and atomic ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    encoded = json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False)
    try:
        tmp.write_text(encoded + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text via a sibling temp file and atomic ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def inside(root: Path, relative: str | Path) -> Path:
    result = (root / relative).resolve()
    if result == root.resolve() or not result.is_relative_to(root.resolve()):
        raise DataReadinessError("symbol correction path escapes repository or targets root")
    return result


def resolve_inside_authority(root: Path, raw: object) -> Path:
    path = (root / str(raw)).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise DataReadinessError(f"artifact escapes authority root: {raw}") from exc
    if not path.is_file():
        raise DataReadinessError(f"authority artifact is missing: {path}")
    return path


__all__ = [
    "inside",
    "read_json_object",
    "resolve_inside_authority",
    "write_json_atomic",
    "write_json_object",
    "write_text_atomic",
]
