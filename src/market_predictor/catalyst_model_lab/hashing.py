"""Deterministic cryptographic hashing helpers for input provenance and replay verification."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

from market_predictor.canonical.store import file_sha256


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any JSON-compatible payload into canonical UTF-8 bytes."""
    text = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_json_default,
    )
    return text.encode("utf-8")


def json_sha256(payload: Any) -> str:
    """Return the lowercase SHA-256 hex digest of canonical JSON bytes."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def bytes_sha256(raw: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(raw).hexdigest()


__all__ = [
    "bytes_sha256",
    "canonical_json_bytes",
    "file_sha256",
    "json_sha256",
]
