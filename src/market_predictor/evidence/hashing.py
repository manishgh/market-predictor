"""Canonical SHA-256 hashing utilities for bytes, files, sequences, JSON, and feature contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd


def bytes_sha256(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file in fixed-size chunks and return its lowercase hex SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_sha256(values: Sequence[str] | pd.Series) -> str:
    """Return a null-delimited SHA-256 digest over an ordered sequence of stringifiable values."""
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def json_sha256(value: Mapping[str, Any] | Sequence[Any]) -> str:
    """Return the canonical compact sorted-key JSON SHA-256 digest."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def feature_contract_sha256(
    feature_names: Sequence[str],
    *,
    cohort_vocabulary: Sequence[str] | None = None,
) -> str:
    """Return the deterministic SHA-256 digest of an ordered model feature contract."""
    if cohort_vocabulary is not None:
        body: dict[str, Any] = {
            "ordered_feature_names": list(feature_names),
            "cohort_vocabulary": list(cohort_vocabulary),
        }
    else:
        body = {"ordered_feature_names": list(feature_names)}
    payload = json.dumps(body, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "bytes_sha256",
    "feature_contract_sha256",
    "file_sha256",
    "json_sha256",
    "sequence_sha256",
]
