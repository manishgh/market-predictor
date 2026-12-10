"""Shared result contracts and atomic SHA-256 artifact helpers for free-feed collectors."""

from __future__ import annotations

import gzip
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, Literal
from uuid import uuid4

import pandas as pd

from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.io import write_json_atomic

FeedStatus = Literal["complete", "environment_pending", "skipped", "failed"]
FREE_FEED_MANIFEST_SCHEMA: Final[str] = "market_predictor.free_feed_manifest.v1"


@dataclass(frozen=True, slots=True)
class FeedCollectionResult:
    """Outcome of running one independent free-data collector."""

    feed_name: str
    status: FeedStatus
    output_dir: Path | None
    manifest_path: Path | None
    manifest_sha256: str | None
    observed_at_utc: datetime
    row_count: int = 0
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feed_name": self.feed_name,
            "status": self.status,
            "output_dir": str(self.output_dir) if self.output_dir is not None else None,
            "manifest_path": str(self.manifest_path) if self.manifest_path is not None else None,
            "manifest_sha256": self.manifest_sha256,
            "observed_at_utc": self.observed_at_utc.astimezone(UTC).isoformat(),
            "row_count": self.row_count,
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class FreeFeedsRunSummary:
    """Aggregated summary returned by ``run_free_data_collectors``."""

    session_date: date
    config_sha256: str
    output_root: Path
    started_at_utc: datetime
    completed_at_utc: datetime
    results: tuple[FeedCollectionResult, ...]

    @property
    def overall_status(self) -> FeedStatus:
        statuses = {item.status for item in self.results}
        if not statuses or statuses == {"skipped"}:
            return "skipped"
        if "failed" in statuses:
            return "failed"
        if "environment_pending" in statuses:
            return "environment_pending"
        return "complete"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FREE_FEED_MANIFEST_SCHEMA,
            "session_date": self.session_date.isoformat(),
            "config_sha256": self.config_sha256,
            "output_root": str(self.output_root),
            "started_at_utc": self.started_at_utc.astimezone(UTC).isoformat(),
            "completed_at_utc": self.completed_at_utc.astimezone(UTC).isoformat(),
            "overall_status": self.overall_status,
            "counts": {
                "complete": sum(1 for r in self.results if r.status == "complete"),
                "environment_pending": sum(1 for r in self.results if r.status == "environment_pending"),
                "failed": sum(1 for r in self.results if r.status == "failed"),
                "skipped": sum(1 for r in self.results if r.status == "skipped"),
            },
            "feeds": [item.to_dict() for item in self.results],
        }


def write_bytes_atomic(path: Path, data: bytes) -> str:
    """Write raw bytes via a sibling temp file + ``os.replace`` and return file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return file_sha256(path)


def write_gzip_bytes_atomic(path: Path, data: bytes) -> str:
    """Write deterministic gzip-compressed bytes atomically and return compressed file SHA-256."""
    compressed = gzip.compress(data, mtime=0)
    return write_bytes_atomic(path, compressed)


def write_parquet_atomic(path: Path, frame: pd.DataFrame) -> str:
    """Write a DataFrame to parquet via a sibling temp file + ``os.replace`` and return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return file_sha256(path)


def write_manifest_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    """Write a sorted JSON manifest atomically and return its SHA-256."""
    write_json_atomic(path, payload)
    return file_sha256(path)


def file_artifact_record(path: Path, base_dir: Path, *, row_count: int | None = None) -> dict[str, Any]:
    """Build a canonical relative-path SHA-256 manifest entry for one written file."""
    entry: dict[str, Any] = {
        "path": path.relative_to(base_dir).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
    if row_count is not None:
        entry["row_count"] = int(row_count)
    return entry


__all__ = [
    "FREE_FEED_MANIFEST_SCHEMA",
    "FeedCollectionResult",
    "FeedStatus",
    "FreeFeedsRunSummary",
    "file_artifact_record",
    "write_bytes_atomic",
    "write_gzip_bytes_atomic",
    "write_manifest_atomic",
    "write_parquet_atomic",
]
