from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.canonical.audits import CanonicalAuditReport
from market_predictor.canonical.contracts import CANONICAL_SCHEMA_VERSION
from market_predictor.core.errors import DataReadinessError
from market_predictor.locking import file_lock

CANONICAL_MANIFEST_SCHEMA = "market_data.artifact_manifest"


def manifest_path_for(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def write_canonical_artifact(
    frame: pd.DataFrame,
    path: Path,
    *,
    artifact_type: str,
    audit: CanonicalAuditReport,
    inputs: Mapping[str, str] | None = None,
    production_ready: bool = True,
) -> dict[str, object]:
    """Atomically publish a canonical table and its integrity manifest.

    Concurrent publishers to the same path are serialized with a file lock, both
    files are staged before either is published, and the manifest (the reader's
    integrity gate) is renamed last so it never references a stale table.
    """

    if not audit.passed:
        audit.raise_for_failure()
    path.parent.mkdir(parents=True, exist_ok=True)
    availability_column = next(
        (column for column in ("feature_available_at_utc", "available_at_utc", "decision_time_utc") if column in frame.columns),
        None,
    )
    availability = (
        pd.to_datetime(frame[availability_column], utc=True, errors="coerce")
        if availability_column is not None
        else pd.Series(dtype="datetime64[ns, UTC]")
    )
    manifest_path = manifest_path_for(path)
    with file_lock(path):
        data_temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        manifest_temporary = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            frame.to_parquet(data_temporary, index=False)
            manifest: dict[str, object] = {
                "schema": CANONICAL_MANIFEST_SCHEMA,
                "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
                "artifact_type": artifact_type.strip().lower(),
                "artifact_path": str(path),
                "artifact_sha256": file_sha256(data_temporary),
                "created_at_utc": datetime.now(UTC).isoformat(),
                "rows": len(frame),
                "columns": list(frame.columns),
                "first_available_at_utc": _iso(availability.min()) if not availability.empty else None,
                "last_available_at_utc": _iso(availability.max()) if not availability.empty else None,
                "inputs": dict(inputs or {}),
                "audit": [check.model_dump() for check in audit.checks],
                "production_ready": production_ready,
            }
            manifest_temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            data_temporary.replace(path)
            manifest_temporary.replace(manifest_path)
            return manifest
        finally:
            data_temporary.unlink(missing_ok=True)
            manifest_temporary.unlink(missing_ok=True)


def load_canonical_artifact(
    path: Path,
    *,
    expected_type: str | None = None,
    allow_research: bool = False,
    columns: Sequence[str] | None = None,
    allow_legacy_v1_schema: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    manifest_path = manifest_path_for(path)
    if not path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"canonical artifact or manifest is missing: {path}")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise DataReadinessError(f"canonical manifest must contain an object: {manifest_path}")
    manifest = {str(key): value for key, value in loaded.items()}
    legacy_schema = allow_legacy_v1_schema and manifest.get("schema") == "market_data.artifact_manifest.v1"
    if not legacy_schema and manifest.get("schema") != CANONICAL_MANIFEST_SCHEMA:
        raise DataReadinessError(f"unsupported canonical manifest schema: {manifest_path}")
    expected_version = "market_data.v1" if legacy_schema else CANONICAL_SCHEMA_VERSION
    if manifest.get("canonical_schema_version") != expected_version:
        raise DataReadinessError(f"canonical schema version mismatch: {manifest_path}")
    if expected_type is not None and manifest.get("artifact_type") != expected_type.strip().lower():
        raise DataReadinessError(f"canonical artifact type mismatch: expected {expected_type}")
    if not allow_research and not bool(manifest.get("production_ready")):
        raise DataReadinessError(f"canonical artifact is not production-ready: {path}")
    expected_hash = str(manifest.get("artifact_sha256", ""))
    if not expected_hash or file_sha256(path) != expected_hash:
        raise DataReadinessError(f"canonical artifact integrity check failed: {path}")
    manifest_columns = list(manifest.get("columns", []))
    projected_columns = list(columns) if columns is not None else manifest_columns
    if len(projected_columns) != len(set(projected_columns)):
        raise DataReadinessError(f"canonical projected columns contain duplicates: {path}")
    missing_projection = sorted(set(projected_columns).difference(manifest_columns))
    if missing_projection:
        raise DataReadinessError(f"canonical projected columns are absent from the manifest: {missing_projection[:10]}")
    frame = pd.read_parquet(path, columns=projected_columns)
    expected_rows = int(manifest.get("rows", -1))
    if not projected_columns:
        parquet = pq.ParquetFile(path, memory_map=True)  # type: ignore[no-untyped-call]
        physical_rows = -1 if parquet.metadata is None else int(parquet.metadata.num_rows)
        if physical_rows != expected_rows:
            raise DataReadinessError(f"canonical artifact row count does not match manifest: {path}")
        frame = pd.DataFrame(index=pd.RangeIndex(expected_rows))
    if len(frame) != expected_rows:
        raise DataReadinessError(f"canonical artifact row count does not match manifest: {path}")
    if list(frame.columns) != projected_columns:
        raise DataReadinessError(f"canonical artifact columns do not match manifest: {path}")
    return frame, manifest


def canonical_artifact_columns(path: Path) -> tuple[str, ...]:
    """Read the declared column order for planning a verified projected load."""

    manifest_path = manifest_path_for(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"canonical artifact manifest is missing: {manifest_path}")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or loaded.get("schema") != CANONICAL_MANIFEST_SCHEMA:
        raise DataReadinessError(f"unsupported canonical manifest schema: {manifest_path}")
    columns = loaded.get("columns")
    if (
        not isinstance(columns, list)
        or not columns
        or any(not isinstance(column, str) or not column for column in columns)
        or len(columns) != len(set(columns))
    ):
        raise DataReadinessError(f"canonical manifest has invalid columns: {manifest_path}")
    return tuple(columns)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(pd.Timestamp(value).isoformat())
