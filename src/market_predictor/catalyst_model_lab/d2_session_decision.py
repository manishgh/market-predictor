"""Atomic publication and verified reading of D2 session decisions."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256

D2_DELTA_SCHEMA_VERSION: Final = "catalyst_model_lab.sp500_session_delta.v1"
D2_DECISION_SCHEMA_VERSION: Final = "catalyst_model_lab.sp500_session_decision.v1"
_GENERATION = re.compile(r"[0-9a-f]{32}")


def decision_generation_dir(decision_path: Path, generation: str) -> Path:
    return decision_path.parent / "generations" / decision_path.stem / generation


def decision_generation_path(decision_path: Path, generation: str, name: str) -> Path:
    return decision_generation_dir(decision_path, generation) / name


def write_artifact(path: Path, document: dict[str, Any]) -> str:
    raw = json.dumps(document, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    with path.open("xb") as output:
        output.write(raw)
        output.flush()
        os.fsync(output.fileno())
    return bytes_sha256(raw)


def publish_session_decision(
    decision_path: Path,
    *,
    generation: str,
    delta_sha256: str,
    manifest: dict[str, Any] | None,
    manifest_file_sha256: str | None,
    error: str | None = None,
    before_eligible_publish: Callable[[], None] | None = None,
) -> None:
    eligible = manifest is not None and manifest["eligible_for_live_capture"] is True
    body = {
        "schema_version": D2_DECISION_SCHEMA_VERSION,
        "entry_session_date": decision_path.stem,
        "generation": generation,
        "manifest_status": manifest["manifest_status"] if manifest is not None else "BLOCKED_INVALID_D2_EVIDENCE",
        "eligible_for_live_capture": eligible,
        "delta_sha256": delta_sha256,
        "manifest_sha256": manifest["manifest_sha256"] if manifest is not None else None,
        "manifest_file_sha256": manifest_file_sha256,
        "roster_file_sha256": manifest_file_sha256 if eligible else None,
        "status_reason": manifest["status_reason"] if manifest is not None else error,
    }
    temp = decision_path.with_name(f".{decision_path.name}.{uuid4().hex}.tmp")
    try:
        write_artifact(temp, {**body, "decision_sha256": json_sha256(body)})
        if manifest is not None:
            read_session_decision(decision_path, temp.read_bytes(), date.fromisoformat(decision_path.stem))
        if eligible and before_eligible_publish is not None:
            before_eligible_publish()
        temp.replace(decision_path)
    finally:
        temp.unlink(missing_ok=True)


def read_session_decision(path: Path, raw: bytes, entry_session_date: date) -> dict[str, Any]:
    """Return the manifest from one immutable generation selected by an atomic pointer read."""
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError(f"Invalid D2 decision authority for session {entry_session_date}")
    digest = document.pop("decision_sha256", None)
    generation = document.get("generation")
    date_text = entry_session_date.isoformat()
    if (
        digest != json_sha256(document)
        or document.get("schema_version") != D2_DECISION_SCHEMA_VERSION
        or document.get("entry_session_date") != date_text
        or path.name != f"{date_text}.json"
        or not isinstance(generation, str)
        or not _GENERATION.fullmatch(generation)
    ):
        raise ValueError(f"Invalid D2 decision authority for session {date_text}")

    delta = decision_generation_path(path, generation, "delta.json").read_bytes()
    delta_sha256 = bytes_sha256(delta)
    delta_document = json.loads(delta)
    if (
        not isinstance(delta_document, dict)
        or delta_sha256 != document.get("delta_sha256")
        or delta_document.get("schema_version") != D2_DELTA_SCHEMA_VERSION
        or delta_document.get("target_entry_session_date") != date_text
    ):
        raise ValueError(f"D2 decision delta hash or date does not match for session {date_text}")

    manifest_file_sha = document.get("manifest_file_sha256")
    if manifest_file_sha is None:
        raise ValueError(f"D2 session {date_text} is blocked ({document.get('status_reason')})")
    manifest_bytes = decision_generation_path(path, generation, "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid D2 decision manifest for session {date_text}")
    manifest_sha = manifest.get("manifest_sha256")
    eligible = manifest.get("eligible_for_live_capture")
    provenance = manifest.get("input_provenance")
    if not isinstance(provenance, list) or not all(isinstance(item, dict) for item in provenance):
        raise ValueError(f"Invalid D2 decision manifest or delta provenance for session {date_text}")
    delta_provenance = [p for p in provenance if p.get("category") == "dated_sp500_constituent_changes"]
    if (
        manifest_file_sha != bytes_sha256(manifest_bytes)
        or manifest_sha != document.get("manifest_sha256")
        or manifest_sha != json_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})
        or manifest.get("entry_session_date") != date_text
        or manifest.get("manifest_status") != document.get("manifest_status")
        or eligible is not document.get("eligible_for_live_capture")
        or document.get("roster_file_sha256") != (manifest_file_sha if eligible is True else None)
        or len(delta_provenance) != 1
        or delta_provenance[0].get("sha256") != delta_sha256
        or (eligible is not True and manifest.get("constituents"))
    ):
        raise ValueError(f"D2 decision manifest or delta provenance does not match for session {date_text}")
    return manifest
