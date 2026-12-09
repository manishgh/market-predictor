"""Shared immutable artifact reading, SHA-256 pinning, and atomic directory publication."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from market_predictor.core.errors import DataReadinessError
from market_predictor.core.path_integrity import verify_no_reparse_ancestry
from market_predictor.core.runtime_memory import guard
from market_predictor.evidence.contracts import Identifier, ImmutableEvidenceContract, Sha256
from market_predictor.evidence.hashing import bytes_sha256, file_sha256
from market_predictor.evidence.io import inside, write_json_object
from market_predictor.evidence.paths import EvidencePaths

MAX_PINNED_ARTIFACT_BYTES = 64 * 1024**2
NON_ACTIONABLE_RESEARCH_FLAGS: dict[str, bool] = {
    "training_ready": False,
    "promotion_eligible": False,
    "production_eligible": False,
}


class ArtifactReference(ImmutableEvidenceContract):
    """Repository-contained artifact path pinned to its SHA-256 content digest."""

    path: Identifier
    sha256: Sha256


def read_pinned_bytes(
    root: Path,
    reference: ArtifactReference,
    pins: dict[str, str],
    *,
    paths: EvidencePaths | None = None,
    maximum_bytes: int = MAX_PINNED_ARTIFACT_BYTES,
) -> bytes:
    """Read and SHA-256 verify a bounded artifact, recording its pin without conflicts."""
    path = inside(root, reference.path) if paths is None else paths.read(reference.path)
    identity = str(path if paths is None else paths.identity(reference.path))
    if path.stat().st_size > maximum_bytes:
        raise DataReadinessError("investment input exceeds bounded byte budget")
    data = path.read_bytes()
    if len(data) > maximum_bytes or bytes_sha256(data) != reference.sha256:
        raise DataReadinessError(f"investment input hash differs: {reference.path}")
    if pins.get(identity, reference.sha256) != reference.sha256:
        raise DataReadinessError(f"investment input conflicts with an earlier pin: {reference.path}")
    pins[identity] = reference.sha256
    return data


def read_pinned_json_object(
    root: Path,
    reference: ArtifactReference,
    pins: dict[str, str],
    *,
    paths: EvidencePaths | None = None,
    maximum_bytes: int = MAX_PINNED_ARTIFACT_BYTES,
) -> dict[str, Any]:
    """Read, SHA-256 verify, and parse a bounded JSON object artifact."""
    result = json.loads(
        read_pinned_bytes(
            root,
            reference,
            pins,
            paths=paths,
            maximum_bytes=maximum_bytes,
        )
    )
    if not isinstance(result, dict):
        raise DataReadinessError("investment input must be a JSON object")
    return result


def publish_immutable_artifact(
    output: Path,
    report: dict[str, Any],
    pins: dict[str, str],
    additional: Callable[[Path], None] | None = None,
    *,
    paths: EvidencePaths | None = None,
    retained_external: frozenset[str] = frozenset(),
    memory_guard: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Recheck all source pins and publish a staged immutable directory with ``_manifest.json``."""
    active_guard = guard if memory_guard is None else memory_guard
    active_guard("investment artifact publication")
    for name, digest in pins.items():
        source = Path(name) if paths is None or name in retained_external else paths.read(name)
        if name in retained_external:
            source = verify_no_reparse_ancestry(source, label="retained investment source")
        if file_sha256(source) != digest:
            raise DataReadinessError(f"investment source changed before publication: {name}")
    identity = output.resolve() if paths is None else paths.identity(output)
    output = identity if paths is None else paths.write(identity)
    if output.exists():
        raise FileExistsError(f"immutable investment artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".investment-") as temporary:
        staged = Path(temporary) / "artifact"
        staged.mkdir()
        if additional is not None:
            additional(staged)
        report["files"] = {p.name: file_sha256(p) for p in staged.iterdir() if p.is_file()}
        write_json_object(staged / "_manifest.json", report)
        # Renaming a new directory publishes the complete artifact in one operation.
        if paths is not None and paths.write(identity) != output:
            raise DataReadinessError("investment publication destination changed")
        os.rename(staged, output)
    return {
        "status": report["status"],
        "manifest_sha256": file_sha256(output / "_manifest.json"),
        "output_directory": str(identity),
        **NON_ACTIONABLE_RESEARCH_FLAGS,
    }


__all__ = [
    "MAX_PINNED_ARTIFACT_BYTES",
    "NON_ACTIONABLE_RESEARCH_FLAGS",
    "ArtifactReference",
    "publish_immutable_artifact",
    "read_pinned_bytes",
    "read_pinned_json_object",
]
