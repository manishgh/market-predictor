"""Fail-closed SHA-256 and governance verification for persisted three-cohort model bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pyarrow.parquet as pq

from market_predictor.evidence.hashing import file_sha256
from market_predictor.modeling.bundles.contracts import (
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    compute_feature_contract_sha256,
)


def _resolve_contained_path(bundle_dir: Path, rel_path: str, *, label: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    candidate = (bundle_dir / rel_path).resolve()
    root_resolved = bundle_dir.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} escapes bundle_dir: {rel_path!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"{label} missing on disk: {candidate}")
    return candidate


def verify_three_cohort_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Fail-closed SHA-256 and governance verification of a three-cohort model bundle."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"three-cohort bundle manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read manifest.json: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be a JSON object")
    if manifest.get("schema") != THREE_COHORT_BUNDLE_SCHEMA:
        raise ValueError(f"unexpected bundle schema: {manifest.get('schema')!r}")
    if manifest.get("research_only") is not True:
        raise ValueError(f"research_only must be True, got {manifest.get('research_only')!r}")
    if manifest.get("actionable") is not False:
        raise ValueError(
            "top-level manifest actionable must be False without an explicit verified governance signature"
        )

    cohorts_obj = manifest.get("cohorts")
    if not isinstance(cohorts_obj, dict):
        raise ValueError("manifest.json missing cohorts mapping")

    verified_cohorts: dict[str, Any] = {}
    for cohort_name in THREE_COHORT_NAMES:
        entry = cohorts_obj.get(cohort_name)
        if not isinstance(entry, dict):
            raise ValueError(f"manifest.json missing cohort entry {cohort_name!r}")
        if entry.get("actionable") is not False:
            raise ValueError(
                f"cohort {cohort_name!r} top-level actionable must be False without governance signature"
            )

        bm_path = _resolve_contained_path(
            bundle_dir,
            str(entry.get("bundle_manifest_path") or ""),
            label=f"{cohort_name}.bundle_manifest_path",
        )
        m_path = _resolve_contained_path(
            bundle_dir,
            str(entry.get("model_path") or ""),
            label=f"{cohort_name}.model_path",
        )
        oos_path = _resolve_contained_path(
            bundle_dir,
            str(entry.get("oos_predictions_path") or ""),
            label=f"{cohort_name}.oos_predictions_path",
        )

        bm_sha = file_sha256(bm_path)
        if bm_sha != entry.get("bundle_manifest_sha256"):
            raise ValueError(
                f"bundle_manifest.json SHA-256 mismatch for {cohort_name!r}: "
                f"expected {entry.get('bundle_manifest_sha256')!r}, observed {bm_sha!r}"
            )
        m_sha = file_sha256(m_path)
        if m_sha != entry.get("model_sha256"):
            raise ValueError(
                f"model.joblib SHA-256 mismatch for {cohort_name!r}: "
                f"expected {entry.get('model_sha256')!r}, observed {m_sha!r}"
            )
        oos_sha = file_sha256(oos_path)
        if oos_sha != entry.get("oos_predictions_sha256"):
            raise ValueError(
                f"oos_predictions.parquet SHA-256 mismatch for {cohort_name!r}: "
                f"expected {entry.get('oos_predictions_sha256')!r}, observed {oos_sha!r}"
            )

        try:
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt bundle_manifest.json for {cohort_name!r}: {exc}") from exc

        if not isinstance(bm, dict):
            raise ValueError(f"bundle_manifest.json for {cohort_name!r} must be a JSON object")
        if bm.get("schema") != THREE_COHORT_BUNDLE_SCHEMA:
            raise ValueError(f"unexpected cohort manifest schema for {cohort_name!r}: {bm.get('schema')!r}")
        if bm.get("cohort") != cohort_name:
            raise ValueError(f"cohort manifest name mismatch: expected {cohort_name!r}, got {bm.get('cohort')!r}")
        if bm.get("research_only") is not True:
            raise ValueError(f"cohort {cohort_name!r} research_only must be True")
        if bm.get("actionable") is not False:
            raise ValueError(
                f"cohort {cohort_name!r} bundle_manifest actionable must be False without governance signature"
            )
        if bm.get("model_sha256") != m_sha:
            raise ValueError(f"cohort {cohort_name!r} inner model_sha256 mismatch")
        if bm.get("oos_predictions_sha256") != oos_sha:
            raise ValueError(f"cohort {cohort_name!r} inner oos_predictions_sha256 mismatch")

        raw_fnames = bm.get("feature_names")
        if not isinstance(raw_fnames, list) or not all(isinstance(x, str) and x.strip() for x in raw_fnames):
            raise ValueError(f"cohort {cohort_name!r} feature_names must be a non-empty list of strings")
        raw_vocab = bm.get("cohort_vocabulary")
        vocab_tuple: tuple[str, ...] | None
        if raw_vocab is None:
            vocab_tuple = None
        elif isinstance(raw_vocab, list) and all(isinstance(x, str) and x.strip() for x in raw_vocab):
            vocab_tuple = tuple(raw_vocab)
        else:
            raise ValueError(f"cohort {cohort_name!r} cohort_vocabulary must be a list of strings or null")

        recomputed_contract = compute_feature_contract_sha256(raw_fnames, cohort_vocabulary=vocab_tuple)
        if (
            bm.get("feature_contract_sha256") != recomputed_contract
            or entry.get("feature_contract_sha256") != recomputed_contract
        ):
            raise ValueError(
                f"cohort {cohort_name!r} feature_contract_sha256 mismatch: expected {recomputed_contract!r}"
            )

        oos_schema = cast(Any, pq).read_schema(oos_path)
        missing_cols = [c for c in OOS_PREDICTIONS_REQUIRED_COLUMNS if c not in oos_schema.names]
        if missing_cols:
            raise ValueError(f"cohort {cohort_name!r} oos_predictions.parquet missing columns: {missing_cols}")

        verified_cohorts[cohort_name] = {
            "model_name": bm.get("model_name"),
            "horizon_sessions": bm.get("horizon_sessions"),
            "bundle_manifest_sha256": bm_sha,
            "model_sha256": m_sha,
            "oos_predictions_sha256": oos_sha,
            "feature_contract_sha256": recomputed_contract,
            "oos_rows": int(cast(Any, pq).read_metadata(oos_path).num_rows),
            "acceptance_passed": bool(entry.get("acceptance_passed", False)),
            "actionable": False,
        }

    return {
        "schema": THREE_COHORT_BUNDLE_SCHEMA,
        "bundle_dir": bundle_dir.as_posix(),
        "verified": True,
        "research_only": True,
        "actionable": False,
        "cohorts": verified_cohorts,
    }


__all__ = ["verify_three_cohort_bundle"]
