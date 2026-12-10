"""Lightweight fail-closed SHA-256 and pre-entry clock verifier for three-cohort shadow snapshots.

Imports zero ML libraries (zero ``sklearn``, zero ``xgboost``) so the read-only HTTP research API
can verify and read persisted shadow snapshots without loading any estimator stack.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from market_predictor.cohorts.shadow.contracts import (
    _COHORT_FILE_NAMES,
    DEFAULT_SHADOW_DIR,
    DEFAULT_SHADOW_OUTPUT_DIR,
    LIVE_SCORES_FILENAME,
    SHADOW_OBSERVATION_MODE,
    SHADOW_SNAPSHOT_SCHEMA,
    CohortShadowPayload,
    ShadowCandidateRow,
    _is_sha256_hex,
    _normalize_policy_provenance,
    _require_iso_date,
    _resolve_contained_file,
)
from market_predictor.core.calendar import parse_optional_utc_timestamp as parse_utc_timestamp
from market_predictor.evidence.hashing import file_sha256
from market_predictor.modeling.bundles.contracts import THREE_COHORT_NAMES


def _raise_bad_candidate(fpath: Path) -> ShadowCandidateRow:
    raise ValueError(f"Cohort shadow file {fpath} contains non-object candidate entry")


def verify_shadow_snapshot(
    snapshot_dir: Path,
    *,
    expected_bundle_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed integrity and governance verification of a three-cohort shadow snapshot."""
    manifest_path = snapshot_dir / "_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Shadow snapshot _manifest.json missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read shadow snapshot _manifest.json: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Shadow snapshot _manifest.json must be a JSON object")
    if manifest.get("schema") != SHADOW_SNAPSHOT_SCHEMA:
        raise ValueError(f"Unexpected shadow snapshot schema: {manifest.get('schema')!r}")
    if manifest.get("research_only") is not True:
        raise ValueError(f"Shadow snapshot research_only must be True, got {manifest.get('research_only')!r}")
    if manifest.get("actionable") is not False:
        raise ValueError(f"Shadow snapshot actionable must be False, got {manifest.get('actionable')!r}")
    if manifest.get("observation_mode") != SHADOW_OBSERVATION_MODE:
        raise ValueError(
            f"Shadow snapshot observation_mode must be {SHADOW_OBSERVATION_MODE!r}, "
            f"got {manifest.get('observation_mode')!r}"
        )

    decision_day = _require_iso_date(manifest.get("decision_date"), field_name="decision_date")
    entry_day = _require_iso_date(manifest.get("intended_entry_date"), field_name="intended_entry_date")
    if entry_day < decision_day:
        raise ValueError(
            f"Shadow snapshot intended_entry_date ({entry_day.isoformat()}) precedes decision_date ({decision_day.isoformat()})"
        )
    if snapshot_dir.name != decision_day.isoformat():
        raise ValueError(
            f"Shadow snapshot directory name {snapshot_dir.name!r} disagrees with manifest decision_date "
            f"{decision_day.isoformat()!r}"
        )

    recorded_utc = parse_utc_timestamp(manifest.get("recorded_at_utc"))
    if recorded_utc is None:
        raise ValueError(f"Shadow snapshot has missing or non-UTC recorded_at_utc: {manifest.get('recorded_at_utc')!r}")
    entry_open_utc = parse_utc_timestamp(manifest.get("intended_entry_open_utc"))
    if entry_open_utc is None:
        raise ValueError(
            f"Shadow snapshot has missing or non-UTC intended_entry_open_utc: {manifest.get('intended_entry_open_utc')!r}"
        )
    if recorded_utc >= entry_open_utc:
        raise ValueError(
            f"Pre-entry clock violation in shadow snapshot {snapshot_dir}: "
            f"recorded_at_utc ({recorded_utc.isoformat()}) >= intended_entry_open_utc ({entry_open_utc.isoformat()})."
        )

    bundle_sha = manifest.get("bundle_manifest_sha256")
    if not _is_sha256_hex(bundle_sha):
        raise ValueError(f"Shadow snapshot has invalid bundle_manifest_sha256: {bundle_sha!r}")
    bundle_sha_str = str(bundle_sha).strip().lower()
    if expected_bundle_manifest_sha256 is not None:
        expected_norm = expected_bundle_manifest_sha256.strip().lower()
        if bundle_sha_str != expected_norm:
            raise ValueError(
                f"Shadow snapshot bundle_manifest_sha256 mismatch: expected {expected_norm!r}, "
                f"observed {bundle_sha_str!r}"
            )

    raw_files = manifest.get("files")
    if not isinstance(raw_files, dict):
        raise ValueError("Shadow snapshot _manifest.json missing files mapping")
    required_file_set = set(_COHORT_FILE_NAMES)
    allowed_file_set = required_file_set | {LIVE_SCORES_FILENAME}
    actual_file_set = set(raw_files.keys())
    missing_files = sorted(required_file_set - actual_file_set)
    unexpected_files = sorted(actual_file_set - allowed_file_set)
    if missing_files or unexpected_files:
        raise ValueError(
            f"Shadow snapshot files mapping invalid: missing={missing_files}, unexpected={unexpected_files}"
        )
    if LIVE_SCORES_FILENAME not in actual_file_set and (snapshot_dir / LIVE_SCORES_FILENAME).exists():
        raise ValueError(
            f"Shadow snapshot contains unmanifested {LIVE_SCORES_FILENAME} in {snapshot_dir}"
        )

    raw_cohorts_meta = manifest.get("cohorts")
    if not isinstance(raw_cohorts_meta, dict):
        raise ValueError("Shadow snapshot _manifest.json missing cohorts metadata mapping")

    verified_files: dict[str, str] = {}
    candidate_counts: dict[str, int] = {}
    for cohort_name in THREE_COHORT_NAMES:
        fname = f"{cohort_name}.json"
        expected_sha = raw_files.get(fname)
        if not _is_sha256_hex(expected_sha):
            raise ValueError(f"Shadow snapshot declares invalid SHA-256 for {fname}: {expected_sha!r}")
        expected_sha_str = str(expected_sha).strip().lower()

        fpath = _resolve_contained_file(snapshot_dir, fname, label=f"shadow_snapshot.{fname}")
        actual_sha = file_sha256(fpath)
        if actual_sha.lower() != expected_sha_str:
            raise ValueError(
                f"SHA-256 tamper detected on {fpath}: expected {expected_sha_str!r}, observed {actual_sha!r}"
            )
        verified_files[fname] = actual_sha

        try:
            cohort_doc = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse cohort shadow file {fpath}: {exc}") from exc

        if not isinstance(cohort_doc, dict):
            raise ValueError(f"Cohort shadow file {fpath} must be a JSON object")
        if cohort_doc.get("schema") != SHADOW_SNAPSHOT_SCHEMA:
            raise ValueError(f"Cohort shadow file {fpath} has unexpected schema: {cohort_doc.get('schema')!r}")
        if cohort_doc.get("research_only") is not True:
            raise ValueError(f"Cohort shadow file {fpath} research_only must be True")
        if cohort_doc.get("actionable") is not False:
            raise ValueError(f"Cohort shadow file {fpath} actionable must be False")
        if cohort_doc.get("observation_mode") != SHADOW_OBSERVATION_MODE:
            raise ValueError(f"Cohort shadow file {fpath} observation_mode must be {SHADOW_OBSERVATION_MODE!r}")
        if cohort_doc.get("cohort") != cohort_name:
            raise ValueError(f"Cohort shadow file {fpath} cohort mismatch: got {cohort_doc.get('cohort')!r}")
        if cohort_doc.get("decision_date") != decision_day.isoformat():
            raise ValueError(f"Cohort shadow file {fpath} decision_date mismatch")
        if cohort_doc.get("intended_entry_date") != entry_day.isoformat():
            raise ValueError(f"Cohort shadow file {fpath} intended_entry_date mismatch")

        raw_candidates = cohort_doc.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError(f"Cohort shadow file {fpath} candidates must be a list")
        parsed_rows = tuple(
            ShadowCandidateRow.from_mapping(item)
            if isinstance(item, Mapping)
            else _raise_bad_candidate(fpath)
            for item in raw_candidates
        )
        required_cohort_keys = {
            "decision_date",
            "intended_entry_date",
            "horizon_sessions",
            "model_name",
            "bundle_manifest_sha256",
            "feature_contract_sha256",
            "model_sha256",
            "acceptance_passed",
            "actionable",
        }
        missing_c_keys = sorted(required_cohort_keys - set(cohort_doc.keys()))
        if missing_c_keys:
            raise ValueError(f"Cohort shadow file {fpath} missing required fields: {missing_c_keys}")
        raw_horizon = cohort_doc["horizon_sessions"]
        if isinstance(raw_horizon, bool) or not isinstance(raw_horizon, int):
            raise ValueError(f"Cohort shadow file {fpath} horizon_sessions must be int, got {raw_horizon!r}")
        raw_acc = cohort_doc["acceptance_passed"]
        if not isinstance(raw_acc, bool):
            raise ValueError(f"Cohort shadow file {fpath} acceptance_passed must be bool, got {raw_acc!r}")

        validated_payload = CohortShadowPayload(
            cohort=cohort_name,
            decision_date=str(cohort_doc["decision_date"]),
            intended_entry_date=str(cohort_doc["intended_entry_date"]),
            horizon_sessions=raw_horizon,
            model_name=str(cohort_doc["model_name"]),
            bundle_manifest_sha256=str(cohort_doc["bundle_manifest_sha256"]),
            feature_contract_sha256=str(cohort_doc["feature_contract_sha256"]),
            model_sha256=str(cohort_doc["model_sha256"]),
            acceptance_passed=raw_acc,
            actionable=cohort_doc["actionable"],
            candidates=parsed_rows,
        )

        c_meta = raw_cohorts_meta.get(cohort_name)
        if not isinstance(c_meta, dict):
            raise ValueError(f"Shadow snapshot _manifest.json missing cohorts[{cohort_name!r}] entry")
        if str(c_meta.get("sha256", "")).strip().lower() != actual_sha.lower():
            raise ValueError(f"Shadow snapshot cohorts[{cohort_name!r}].sha256 disagrees with files[{fname!r}]")
        if c_meta.get("actionable") is not False:
            raise ValueError(f"Shadow snapshot cohorts[{cohort_name!r}].actionable must be False")
        if c_meta.get("feature_contract_sha256") != validated_payload.feature_contract_sha256:
            raise ValueError(f"Shadow snapshot cohorts[{cohort_name!r}].feature_contract_sha256 mismatch")
        if c_meta.get("model_sha256") != validated_payload.model_sha256:
            raise ValueError(f"Shadow snapshot cohorts[{cohort_name!r}].model_sha256 mismatch")
        if c_meta.get("bundle_manifest_sha256") != validated_payload.bundle_manifest_sha256:
            raise ValueError(f"Shadow snapshot cohorts[{cohort_name!r}].bundle_manifest_sha256 mismatch")

        candidate_counts[cohort_name] = len(validated_payload.candidates)

    if LIVE_SCORES_FILENAME in raw_files:
        expected_ls_sha = raw_files.get(LIVE_SCORES_FILENAME)
        if not _is_sha256_hex(expected_ls_sha):
            raise ValueError(
                f"Shadow snapshot declares invalid SHA-256 for {LIVE_SCORES_FILENAME}: {expected_ls_sha!r}"
            )
        ls_path = _resolve_contained_file(
            snapshot_dir, LIVE_SCORES_FILENAME, label=f"shadow_snapshot.{LIVE_SCORES_FILENAME}"
        )
        actual_ls_sha = file_sha256(ls_path)
        if actual_ls_sha.lower() != str(expected_ls_sha).strip().lower():
            raise ValueError(
                f"SHA-256 tamper detected on {ls_path}: expected {str(expected_ls_sha).strip().lower()!r}, "
                f"observed {actual_ls_sha!r}"
            )
        verified_files[LIVE_SCORES_FILENAME] = actual_ls_sha

    verified_policy: dict[str, str | float] | None = None
    if "policy_provenance" in manifest:
        raw_policy = manifest["policy_provenance"]
        if not isinstance(raw_policy, Mapping) or not raw_policy:
            raise ValueError("Shadow snapshot _manifest.json policy_provenance must be a non-empty JSON object")
        unknown_keys = sorted(
            set(raw_policy.keys())
            - {"midcap_macro_shield_mode", "sp500_defensive_asset", "midcap_max_finra_days_to_cover"}
        )
        if unknown_keys:
            raise ValueError(f"Shadow snapshot policy_provenance contains unknown keys: {unknown_keys}")
        null_keys = sorted(str(k) for k, v in raw_policy.items() if v is None)
        if null_keys:
            raise ValueError(f"Shadow snapshot policy_provenance contains null values for keys: {null_keys}")
        verified_policy = _normalize_policy_provenance(
            midcap_macro_shield_mode=raw_policy.get("midcap_macro_shield_mode"),
            sp500_defensive_asset=raw_policy.get("sp500_defensive_asset"),
            midcap_max_finra_days_to_cover=raw_policy.get("midcap_max_finra_days_to_cover"),
        )

    result: dict[str, Any] = {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "verified": True,
        "snapshot_dir": snapshot_dir.as_posix(),
        "snapshot_manifest_sha256": file_sha256(manifest_path),
        "decision_date": decision_day.isoformat(),
        "intended_entry_date": entry_day.isoformat(),
        "recorded_at_utc": recorded_utc.isoformat(),
        "intended_entry_open_utc": entry_open_utc.isoformat(),
        "research_only": True,
        "actionable": False,
        "observation_mode": SHADOW_OBSERVATION_MODE,
        "bundle_manifest_sha256": bundle_sha_str,
        "files": verified_files,
        "candidate_counts": candidate_counts,
        "has_live_scores": LIVE_SCORES_FILENAME in verified_files,
    }
    if verified_policy:
        result["policy_provenance"] = verified_policy
    if isinstance(manifest.get("macro_regime_summary"), Mapping):
        result["macro_regime_summary"] = dict(manifest["macro_regime_summary"])
    return result


__all__ = [
    "DEFAULT_SHADOW_DIR",
    "DEFAULT_SHADOW_OUTPUT_DIR",
    "LIVE_SCORES_FILENAME",
    "SHADOW_OBSERVATION_MODE",
    "SHADOW_SNAPSHOT_SCHEMA",
    "verify_shadow_snapshot",
]
