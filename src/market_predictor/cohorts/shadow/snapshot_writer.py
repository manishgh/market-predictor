"""Atomic pre-entry clock-verified writer for immutable three-cohort shadow snapshots."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from market_predictor.cohorts.shadow.contracts import (
    LIVE_SCORES_FILENAME,
    SHADOW_LOG_NAME,
    SHADOW_OBSERVATION_MODE,
    SHADOW_SNAPSHOT_SCHEMA,
    CohortShadowPayload,
    ShadowCandidateRow,
    _json_safe,
    _normalize_policy_provenance,
    _require_aware_utc,
    _require_iso_date,
    _write_json_atomic,
)
from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import DefensiveAsset, MacroStressShieldMode
from market_predictor.evidence.hashing import file_sha256
from market_predictor.modeling.bundles.contracts import THREE_COHORT_NAMES
from market_predictor.modeling.bundles.manifest_verifier import verify_three_cohort_bundle


def record_three_cohort_shadow_snapshot(
    *,
    bundle_dir: Path,
    output_dir: Path,
    decision_date: str,
    intended_entry_date: str,
    cohort_candidates: Mapping[str, Sequence[ShadowCandidateRow]],
    recorded_at_utc: datetime | None = None,
    intended_entry_open_utc: datetime | None = None,
    expected_bundle_manifest_sha256: str | None = None,
    midcap_macro_shield_mode: MacroStressShieldMode | None = None,
    sp500_defensive_asset: DefensiveAsset | None = None,
    midcap_max_finra_days_to_cover: float | None = None,
    live_scores_parquet_bytes: bytes | None = None,
    macro_regime_summary: Mapping[str, Any] | None = None,
    fillability_guard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record an immutable, SHA-256-verified pre-entry three-cohort shadow snapshot."""
    policy_provenance = _normalize_policy_provenance(
        midcap_macro_shield_mode=midcap_macro_shield_mode,
        sp500_defensive_asset=sp500_defensive_asset,
        midcap_max_finra_days_to_cover=midcap_max_finra_days_to_cover,
    )
    verified_bundle = verify_three_cohort_bundle(bundle_dir)
    top_manifest_path = bundle_dir / "manifest.json"
    top_manifest_sha256 = file_sha256(top_manifest_path)
    if expected_bundle_manifest_sha256 is not None:
        expected_norm = expected_bundle_manifest_sha256.strip().lower()
        if top_manifest_sha256.lower() != expected_norm:
            raise ValueError(
                f"Bundle manifest SHA-256 mismatch for {top_manifest_path}: "
                f"expected {expected_norm!r}, observed {top_manifest_sha256!r}. "
                "Refusing to record a shadow snapshot against an unverified model bundle."
            )

    decision_day = _require_iso_date(decision_date, field_name="decision_date")
    entry_day = _require_iso_date(intended_entry_date, field_name="intended_entry_date")
    if entry_day < decision_day:
        raise ValueError(
            f"intended_entry_date ({intended_entry_date}) cannot precede decision_date ({decision_date})."
        )

    if intended_entry_open_utc is None:
        try:
            entry_clock = resolve_xnys_session_clock(entry_day)
        except DataReadinessError as exc:
            raise ValueError(
                f"Cannot resolve XNYS market open for intended_entry_date {intended_entry_date}: {exc}"
            ) from exc
        resolved_entry_open_utc = entry_clock.session_open_utc.astimezone(UTC)
    else:
        resolved_entry_open_utc = _require_aware_utc(
            intended_entry_open_utc,
            field_name="intended_entry_open_utc",
        )

    resolved_recorded_at_utc = (
        datetime.now(UTC)
        if recorded_at_utc is None
        else _require_aware_utc(recorded_at_utc, field_name="recorded_at_utc")
    )

    if resolved_recorded_at_utc >= resolved_entry_open_utc:
        raise ValueError(
            f"Pre-entry clock violation: shadow snapshot recorded_at_utc ({resolved_recorded_at_utc.isoformat()}) "
            f"is at or after intended market open ({resolved_entry_open_utc.isoformat()}) for {intended_entry_date}. "
            "Recording a shadow snapshot after entry open would contaminate prospective evidence with post-entry data."
        )

    missing_cohorts = [c for c in THREE_COHORT_NAMES if c not in cohort_candidates]
    if missing_cohorts:
        raise ValueError(f"cohort_candidates missing required cohorts: {missing_cohorts!r}")
    extra_cohorts = sorted(set(cohort_candidates.keys()) - set(THREE_COHORT_NAMES))
    if extra_cohorts:
        raise ValueError(f"cohort_candidates contains unrecognized cohorts: {extra_cohorts!r}")

    verified_cohorts = cast(Mapping[str, Mapping[str, Any]], verified_bundle["cohorts"])
    payloads: dict[str, CohortShadowPayload] = {}
    for cohort_name in THREE_COHORT_NAMES:
        raw_rows = cohort_candidates[cohort_name]
        rows_tuple = tuple(raw_rows)
        for row in rows_tuple:
            if not isinstance(row, ShadowCandidateRow):
                raise ValueError(
                    f"cohort {cohort_name!r} candidate must be ShadowCandidateRow, got {type(row).__name__}"
                )
            if row.actionable is not False:
                raise ValueError(f"cohort {cohort_name!r} candidate {row.ticker!r} must have actionable=False")
        v_cohort = verified_cohorts[cohort_name]
        payloads[cohort_name] = CohortShadowPayload(
            cohort=cohort_name,
            decision_date=decision_day.isoformat(),
            intended_entry_date=entry_day.isoformat(),
            horizon_sessions=int(v_cohort["horizon_sessions"]),
            model_name=str(v_cohort["model_name"]),
            bundle_manifest_sha256=str(v_cohort["bundle_manifest_sha256"]),
            feature_contract_sha256=str(v_cohort["feature_contract_sha256"]),
            model_sha256=str(v_cohort["model_sha256"]),
            acceptance_passed=bool(v_cohort["acceptance_passed"]),
            actionable=False,
            candidates=rows_tuple,
        )

    snapshot_dir = output_dir / decision_day.isoformat()
    if snapshot_dir.exists():
        raise FileExistsError(
            f"Shadow snapshot already exists for decision_date {decision_day.isoformat()} at {snapshot_dir}. "
            "Existing snapshots are immutable and cannot be overwritten."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / f".{decision_day.isoformat()}.{uuid4().hex}.tmp"
    staging_dir.mkdir(parents=True, exist_ok=False)
    try:
        files_sha256: dict[str, str] = {}
        cohort_summaries: dict[str, dict[str, Any]] = {}
        for cohort_name in THREE_COHORT_NAMES:
            payload = payloads[cohort_name]
            fname = f"{cohort_name}.json"
            fpath = staging_dir / fname
            _write_json_atomic(fpath, payload.to_dict())
            files_sha256[fname] = file_sha256(fpath)
            cohort_summaries[cohort_name] = {
                "file": fname,
                "sha256": files_sha256[fname],
                "model_name": payload.model_name,
                "horizon_sessions": payload.horizon_sessions,
                "bundle_manifest_sha256": payload.bundle_manifest_sha256,
                "feature_contract_sha256": payload.feature_contract_sha256,
                "model_sha256": payload.model_sha256,
                "acceptance_passed": payload.acceptance_passed,
                "actionable": False,
                "candidate_count": len(payload.candidates),
            }

        if live_scores_parquet_bytes is not None:
            ls_path = staging_dir / LIVE_SCORES_FILENAME
            ls_tmp = ls_path.with_name(f".{ls_path.name}.{uuid4().hex}.tmp")
            try:
                ls_tmp.write_bytes(live_scores_parquet_bytes)
                os.replace(ls_tmp, ls_path)
            finally:
                ls_tmp.unlink(missing_ok=True)
            files_sha256[LIVE_SCORES_FILENAME] = file_sha256(ls_path)

        manifest: dict[str, Any] = {
            "schema": SHADOW_SNAPSHOT_SCHEMA,
            "decision_date": decision_day.isoformat(),
            "intended_entry_date": entry_day.isoformat(),
            "recorded_at_utc": resolved_recorded_at_utc.isoformat(),
            "intended_entry_open_utc": resolved_entry_open_utc.isoformat(),
            "research_only": True,
            "actionable": False,
            "observation_mode": SHADOW_OBSERVATION_MODE,
            "bundle_dir": bundle_dir.as_posix(),
            "bundle_manifest_sha256": top_manifest_sha256,
            "cohorts": cohort_summaries,
            "files": files_sha256,
        }
        if policy_provenance:
            manifest["policy_provenance"] = policy_provenance
        if macro_regime_summary is not None:
            manifest["macro_regime_summary"] = _json_safe(dict(macro_regime_summary))
        if fillability_guard is not None:
            manifest["fillability_guard"] = _json_safe(dict(fillability_guard))
        staging_manifest_path = staging_dir / "_manifest.json"
        _write_json_atomic(staging_manifest_path, manifest)
        manifest_sha256 = file_sha256(staging_manifest_path)

        try:
            os.rename(staging_dir, snapshot_dir)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Shadow snapshot already exists for decision_date {decision_day.isoformat()} at {snapshot_dir}. "
                "Existing snapshots are immutable and cannot be overwritten."
            ) from exc
        except OSError as exc:
            if snapshot_dir.exists():
                raise FileExistsError(
                    f"Shadow snapshot already exists for decision_date {decision_day.isoformat()} at {snapshot_dir}. "
                    "Existing snapshots are immutable and cannot be overwritten."
                ) from exc
            raise
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    log_path = output_dir / SHADOW_LOG_NAME
    log_entry: dict[str, Any] = {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "decision_date": decision_day.isoformat(),
        "intended_entry_date": entry_day.isoformat(),
        "recorded_at_utc": resolved_recorded_at_utc.isoformat(),
        "intended_entry_open_utc": resolved_entry_open_utc.isoformat(),
        "research_only": True,
        "actionable": False,
        "observation_mode": SHADOW_OBSERVATION_MODE,
        "bundle_manifest_sha256": top_manifest_sha256,
        "snapshot_manifest_sha256": manifest_sha256,
        "snapshot_dir": snapshot_dir.as_posix(),
        "candidate_counts": {c: len(payloads[c].candidates) for c in THREE_COHORT_NAMES},
    }
    if policy_provenance:
        log_entry["policy_provenance"] = policy_provenance
    encoded_line = json.dumps(_json_safe(log_entry), separators=(",", ":"), sort_keys=True, allow_nan=False)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(encoded_line + "\n")

    return {
        **manifest,
        "snapshot_dir": snapshot_dir.as_posix(),
        "snapshot_manifest_sha256": manifest_sha256,
        "shadow_log_path": log_path.as_posix(),
    }


__all__ = ["record_three_cohort_shadow_snapshot"]
