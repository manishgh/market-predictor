"""Three-cohort prospective shadow snapshot recorder and pre-paper fillability guard (WP-D2).

Provides two fail-closed research-lane safeguards for the frozen three-cohort model bundle
(``sp500``, ``midcap_liquid``, ``catalyst_earnings``):

1. **Immutable Pre-Entry Shadow Snapshot Recorder:**
   - Strictly verifies the three-cohort model bundle via ``verify_three_cohort_bundle`` and
     pins the top-level bundle ``manifest.json`` SHA-256.
   - Enforces the ``R1`` pre-entry clock invariant: ``recorded_at_utc`` must be timezone-aware
     and strictly earlier than ``intended_entry_open_utc`` (resolved from the ``XNYS`` exchange
     calendar when not explicitly supplied).
   - Writes atomic per-cohort JSON snapshots (``sp500.json``, ``midcap_liquid.json``,
     ``catalyst_earnings.json``) plus a SHA-256 ``_manifest.json`` with ``research_only=True``,
     ``actionable=False``, and ``observation_mode="prospective_shadow_only"``.
   - Refuses to overwrite an existing snapshot directory (raises ``FileExistsError``) and
     appends an audit line to ``shadow_log.jsonl``.
   - ``verify_shadow_snapshot`` fails closed on missing files, schema errors, governance flag
     violations, post-entry timestamps, bundle hash mismatches, or any 1-byte file tamper.

2. **Pre-Paper Liquidity & Fillability Guard:**
   - Evaluates a proposed order basket before paper or live execution to prevent partial-fill
     capital under-deployment and equal-weight distortion (such as the November 30 observed
     62.93% capital deployment and 11.78 percentage-point weight distortion).
   - Aligns deployment ratio and single-name weight distortion directly with
     ``paper_entry_audit.execution_parity_summary``.
   - Enforces ``actionable_flag``, universe roster freshness, SEC coverage completeness,
     per-order opening-bar and 20-day median ADV participation limits, binary clinical/pharma
     biotech veto policy, minimum capital deployment ratio, and maximum weight distortion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.core.calendar import (
    parse_optional_utc_timestamp as parse_utc_timestamp,
)
from market_predictor.core.calendar import (
    resolve_xnys_session_clock,
)
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256
from market_predictor.research_lane.cohort_bundle import (
    DEFAULT_BUNDLE_DIR,
    THREE_COHORT_NAMES,
    verify_three_cohort_bundle,
)
from market_predictor.research_lane.sector_classification import UNKNOWN_SECTOR
from market_predictor.research_lane.two_signal_engine import (
    combine_two_signals,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)

SHADOW_SNAPSHOT_SCHEMA: Final[str] = "market_predictor.research_lane.three_cohort_shadow.v1"
FILLABILITY_GUARD_SCHEMA: Final[str] = "market_predictor.research_lane.fillability_guard.v1"
DEFAULT_SHADOW_DIR: Final[Path] = Path("data/research/research_lane/three_cohort_shadow")
SHADOW_LOG_NAME: Final[str] = "shadow_log.jsonl"
SHADOW_OBSERVATION_MODE: Final[str] = "prospective_shadow_only"

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_COHORT_FILE_NAMES: Final[tuple[str, ...]] = tuple(f"{cohort}.json" for cohort in THREE_COHORT_NAMES)


# ---------------------------------------------------------------------------
# Internal helpers: validation, JSON safety, atomic IO
# ---------------------------------------------------------------------------


def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value.strip().lower()))


def _require_aware_utc(ts: datetime, *, field_name: str) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime")
    return ts.astimezone(UTC)


def _require_iso_date(raw: object, *, field_name: str) -> date:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO YYYY-MM-DD date string")
    try:
        parsed = date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid ISO YYYY-MM-DD date: {raw!r}") from exc
    if raw.strip() != parsed.isoformat():
        raise ValueError(f"{field_name} must use canonical YYYY-MM-DD formatting, got {raw!r}")
    return parsed


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    encoded = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True, allow_nan=False)
    try:
        tmp.write_text(encoded + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _resolve_contained_file(root_dir: Path, rel_path: str, *, label: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    candidate = (root_dir / rel_path).resolve()
    root_resolved = root_dir.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} escapes directory {root_dir}: {rel_path!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"{label} missing on disk: {candidate}")
    return candidate


def _opt_positive_finite_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


# ---------------------------------------------------------------------------
# Shadow Snapshot Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShadowCandidateRow:
    """One ranked prospective shadow candidate row inside a cohort snapshot."""

    rank: int
    security_id: str
    ticker: str
    cohort: str
    sector: str
    score: float
    binary_biotech: bool
    median_dollar_volume_20d: float | None
    target_weight: float
    actionable: bool = False
    technical_signal: dict[str, Any] | None = None
    catalyst_news_signal: dict[str, Any] | None = None
    combined_signal_action: str | None = None

    def __post_init__(self) -> None:
        if self.actionable is not False:
            raise ValueError(
                f"ShadowCandidateRow for {self.ticker!r} ({self.security_id!r}) must have actionable=False; "
                "shadow snapshots are observational only and cannot authorize execution."
            )
        if isinstance(self.rank, bool) or self.rank < 1:
            raise ValueError(f"rank must be an integer >= 1, got {self.rank!r}")
        if not isinstance(self.security_id, str) or not self.security_id.strip():
            raise ValueError("security_id must be a non-empty string")
        if not isinstance(self.ticker, str) or not self.ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if self.cohort not in THREE_COHORT_NAMES:
            raise ValueError(f"cohort must be one of {THREE_COHORT_NAMES}, got {self.cohort!r}")
        if not isinstance(self.sector, str) or not self.sector.strip():
            raise ValueError("sector must be a non-empty string (use 'Unknown' when unmapped)")
        if isinstance(self.score, bool) or not math.isfinite(self.score):
            raise ValueError(f"score must be a finite float, got {self.score!r}")
        if not isinstance(self.binary_biotech, bool):
            raise ValueError(f"binary_biotech must be a bool, got {self.binary_biotech!r}")
        if self.median_dollar_volume_20d is not None:
            if (
                isinstance(self.median_dollar_volume_20d, bool)
                or not math.isfinite(self.median_dollar_volume_20d)
                or self.median_dollar_volume_20d <= 0.0
            ):
                raise ValueError(
                    "median_dollar_volume_20d must be None or a positive finite float; "
                    f"unavailable liquidity must remain None rather than {self.median_dollar_volume_20d!r}"
                )
        if isinstance(self.target_weight, bool) or not math.isfinite(self.target_weight) or not (0.0 <= self.target_weight <= 1.0):
            raise ValueError(f"target_weight must be a finite float in [0.0, 1.0], got {self.target_weight!r}")
        if self.technical_signal is not None and not isinstance(self.technical_signal, dict):
            raise ValueError(
                f"technical_signal must be a dict or None, got {type(self.technical_signal).__name__}"
            )
        if self.catalyst_news_signal is not None and not isinstance(self.catalyst_news_signal, dict):
            raise ValueError(
                f"catalyst_news_signal must be a dict or None, got {type(self.catalyst_news_signal).__name__}"
            )
        if self.combined_signal_action is not None and (
            not isinstance(self.combined_signal_action, str) or not self.combined_signal_action.strip()
        ):
            raise ValueError(
                f"combined_signal_action must be a non-empty string or None, got {self.combined_signal_action!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "security_id": self.security_id,
            "ticker": self.ticker,
            "cohort": self.cohort,
            "sector": self.sector,
            "score": float(self.score),
            "binary_biotech": bool(self.binary_biotech),
            "median_dollar_volume_20d": (
                None if self.median_dollar_volume_20d is None else float(self.median_dollar_volume_20d)
            ),
            "target_weight": float(self.target_weight),
            "actionable": False,
            "technical_signal": None if self.technical_signal is None else _json_safe(self.technical_signal),
            "catalyst_news_signal": (
                None if self.catalyst_news_signal is None else _json_safe(self.catalyst_news_signal)
            ),
            "combined_signal_action": self.combined_signal_action,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ShadowCandidateRow:
        required = {
            "rank",
            "security_id",
            "ticker",
            "cohort",
            "sector",
            "score",
            "binary_biotech",
            "median_dollar_volume_20d",
            "target_weight",
            "actionable",
        }
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ValueError(f"ShadowCandidateRow missing required fields: {missing}")
        if raw["actionable"] is not False:
            raise ValueError(f"ShadowCandidateRow actionable must be False, got {raw['actionable']!r}")
        if not isinstance(raw["binary_biotech"], bool):
            raise ValueError(f"ShadowCandidateRow binary_biotech must be bool, got {raw['binary_biotech']!r}")
        raw_rank = raw["rank"]
        if isinstance(raw_rank, bool) or not isinstance(raw_rank, int):
            raise ValueError(f"ShadowCandidateRow rank must be int, got {raw_rank!r}")
        raw_score = raw["score"]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ValueError(f"ShadowCandidateRow score must be float, got {raw_score!r}")
        raw_weight = raw["target_weight"]
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"ShadowCandidateRow target_weight must be float, got {raw_weight!r}")
        raw_adv = raw["median_dollar_volume_20d"]
        adv_val: float | None
        if raw_adv is None:
            adv_val = None
        elif isinstance(raw_adv, bool) or not isinstance(raw_adv, (int, float)):
            raise ValueError(f"ShadowCandidateRow median_dollar_volume_20d must be float or None, got {raw_adv!r}")
        else:
            adv_val = float(raw_adv)
        raw_tech = raw.get("technical_signal")
        tech_val: dict[str, Any] | None
        if raw_tech is None:
            tech_val = None
        elif isinstance(raw_tech, Mapping):
            tech_val = dict(raw_tech)
        else:
            raise ValueError(f"ShadowCandidateRow technical_signal must be a mapping or None, got {raw_tech!r}")
        raw_cat = raw.get("catalyst_news_signal")
        cat_val: dict[str, Any] | None
        if raw_cat is None:
            cat_val = None
        elif isinstance(raw_cat, Mapping):
            cat_val = dict(raw_cat)
        else:
            raise ValueError(f"ShadowCandidateRow catalyst_news_signal must be a mapping or None, got {raw_cat!r}")
        raw_comb = raw.get("combined_signal_action")
        comb_val: str | None
        if raw_comb is None:
            comb_val = None
        elif isinstance(raw_comb, str) and raw_comb.strip():
            comb_val = raw_comb.strip()
        else:
            raise ValueError(
                f"ShadowCandidateRow combined_signal_action must be a non-empty string or None, got {raw_comb!r}"
            )
        return cls(
            rank=raw_rank,
            security_id=str(raw["security_id"]),
            ticker=str(raw["ticker"]),
            cohort=str(raw["cohort"]),
            sector=str(raw["sector"]),
            score=float(raw_score),
            binary_biotech=raw["binary_biotech"],
            median_dollar_volume_20d=adv_val,
            target_weight=float(raw_weight),
            actionable=raw["actionable"],
            technical_signal=tech_val,
            catalyst_news_signal=cat_val,
            combined_signal_action=comb_val,
        )


@dataclass(frozen=True, slots=True)
class CohortShadowPayload:
    """Complete per-cohort shadow prediction payload written to ``<cohort>.json``."""

    cohort: str
    decision_date: str
    intended_entry_date: str
    horizon_sessions: int
    model_name: str
    bundle_manifest_sha256: str
    feature_contract_sha256: str
    model_sha256: str
    acceptance_passed: bool
    actionable: bool
    candidates: tuple[ShadowCandidateRow, ...]

    def __post_init__(self) -> None:
        if self.cohort not in THREE_COHORT_NAMES:
            raise ValueError(f"cohort must be one of {THREE_COHORT_NAMES}, got {self.cohort!r}")
        decision_day = _require_iso_date(self.decision_date, field_name="decision_date")
        entry_day = _require_iso_date(self.intended_entry_date, field_name="intended_entry_date")
        if entry_day < decision_day:
            raise ValueError(
                f"intended_entry_date ({self.intended_entry_date}) cannot precede decision_date ({self.decision_date})"
            )
        if isinstance(self.horizon_sessions, bool) or self.horizon_sessions < 1:
            raise ValueError(f"horizon_sessions must be >= 1, got {self.horizon_sessions!r}")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        for label, digest in (
            ("bundle_manifest_sha256", self.bundle_manifest_sha256),
            ("feature_contract_sha256", self.feature_contract_sha256),
            ("model_sha256", self.model_sha256),
        ):
            if not _is_sha256_hex(digest):
                raise ValueError(f"{label} must be a 64-character hex SHA-256 digest, got {digest!r}")
        if not isinstance(self.acceptance_passed, bool):
            raise ValueError(f"acceptance_passed must be a bool, got {self.acceptance_passed!r}")
        if self.actionable is not False:
            raise ValueError(
                f"CohortShadowPayload for {self.cohort!r} must have actionable=False; "
                "shadow snapshots are observational only."
            )
        seen_sids: set[str] = set()
        seen_ranks: set[int] = set()
        for row in self.candidates:
            if not isinstance(row, ShadowCandidateRow):
                raise ValueError(f"all candidates must be ShadowCandidateRow instances, got {type(row).__name__}")
            if row.cohort != self.cohort:
                raise ValueError(
                    f"candidate {row.ticker!r} ({row.security_id!r}) has cohort={row.cohort!r}, "
                    f"expected {self.cohort!r}"
                )
            if row.actionable is not False:
                raise ValueError(f"candidate {row.ticker!r} must have actionable=False")
            if row.security_id in seen_sids:
                raise ValueError(f"duplicate security_id {row.security_id!r} in cohort {self.cohort!r}")
            if row.rank in seen_ranks:
                raise ValueError(f"duplicate rank {row.rank} in cohort {self.cohort!r}")
            seen_sids.add(row.security_id)
            seen_ranks.add(row.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SHADOW_SNAPSHOT_SCHEMA,
            "research_only": True,
            "observation_mode": SHADOW_OBSERVATION_MODE,
            "cohort": self.cohort,
            "decision_date": self.decision_date,
            "intended_entry_date": self.intended_entry_date,
            "horizon_sessions": int(self.horizon_sessions),
            "model_name": self.model_name,
            "bundle_manifest_sha256": self.bundle_manifest_sha256,
            "feature_contract_sha256": self.feature_contract_sha256,
            "model_sha256": self.model_sha256,
            "acceptance_passed": bool(self.acceptance_passed),
            "actionable": False,
            "candidate_count": len(self.candidates),
            "candidates": [row.to_dict() for row in self.candidates],
        }


# ---------------------------------------------------------------------------
# Shadow Snapshot Recorder & Fail-Closed Verifier
# ---------------------------------------------------------------------------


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
) -> dict[str, Any]:
    """Record an immutable, SHA-256-verified pre-entry three-cohort shadow snapshot.

    Enforces:
    1. Fail-closed verification of ``bundle_dir`` via ``verify_three_cohort_bundle`` and exact
       optional ``expected_bundle_manifest_sha256`` check against ``<bundle_dir>/manifest.json``.
    2. Strict pre-entry clock invariant (``R1``): ``recorded_at_utc`` must be timezone-aware and
       strictly earlier than ``intended_entry_open_utc`` (preventing post-entry catch-up
       contamination).
    3. Presence of all three cohorts (``sp500``, ``midcap_liquid``, ``catalyst_earnings``),
       ``actionable=False`` on every row, atomic per-cohort JSON and ``_manifest.json`` creation,
       immutability (never overwrites an existing ``<output_dir>/<decision_date>`` directory),
       and append-only logging to ``<output_dir>/shadow_log.jsonl``.
    """
    # Step 1: Strictly verify model bundle and top-level manifest digest.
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

    # Step 2: Validate dates and enforce strict pre-entry R1 clock invariant.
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

    # Step 3: Validate all three cohorts and build per-cohort payloads.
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

    # Immutability check before staging.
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
    encoded_line = json.dumps(_json_safe(log_entry), separators=(",", ":"), sort_keys=True, allow_nan=False)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(encoded_line + "\n")

    return {
        **manifest,
        "snapshot_dir": snapshot_dir.as_posix(),
        "snapshot_manifest_sha256": manifest_sha256,
        "shadow_log_path": log_path.as_posix(),
    }


def verify_shadow_snapshot(
    snapshot_dir: Path,
    *,
    expected_bundle_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed integrity and governance verification of a three-cohort shadow snapshot.

    Raises ``ValueError`` on missing ``_manifest.json``, invalid schema, ``research_only != True``,
    ``actionable != False``, ``observation_mode != "prospective_shadow_only"``, post-entry
    timestamps (``recorded_at_utc >= intended_entry_open_utc``), bundle hash mismatch, or any
    1-byte tamper in any cohort JSON file.
    """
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
    expected_file_set = set(_COHORT_FILE_NAMES)
    actual_file_set = set(raw_files.keys())
    if actual_file_set != expected_file_set:
        raise ValueError(
            f"Shadow snapshot files mapping must contain exactly {sorted(expected_file_set)}, "
            f"got {sorted(actual_file_set)}"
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
            else (_raise_bad_candidate(fpath))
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

        # Re-validate via CohortShadowPayload to enforce cohort consistency, hashes, and uniqueness.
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

    return {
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
    }


def _raise_bad_candidate(fpath: Path) -> ShadowCandidateRow:
    raise ValueError(f"Cohort shadow file {fpath} contains non-object candidate entry")


# ---------------------------------------------------------------------------
# Pre-Paper Liquidity & Fillability Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProposedOrder:
    """One proposed equity buy order submitted to the pre-paper fillability guard."""

    security_id: str
    ticker: str
    cohort: str
    target_usd: float
    median_dollar_volume_20d: float | None
    estimated_opening_bar_usd: float | None = None
    binary_biotech: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.security_id, str) or not self.security_id.strip():
            raise ValueError("security_id must be a non-empty string")
        if not isinstance(self.ticker, str) or not self.ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if not isinstance(self.cohort, str) or not self.cohort.strip():
            raise ValueError("cohort must be a non-empty string")
        if isinstance(self.target_usd, bool) or not math.isfinite(self.target_usd) or self.target_usd <= 0.0:
            raise ValueError(f"target_usd must be a positive finite float, got {self.target_usd!r}")
        if not isinstance(self.binary_biotech, bool):
            raise ValueError(f"binary_biotech must be a bool, got {self.binary_biotech!r}")


@dataclass(frozen=True, slots=True)
class FillabilityGuardConfig:
    """Thresholds controlling opening-bar participation, ADV participation, and basket parity."""

    opening_liquidity_fraction: float = 0.03
    max_opening_bar_participation: float = 0.05
    max_adv_participation: float = 0.0025
    min_deployment_ratio: float = 0.90
    max_weight_distortion_pp: float = 2.0
    veto_binary_biotech: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("opening_liquidity_fraction", self.opening_liquidity_fraction),
            ("max_opening_bar_participation", self.max_opening_bar_participation),
            ("max_adv_participation", self.max_adv_participation),
            ("min_deployment_ratio", self.min_deployment_ratio),
        ):
            if isinstance(val, bool) or not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError(f"{name} must be a finite float in (0.0, 1.0], got {val!r}")
        if (
            isinstance(self.max_weight_distortion_pp, bool)
            or not math.isfinite(self.max_weight_distortion_pp)
            or self.max_weight_distortion_pp < 0.0
        ):
            raise ValueError(
                f"max_weight_distortion_pp must be a non-negative finite float, got {self.max_weight_distortion_pp!r}"
            )
        if not isinstance(self.veto_binary_biotech, bool):
            raise ValueError(f"veto_binary_biotech must be a bool, got {self.veto_binary_biotech!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "opening_liquidity_fraction": float(self.opening_liquidity_fraction),
            "max_opening_bar_participation": float(self.max_opening_bar_participation),
            "max_adv_participation": float(self.max_adv_participation),
            "min_deployment_ratio": float(self.min_deployment_ratio),
            "max_weight_distortion_pp": float(self.max_weight_distortion_pp),
            "veto_binary_biotech": bool(self.veto_binary_biotech),
        }


@dataclass(frozen=True, slots=True)
class OrderFillabilityCheck:
    """Per-order liquidity, participation, biotech-veto, and weight-distortion audit result."""

    security_id: str
    ticker: str
    cohort: str
    target_usd: float
    median_dollar_volume_20d: float | None
    opening_bar_usd: float | None
    opening_bar_source: str
    binary_biotech: bool
    binary_biotech_vetoed: bool
    opening_bar_cap_usd: float | None
    adv_cap_usd: float | None
    opening_bar_participation: float | None
    adv_participation: float | None
    safe_fillable_usd: float
    fillable_ratio: float
    target_weight: float
    fillable_weight: float
    weight_distortion_pp: float
    order_admitted: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "security_id": self.security_id,
            "ticker": self.ticker,
            "cohort": self.cohort,
            "target_usd": float(self.target_usd),
            "median_dollar_volume_20d": (
                None if self.median_dollar_volume_20d is None else float(self.median_dollar_volume_20d)
            ),
            "opening_bar_usd": None if self.opening_bar_usd is None else float(self.opening_bar_usd),
            "opening_bar_source": self.opening_bar_source,
            "binary_biotech": bool(self.binary_biotech),
            "binary_biotech_vetoed": bool(self.binary_biotech_vetoed),
            "opening_bar_cap_usd": None if self.opening_bar_cap_usd is None else float(self.opening_bar_cap_usd),
            "adv_cap_usd": None if self.adv_cap_usd is None else float(self.adv_cap_usd),
            "opening_bar_participation": (
                None if self.opening_bar_participation is None else float(self.opening_bar_participation)
            ),
            "adv_participation": None if self.adv_participation is None else float(self.adv_participation),
            "safe_fillable_usd": float(self.safe_fillable_usd),
            "fillable_ratio": float(self.fillable_ratio),
            "target_weight": float(self.target_weight),
            "fillable_weight": float(self.fillable_weight),
            "weight_distortion_pp": float(self.weight_distortion_pp),
            "order_admitted": bool(self.order_admitted),
            "issues": list(self.issues),
        }


@dataclass(frozen=True, slots=True)
class FillabilityGuardReport:
    """Basket-level pre-paper admission report aligned with ``execution_parity_summary``."""

    schema: str
    admitted: bool
    actionable_flag: bool
    roster_fresh: bool
    sec_coverage_complete: bool
    total_target_usd: float
    total_fillable_usd: float
    idle_unfillable_usd: float
    expected_deployment_ratio: float | None
    max_weight_distortion_pp: float | None
    config: FillabilityGuardConfig
    orders: tuple[OrderFillabilityCheck, ...]
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "admitted": bool(self.admitted),
            "actionable_flag": bool(self.actionable_flag),
            "roster_fresh": bool(self.roster_fresh),
            "sec_coverage_complete": bool(self.sec_coverage_complete),
            "total_target_usd": float(self.total_target_usd),
            "total_fillable_usd": float(self.total_fillable_usd),
            "idle_unfillable_usd": float(self.idle_unfillable_usd),
            "expected_deployment_ratio": (
                None if self.expected_deployment_ratio is None else float(self.expected_deployment_ratio)
            ),
            "max_weight_distortion_pp": (
                None if self.max_weight_distortion_pp is None else float(self.max_weight_distortion_pp)
            ),
            "config": self.config.to_dict(),
            "orders": [o.to_dict() for o in self.orders],
            "blocking_reasons": list(self.blocking_reasons),
        }


def evaluate_fillability_guard(
    *,
    orders: Sequence[ProposedOrder],
    actionable_flag: bool,
    roster_fresh: bool,
    sec_coverage_complete: bool,
    config: FillabilityGuardConfig = FillabilityGuardConfig(),
) -> FillabilityGuardReport:
    """Evaluate pre-paper fillability, liquidity participation, and basket parity gates.

    Computes per-order ``safe_fillable_usd = min(target_usd, max_opening_bar_participation *
    opening_bar_usd, max_adv_participation * adv)`` (or ``0.0`` if ADV is missing/invalid or
    the order is vetoed as binary biotech), then computes ``expected_deployment_ratio`` and
    ``max_weight_distortion_pp`` matching ``paper_entry_audit.execution_parity_summary``.
    """
    blocking_reasons: list[str] = []
    is_actionable = actionable_flag is True
    is_roster_fresh = roster_fresh is True
    is_sec_complete = sec_coverage_complete is True

    if not is_actionable:
        blocking_reasons.append(
            "Observational shadow mode only (actionable_flag=False): paper and live order emission is blocked."
        )
    if not is_roster_fresh:
        blocking_reasons.append(
            "Universe roster is stale (roster_fresh=False): point-in-time universe membership must be refreshed before order admission."
        )
    if not is_sec_complete:
        blocking_reasons.append(
            "SEC filing coverage is incomplete (sec_coverage_complete=False): "
            "required SEC submissions and facts must be complete before order admission."
        )

    orders_tuple = tuple(orders)
    if not orders_tuple:
        blocking_reasons.append("No proposed orders supplied: an empty basket cannot be admitted.")
        return FillabilityGuardReport(
            schema=FILLABILITY_GUARD_SCHEMA,
            admitted=False,
            actionable_flag=is_actionable,
            roster_fresh=is_roster_fresh,
            sec_coverage_complete=is_sec_complete,
            total_target_usd=0.0,
            total_fillable_usd=0.0,
            idle_unfillable_usd=0.0,
            expected_deployment_ratio=None,
            max_weight_distortion_pp=None,
            config=config,
            orders=(),
            blocking_reasons=tuple(blocking_reasons),
        )

    pre_rows: list[dict[str, Any]] = []
    for order in orders_tuple:
        if not isinstance(order, ProposedOrder):
            raise ValueError(f"every order must be a ProposedOrder instance, got {type(order).__name__}")

        adv = _opt_positive_finite_float(order.median_dollar_volume_20d)
        adv_valid = adv is not None

        opening_bar_usd: float | None
        opening_bar_source: str
        if order.estimated_opening_bar_usd is not None:
            direct_open = _opt_positive_finite_float(order.estimated_opening_bar_usd)
            if direct_open is not None:
                opening_bar_usd = direct_open
                opening_bar_source = "direct_opening_bar_usd"
            else:
                opening_bar_usd = None
                opening_bar_source = "invalid_direct_opening_bar_usd"
        elif adv_valid:
            assert adv is not None
            opening_bar_usd = config.opening_liquidity_fraction * adv
            opening_bar_source = "adv_fraction_proxy"
        else:
            opening_bar_usd = None
            opening_bar_source = "unavailable"

        adv_cap_usd = (config.max_adv_participation * adv) if adv is not None else None
        opening_bar_cap_usd = (
            config.max_opening_bar_participation * opening_bar_usd if opening_bar_usd is not None else None
        )
        adv_participation = (order.target_usd / adv) if adv is not None else None
        opening_bar_participation = (order.target_usd / opening_bar_usd) if opening_bar_usd is not None else None
        biotech_vetoed = bool(order.binary_biotech and config.veto_binary_biotech)

        order_issues: list[str] = []
        if biotech_vetoed:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) is flagged as binary biotech and vetoed under current policy."
            )
        if not adv_valid:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) lacks a valid positive 20-day median dollar volume "
                f"(observed {order.median_dollar_volume_20d!r})."
            )
        if order.estimated_opening_bar_usd is not None and opening_bar_usd is None:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) has an invalid opening-bar dollar volume estimate "
                f"(observed {order.estimated_opening_bar_usd!r})."
            )
        if opening_bar_cap_usd is not None and order.target_usd > opening_bar_cap_usd + 1e-12:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) target order ${order.target_usd:,.2f} exceeds "
                f"{100.0 * config.max_opening_bar_participation:.2f}% of opening-bar liquidity "
                f"(safe cap ${opening_bar_cap_usd:,.2f})."
            )
        if adv_cap_usd is not None and order.target_usd > adv_cap_usd + 1e-12:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) target order ${order.target_usd:,.2f} exceeds "
                f"{100.0 * config.max_adv_participation:.3f}% of 20-day median ADV "
                f"(safe cap ${adv_cap_usd:,.2f})."
            )

        if biotech_vetoed or not adv_valid or opening_bar_cap_usd is None or adv_cap_usd is None:
            safe_fillable_usd = 0.0
        else:
            safe_fillable_usd = min(order.target_usd, opening_bar_cap_usd, adv_cap_usd)

        pre_rows.append(
            {
                "order": order,
                "adv": adv,
                "opening_bar_usd": opening_bar_usd,
                "opening_bar_source": opening_bar_source,
                "biotech_vetoed": biotech_vetoed,
                "opening_bar_cap_usd": opening_bar_cap_usd,
                "adv_cap_usd": adv_cap_usd,
                "opening_bar_participation": opening_bar_participation,
                "adv_participation": adv_participation,
                "safe_fillable_usd": safe_fillable_usd,
                "issues": tuple(order_issues),
            }
        )

    total_target_usd = sum(float(item["order"].target_usd) for item in pre_rows)
    total_fillable_usd = sum(float(item["safe_fillable_usd"]) for item in pre_rows)
    idle_unfillable_usd = max(0.0, total_target_usd - total_fillable_usd)
    expected_deployment_ratio = total_fillable_usd / total_target_usd if total_target_usd > 0.0 else None

    order_checks: list[OrderFillabilityCheck] = []
    for item in pre_rows:
        order = cast(ProposedOrder, item["order"])
        safe_fillable = float(item["safe_fillable_usd"])
        target_w = order.target_usd / total_target_usd
        # Matches paper_entry_audit.execution_parity_summary: actual realized share of deployed capital,
        # falling back to 0.0 when nothing is fillable.
        fillable_w = (safe_fillable / total_fillable_usd) if total_fillable_usd > 0.0 else 0.0
        distortion_pp = abs(fillable_w - target_w) * 100.0
        issues_tuple = cast(tuple[str, ...], item["issues"])
        order_checks.append(
            OrderFillabilityCheck(
                security_id=order.security_id,
                ticker=order.ticker,
                cohort=order.cohort,
                target_usd=float(order.target_usd),
                median_dollar_volume_20d=cast(float | None, item["adv"]),
                opening_bar_usd=cast(float | None, item["opening_bar_usd"]),
                opening_bar_source=str(item["opening_bar_source"]),
                binary_biotech=order.binary_biotech,
                binary_biotech_vetoed=bool(item["biotech_vetoed"]),
                opening_bar_cap_usd=cast(float | None, item["opening_bar_cap_usd"]),
                adv_cap_usd=cast(float | None, item["adv_cap_usd"]),
                opening_bar_participation=cast(float | None, item["opening_bar_participation"]),
                adv_participation=cast(float | None, item["adv_participation"]),
                safe_fillable_usd=safe_fillable,
                fillable_ratio=safe_fillable / order.target_usd,
                target_weight=target_w,
                fillable_weight=fillable_w,
                weight_distortion_pp=distortion_pp,
                order_admitted=len(issues_tuple) == 0,
                issues=issues_tuple,
            )
        )
        blocking_reasons.extend(issues_tuple)

    max_weight_distortion_pp = max(check.weight_distortion_pp for check in order_checks)

    if expected_deployment_ratio is not None and expected_deployment_ratio < config.min_deployment_ratio - 1e-12:
        blocking_reasons.append(
            f"Expected capital deployment is {100.0 * expected_deployment_ratio:.2f}% "
            f"(${total_fillable_usd:,.2f} of ${total_target_usd:,.2f}), below the required "
            f"{100.0 * config.min_deployment_ratio:.2f}% minimum."
        )
    if max_weight_distortion_pp > config.max_weight_distortion_pp + 1e-12:
        blocking_reasons.append(
            f"Maximum single-name weight distortion is {max_weight_distortion_pp:.2f} percentage points, "
            f"exceeding the {config.max_weight_distortion_pp:.2f} percentage-point limit."
        )

    return FillabilityGuardReport(
        schema=FILLABILITY_GUARD_SCHEMA,
        admitted=len(blocking_reasons) == 0,
        actionable_flag=is_actionable,
        roster_fresh=is_roster_fresh,
        sec_coverage_complete=is_sec_complete,
        total_target_usd=total_target_usd,
        total_fillable_usd=total_fillable_usd,
        idle_unfillable_usd=idle_unfillable_usd,
        expected_deployment_ratio=expected_deployment_ratio,
        max_weight_distortion_pp=max_weight_distortion_pp,
        config=config,
        orders=tuple(order_checks),
        blocking_reasons=tuple(blocking_reasons),
    )


# ---------------------------------------------------------------------------
# Read-Only Bundle Shadow Smoke Helper
# ---------------------------------------------------------------------------


def _extract_raw_adv_from_oos_row(row: Mapping[str, Any]) -> float | None:
    """Extract raw USD 20-day median dollar volume when explicitly available; never invert normalized ranks."""
    direct = _opt_positive_finite_float(row.get("median_dollar_volume_20d"))
    if direct is not None:
        return direct
    raw_snap = row.get("feature_snapshot_json")
    if isinstance(raw_snap, str) and raw_snap.strip():
        try:
            snap = json.loads(raw_snap)
        except json.JSONDecodeError:
            return None
        if isinstance(snap, Mapping):
            snap_direct = _opt_positive_finite_float(snap.get("median_dollar_volume_20d"))
            if snap_direct is not None:
                return snap_direct
            # `log_trailing_dollar_volume_20d` in catalyst_earnings is natural log of raw USD ADV.
            log_dv = snap.get("log_trailing_dollar_volume_20d")
            if isinstance(log_dv, (int, float)) and not isinstance(log_dv, bool) and math.isfinite(log_dv) and log_dv > 0.0:
                try:
                    recovered = math.exp(float(log_dv))
                except OverflowError:
                    return None
                if math.isfinite(recovered) and recovered > 0.0:
                    return recovered
    return None


def _clean_sector(raw: object) -> str:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return UNKNOWN_SECTOR


def _parse_feature_snapshot(raw_snap: object) -> dict[str, Any]:
    if not isinstance(raw_snap, str) or not raw_snap.strip():
        return {}
    try:
        parsed = json.loads(raw_snap)
    except json.JSONDecodeError:
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _snapshot_optional_float(snapshot: Mapping[str, Any], key: str) -> float | None:
    if key not in snapshot:
        return None
    raw = snapshot[key]
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _snapshot_optional_flag(snapshot: Mapping[str, Any], primary_key: str, fallback_key: str) -> bool | None:
    if primary_key in snapshot:
        raw = snapshot[primary_key]
    elif fallback_key in snapshot:
        raw = snapshot[fallback_key]
    else:
        return None
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val > 0.0


def _compute_cohort_rank_percentiles(values_by_id: Mapping[str, float]) -> dict[str, float]:
    if not values_by_id:
        return {}
    series = pd.Series(values_by_id, dtype="float64")
    ranked = series.rank(method="average", pct=True)
    return {str(sid): float(val) for sid, val in ranked.items()}


def run_shadow_smoke_check_from_bundle(
    bundle_dir: Path,
    output_dir: Path,
    *,
    decision_date: str | None = None,
    top_k: int = 5,
    notional_per_order_usd: float = 2_000.0,
) -> dict[str, Any]:
    """Read-only bundle smoke check: build, record, verify a shadow snapshot and run the shadow-mode guard.

    Verifies ``bundle_dir`` fail-closed, loads ``oos_predictions.parquet`` for all three cohorts,
    selects ``decision_date`` (or the latest common valid ``decision_date`` across all three
    cohorts), records and verifies an immutable pre-entry shadow snapshot in ``output_dir``, and
    evaluates ``evaluate_fillability_guard(..., actionable_flag=False, ...)`` confirming that
    shadow mode never admits paper or live orders.
    """
    if isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    if isinstance(notional_per_order_usd, bool) or not math.isfinite(notional_per_order_usd) or notional_per_order_usd <= 0.0:
        raise ValueError(f"notional_per_order_usd must be a positive finite float, got {notional_per_order_usd!r}")

    verify_three_cohort_bundle(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    bundle_manifest_sha256 = file_sha256(manifest_path)
    top_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cohorts_manifest = cast(Mapping[str, Mapping[str, Any]], top_manifest["cohorts"])

    frames: dict[str, pd.DataFrame] = {}
    dates_by_cohort: dict[str, set[str]] = {}
    for cohort_name in THREE_COHORT_NAMES:
        oos_rel = str(cohorts_manifest[cohort_name]["oos_predictions_path"])
        oos_path = _resolve_contained_file(bundle_dir, oos_rel, label=f"{cohort_name}.oos_predictions_path")
        df = cast(Any, pq).read_table(oos_path, use_threads=False).to_pandas()
        frames[cohort_name] = df
        valid_dates = {
            str(d).strip()
            for d in df["decision_date"].dropna().astype(str).tolist()
            if str(d).strip()
        }
        dates_by_cohort[cohort_name] = valid_dates

    if decision_date is not None:
        selected_day = _require_iso_date(decision_date, field_name="decision_date")
        selected_date_str = selected_day.isoformat()
        missing_date_cohorts = [c for c in THREE_COHORT_NAMES if selected_date_str not in dates_by_cohort[c]]
        if missing_date_cohorts:
            raise ValueError(
                f"decision_date {selected_date_str} is absent from oos_predictions.parquet in cohorts: "
                f"{missing_date_cohorts!r}"
            )
    else:
        common_dates = sorted(
            dates_by_cohort[THREE_COHORT_NAMES[0]]
            & dates_by_cohort[THREE_COHORT_NAMES[1]]
            & dates_by_cohort[THREE_COHORT_NAMES[2]]
        )
        if not common_dates:
            raise ValueError(
                "No common decision_date exists across all three cohorts in oos_predictions.parquet; "
                "specify decision_date explicitly or inspect cohort date coverage."
            )
        selected_date_str = common_dates[-1]
        selected_day = _require_iso_date(selected_date_str, field_name="decision_date")

    try:
        decision_clock = resolve_xnys_session_clock(selected_day)
    except DataReadinessError as exc:
        raise ValueError(f"Selected decision_date {selected_date_str} is not a valid XNYS session: {exc}") from exc

    intended_entry_date = decision_clock.next_tradable_session.isoformat()
    intended_entry_open_utc = decision_clock.next_tradable_open_utc.astimezone(UTC)
    recorded_at_utc = decision_clock.settlement_ready_utc.astimezone(UTC)

    cohort_candidates: dict[str, tuple[ShadowCandidateRow, ...]] = {}
    proposed_orders: list[ProposedOrder] = []
    for cohort_name in THREE_COHORT_NAMES:
        df = frames[cohort_name]
        sub_all = df.loc[df["decision_date"].astype(str) == selected_date_str].copy()
        sub_all["score"] = pd.to_numeric(sub_all["score"], errors="coerce")
        sub_all = sub_all.loc[sub_all["score"].notna()].copy()
        sub_all = sub_all.sort_values(by=["score", "security_id"], ascending=[False, True], kind="mergesort")
        sub_all = sub_all.drop_duplicates(subset=["security_id"], keep="first")

        all_records = [cast(Mapping[str, Any], rec) for rec in sub_all.to_dict(orient="records")]
        snapshots_by_sid: dict[str, dict[str, Any]] = {}
        mom_by_sid: dict[str, float] = {}
        score_by_sid: dict[str, float] = {}
        for rec_map in all_records:
            sid = str(rec_map["security_id"])
            snap = _parse_feature_snapshot(rec_map.get("feature_snapshot_json"))
            snapshots_by_sid[sid] = snap
            score_by_sid[sid] = float(rec_map["score"])
            mom_val = _snapshot_optional_float(snap, "px_mom_12_1")
            if mom_val is not None:
                mom_by_sid[sid] = mom_val

        rank_pct_by_sid = (
            _compute_cohort_rank_percentiles(mom_by_sid)
            if mom_by_sid
            else _compute_cohort_rank_percentiles(score_by_sid)
        )

        selected_records = all_records[:top_k]
        n_selected = len(selected_records)
        if n_selected == 0:
            raise ValueError(
                f"Cohort {cohort_name!r} has zero finite-score rows on decision_date {selected_date_str}"
            )
        weight = 1.0 / float(n_selected)
        rows: list[ShadowCandidateRow] = []
        for rank_idx, rec_map in enumerate(selected_records, start=1):
            sid = str(rec_map["security_id"])
            adv_val = _extract_raw_adv_from_oos_row(rec_map)
            snap = snapshots_by_sid[sid]
            is_biotech = bool(rec_map["binary_biotech"])

            dist_sma50 = _snapshot_optional_float(snap, "ind_dist_sma_50")
            above_sma50 = (dist_sma50 > 0.0) if dist_sma50 is not None else None
            dist_sma200 = _snapshot_optional_float(snap, "ind_dist_sma_200")
            above_sma200 = (dist_sma200 > 0.0) if dist_sma200 is not None else None

            tech_sig = evaluate_technical_signal(
                score=float(rec_map["score"]),
                momentum_rank_pct=rank_pct_by_sid.get(sid),
                above_sma50=above_sma50,
                above_sma200=above_sma200,
            )
            cat_sig = evaluate_catalyst_news_signal(
                dilutive_offering=_snapshot_optional_flag(snap, "dilutive_offering_flag_60d", "dilutive_offering"),
                accounting_distress=_snapshot_optional_flag(
                    snap, "accounting_distress_flag_60d", "accounting_distress"
                ),
                activist_13d=_snapshot_optional_flag(snap, "activist_13d_flag_60d", "activist_13d"),
                sec_8k_202_reaction=_snapshot_optional_float(snap, "sec_8k_202_reaction_21d"),
                binary_biotech=is_biotech,
            )
            decision = combine_two_signals(tech_sig, cat_sig)

            cand = ShadowCandidateRow(
                rank=rank_idx,
                security_id=sid,
                ticker=str(rec_map["ticker"]),
                cohort=cohort_name,
                sector=_clean_sector(rec_map.get("sector")),
                score=float(rec_map["score"]),
                binary_biotech=is_biotech,
                median_dollar_volume_20d=adv_val,
                target_weight=weight,
                actionable=False,
                technical_signal=tech_sig.to_dict(),
                catalyst_news_signal=cat_sig.to_dict(),
                combined_signal_action=decision.combined_action,
            )
            rows.append(cand)
            proposed_orders.append(
                ProposedOrder(
                    security_id=cand.security_id,
                    ticker=cand.ticker,
                    cohort=cand.cohort,
                    target_usd=notional_per_order_usd,
                    median_dollar_volume_20d=cand.median_dollar_volume_20d,
                    binary_biotech=cand.binary_biotech,
                )
            )
        cohort_candidates[cohort_name] = tuple(rows)

    recorded = record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir,
        output_dir=output_dir,
        decision_date=selected_date_str,
        intended_entry_date=intended_entry_date,
        cohort_candidates=cohort_candidates,
        recorded_at_utc=recorded_at_utc,
        intended_entry_open_utc=intended_entry_open_utc,
        expected_bundle_manifest_sha256=bundle_manifest_sha256,
    )
    snapshot_dir = output_dir / selected_date_str
    verified = verify_shadow_snapshot(
        snapshot_dir,
        expected_bundle_manifest_sha256=bundle_manifest_sha256,
    )
    guard_report = evaluate_fillability_guard(
        orders=proposed_orders,
        actionable_flag=False,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    if guard_report.admitted:
        raise RuntimeError("Fillability guard unexpectedly admitted orders while actionable_flag=False")

    return {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "decision_date": selected_date_str,
        "intended_entry_date": intended_entry_date,
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "snapshot_dir": snapshot_dir.as_posix(),
        "recorded_snapshot": recorded,
        "verification": verified,
        "fillability_guard": guard_report.to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to record and verify an immutable three-cohort shadow snapshot."""
    from market_predictor.research_lane.run_config import (
        ShadowDailyRunConfig,
        load_run_config,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Record and verify an immutable pre-entry three-cohort shadow snapshot "
            "(always research_only=True, actionable=False)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional TOML run configuration file (e.g. configs/runs/shadow_daily.toml).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Path to the verified three-cohort model bundle directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory where the immutable shadow snapshot will be written.",
    )
    parser.add_argument(
        "--decision-date",
        type=str,
        default=None,
        help="Optional ISO YYYY-MM-DD decision date (defaults to latest common date across all three cohorts).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum number of ranked shadow candidates to record per cohort (default: 15).",
    )
    parser.add_argument(
        "--notional-per-order-usd",
        type=float,
        default=None,
        help="Proposed notional per candidate order for the shadow-mode fillability guard (default: 2000.0).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_run_config(args.config, ShadowDailyRunConfig) if args.config is not None else ShadowDailyRunConfig()

    result = run_shadow_smoke_check_from_bundle(
        bundle_dir=args.bundle_dir if args.bundle_dir is not None else cfg.bundle_dir,
        output_dir=args.output_dir if args.output_dir is not None else cfg.output_dir,
        decision_date=args.decision_date if args.decision_date is not None else cfg.decision_date,
        top_k=args.top_k if args.top_k is not None else cfg.top_k,
        notional_per_order_usd=(
            args.notional_per_order_usd
            if args.notional_per_order_usd is not None
            else cfg.notional_per_order_usd
        ),
    )
    verified = verify_shadow_snapshot(
        Path(result["snapshot_dir"]),
        expected_bundle_manifest_sha256=str(result["bundle_manifest_sha256"]),
    )
    summary = {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "run_config_sha256": cfg.config_sha256(),
        "research_only": True,
        "actionable": False,
        "observation_mode": SHADOW_OBSERVATION_MODE,
        "verified": bool(verified["verified"]),
        "decision_date": result["decision_date"],
        "intended_entry_date": result["intended_entry_date"],
        "bundle_manifest_sha256": result["bundle_manifest_sha256"],
        "snapshot_dir": result["snapshot_dir"],
        "snapshot_manifest_sha256": verified["snapshot_manifest_sha256"],
        "candidate_counts": verified["candidate_counts"],
        "fillability_guard_admitted": bool(result["fillability_guard"]["admitted"]),
    }
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True, allow_nan=False))
    return 0


__all__ = [
    "CohortShadowPayload",
    "DEFAULT_BUNDLE_DIR",
    "DEFAULT_SHADOW_DIR",
    "FILLABILITY_GUARD_SCHEMA",
    "FillabilityGuardConfig",
    "FillabilityGuardReport",
    "OrderFillabilityCheck",
    "ProposedOrder",
    "SHADOW_LOG_NAME",
    "SHADOW_OBSERVATION_MODE",
    "SHADOW_SNAPSHOT_SCHEMA",
    "ShadowCandidateRow",
    "evaluate_fillability_guard",
    "main",
    "record_three_cohort_shadow_snapshot",
    "run_shadow_smoke_check_from_bundle",
    "verify_shadow_snapshot",
]


if __name__ == "__main__":
    raise SystemExit(main())
