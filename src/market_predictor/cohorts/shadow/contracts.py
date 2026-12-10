"""Typed contracts, constants, and atomic JSON helpers for three-cohort shadow snapshots."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast
from uuid import uuid4

from market_predictor.modeling.bundles.contracts import THREE_COHORT_NAMES

SHADOW_SNAPSHOT_SCHEMA: Final[str] = "market_predictor.research_lane.three_cohort_shadow.v1"
FILLABILITY_GUARD_SCHEMA: Final[str] = "market_predictor.research_lane.fillability_guard.v1"
DEFAULT_SHADOW_DIR: Final[Path] = Path("data/research/research_lane/three_cohort_shadow")
DEFAULT_SHADOW_OUTPUT_DIR: Final[Path] = DEFAULT_SHADOW_DIR
SHADOW_LOG_NAME: Final[str] = "shadow_log.jsonl"
SHADOW_OBSERVATION_MODE: Final[str] = "prospective_shadow_only"

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_COHORT_FILE_NAMES: Final[tuple[str, ...]] = tuple(f"{cohort}.json" for cohort in THREE_COHORT_NAMES)
_VALID_MACRO_SHIELD_MODES: Final[frozenset[str]] = frozenset({"none", "vix_1d", "macro_2of3"})
_VALID_DEFENSIVE_ASSETS: Final[frozenset[str]] = frozenset({"SPY", "SGOV"})


def _normalize_policy_provenance(
    midcap_macro_shield_mode: object = None,
    sp500_defensive_asset: object = None,
    midcap_max_finra_days_to_cover: object = None,
) -> dict[str, str | float]:
    out: dict[str, str | float] = {}
    if midcap_macro_shield_mode is not None:
        if not isinstance(midcap_macro_shield_mode, str) or midcap_macro_shield_mode not in _VALID_MACRO_SHIELD_MODES:
            raise ValueError(f"Invalid midcap_macro_shield_mode: {midcap_macro_shield_mode!r}")
        out["midcap_macro_shield_mode"] = midcap_macro_shield_mode
    if sp500_defensive_asset is not None:
        if not isinstance(sp500_defensive_asset, str) or sp500_defensive_asset not in _VALID_DEFENSIVE_ASSETS:
            raise ValueError(f"Invalid sp500_defensive_asset: {sp500_defensive_asset!r}")
        out["sp500_defensive_asset"] = sp500_defensive_asset
    if midcap_max_finra_days_to_cover is not None:
        if isinstance(midcap_max_finra_days_to_cover, bool) or not isinstance(midcap_max_finra_days_to_cover, (int, float)):
            raise ValueError(f"Invalid midcap_max_finra_days_to_cover: {midcap_max_finra_days_to_cover!r}")
        dtc_val = float(midcap_max_finra_days_to_cover)
        if not math.isfinite(dtc_val) or dtc_val <= 0.0:
            raise ValueError(f"Invalid midcap_max_finra_days_to_cover: {midcap_max_finra_days_to_cover!r}")
        out["midcap_max_finra_days_to_cover"] = dtc_val
    return out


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


__all__ = [
    "DEFAULT_SHADOW_DIR",
    "DEFAULT_SHADOW_OUTPUT_DIR",
    "FILLABILITY_GUARD_SCHEMA",
    "SHADOW_LOG_NAME",
    "SHADOW_OBSERVATION_MODE",
    "SHADOW_SNAPSHOT_SCHEMA",
    "CohortShadowPayload",
    "ShadowCandidateRow",
    "_COHORT_FILE_NAMES",
    "_is_sha256_hex",
    "_json_safe",
    "_normalize_policy_provenance",
    "_opt_positive_finite_float",
    "_require_aware_utc",
    "_require_iso_date",
    "_resolve_contained_file",
    "_write_json_atomic",
]
