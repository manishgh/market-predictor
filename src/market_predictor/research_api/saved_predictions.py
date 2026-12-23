"""Turn saved, hash-verified predictions into API rows. Unknown values stay null."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from market_predictor.core.calendar import MARKET_TIMEZONE, resolve_xnys_session_clock
from market_predictor.features.signals import combine_signals, evaluate_catalyst_news_signal, rank_signal
from market_predictor.research_api.errors import ResearchModelUnavailableError
from market_predictor.universe.sectors import UNKNOWN_SECTOR


def verified_contained_bytes(bundle_dir: Path, rel_path: str, expected_sha256: str) -> bytes:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("artifact relative path must be non-empty")
    root_resolved = bundle_dir.resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"artifact path escapes bundle directory: {rel_path!r}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"artifact missing on disk: {rel_path!r}")
    data = candidate.read_bytes()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {rel_path!r}: expected {expected_sha256!r}, observed {actual_sha256!r}"
        )
    return data


def session_clocks(session_date: date) -> tuple[str, str]:
    try:
        clock = resolve_xnys_session_clock(session_date)
        return clock.session_close_utc.isoformat(), clock.source_cutoff_utc.isoformat()
    except Exception:
        close_ts = pd.Timestamp(session_date).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=16)
        close_iso = cast(str, close_ts.tz_convert("UTC").to_pydatetime().isoformat())
        return close_iso, close_iso


def extract_sorted_dates(oos_bytes: bytes) -> list[str]:
    frame = pd.read_parquet(io.BytesIO(oos_bytes), columns=["decision_date"])
    dates = {
        str(value).strip()
        for value in frame["decision_date"].dropna().tolist()
        if str(value).strip()
    }
    return sorted(dates)


def _normalize_sector(raw_sector: Any) -> str:
    if raw_sector is None or bool(pd.isna(raw_sector)):
        return UNKNOWN_SECTOR
    cleaned = str(raw_sector).strip()
    return cleaned if cleaned else UNKNOWN_SECTOR


def _parse_score(raw_score: Any) -> float | None:
    if raw_score is None or isinstance(raw_score, (bool, np.bool_)) or bool(pd.isna(raw_score)):
        return None
    value = float(raw_score)
    return value if math.isfinite(value) else None


def _parse_optional_flag(snapshot: Mapping[str, Any], primary_key: str, fallback_key: str) -> bool | None:
    if primary_key in snapshot:
        raw = snapshot[primary_key]
    elif fallback_key in snapshot:
        raw = snapshot[fallback_key]
    else:
        return None
    if raw is None:
        return None
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, (int, float, np.integer, np.floating)):
        fv = float(raw)
        if not math.isfinite(fv):
            return None
        return fv > 0.0
    return None


def _is_unavailable_feature_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    return False


def _extract_unavailable_features(
    snapshot: Mapping[str, Any],
    expected_feature_names: Sequence[str],
) -> list[str]:
    unavailable: list[str] = []
    seen: set[str] = set()
    for name in expected_feature_names:
        seen.add(name)
        if name not in snapshot or _is_unavailable_feature_value(snapshot[name]):
            unavailable.append(name)
    for name in sorted(snapshot):
        if name in seen:
            continue
        if _is_unavailable_feature_value(snapshot[name]):
            unavailable.append(name)
    return unavailable


def unavailable_cohort_state(cohort_name: str, reason: str) -> dict[str, Any]:
    return {
        "cohort": cohort_name,
        "horizon_sessions": None,
        "model_name": None,
        "research_only": True,
        "actionable": False,
        "acceptance_passed": False,
        "integrity_verified": False,
        "available": False,
        "bundle_manifest_sha256": None,
        "feature_contract_sha256": None,
        "model_sha256": None,
        "oos_predictions_sha256": None,
        "available_dates_count": 0,
        "first_session_date": None,
        "last_session_date": None,
        "reason": reason,
    }


def candidate_sort_key(candidate: Mapping[str, Any]) -> tuple[int, float, str]:
    score = candidate["score"]
    security_id = str(candidate["security_id"])
    if score is None:
        return (1, 0.0, security_id)
    return (0, -float(score), security_id)


def build_candidates(
    *,
    session_frame: pd.DataFrame,
    expected_cohort: str,
    expected_feature_names: Sequence[str],
) -> list[dict[str, Any]]:
    parsed_rows: list[dict[str, Any]] = []
    seen_security_ids: set[str] = set()
    for row in session_frame.to_dict("records"):
        row_cohort = str(row.get("cohort", "")).strip()
        if row_cohort != expected_cohort:
            raise ResearchModelUnavailableError(
                "Saved out-of-sample predictions contain an inconsistent cohort identifier."
            )
        raw_sid = row.get("security_id")
        if raw_sid is None or bool(pd.isna(raw_sid)) or not str(raw_sid).strip():
            raise ResearchModelUnavailableError(
                "Saved out-of-sample predictions contain a missing security_id."
            )
        security_id = str(raw_sid).strip()
        if security_id in seen_security_ids:
            raise ResearchModelUnavailableError(
                "Saved out-of-sample predictions contain duplicate security_id rows for the session."
            )
        seen_security_ids.add(security_id)

        raw_ticker = row.get("ticker")
        if raw_ticker is None or bool(pd.isna(raw_ticker)) or not str(raw_ticker).strip():
            raise ResearchModelUnavailableError(
                "Saved out-of-sample predictions contain a missing ticker."
            )
        ticker = str(raw_ticker).strip().upper()

        raw_biotech = row.get("binary_biotech")
        if not isinstance(raw_biotech, (bool, np.bool_)):
            raise ResearchModelUnavailableError(
                "Saved out-of-sample predictions contain a non-boolean binary_biotech flag."
            )
        binary_biotech = bool(raw_biotech)

        raw_snapshot = row.get("feature_snapshot_json")
        if raw_snapshot is None or bool(pd.isna(raw_snapshot)) or not str(raw_snapshot).strip():
            snapshot: dict[str, Any] = {}
        else:
            try:
                parsed = json.loads(str(raw_snapshot))
            except json.JSONDecodeError as exc:
                raise ResearchModelUnavailableError(
                    "Saved out-of-sample predictions contain invalid feature_snapshot_json."
                ) from exc
            if not isinstance(parsed, dict):
                raise ResearchModelUnavailableError(
                    "Saved out-of-sample predictions feature_snapshot_json must be a JSON object."
                )
            snapshot = parsed

        score = _parse_score(row.get("score"))
        parsed_rows.append(
            {
                "security_id": security_id,
                "ticker": ticker,
                "sector": _normalize_sector(row.get("sector")),
                "score": score,
                "binary_biotech": binary_biotech,
                "snapshot": snapshot,
                "dilutive_offering": _parse_optional_flag(
                    snapshot,
                    "dilutive_offering_flag_60d",
                    "dilutive_offering",
                ),
                "accounting_distress": _parse_optional_flag(
                    snapshot,
                    "accounting_distress_flag_60d",
                    "accounting_distress",
                ),
            }
        )

    scored = sorted(
        (item for item in parsed_rows if item["score"] is not None), key=lambda item: (-item["score"], item["security_id"])
    )
    rank_of = {str(item["security_id"]): rank for rank, item in enumerate(scored, start=1)}
    candidates: list[dict[str, Any]] = []
    for item in parsed_rows:
        security_id = str(item["security_id"])
        snapshot = cast(dict[str, Any], item["snapshot"])
        rank = rank_of.get(security_id)
        by_rank = rank_signal(
            score=item["score"], rank=rank, rank_pct=None if rank is None else 1.0 - (rank - 1) / len(scored)
        )
        risk = evaluate_catalyst_news_signal(
            accounting_distress=item["accounting_distress"], binary_biotech=bool(item["binary_biotech"])
        )
        candidates.append(
            {
                "security_id": security_id,
                "ticker": str(item["ticker"]),
                "sector": str(item["sector"]),
                "score": item["score"],
                "risk_flags": {
                    "binary_biotech": bool(item["binary_biotech"]),
                    "dilutive_offering": item["dilutive_offering"],
                    "accounting_distress": item["accounting_distress"],
                },
                "unavailable_features": _extract_unavailable_features(snapshot, expected_feature_names),
                "technical_signal": by_rank.to_dict(),
                "catalyst_news_signal": risk.to_dict(),
                "combined_signal_action": combine_signals(by_rank, risk)[0],
                "actionable": False,
            }
        )
    return candidates


__all__ = [
    "build_candidates", "candidate_sort_key", "extract_sorted_dates", "session_clocks", "unavailable_cohort_state",
    "verified_contained_bytes",
]
