"""Fail-closed read-only service for the verified three-cohort research bundle.

Reads only SHA-256 verified artifacts produced by ``train_three_cohorts.py``
(``sp500``, ``midcap_liquid``, ``catalyst_earnings``). Never fits models, never
modifies artifacts, and always keeps ``research_only=True`` and
``actionable=False`` until a separate prospective governance promotion exists.
"""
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

from market_predictor.research_api.service import (
    ResearchFeatureUnavailableError,
    ResearchModelUnavailableError,
)
from market_predictor.research_lane.panel import MARKET_TIMEZONE
from market_predictor.research_lane.prospective_contracts import resolve_xnys_session_clock
from market_predictor.research_lane.sector_classification import UNKNOWN_SECTOR
from market_predictor.research_lane.train_three_cohorts import (
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    verify_three_cohort_bundle,
)
from market_predictor.research_lane.two_signal_engine import (
    combine_two_signals,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)


def _verified_contained_bytes(bundle_dir: Path, rel_path: str, expected_sha256: str) -> bytes:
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


def _session_clocks(session_date: date) -> tuple[str, str]:
    try:
        clock = resolve_xnys_session_clock(session_date)
        return clock.session_close_utc.isoformat(), clock.source_cutoff_utc.isoformat()
    except Exception:
        close_ts = pd.Timestamp(session_date).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=16)
        close_iso = cast(str, close_ts.tz_convert("UTC").to_pydatetime().isoformat())
        return close_iso, close_iso


def _extract_sorted_dates(oos_bytes: bytes) -> list[str]:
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


def _parse_optional_float(snapshot: Mapping[str, Any], key: str) -> float | None:
    if key not in snapshot:
        return None
    raw = snapshot[key]
    if raw is None or isinstance(raw, (bool, np.bool_)) or bool(pd.isna(raw)):
        return None
    if isinstance(raw, (int, float, np.integer, np.floating)):
        fv = float(raw)
        return fv if math.isfinite(fv) else None
    return None


def _compute_rank_percentiles(values_by_id: Mapping[str, float]) -> dict[str, float]:
    if not values_by_id:
        return {}
    series = pd.Series(values_by_id, dtype="float64")
    ranked = series.rank(method="average", pct=True)
    return {str(sid): float(val) for sid, val in ranked.items()}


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


def _unavailable_cohort_state(cohort_name: str, reason: str) -> dict[str, Any]:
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


def _candidate_sort_key(candidate: Mapping[str, Any]) -> tuple[int, float, str]:
    score = candidate["score"]
    security_id = str(candidate["security_id"])
    if score is None:
        return (1, 0.0, security_id)
    return (0, -float(score), security_id)


class ThreeCohortResearchService:
    """Verified read-only query service for ``sp500``, ``midcap_liquid``, and ``catalyst_earnings``."""

    def __init__(self, repository_root: Path, bundle_dir: Path | None = None) -> None:
        self.repository_root = repository_root.resolve()
        if bundle_dir is None:
            resolved_bundle = (self.repository_root / DEFAULT_BUNDLE_DIR).resolve()
        elif bundle_dir.is_absolute():
            resolved_bundle = bundle_dir.resolve()
        else:
            resolved_bundle = (self.repository_root / bundle_dir).resolve()
        self.bundle_dir = resolved_bundle

    def cohort_states(self) -> list[dict[str, Any]]:
        try:
            verified = verify_three_cohort_bundle(self.bundle_dir)
            manifest = self._load_top_manifest()
        except (OSError, ValueError, KeyError, TypeError):
            if not (self.bundle_dir / "manifest.json").is_file():
                reason = (
                    "Three-cohort bundle manifest is missing; saved cohort predictions are unavailable."
                )
            else:
                reason = (
                    "Three-cohort bundle failed SHA-256 or governance integrity verification; "
                    "saved cohort predictions are unavailable."
                )
            return [_unavailable_cohort_state(name, reason) for name in THREE_COHORT_NAMES]

        states: list[dict[str, Any]] = []
        verified_cohorts = verified["cohorts"]
        manifest_cohorts = manifest["cohorts"]
        for cohort_name in THREE_COHORT_NAMES:
            try:
                info = verified_cohorts[cohort_name]
                entry = manifest_cohorts[cohort_name]
                oos_bytes = _verified_contained_bytes(
                    self.bundle_dir,
                    str(entry["oos_predictions_path"]),
                    str(info["oos_predictions_sha256"]),
                )
                dates = _extract_sorted_dates(oos_bytes)
            except (OSError, ValueError, KeyError, TypeError):
                states.append(
                    _unavailable_cohort_state(
                        cohort_name,
                        "Cohort out-of-sample predictions failed SHA-256 or schema verification.",
                    )
                )
                continue

            acceptance_passed = bool(info["acceptance_passed"])
            dates_count = len(dates)
            first_date = dates[0] if dates else None
            last_date = dates[-1] if dates else None
            available = dates_count > 0
            if not available:
                reason = (
                    "Verified research-only cohort bundle contains zero saved out-of-sample session dates; "
                    "not actionable for trading."
                )
            elif acceptance_passed:
                reason = (
                    f"Verified research-only cohort bundle with {dates_count} saved out-of-sample session date(s) "
                    f"({first_date} to {last_date}); acceptance gates passed, but prospective shadow verification "
                    "is still required before trading admission (actionable=false)."
                )
            else:
                reason = (
                    f"Verified research-only cohort bundle with {dates_count} saved out-of-sample session date(s) "
                    f"({first_date} to {last_date}); acceptance gates not yet passed and not actionable for trading."
                )
            states.append(
                {
                    "cohort": cohort_name,
                    "horizon_sessions": int(info["horizon_sessions"]),
                    "model_name": str(info["model_name"]),
                    "research_only": True,
                    "actionable": False,
                    "acceptance_passed": acceptance_passed,
                    "integrity_verified": True,
                    "available": available,
                    "bundle_manifest_sha256": str(info["bundle_manifest_sha256"]),
                    "feature_contract_sha256": str(info["feature_contract_sha256"]),
                    "model_sha256": str(info["model_sha256"]),
                    "oos_predictions_sha256": str(info["oos_predictions_sha256"]),
                    "available_dates_count": dates_count,
                    "first_session_date": first_date,
                    "last_session_date": last_date,
                    "reason": reason,
                }
            )
        return states

    def predict(
        self,
        *,
        cohort: str,
        session_date: date,
        tickers: list[str] | None = None,
        top_k: int = 15,
        exclude_binary_biotech: bool = False,
    ) -> dict[str, Any]:
        if cohort not in THREE_COHORT_NAMES:
            raise KeyError(f"Unknown research cohort: {cohort!r}")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        try:
            verified = verify_three_cohort_bundle(self.bundle_dir)
            if (
                verified.get("verified") is not True
                or verified.get("research_only") is not True
                or verified.get("actionable") is not False
            ):
                raise ValueError("three-cohort bundle verification flags are invalid")

            manifest = self._load_top_manifest()
            cohort_info = verified["cohorts"][cohort]
            entry = manifest["cohorts"][cohort]
            if cohort_info.get("actionable") is not False or entry.get("actionable") is not False:
                raise ValueError("cohort actionable flag must be False in research lane")

            bm_bytes = _verified_contained_bytes(
                self.bundle_dir,
                str(entry["bundle_manifest_path"]),
                str(cohort_info["bundle_manifest_sha256"]),
            )
            bundle_manifest = json.loads(bm_bytes.decode("utf-8"))
            if (
                not isinstance(bundle_manifest, dict)
                or bundle_manifest.get("research_only") is not True
                or bundle_manifest.get("actionable") is not False
            ):
                raise ValueError("cohort bundle_manifest governance flags are invalid")

            raw_feature_names = bundle_manifest.get("feature_names")
            if not isinstance(raw_feature_names, list) or not all(
                isinstance(name, str) and name.strip() for name in raw_feature_names
            ):
                raise ValueError("cohort bundle_manifest feature_names are invalid")
            expected_feature_names = tuple(raw_feature_names)

            oos_bytes = _verified_contained_bytes(
                self.bundle_dir,
                str(entry["oos_predictions_path"]),
                str(cohort_info["oos_predictions_sha256"]),
            )
            frame = pd.read_parquet(io.BytesIO(oos_bytes))
            missing_cols = [col for col in OOS_PREDICTIONS_REQUIRED_COLUMNS if col not in frame.columns]
            if missing_cols:
                raise ValueError(f"oos_predictions.parquet missing required columns: {missing_cols}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ResearchModelUnavailableError(
                "Pinned three-cohort bundle artifacts are missing, modified, or inconsistent."
            ) from exc

        session_iso = session_date.isoformat()
        date_series = frame["decision_date"].astype(str).str.strip()
        available_dates = sorted({value for value in date_series.tolist() if value and value.lower() != "nan"})
        session_frame = frame.loc[date_series == session_iso]
        if session_frame.empty:
            if available_dates:
                raise ResearchFeatureUnavailableError(
                    f"No saved out-of-sample predictions exist for cohort '{cohort}' on {session_iso}. "
                    f"Available session dates ({len(available_dates)} total): "
                    f"{available_dates[0]} through {available_dates[-1]}."
                )
            raise ResearchFeatureUnavailableError(
                f"No saved out-of-sample predictions exist for cohort '{cohort}' on {session_iso}; "
                "the bundle contains zero saved session dates."
            )

        candidates = self._build_candidates(
            session_frame=session_frame,
            expected_cohort=cohort,
            expected_feature_names=expected_feature_names,
        )

        rejected: list[dict[str, str]] = []
        if tickers is not None:
            normalized_requested = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
            by_ticker: dict[str, list[dict[str, Any]]] = {}
            for candidate in candidates:
                by_ticker.setdefault(str(candidate["ticker"]).upper(), []).append(candidate)

            selected: list[dict[str, Any]] = []
            for requested_ticker in normalized_requested:
                matched = by_ticker.get(requested_ticker, [])
                if not matched:
                    rejected.append(
                        {
                            "ticker": requested_ticker,
                            "reason": (
                                f"No saved out-of-sample row for {requested_ticker} in cohort '{cohort}' "
                                f"on {session_iso}."
                            ),
                        }
                    )
                    continue
                if exclude_binary_biotech:
                    kept = [row for row in matched if not bool(row["risk_flags"]["binary_biotech"])]
                    if not kept:
                        rejected.append(
                            {
                                "ticker": requested_ticker,
                                "reason": (
                                    f"Ticker {requested_ticker} was excluded because binary_biotech is true "
                                    "and exclude_binary_biotech is enabled."
                                ),
                            }
                        )
                        continue
                    selected.extend(kept)
                else:
                    selected.extend(matched)
        else:
            if exclude_binary_biotech:
                selected = [row for row in candidates if not bool(row["risk_flags"]["binary_biotech"])]
            else:
                selected = list(candidates)

        selected.sort(key=_candidate_sort_key)
        if tickers is None:
            selected = selected[:top_k]

        ranked_candidates: list[dict[str, Any]] = []
        for idx, candidate in enumerate(selected, start=1):
            ranked_candidates.append({"rank": idx, **candidate})

        as_of_utc, source_cutoff_utc = _session_clocks(session_date)
        return {
            "cohort": cohort,
            "session_date": session_iso,
            "horizon_sessions": int(cohort_info["horizon_sessions"]),
            "model_name": str(cohort_info["model_name"]),
            "as_of_utc": as_of_utc,
            "source_cutoff_utc": source_cutoff_utc,
            "research_only": True,
            "actionable": False,
            "acceptance_passed": bool(cohort_info["acceptance_passed"]),
            "model_manifest_sha256": str(cohort_info["bundle_manifest_sha256"]),
            "feature_contract_sha256": str(cohort_info["feature_contract_sha256"]),
            "model_sha256": str(cohort_info["model_sha256"]),
            "oos_predictions_sha256": str(cohort_info["oos_predictions_sha256"]),
            "ranked_candidates": ranked_candidates,
            "rejected": rejected,
        }

    def _load_top_manifest(self) -> dict[str, Any]:
        manifest_path = self.bundle_dir / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != THREE_COHORT_BUNDLE_SCHEMA
            or payload.get("research_only") is not True
            or payload.get("actionable") is not False
            or not isinstance(payload.get("cohorts"), dict)
        ):
            raise ValueError("three-cohort top-level manifest is invalid")
        return payload

    def _build_candidates(
        self,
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
                    "px_mom_12_1": _parse_optional_float(snapshot, "px_mom_12_1"),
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

        mom_values: dict[str, float] = {
            str(item["security_id"]): float(item["px_mom_12_1"])
            for item in parsed_rows
            if item["px_mom_12_1"] is not None
        }
        if mom_values:
            rank_pct_by_id = _compute_rank_percentiles(mom_values)
        else:
            score_values: dict[str, float] = {
                str(item["security_id"]): float(item["score"])
                for item in parsed_rows
                if item["score"] is not None
            }
            rank_pct_by_id = _compute_rank_percentiles(score_values)

        candidates: list[dict[str, Any]] = []
        for item in parsed_rows:
            security_id = str(item["security_id"])
            snapshot = cast(dict[str, Any], item["snapshot"])
            score = cast(float | None, item["score"])
            binary_biotech = bool(item["binary_biotech"])
            dilutive_offering = cast(bool | None, item["dilutive_offering"])
            accounting_distress = cast(bool | None, item["accounting_distress"])

            dist_sma50 = _parse_optional_float(snapshot, "ind_dist_sma_50")
            above_sma50 = (dist_sma50 > 0.0) if dist_sma50 is not None else None
            dist_sma200 = _parse_optional_float(snapshot, "ind_dist_sma_200")
            above_sma200 = (dist_sma200 > 0.0) if dist_sma200 is not None else None

            technical_signal = evaluate_technical_signal(
                score=score,
                momentum_rank_pct=rank_pct_by_id.get(security_id),
                above_sma50=above_sma50,
                above_sma200=above_sma200,
            )
            catalyst_signal = evaluate_catalyst_news_signal(
                dilutive_offering=dilutive_offering,
                accounting_distress=accounting_distress,
                activist_13d=_parse_optional_flag(snapshot, "activist_13d_flag_60d", "activist_13d"),
                sec_8k_202_reaction=_parse_optional_float(snapshot, "sec_8k_202_reaction_21d"),
                binary_biotech=binary_biotech,
            )
            decision = combine_two_signals(technical_signal, catalyst_signal)

            candidates.append(
                {
                    "security_id": security_id,
                    "ticker": str(item["ticker"]),
                    "sector": str(item["sector"]),
                    "score": score,
                    "risk_flags": {
                        "binary_biotech": binary_biotech,
                        "dilutive_offering": dilutive_offering,
                        "accounting_distress": accounting_distress,
                    },
                    "unavailable_features": _extract_unavailable_features(snapshot, expected_feature_names),
                    "technical_signal": technical_signal.to_dict(),
                    "catalyst_news_signal": catalyst_signal.to_dict(),
                    "combined_signal_action": decision.combined_action,
                    "actionable": False,
                }
            )
        return candidates
