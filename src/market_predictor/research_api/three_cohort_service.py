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
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from market_predictor.cohorts.shadow.snapshot_reader import (
    DEFAULT_SHADOW_DIR,
    SHADOW_OBSERVATION_MODE,
    verify_shadow_snapshot,
)
from market_predictor.core.calendar import MARKET_TIMEZONE, resolve_xnys_session_clock
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.fundamentals import evaluate_fundamental_signal
from market_predictor.features.signals import (
    combine_two_signals,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)
from market_predictor.modeling.bundles import (
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    verify_three_cohort_bundle,
)
from market_predictor.research_api.errors import (
    ResearchFeatureUnavailableError,
    ResearchModelUnavailableError,
)
from market_predictor.research_api.live_shadow_service import (
    enrich_latest_shadow_candidate,
    maybe_monitor_from_live_shadow,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR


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

    def __init__(
        self,
        repository_root: Path,
        bundle_dir: Path | None = None,
        shadow_dir: Path | None = None,
    ) -> None:
        self.repository_root = repository_root.resolve()
        if bundle_dir is None:
            resolved_bundle = resolve_relocatable_path(self.repository_root, DEFAULT_BUNDLE_DIR).resolve()
        elif bundle_dir.is_absolute():
            resolved_bundle = bundle_dir.resolve()
        else:
            resolved_bundle = resolve_relocatable_path(self.repository_root, bundle_dir).resolve()
        self.bundle_dir = resolved_bundle
        if shadow_dir is None:
            resolved_shadow = resolve_relocatable_path(self.repository_root, DEFAULT_SHADOW_DIR).resolve()
        elif shadow_dir.is_absolute():
            resolved_shadow = shadow_dir.resolve()
        else:
            resolved_shadow = resolve_relocatable_path(self.repository_root, shadow_dir).resolve()
        self.shadow_dir = resolved_shadow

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

    def latest_shadow(
        self,
        *,
        cohort: str,
        top_k: int = 5,
        exclude_binary_biotech: bool = True,
        decision_date: date | None = None,
    ) -> dict[str, Any]:
        """Serve a SHA-256 verified pre-entry shadow snapshot (always research_only, actionable=False)."""
        if cohort not in THREE_COHORT_NAMES:
            raise KeyError(f"Unknown research cohort: {cohort!r}")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        if not self.shadow_dir.is_dir():
            raise ResearchFeatureUnavailableError(
                "No verified three-cohort shadow snapshots exist on disk yet."
            )

        if decision_date is not None:
            target_dir = self.shadow_dir / decision_date.isoformat()
            if not target_dir.is_dir():
                raise ResearchFeatureUnavailableError(
                    f"No shadow snapshot exists for decision_date={decision_date.isoformat()}."
                )
        else:
            dated_dirs = sorted(
                d
                for d in self.shadow_dir.iterdir()
                if d.is_dir() and len(d.name) == 10 and d.name[4] == "-" and d.name[7] == "-"
            )
            if not dated_dirs:
                raise ResearchFeatureUnavailableError(
                    "No verified three-cohort shadow snapshots exist on disk yet."
                )
            target_dir = dated_dirs[-1]

        try:
            verified = verify_shadow_snapshot(target_dir)
            manifest = json.loads((target_dir / "_manifest.json").read_text(encoding="utf-8"))
            cohort_entry = manifest["cohorts"][cohort]
            cohort_bytes = _verified_contained_bytes(
                target_dir,
                str(cohort_entry["file"]),
                str(cohort_entry["sha256"]),
            )
            cohort_payload = json.loads(cohort_bytes.decode("utf-8"))
            raw_candidates = cohort_payload.get("candidates", [])
            if not isinstance(raw_candidates, list):
                raise ValueError("shadow cohort payload candidates must be a list")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ResearchModelUnavailableError(
                "Three-cohort shadow snapshot failed SHA-256, R1 pre-entry clock, or schema verification."
            ) from exc

        rows: list[dict[str, Any]] = []
        for rec in raw_candidates:
            if not isinstance(rec, Mapping):
                continue
            is_biotech = bool(rec.get("binary_biotech", False))
            if exclude_binary_biotech and is_biotech:
                continue
            clean_rec: dict[str, Any] = {}
            for k, v in rec.items():
                if v is None or (isinstance(v, float) and not math.isfinite(v)):
                    clean_rec[str(k)] = None
                elif isinstance(v, (bool, np.bool_)):
                    clean_rec[str(k)] = bool(v)
                elif isinstance(v, (int, np.integer)):
                    clean_rec[str(k)] = int(v)
                elif isinstance(v, (float, np.floating)):
                    fv = float(v)
                    clean_rec[str(k)] = fv if math.isfinite(fv) else None
                else:
                    clean_rec[str(k)] = v
            rows.append(enrich_latest_shadow_candidate(clean_rec))

        rows = rows[:top_k]
        for idx, item in enumerate(rows, start=1):
            item["rank"] = idx

        response_payload: dict[str, Any] = {
            "cohort": cohort,
            "decision_date": str(manifest["decision_date"]),
            "intended_entry_date": str(manifest["intended_entry_date"]),
            "recorded_at_utc": str(manifest["recorded_at_utc"]),
            "intended_entry_open_utc": str(manifest["intended_entry_open_utc"]),
            "observation_mode": SHADOW_OBSERVATION_MODE,
            "research_only": True,
            "actionable": False,
            "bundle_manifest_sha256": str(manifest["bundle_manifest_sha256"]),
            "snapshot_manifest_sha256": str(verified["snapshot_manifest_sha256"]),
            "ranked_candidates": rows,
        }
        if "macro_regime_summary" in verified:
            response_payload["macro_regime_summary"] = verified["macro_regime_summary"]
        if "policy_provenance" in verified:
            response_payload["policy_provenance"] = verified["policy_provenance"]
        return response_payload

    def monitor(
        self,
        *,
        cohort: str,
        positions: Sequence[Mapping[str, Any]],
        watchlist: Sequence[str],
        session_date: date | None = None,
        exclude_binary_biotech: bool = True,
    ) -> dict[str, Any]:
        """Evaluate held positions (currently_held=True, hold>=65%) and watchlist (buy>=85%) with fundamentals."""
        if cohort not in THREE_COHORT_NAMES:
            raise KeyError(f"Unknown research cohort: {cohort!r}")

        live_mon = maybe_monitor_from_live_shadow(
            shadow_dir=self.shadow_dir,
            cohort=cohort,
            positions=positions,
            watchlist=watchlist,
            session_date=session_date,
            exclude_binary_biotech=exclude_binary_biotech,
        )
        if live_mon is not None:
            return live_mon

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
            bm_bytes = _verified_contained_bytes(
                self.bundle_dir,
                str(entry["bundle_manifest_path"]),
                str(cohort_info["bundle_manifest_sha256"]),
            )
            bundle_manifest = json.loads(bm_bytes.decode("utf-8"))
            expected_feature_names = tuple(bundle_manifest["feature_names"])
            oos_bytes = _verified_contained_bytes(
                self.bundle_dir,
                str(entry["oos_predictions_path"]),
                str(cohort_info["oos_predictions_sha256"]),
            )
            frame = pd.read_parquet(io.BytesIO(oos_bytes))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ResearchModelUnavailableError(
                "Pinned three-cohort bundle artifacts are missing, modified, or inconsistent."
            ) from exc

        date_series = frame["decision_date"].astype(str).str.strip()
        available_dates = sorted({v for v in date_series.tolist() if v and v.lower() != "nan"})
        if not available_dates:
            raise ResearchFeatureUnavailableError(f"Cohort '{cohort}' contains zero saved session dates.")
        resolved_iso = session_date.isoformat() if session_date is not None else available_dates[-1]
        session_frame = frame.loc[date_series == resolved_iso]
        if session_frame.empty:
            raise ResearchFeatureUnavailableError(
                f"No saved predictions for cohort '{cohort}' on {resolved_iso} "
                f"(available: {available_dates[0]}..{available_dates[-1]})."
            )

        # Build lookup by ticker with raw parsed fields so we can evaluate currently_held True vs False accurately
        parsed_by_ticker: dict[str, dict[str, Any]] = {}
        mom_values: dict[str, float] = {}
        score_values: dict[str, float] = {}
        for row in session_frame.to_dict("records"):
            sid = str(row.get("security_id") or "").strip()
            tk = str(row.get("ticker") or "").strip().upper()
            if not sid or not tk:
                continue
            raw_snap = row.get("feature_snapshot_json")
            snap: dict[str, Any] = json.loads(str(raw_snap)) if raw_snap and not pd.isna(raw_snap) else {}
            sc = _parse_score(row.get("score"))
            mom = _parse_optional_float(snap, "px_mom_12_1")
            if mom is not None:
                mom_values[sid] = mom
            if sc is not None:
                score_values[sid] = sc
            parsed_by_ticker[tk] = {
                "security_id": sid,
                "ticker": tk,
                "sector": _normalize_sector(row.get("sector")),
                "score": sc,
                "binary_biotech": bool(row.get("binary_biotech", False)),
                "snapshot": snap,
            }
        rank_pct_by_id = _compute_rank_percentiles(mom_values if mom_values else score_values)

        def _score_one(ticker: str, *, currently_held: bool, entry_date_str: str | None) -> dict[str, Any]:
            tk = ticker.strip().upper()
            item = parsed_by_ticker.get(tk)
            if item is None:
                return {
                    "ticker": tk,
                    "status": "out_of_universe",
                    "currently_held": currently_held,
                    "entry_date": entry_date_str,
                    "security_id": None,
                    "sector": None,
                    "technical_signal": None,
                    "catalyst_news_signal": None,
                    "fundamental_signal": evaluate_fundamental_signal().to_dict(),
                    "combined_signal_action": "UNAVAILABLE",
                    "explanation": f"Ticker {tk} is not present in cohort '{cohort}' on {resolved_iso}.",
                    "unavailable_features": list(expected_feature_names),
                    "actionable": False,
                }
            sid = str(item["security_id"])
            snap = cast(dict[str, Any], item["snapshot"])
            sc = cast(float | None, item["score"])
            is_biotech = bool(item["binary_biotech"])
            dist50 = _parse_optional_float(snap, "ind_dist_sma_50")
            dist200 = _parse_optional_float(snap, "ind_dist_sma_200")
            tech = evaluate_technical_signal(
                score=sc,
                momentum_rank_pct=rank_pct_by_id.get(sid),
                above_sma50=(dist50 > 0.0) if dist50 is not None else None,
                above_sma200=(dist200 > 0.0) if dist200 is not None else None,
                currently_held=currently_held,
            )
            cat = evaluate_catalyst_news_signal(
                dilutive_offering=_parse_optional_flag(snap, "dilutive_offering_flag_60d", "dilutive_offering"),
                accounting_distress=_parse_optional_flag(snap, "accounting_distress_flag_60d", "accounting_distress"),
                activist_13d=_parse_optional_flag(snap, "activist_13d_flag_60d", "activist_13d"),
                sec_8k_202_reaction=_parse_optional_float(snap, "sec_8k_202_reaction_21d"),
                binary_biotech=is_biotech,
            )
            decision = combine_two_signals(tech, cat)
            fund = evaluate_fundamental_signal(
                operating_profitability=_parse_optional_float(snap, "operating_profitability"),
                free_cash_flow_yield=_parse_optional_float(snap, "free_cash_flow_yield"),
                gross_profit_to_assets=_parse_optional_float(snap, "gross_profit_to_assets"),
                accruals=_parse_optional_float(snap, "accruals"),
                net_share_issuance=_parse_optional_float(snap, "net_share_issuance"),
                earnings_surprise=_parse_optional_float(snap, "sue_eps_surprise"),
                revenue_surprise=_parse_optional_float(snap, "revenue_acceleration_yoy"),
            )
            action = decision.combined_action
            explanation = decision.explanation
            if not currently_held and exclude_binary_biotech and is_biotech:
                action = "VETO_NEGATIVE_CATALYST"
                explanation = f"{explanation} Excluded from new entries by exclude_binary_biotech=true."
            return {
                "ticker": tk,
                "status": "monitored",
                "currently_held": currently_held,
                "entry_date": entry_date_str,
                "security_id": sid,
                "sector": str(item["sector"]),
                "technical_signal": tech.to_dict(),
                "catalyst_news_signal": cat.to_dict(),
                "fundamental_signal": fund.to_dict(),
                "combined_signal_action": action,
                "explanation": explanation,
                "unavailable_features": _extract_unavailable_features(snap, expected_feature_names),
                "actionable": False,
            }

        monitored_positions = [
            _score_one(
                str(pos["ticker"]),
                currently_held=True,
                entry_date_str=(str(pos["entry_date"]) if pos.get("entry_date") is not None else None),
            )
            for pos in positions
        ]
        monitored_watchlist = [
            _score_one(tk, currently_held=False, entry_date_str=None)
            for tk in watchlist
        ]
        resolved_date_obj = date.fromisoformat(resolved_iso)
        as_of_utc, source_cutoff_utc = _session_clocks(resolved_date_obj)
        return {
            "cohort": cohort,
            "session_date": resolved_iso,
            "model_name": str(cohort_info["model_name"]),
            "as_of_utc": as_of_utc,
            "source_cutoff_utc": source_cutoff_utc,
            "research_only": True,
            "actionable": False,
            "model_manifest_sha256": str(cohort_info["bundle_manifest_sha256"]),
            "monitored_positions": monitored_positions,
            "monitored_watchlist": monitored_watchlist,
        }

    def health(self) -> dict[str, Any]:
        """Report SHA-256 bundle and latest shadow readiness for health endpoints."""
        checked_at = datetime.now(UTC).isoformat()
        try:
            top_manifest = self._load_top_manifest()
            manifest_path = self.bundle_dir / "manifest.json"
            manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else ""
            latest_shadow_date: str | None = None
            shadow_status = "unavailable"
            if self.shadow_dir.is_dir():
                dated_dirs = sorted(
                    d
                    for d in self.shadow_dir.iterdir()
                    if d.is_dir() and len(d.name) == 10 and d.name[4] == "-" and d.name[7] == "-"
                )
                if dated_dirs:
                    latest_dir = dated_dirs[-1]
                    try:
                        verify_shadow_snapshot(latest_dir)
                        latest_shadow_date = latest_dir.name
                        shadow_status = "ready"
                    except Exception as shadow_exc:
                        shadow_status = f"error: {shadow_exc}"
            return {
                "status": "ready",
                "checked_at_utc": checked_at,
                "components": {
                    "three_cohort_bundle": {
                        "status": "ready",
                        "schema": str(top_manifest.get("schema") or ""),
                        "manifest_sha256": manifest_sha,
                    },
                    "live_shadow": {
                        "status": shadow_status,
                        "latest_decision_date": latest_shadow_date,
                    },
                },
            }
        except Exception as exc:
            return {
                "status": "not_ready",
                "checked_at_utc": checked_at,
                "reason": str(exc),
                "components": {
                    "three_cohort_bundle": {"status": "not_ready"},
                },
            }
