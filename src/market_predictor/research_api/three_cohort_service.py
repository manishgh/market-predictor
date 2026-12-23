"""Fail-closed read-only service for the verified three-cohort research bundle.

Reads only the SHA-256 verified mid-cap artifacts of the saved bundle (its S&P 500 and
earnings models are retired and never opened). Never fits models, never modifies artifacts, and always keeps ``research_only=True`` and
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
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.cohorts.shadow.snapshot_reader import (
    DEFAULT_SHADOW_DIR,
    SHADOW_OBSERVATION_MODE,
    verify_shadow_snapshot,
)
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.modeling.bundles.contracts import (
    COHORT_NAMES,
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
)
from market_predictor.modeling.bundles.manifest_verifier import verify_three_cohort_bundle
from market_predictor.research_api.errors import (
    ResearchFeatureUnavailableError,
    ResearchModelUnavailableError,
)
from market_predictor.research_api.live_shadow_service import (
    enrich_latest_shadow_candidate,
    monitor_from_live_shadow,
)
from market_predictor.research_api.saved_predictions import (
    build_candidates,
    candidate_sort_key,
    extract_sorted_dates,
    session_clocks,
    unavailable_cohort_state,
    verified_contained_bytes,
)


class ThreeCohortResearchService:
    """Verified read-only query service for the active research cohort."""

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
            return [unavailable_cohort_state(name, reason) for name in COHORT_NAMES]

        states: list[dict[str, Any]] = []
        verified_cohorts = verified["cohorts"]
        manifest_cohorts = manifest["cohorts"]
        for cohort_name in COHORT_NAMES:
            try:
                info = verified_cohorts[cohort_name]
                entry = manifest_cohorts[cohort_name]
                oos_bytes = verified_contained_bytes(
                    self.bundle_dir,
                    str(entry["oos_predictions_path"]),
                    str(info["oos_predictions_sha256"]),
                )
                dates = extract_sorted_dates(oos_bytes)
            except (OSError, ValueError, KeyError, TypeError):
                states.append(
                    unavailable_cohort_state(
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
        if cohort not in COHORT_NAMES:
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

            bm_bytes = verified_contained_bytes(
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

            oos_bytes = verified_contained_bytes(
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

        candidates = build_candidates(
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

        selected.sort(key=candidate_sort_key)
        if tickers is None:
            selected = selected[:top_k]

        ranked_candidates: list[dict[str, Any]] = []
        for idx, candidate in enumerate(selected, start=1):
            ranked_candidates.append({"rank": idx, **candidate})

        as_of_utc, source_cutoff_utc = session_clocks(session_date)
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

    def latest_shadow(
        self,
        *,
        cohort: str,
        top_k: int = 5,
        exclude_binary_biotech: bool = True,
        decision_date: date | None = None,
    ) -> dict[str, Any]:
        """Serve a SHA-256 verified pre-entry shadow snapshot (always research_only, actionable=False)."""
        if cohort not in COHORT_NAMES:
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
            cohort_bytes = verified_contained_bytes(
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
        """Report what the latest verified live snapshot says about held and watched stocks."""
        if cohort not in COHORT_NAMES:
            raise KeyError(f"Unknown research cohort: {cohort!r}")
        result = monitor_from_live_shadow(
            shadow_dir=self.shadow_dir, cohort=cohort, positions=positions, watchlist=watchlist,
            session_date=session_date, exclude_binary_biotech=exclude_binary_biotech,
        )
        if result is None:
            raise ResearchFeatureUnavailableError("No verified live snapshot exists for this session yet.")
        return result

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
