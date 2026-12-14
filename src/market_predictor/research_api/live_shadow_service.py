"""Fail-closed helper for enriching latest-shadow responses and monitoring positions from live shadow snapshots.

Imports zero ML libraries (zero ``sklearn``, zero ``xgboost``) so the read-only HTTP research API
remains fast and isolated.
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
import pyarrow as pa

from market_predictor.cohorts.shadow.contracts import (
    EXECUTION_GUARDRAIL_FIELDS,
    LIVE_SCORES_FILENAME,
)
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.core.calendar import MARKET_TIMEZONE, resolve_xnys_session_clock
from market_predictor.features.fundamentals import evaluate_fundamental_signal
from market_predictor.features.signals import evaluate_technical_signal
from market_predictor.research_api.service import ResearchModelUnavailableError
from market_predictor.universe.sectors import UNKNOWN_SECTOR

_HARD_OVERRIDE_ACTIONS: frozenset[str] = frozenset(
    {
        "SELL_MACRO_PANIC",
        "PARK_SPY_STRESS",
        "VETO_HIGH_DTC",
        "AVOID_OVERNIGHT_BINARY",
        "SELL_NEGATIVE_NEWS",
        "VETO_NEGATIVE_CATALYST",
        "BUY_PULLBACK_EARNINGS_CONFIRMATION",
        "BUY_POST_EARNINGS_DRIFT",
    }
)


def _clean_opt_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    try:
        if bool(pd.isna(raw)):
            return None
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _clean_opt_bool(raw: Any) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    try:
        if bool(pd.isna(raw)):
            return None
    except (TypeError, ValueError):
        pass
    return None


def _clean_opt_str(raw: Any) -> str | None:
    if raw is None:
        return None
    try:
        if bool(pd.isna(raw)):
            return None
    except (TypeError, ValueError):
        pass
    text = str(raw).strip()
    return text if text and text.lower() not in {"none", "nan", "nat"} else None


def _verified_file_bytes(snapshot_dir: Path, filename: str, expected_sha256: str) -> bytes:
    root_resolved = snapshot_dir.resolve()
    candidate = (root_resolved / filename).resolve()
    candidate.relative_to(root_resolved)
    if not candidate.is_file():
        raise FileNotFoundError(f"shadow artifact missing on disk: {candidate}")
    data = candidate.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {filename}: expected {expected_sha256!r}, observed {actual!r}")
    return data


def _session_clocks_iso(session_date: date) -> tuple[str, str]:
    try:
        clock = resolve_xnys_session_clock(session_date)
        return clock.session_close_utc.isoformat(), clock.source_cutoff_utc.isoformat()
    except Exception:
        close_ts = pd.Timestamp(session_date).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=16)
        close_iso = cast(str, close_ts.tz_convert("UTC").to_pydatetime().isoformat())
        return close_iso, close_iso


def enrich_latest_shadow_candidate(clean_rec: Mapping[str, Any]) -> dict[str, Any]:
    """Ensure every latest-shadow candidate exposes optional execution-guardrail & free-feed fields."""
    out = dict(clean_rec)
    for field in EXECUTION_GUARDRAIL_FIELDS:
        if field not in out:
            out[field] = None
    out["actionable"] = False
    return out


def _snapshot_declares_or_has_live_scores(snapshot_dir: Path) -> bool:
    if (snapshot_dir / LIVE_SCORES_FILENAME).exists():
        return True
    manifest_path = snapshot_dir / "_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(raw, dict) and isinstance(raw.get("files"), dict) and LIVE_SCORES_FILENAME in raw["files"]


def _resolve_live_shadow_dir(shadow_dir: Path, session_date: date | None) -> Path | None:
    if not shadow_dir.is_dir():
        return None
    if session_date is not None:
        candidate = shadow_dir / session_date.isoformat()
        if candidate.is_dir() and _snapshot_declares_or_has_live_scores(candidate):
            return candidate
        return None
    dated_dirs = sorted(
        d
        for d in shadow_dir.iterdir()
        if d.is_dir() and len(d.name) == 10 and d.name[4] == "-" and d.name[7] == "-"
    )
    for candidate in reversed(dated_dirs):
        if _snapshot_declares_or_has_live_scores(candidate):
            return candidate
    return None


def _parse_json_obj(raw: Any) -> dict[str, Any] | None:
    text = _clean_opt_str(raw)
    if text is None:
        return None
    parsed = json.loads(text)
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _parse_json_list(raw: Any) -> list[str]:
    text = _clean_opt_str(raw)
    if text is None:
        return []
    parsed = json.loads(text)
    return [str(x) for x in parsed] if isinstance(parsed, list) else []


def maybe_monitor_from_live_shadow(
    *,
    shadow_dir: Path,
    cohort: str,
    positions: Sequence[Mapping[str, Any]],
    watchlist: Sequence[str],
    session_date: date | None,
    exclude_binary_biotech: bool,
) -> dict[str, Any] | None:
    """Monitor positions & watchlist from a SHA-256 verified live shadow snapshot when available.

    Returns ``None`` when no live-scored shadow snapshot matches (allowing seamless fallback to the
    verified historical three-cohort bundle). Raises ``ResearchModelUnavailableError`` fail-closed
    if a matching live shadow snapshot fails SHA-256, pre-entry clock, or schema verification.
    """
    target_dir = _resolve_live_shadow_dir(shadow_dir, session_date)
    if target_dir is None:
        return None

    try:
        verified = verify_shadow_snapshot(target_dir)
        ls_sha = verified["files"].get(LIVE_SCORES_FILENAME)
        if not ls_sha:
            raise ValueError(f"{LIVE_SCORES_FILENAME} missing from verified shadow snapshot manifest")
        ls_bytes = _verified_file_bytes(target_dir, LIVE_SCORES_FILENAME, str(ls_sha))
        frame = pd.read_parquet(io.BytesIO(ls_bytes))
        manifest = json.loads((target_dir / "_manifest.json").read_text(encoding="utf-8"))
        cohort_meta = manifest["cohorts"][cohort]
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, pa.ArrowException) as exc:
        raise ResearchModelUnavailableError(
            "Verified live shadow snapshot failed SHA-256, pre-entry clock, or live_scores.parquet verification."
        ) from exc

    resolved_iso = str(verified["decision_date"])
    cohort_df = frame.loc[frame["cohort"].astype(str) == cohort] if "cohort" in frame.columns else pd.DataFrame()
    by_ticker: dict[str, Mapping[str, Any]] = {}
    for row in cohort_df.to_dict(orient="records"):
        tk = _clean_opt_str(row.get("ticker"))
        if tk:
            by_ticker[tk.upper()] = row

    def _evaluate_one(ticker: str, *, currently_held: bool, entry_date_str: str | None) -> dict[str, Any]:
        tk = ticker.strip().upper()
        rec = by_ticker.get(tk)
        if rec is None:
            return {
                "ticker": tk,
                "status": "out_of_universe",
                "currently_held": currently_held,
                "entry_date": entry_date_str,
                "security_id": None,
                "sector": None,
                "ref_close_usd": None,
                "median_dollar_volume_20d": None,
                "atr_14_pct": None,
                "max_unfavorable_gap_pct": None,
                "max_chase_gap_pct": None,
                "macro_2of3_stress": None,
                "vix_backwardation": None,
                "finra_days_to_cover": None,
                "finra_dtc_veto": None,
                "overnight_earnings_binary": None,
                "upcoming_earnings_date": None,
                "technical_signal": None,
                "catalyst_news_signal": None,
                "fundamental_signal": evaluate_fundamental_signal().to_dict(),
                "combined_signal_action": "UNAVAILABLE",
                "explanation": f"Ticker {tk} is not present in live cohort '{cohort}' snapshot on {resolved_iso}.",
                "unavailable_features": [],
                "actionable": False,
            }

        raw_action = _clean_opt_str(rec.get("combined_signal_action")) or "UNAVAILABLE"
        explanation = _clean_opt_str(rec.get("explanation")) or ""
        tech_dict = _parse_json_obj(rec.get("technical_signal_json"))
        cat_dict = _parse_json_obj(rec.get("catalyst_news_signal_json"))
        unavail = _parse_json_list(rec.get("unavailable_features_json"))
        is_biotech = bool(_clean_opt_bool(rec.get("binary_biotech")) or False)

        # Re-evaluate held vs watchlist technical rank band only for S&P 500 continuous momentum;
        # midcap_liquid already records exact Stage-2 top_k / hold_rank_buffer hysteresis bands in live_scores.
        sc = _clean_opt_float(rec.get("score"))
        rank_pct = _clean_opt_float(rec.get("momentum_rank_pct"))
        above_50 = _clean_opt_bool(tech_dict.get("above_sma50")) if tech_dict else None
        above_200 = _clean_opt_bool(tech_dict.get("above_sma200")) if tech_dict else None
        action = raw_action
        out_tech_dict: dict[str, Any] | None = tech_dict
        if rank_pct is not None and cohort == "sp500":
            re_tech = evaluate_technical_signal(
                score=sc,
                momentum_rank_pct=rank_pct,
                above_sma50=above_50,
                above_sma200=above_200,
                currently_held=currently_held,
            )
            out_tech_dict = re_tech.to_dict()
            if raw_action not in _HARD_OVERRIDE_ACTIONS:
                if re_tech.action == "SELL":
                    action = "SELL_TECHNICAL"
                elif re_tech.action == "HOLD":
                    action = "HOLD"
                elif re_tech.action == "BUY":
                    action = "BUY"
                else:
                    action = "UNAVAILABLE"
                explanation = re_tech.reason

        if (
            not currently_held
            and exclude_binary_biotech
            and is_biotech
            and action not in {"SELL_MACRO_PANIC", "PARK_SPY_STRESS", "VETO_HIGH_DTC"}
        ):
            action = "VETO_NEGATIVE_CATALYST"
            explanation = f"{explanation} Excluded from new entries by exclude_binary_biotech=true."

        return {
            "ticker": tk,
            "status": "monitored",
            "currently_held": currently_held,
            "entry_date": entry_date_str,
            "security_id": _clean_opt_str(rec.get("security_id")),
            "sector": _clean_opt_str(rec.get("sector")) or UNKNOWN_SECTOR,
            "ref_close_usd": _clean_opt_float(rec.get("ref_close_usd")),
            "median_dollar_volume_20d": _clean_opt_float(rec.get("median_dollar_volume_20d")),
            "atr_14_pct": _clean_opt_float(rec.get("atr_14_pct")),
            "max_unfavorable_gap_pct": _clean_opt_float(rec.get("max_unfavorable_gap_pct")),
            "max_chase_gap_pct": _clean_opt_float(rec.get("max_chase_gap_pct")),
            "macro_2of3_stress": _clean_opt_bool(rec.get("macro_2of3_stress")),
            "vix_backwardation": _clean_opt_bool(rec.get("vix_backwardation")),
            "finra_days_to_cover": _clean_opt_float(rec.get("finra_days_to_cover")),
            "finra_dtc_veto": _clean_opt_bool(rec.get("finra_dtc_veto")),
            "overnight_earnings_binary": _clean_opt_bool(rec.get("overnight_earnings_binary")),
            "upcoming_earnings_date": _clean_opt_str(rec.get("upcoming_earnings_date")),
            "technical_signal": out_tech_dict,
            "catalyst_news_signal": cat_dict,
            "fundamental_signal": evaluate_fundamental_signal().to_dict(),
            "combined_signal_action": action,
            "explanation": explanation,
            "unavailable_features": unavail,
            "actionable": False,
        }

    monitored_positions = [
        _evaluate_one(
            str(pos["ticker"]),
            currently_held=True,
            entry_date_str=(str(pos["entry_date"]) if pos.get("entry_date") is not None else None),
        )
        for pos in positions
    ]
    monitored_watchlist = [_evaluate_one(tk, currently_held=False, entry_date_str=None) for tk in watchlist]
    as_of_utc, source_cutoff_utc = _session_clocks_iso(date.fromisoformat(resolved_iso))
    return {
        "cohort": cohort,
        "session_date": resolved_iso,
        "intended_entry_date": str(verified["intended_entry_date"]),
        "source_mode": "live_shadow_snapshot",
        "model_name": str(cohort_meta["model_name"]),
        "as_of_utc": as_of_utc,
        "source_cutoff_utc": source_cutoff_utc,
        "research_only": True,
        "actionable": False,
        "model_manifest_sha256": str(cohort_meta["bundle_manifest_sha256"]),
        "snapshot_manifest_sha256": str(verified["snapshot_manifest_sha256"]),
        "live_scores_sha256": str(ls_sha),
        "macro_regime_summary": verified.get("macro_regime_summary"),
        "monitored_positions": monitored_positions,
        "monitored_watchlist": monitored_watchlist,
    }


__all__ = [
    "enrich_latest_shadow_candidate",
    "maybe_monitor_from_live_shadow",
]
