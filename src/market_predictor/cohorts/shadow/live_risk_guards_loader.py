"""Strictly causal macro-regime (2-of-3 stress + VIX) and FINRA short-interest DTC live loaders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.shadow.live_market_metrics import _clean_text, _opt_date, _opt_float
from market_predictor.cohorts.training.contracts import CBOE_VOL_INDICES_PATH
from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_ETFS_DIR,
    FREE_FEEDS_MACRO_FRED_DIR,
    _load_fred_series_frame,
    _load_macro_etf_frames,
    _read_parquet_frame,
    load_macro_2of3_stress_dates,
)
from market_predictor.cohorts.training.short_interest_guard_loader import (
    COLLECTOR_SI_GLOB,
    CONSOLIDATED_SI_DIR,
    CONSOLIDATED_SI_GLOB,
    FALLBACK_SI_GLOB,
    FREE_FEEDS_FINRA_SHORT_DIR,
    _read_and_normalize_si_frame,
)
from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.evidence.hashing import file_sha256
from market_predictor.features.macro_regime import build_causal_macro_regime_features
from market_predictor.features.short_interest import build_causal_finra_short_interest_features

MAX_MACRO_STALENESS_DAYS: Final[int] = 10
MAX_FINRA_SI_STALENESS_DAYS: Final[int] = 60


@dataclass(frozen=True, slots=True)
class LiveMacroState:
    """Strictly causal macro regime snapshot on ``decision_date``."""

    decision_date: date
    macro_2of3_stress: bool | None
    vix_backwardation: bool | None
    available: bool
    reason: str | None
    input_sha256: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_date": self.decision_date.isoformat(),
            "macro_2of3_stress": self.macro_2of3_stress,
            "vix_backwardation": self.vix_backwardation,
            "available": self.available,
            "reason": self.reason,
            "input_sha256": dict(self.input_sha256),
        }


def _resolve_vix_backwardation_1d(root: Path, decision_date: date, vix_parquet: Path | None) -> bool | None:
    resolved = (
        root / CBOE_VOL_INDICES_PATH
        if vix_parquet is None
        else (vix_parquet if vix_parquet.is_absolute() else root / vix_parquet)
    )
    if not resolved.is_file():
        return None
    df = cast(Any, pq).read_table(resolved, use_threads=False).to_pandas()
    dcol = "available_date" if "available_date" in df.columns else ("session_date" if "session_date" in df.columns else None)
    if df.empty or dcol is None or "vix" not in df.columns or "vix3m" not in df.columns:
        return None
    sub = df[[dcol, "vix", "vix3m"]].copy()
    sub["_d"] = pd.to_datetime(sub[dcol], errors="coerce").dt.date
    sub["vix"] = pd.to_numeric(sub["vix"], errors="coerce")
    sub["vix3m"] = pd.to_numeric(sub["vix3m"], errors="coerce")
    sub = sub.loc[sub["_d"].notna() & (sub["_d"] <= decision_date) & sub["vix"].notna() & sub["vix3m"].notna()]
    if sub.empty:
        return None
    latest = sub.sort_values("_d").iloc[-1]
    if (decision_date - cast(date, latest["_d"])).days > MAX_MACRO_STALENESS_DAYS:
        return None
    return bool(float(latest["vix"]) > float(latest["vix3m"]))


def _macro_etf_fresh_and_has_signals(root: Path, trailing_dates: Sequence[date], vix_parquet: Path | None) -> bool:
    decision_date = trailing_dates[-1]
    etfs_dir = root / FREE_FEEDS_MACRO_ETFS_DIR
    fred_dir = root / FREE_FEEDS_MACRO_FRED_DIR
    etf_frames = _load_macro_etf_frames(etfs_dir, {})
    if len(etf_frames) < 4:
        return False
    for frame in etf_frames.values():
        dcol = "available_date" if "available_date" in frame.columns else (
            "session_date" if "session_date" in frame.columns else "date"
        )
        ds = pd.to_datetime(frame[dcol], errors="coerce").dt.date
        ds = ds.loc[ds.notna() & (ds <= decision_date)]
        if ds.empty or (decision_date - cast(date, ds.max())).days > MAX_MACRO_STALENESS_DAYS:
            return False

    fred_cache: dict[str, pd.DataFrame | None] = {}
    fred_hy = _load_fred_series_frame(
        fred_dir, series_id="BAMLH0A0HYM2", single_filename="bamlh0a0hym2.parquet",
        input_hashes={}, combined_cache=fred_cache,
    )
    fred_yc = _load_fred_series_frame(
        fred_dir, series_id="T10Y2Y", single_filename="t10y2y.parquet",
        input_hashes={}, combined_cache=fred_cache,
    )
    vix_path = (
        root / CBOE_VOL_INDICES_PATH
        if vix_parquet is None
        else (vix_parquet if vix_parquet.is_absolute() else root / vix_parquet)
    )
    vix_df = _read_parquet_frame(vix_path)
    macro_df = build_causal_macro_regime_features(
        trailing_dates, fred_hy_oas=fred_hy, fred_t10y2y=fred_yc, etf_closes=etf_frames, vix_df=vix_df
    )
    if macro_df.empty:
        return False
    last_row = macro_df.iloc[-1]
    pillar_cols = (
        "vix_term_stress_flag",
        "hyg_ief_credit_stress_flag",
        "hy_oas_change_20d_bps",
        "rsp_spy_below_sma50_flag",
    )
    return any((v := _opt_float(last_row.get(col))) is not None and math.isfinite(v) for col in pillar_cols)


def load_live_macro_state(
    root: Path,
    decision_date: date,
    *,
    vix_parquet: Path | None = None,
    macro_override: LiveMacroState | None = None,
) -> LiveMacroState:
    """Evaluate causal 2-of-3 macro stress and closing VIX > VIX3M state on ``decision_date``."""
    if macro_override is not None:
        return macro_override
    cal = get_xnys_calendar()
    end_ts = pd.Timestamp(decision_date)
    sessions = [pd.Timestamp(s).date() for s in cal.sessions_in_range(end_ts - pd.Timedelta(days=120), end_ts)]
    if not sessions or sessions[-1] != decision_date:
        sessions = sorted({*sessions, decision_date})
    trailing = sessions[-65:]
    stress_dates, audit = load_macro_2of3_stress_dates(root, trailing, vix_parquet=vix_parquet)
    vix_1d = _resolve_vix_backwardation_1d(root, decision_date, vix_parquet)
    hashes = dict(audit.get("input_sha256") or {})
    if not audit.get("available"):
        return LiveMacroState(
            decision_date, None, vix_1d, False, str(audit.get("reason") or "macro_unavailable"), hashes
        )
    if not _macro_etf_fresh_and_has_signals(root, trailing, vix_parquet):
        return LiveMacroState(decision_date, None, vix_1d, False, "macro_inputs_stale", hashes)
    return LiveMacroState(decision_date, decision_date.isoformat() in stress_dates, vix_1d, True, None, hashes)


def load_live_finra_dtc(
    root: Path,
    decision_date: date,
    *,
    max_days_to_cover: float | None = 10.0,
    short_interest_parquet: Path | None = None,
    short_interest_df: pd.DataFrame | None = None,
) -> tuple[dict[str, float], frozenset[str], dict[str, Any]]:
    """Load strictly causal, fresh FINRA short-interest DTC values & vetoes (``dissemination_date <= decision_date``)."""
    frames: list[pd.DataFrame] = []
    source_paths: list[str] = []
    input_sha256: dict[str, str] = {}
    if short_interest_df is not None:
        if not short_interest_df.empty:
            frames.append(short_interest_df.copy())
            source_paths.append("injected")
    else:
        paths: list[Path] = []
        if short_interest_parquet is not None:
            resolved = short_interest_parquet if short_interest_parquet.is_absolute() else root / short_interest_parquet
            if resolved.is_file():
                paths.append(resolved)
        else:
            if (root / CONSOLIDATED_SI_DIR).is_dir():
                paths.extend(sorted(p for p in (root / CONSOLIDATED_SI_DIR).glob(CONSOLIDATED_SI_GLOB) if p.is_file()))
            if (root / FREE_FEEDS_FINRA_SHORT_DIR).is_dir():
                extra = {p for p in (root / FREE_FEEDS_FINRA_SHORT_DIR).glob(COLLECTOR_SI_GLOB) if p.is_file()} | {
                    p for p in (root / FREE_FEEDS_FINRA_SHORT_DIR).rglob(FALLBACK_SI_GLOB) if p.is_file()
                }
                paths.extend(sorted(extra - set(paths)))
        for idx, path in enumerate(paths):
            if (norm := _read_and_normalize_si_frame(path)) is not None:
                frames.append(norm)
                source_paths.append(path.as_posix())
                input_sha256[f"finra_si_{idx}_{path.stem.lower()}_sha256"] = file_sha256(path)

    if not frames:
        return {}, frozenset(), {
            "available": False, "reason": "free_feeds_finra_si_missing", "source_paths": [], "input_sha256": {},
        }
    combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if "days_to_cover" in combined.columns and "days_to_cover_quantity" not in combined.columns:
        combined["days_to_cover_quantity"] = combined["days_to_cover"]
    feats = build_causal_finra_short_interest_features(combined, decision_dates=[decision_date])
    dtc_by_sym: dict[str, float] = {}
    vetoes: set[str] = set()
    stale_dropped = 0
    for row in feats.to_dict(orient="records"):
        sym, dtc = _clean_text(row.get("symbol")), _opt_float(row.get("days_to_cover"))
        dissem = _opt_date(row.get("short_interest_dissemination_date"))
        if dissem is None or (decision_date - dissem).days > MAX_FINRA_SI_STALENESS_DAYS:
            stale_dropped += 1
            continue
        if sym and dtc is not None and dtc >= 0.0:
            dtc_by_sym[sym.upper()] = dtc
            if max_days_to_cover is not None and dtc > max_days_to_cover:
                vetoes.add(sym.upper())
    return dtc_by_sym, frozenset(vetoes), {
        "available": bool(dtc_by_sym),
        "reason": None if dtc_by_sym else "free_feeds_finra_si_no_coverage",
        "covered_symbols": len(dtc_by_sym),
        "veto_count": len(vetoes),
        "stale_dropped": stale_dropped,
        "max_days_to_cover": max_days_to_cover,
        "source_paths": source_paths,
        "input_sha256": input_sha256,
    }


__all__ = [
    "MAX_FINRA_SI_STALENESS_DAYS",
    "MAX_MACRO_STALENESS_DAYS",
    "LiveMacroState",
    "load_live_finra_dtc",
    "load_live_macro_state",
]
