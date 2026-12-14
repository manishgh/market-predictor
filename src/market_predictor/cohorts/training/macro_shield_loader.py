"""Strictly causal loader for 2-of-3 macro stress shield dates from retained free-feed data."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.training.contracts import CBOE_VOL_INDICES_PATH
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.macro_regime import (
    MacroStressConfig,
    build_causal_macro_regime_features,
)

FREE_FEEDS_MACRO_ETFS_DIR: Final[Path] = Path("data/raw/free_feeds/macro_regime/etfs")
FREE_FEEDS_MACRO_FRED_DIR: Final[Path] = Path("data/raw/free_feeds/macro_regime/fred")
FREE_FEEDS_MACRO_CBOE_PATH: Final[Path] = Path("data/raw/free_feeds/macro_regime/cboe/cboe_daily.parquet")
COMBINED_ETF_BARS_FILENAME: Final[str] = "macro_etf_daily_bars.parquet"
COMBINED_FRED_FILENAME: Final[str] = "fred_macro_observations.parquet"
_ETF_DATE_COLUMNS: Final[tuple[str, ...]] = ("available_date", "session_date", "date")
_VIX_DATE_COLUMNS: Final[tuple[str, ...]] = ("available_date", "session_date", "date")

_MACRO_ETF_FILES: Final[tuple[tuple[str, str], ...]] = (
    ("HYG", "hyg_daily.parquet"),
    ("IEF", "ief_daily.parquet"),
    ("RSP", "rsp_daily.parquet"),
    ("SPY", "spy_daily.parquet"),
)
_REQUIRED_ETF_SYMBOLS: Final[tuple[str, ...]] = tuple(sorted(sym for sym, _ in _MACRO_ETF_FILES))


def _read_parquet_frame(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    return df if isinstance(df, pd.DataFrame) and not df.empty else None


def _has_valid_etf_columns(df: pd.DataFrame) -> bool:
    return "close" in df.columns and any(col in df.columns for col in _ETF_DATE_COLUMNS)


def resolve_vix_parquet_path(
    root: Path, vix_parquet: Path | None = None, *, data_root: Path | None = None
) -> Path:
    """Resolve CBOE VIX/VIX3M parquet, preferring fresh free-feed output over legacy archive."""
    if vix_parquet is not None:
        return vix_parquet if vix_parquet.is_absolute() else resolve_relocatable_path(root, vix_parquet, data_root=data_root)
    fresh = resolve_relocatable_path(root, FREE_FEEDS_MACRO_CBOE_PATH, data_root=data_root)
    if fresh.is_file():
        return fresh
    return resolve_relocatable_path(root, CBOE_VOL_INDICES_PATH, data_root=data_root)


def _normalize_vix_frame(raw_df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Normalize free-feed (``vix_close``/``vix3m_close``) or legacy (``vix``/``vix3m``) CBOE frames."""
    if raw_df is None or raw_df.empty:
        return None
    date_col = next((col for col in _VIX_DATE_COLUMNS if col in raw_df.columns), None)
    vix_col = "vix_close" if "vix_close" in raw_df.columns else ("vix" if "vix" in raw_df.columns else None)
    vix3m_col = (
        "vix3m_close" if "vix3m_close" in raw_df.columns else ("vix3m" if "vix3m" in raw_df.columns else None)
    )
    if date_col is None or vix_col is None or vix3m_col is None:
        return None
    return pd.DataFrame(
        {
            "available_date": raw_df[date_col],
            "vix": raw_df[vix_col],
            "vix3m": raw_df[vix3m_col],
        }
    )


def _unavailable_metadata(
    *,
    reason: str,
    etfs_dir: Path,
    fred_dir: Path,
    etf_symbols_loaded: list[str],
    missing_etf_symbols: list[str],
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "etfs_dir": etfs_dir.as_posix(),
        "fred_dir": fred_dir.as_posix(),
        "vix_path": None,
        "etf_symbols_loaded": etf_symbols_loaded,
        "missing_etf_symbols": missing_etf_symbols,
        "fred_series_loaded": [],
        "vix_loaded": False,
        "input_sha256": input_hashes,
        "evaluated_dates_count": 0,
        "stress_dates_count": 0,
        "first_stress_date": None,
        "last_stress_date": None,
    }


def _load_macro_etf_frames(
    etfs_dir: Path,
    input_hashes: dict[str, str],
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol, filename in _MACRO_ETF_FILES:
        fpath = etfs_dir / filename
        df = _read_parquet_frame(fpath)
        if df is not None and _has_valid_etf_columns(df):
            frames[symbol] = df
            input_hashes[f"macro_etf_{symbol.lower()}_sha256"] = file_sha256(fpath)

    if len(frames) < len(_MACRO_ETF_FILES):
        combined_path = etfs_dir / COMBINED_ETF_BARS_FILENAME
        combined = _read_parquet_frame(combined_path)
        if combined is not None and "symbol" in combined.columns and _has_valid_etf_columns(combined):
            sym_upper = combined["symbol"].astype(str).str.upper()
            loaded_from_combined = False
            for symbol, _ in _MACRO_ETF_FILES:
                if symbol in frames:
                    continue
                sub = combined.loc[sym_upper == symbol]
                if not sub.empty:
                    frames[symbol] = sub.reset_index(drop=True)
                    loaded_from_combined = True
            if loaded_from_combined:
                input_hashes["macro_etf_daily_bars_sha256"] = file_sha256(combined_path)
    return frames


def _load_fred_series_frame(
    fred_dir: Path,
    *,
    series_id: str,
    single_filename: str,
    input_hashes: dict[str, str],
    combined_cache: dict[str, pd.DataFrame | None],
) -> pd.DataFrame | None:
    if not fred_dir.is_dir():
        return None
    single_path = fred_dir / single_filename
    single_df = _read_parquet_frame(single_path)
    if single_df is not None and "available_date" in single_df.columns and "value" in single_df.columns:
        input_hashes[f"fred_{series_id.lower()}_sha256"] = file_sha256(single_path)
        return single_df

    if "combined" not in combined_cache:
        combined_path = fred_dir / COMBINED_FRED_FILENAME
        combined_cache["combined"] = _read_parquet_frame(combined_path)
        if combined_cache["combined"] is not None:
            input_hashes["fred_macro_observations_sha256"] = file_sha256(combined_path)

    combined = combined_cache["combined"]
    if (
        combined is not None
        and "series_id" in combined.columns
        and "available_date" in combined.columns
        and "value" in combined.columns
    ):
        sub = combined.loc[combined["series_id"].astype(str).str.upper() == series_id.upper()]
        if not sub.empty:
            return sub.reset_index(drop=True)
    return None


def load_macro_2of3_stress_dates(
    root: Path,
    decision_dates: Sequence[date],
    *,
    vix_parquet: Path | None = None,
    config: MacroStressConfig = MacroStressConfig(),
    data_root: Path | None = None,
) -> tuple[frozenset[str], dict[str, Any]]:
    """Load strictly causal 2-of-3 macro stress dates from retained free-feed ETF, FRED, and VIX files.

    Uses ``build_causal_macro_regime_features`` (``available_date <= decision_date``). Fails closed
    with ``available=False`` when the free-feed ETF directory is absent (``free_feeds_etfs_missing``)
    or missing any of the 4 required ETFs ``HYG, IEF, RSP, SPY`` (``free_feeds_etfs_incomplete``).
    """
    etfs_dir = resolve_relocatable_path(root, FREE_FEEDS_MACRO_ETFS_DIR, data_root=data_root)
    fred_dir = resolve_relocatable_path(root, FREE_FEEDS_MACRO_FRED_DIR, data_root=data_root)
    if not etfs_dir.is_dir():
        return frozenset(), _unavailable_metadata(
            reason="free_feeds_etfs_missing",
            etfs_dir=etfs_dir,
            fred_dir=fred_dir,
            etf_symbols_loaded=[],
            missing_etf_symbols=list(_REQUIRED_ETF_SYMBOLS),
            input_hashes={},
        )

    input_hashes: dict[str, str] = {}
    etf_frames = _load_macro_etf_frames(etfs_dir, input_hashes)
    loaded_symbols = sorted(etf_frames.keys())
    missing_symbols = [sym for sym in _REQUIRED_ETF_SYMBOLS if sym not in etf_frames]
    if not loaded_symbols or missing_symbols:
        reason = "free_feeds_etfs_missing" if not loaded_symbols else "free_feeds_etfs_incomplete"
        return frozenset(), _unavailable_metadata(
            reason=reason,
            etfs_dir=etfs_dir,
            fred_dir=fred_dir,
            etf_symbols_loaded=loaded_symbols,
            missing_etf_symbols=missing_symbols,
            input_hashes=input_hashes,
        )

    fred_cache: dict[str, pd.DataFrame | None] = {}
    fred_hy_oas = _load_fred_series_frame(
        fred_dir, series_id="BAMLH0A0HYM2", single_filename="bamlh0a0hym2.parquet",
        input_hashes=input_hashes, combined_cache=fred_cache,
    )
    fred_t10y2y = _load_fred_series_frame(
        fred_dir, series_id="T10Y2Y", single_filename="t10y2y.parquet",
        input_hashes=input_hashes, combined_cache=fred_cache,
    )
    fred_loaded = [
        name for name, frame in (("BAMLH0A0HYM2", fred_hy_oas), ("T10Y2Y", fred_t10y2y)) if frame is not None
    ]

    resolved_vix = resolve_vix_parquet_path(root, vix_parquet, data_root=data_root)
    vix_df = _normalize_vix_frame(_read_parquet_frame(resolved_vix))
    if vix_df is not None:
        input_hashes["cboe_vol_indices_sha256"] = file_sha256(resolved_vix)

    ordered_dates = sorted(dict.fromkeys(decision_dates))
    stress_dates: frozenset[str] = frozenset()
    if ordered_dates:
        macro_df = build_causal_macro_regime_features(
            ordered_dates,
            fred_hy_oas=fred_hy_oas,
            fred_t10y2y=fred_t10y2y,
            etf_closes=etf_frames,
            vix_df=vix_df,
            config=config,
        )
        stress_mask = macro_df["macro_regime_recommendation"] == "ROTATE_TO_SGOV_OR_SPY"
        stress_dates = frozenset(
            item.isoformat() if isinstance(item, date) else str(item)[:10]
            for item in macro_df.loc[stress_mask, "decision_date"].tolist()
        )
    return stress_dates, {
        "available": True,
        "reason": None,
        "etfs_dir": etfs_dir.as_posix(),
        "fred_dir": fred_dir.as_posix(),
        "vix_path": resolved_vix.as_posix() if vix_df is not None else None,
        "etf_symbols_loaded": loaded_symbols,
        "missing_etf_symbols": [],
        "fred_series_loaded": sorted(fred_loaded),
        "vix_loaded": vix_df is not None,
        "input_sha256": input_hashes,
        "evaluated_dates_count": len(ordered_dates),
        "stress_dates_count": len(stress_dates),
        "first_stress_date": min(stress_dates) if stress_dates else None,
        "last_stress_date": max(stress_dates) if stress_dates else None,
    }


__all__ = [
    "COMBINED_ETF_BARS_FILENAME",
    "COMBINED_FRED_FILENAME",
    "FREE_FEEDS_MACRO_CBOE_PATH",
    "FREE_FEEDS_MACRO_ETFS_DIR",
    "FREE_FEEDS_MACRO_FRED_DIR",
    "load_macro_2of3_stress_dates",
    "resolve_vix_parquet_path",
]
