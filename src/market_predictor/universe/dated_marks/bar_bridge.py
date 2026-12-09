"""Canonical daily bar loading, conflict-checked indexing, and cross-rename adjustment bridging."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from market_predictor.evidence.hashing import file_sha256
from market_predictor.universe.dated_marks.contracts import (
    ADJUSTED_MODES,
    DEFAULT_ADJUSTED_BARS_ROOT,
    RAW_MODES,
    BarPoint,
    MarkResolutionStatus,
    PriceBasis,
    coerce_session_date,
)


def load_canonical_bars_for_tickers(
    bars_root: Path,
    *,
    tickers: Sequence[str],
    security_ids: Sequence[str] = (),
    verify_hashes: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load daily bar frames for the requested tickers from a canonical archive ``_manifest.json``."""
    manifest_path = bars_root / "_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Canonical bars manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    target_tickers = {t.strip().upper() for t in tickers if t.strip()}
    target_sids = {s.strip() for s in security_ids if s.strip()}

    pieces: dict[str, list[pd.DataFrame]] = {}
    for row in manifest.get("unit_artifacts", []):
        if row.get("status") != "observed":
            continue
        tkr = str(row.get("ticker", "")).strip().upper()
        if tkr not in target_tickers:
            continue
        unit_sid = str(row.get("security_id", "")).strip()
        if target_sids and unit_sid not in target_sids:
            continue
        bars_rel = row.get("bars_path")
        if not bars_rel:
            continue
        bars_path = bars_root / Path(str(bars_rel).replace("\\", "/"))
        if not bars_path.exists():
            continue
        if verify_hashes:
            expected_sha = row.get("bars_sha256")
            if expected_sha and file_sha256(bars_path) != expected_sha:
                raise ValueError(f"SHA-256 mismatch for canonical bar artifact {bars_path}")
        frame = pd.read_parquet(bars_path)
        pieces.setdefault(tkr, []).append(frame)

    result: dict[str, pd.DataFrame] = {}
    for tkr, frames in pieces.items():
        result[tkr] = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return result


def index_ticker_bars(
    frame: pd.DataFrame,
    *,
    ticker: str,
) -> tuple[dict[date, BarPoint] | None, str | None, str]:
    """Index a single ticker's daily bars by ``date``; reject conflicting duplicate closes."""
    if frame.empty:
        return ({}, None, "empty_bar_frame")

    sub = frame
    if "ticker" in sub.columns:
        sub = sub[sub["ticker"].astype(str).str.strip().str.upper() == ticker]
    if sub.empty:
        return ({}, None, f"no_rows_for_ticker_{ticker}")

    points: dict[date, BarPoint] = {}
    adjustments: set[str] = set()
    has_vol = "volume" in sub.columns
    has_adj = "adjustment" in sub.columns

    for rec in sub.to_dict(orient="records"):
        raw_d = rec.get("session_date")
        if raw_d is None or pd.isna(raw_d):
            continue
        d = coerce_session_date(raw_d)
        raw_close = rec.get("close")
        if raw_close is None or pd.isna(raw_close):
            continue
        close_val = float(raw_close)
        vol_val: float | None = None
        if has_vol:
            raw_v = rec.get("volume")
            if raw_v is not None and not pd.isna(raw_v):
                v_f = float(raw_v)
                if math.isfinite(v_f):
                    vol_val = v_f
        adj_val: str | None = None
        if has_adj:
            raw_a = rec.get("adjustment")
            if raw_a is not None and not pd.isna(raw_a):
                adj_str = str(raw_a).strip().lower()
                if adj_str:
                    adj_val = adj_str
                    adjustments.add(adj_str)

        existing = points.get(d)
        if existing is not None:
            if not math.isclose(existing.close, close_val, rel_tol=1e-9, abs_tol=1e-9):
                return (
                    None,
                    None,
                    f"Conflicting close prices for {ticker} on {d.isoformat()}: {existing.close} vs {close_val}",
                )
            continue
        points[d] = BarPoint(close=close_val, volume=vol_val, adjustment=adj_val)

    if len(adjustments) > 1:
        return (None, None, f"Mixed adjustment modes for {ticker}: {sorted(adjustments)}")
    resolved_adj = next(iter(adjustments)) if adjustments else None
    return (points, resolved_adj, "ok")


def extract_bars_map(
    *,
    tickers: Sequence[str],
    security_ids: Sequence[str],
    bars_root: Path | None,
    bars_by_ticker: Mapping[str, pd.DataFrame] | None,
    bars_df: pd.DataFrame | None,
    verify_hashes: bool,
) -> dict[str, pd.DataFrame]:
    """Assemble ticker -> bar DataFrame from in-memory inputs or canonical archive."""
    if bars_by_ticker is not None:
        return {k.strip().upper(): v for k, v in bars_by_ticker.items()}
    if bars_df is not None:
        out: dict[str, pd.DataFrame] = {}
        if "ticker" not in bars_df.columns:
            raise ValueError("bars_df must contain a 'ticker' column")
        tkr_col = bars_df["ticker"].astype(str).str.strip().str.upper()
        for tkr in {t.strip().upper() for t in tickers if t.strip()}:
            sub = bars_df[tkr_col == tkr]
            if not sub.empty:
                out[tkr] = sub
        return out
    resolved_root = bars_root if bars_root is not None else DEFAULT_ADJUSTED_BARS_ROOT
    return load_canonical_bars_for_tickers(
        resolved_root,
        tickers=tickers,
        security_ids=security_ids,
        verify_hashes=verify_hashes,
    )


def compute_cross_ticker_bridge(
    *,
    entry_ticker: str,
    exit_ticker: str,
    entry_date: date,
    exit_date: date,
    entry_points: Mapping[date, BarPoint],
    exit_points: Mapping[date, BarPoint],
    entry_adj: str | None,
    exit_adj: str | None,
    require_consistent_adjustment_basis: bool,
    volume_match_tolerance: float,
) -> tuple[MarkResolutionStatus, PriceBasis, float | None, date | None, str]:
    """Determine the adjustment bridge factor ``exit_basis / entry_basis`` across a ticker rename."""
    if entry_adj in RAW_MODES and exit_adj in RAW_MODES:
        return (
            "resolved",
            "cross_ticker_raw_unadjusted",
            1.0,
            None,
            f"Raw unadjusted marks bridged directly across {entry_ticker} -> {exit_ticker}",
        )

    common_dates = sorted(
        d
        for d in (set(entry_points) & set(exit_points))
        if d <= exit_date
        and math.isfinite(entry_points[d].close)
        and entry_points[d].close > 0.0
        and math.isfinite(exit_points[d].close)
        and exit_points[d].close > 0.0
    )

    if common_dates:
        link_date = entry_date if entry_date in common_dates else common_dates[-1]
        ep = entry_points[link_date]
        xp = exit_points[link_date]

        if ep.volume is not None and xp.volume is not None and max(ep.volume, xp.volume) > 0.0:
            rel_diff = abs(ep.volume - xp.volume) / max(ep.volume, xp.volume)
            if rel_diff > volume_match_tolerance:
                return (
                    "unverified_overlap_volume_mismatch",
                    "unresolved",
                    None,
                    link_date,
                    (
                        f"Overlap volume mismatch on {link_date.isoformat()} between {entry_ticker} "
                        f"(vol={ep.volume:.0f}) and {exit_ticker} (vol={xp.volume:.0f}); refusing "
                        f"unverified adjusted-bar bridge (likely spin-off or when-issued overlap)"
                    ),
                )

        bridge = xp.close / ep.close
        basis: PriceBasis = (
            "rebased_via_continuous_exit_adjusted_series"
            if link_date == entry_date
            else "rebased_via_overlap_link_date"
        )
        return (
            "resolved",
            basis,
            bridge,
            link_date,
            (
                f"Bridged {entry_ticker} -> {exit_ticker} via verified overlap on {link_date.isoformat()} "
                f"(factor={bridge:.6f})"
            ),
        )

    is_adjusted = (entry_adj in ADJUSTED_MODES) or (exit_adj in ADJUSTED_MODES)
    if is_adjusted and require_consistent_adjustment_basis:
        return (
            "unbridgeable_adjustment_basis",
            "unresolved",
            None,
            None,
            (
                f"Cannot verify consistent dividend/split adjustment basis across disjoint adjusted "
                f"bar series for {entry_ticker} -> {exit_ticker} (no overlap date <= {exit_date.isoformat()})"
            ),
        )

    return (
        "resolved",
        "cross_ticker_unbridged",
        1.0,
        None,
        f"Unbridged cross-ticker marks across {entry_ticker} -> {exit_ticker}",
    )


__all__ = [
    "compute_cross_ticker_bridge",
    "extract_bars_map",
    "index_ticker_bars",
    "load_canonical_bars_for_tickers",
]
