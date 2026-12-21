"""Causal live-shadow catalyst decay & absorption enrichment from OHLCV bars and industry peers."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from datetime import date, datetime
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.catalysts.issuer_events.catalyst_decay import (
    compute_catalyst_decay_summary,
)
from market_predictor.cohorts.shadow.live_market_metrics import LiveNewsSummary
from market_predictor.core.calendar import parse_optional_utc_timestamp


def _is_available_by_cutoff(raw: object, cutoff: datetime) -> bool:
    if not isinstance(raw, (str, datetime)) or bool(pd.isna(raw)):
        return False
    parsed = parse_optional_utc_timestamp(raw)
    return parsed is not None and parsed <= cutoff


def available_daily_bars(bars: pd.DataFrame, cutoff_utc: datetime) -> pd.DataFrame:
    """Apply one strict clock to both nightly inputs and standalone decay replays."""
    cutoff = parse_optional_utc_timestamp(cutoff_utc)
    if cutoff is None or "available_at_utc" not in bars.columns:
        return bars.iloc[:0]
    stamps = bars["available_at_utc"]
    if isinstance(stamps.dtype, pd.DatetimeTZDtype):
        return bars.loc[stamps.notna() & (stamps <= cutoff)]
    # Parsing a mixed ISO column with utc=True would silently localize naive rows.
    mask = np.fromiter((_is_available_by_cutoff(raw, cutoff) for raw in stamps), dtype=bool, count=len(stamps))
    return bars.loc[mask]


def _extract_causal_bars_and_atr(
    bars_df: pd.DataFrame | None,
    *,
    decision_date: date,
    cutoff_utc: datetime,
) -> tuple[dict[str, dict[date, float]], dict[str, dict[date, float]]]:
    """Extract strictly causal ``(closes_by_ticker, atr_14_pct_by_ticker)`` with ``date <= decision_date``."""
    if bars_df is None or bars_df.empty:
        return {}, {}
    sym_col = "symbol" if "symbol" in bars_df.columns else ("ticker" if "ticker" in bars_df.columns else None)
    day_col = "date" if "date" in bars_df.columns else ("session_date" if "session_date" in bars_df.columns else None)
    if sym_col is None or day_col is None or "close" not in bars_df.columns:
        return {}, {}

    df = available_daily_bars(bars_df, cutoff_utc).copy()
    if df.empty:
        return {}, {}
    df["_sym"] = df[sym_col].astype(str).str.strip().str.upper()
    df["_date"] = pd.to_datetime(df[day_col], errors="coerce").dt.date
    mask = df["_sym"].ne("") & df["_date"].notna() & (df["_date"] <= decision_date)
    df = df.loc[mask].copy()
    if df.empty:
        return {}, {}

    for col in ("high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    df = df.sort_values(["_sym", "_date"], kind="mergesort").drop_duplicates(["_sym", "_date"], keep="last")

    closes_by_tk: dict[str, dict[date, float]] = {}
    atr_by_tk: dict[str, dict[date, float]] = {}
    for sym, grp in df.groupby("_sym", sort=False):
        dates_list = grp["_date"].tolist()
        closes = grp["close"].to_numpy(dtype=np.float64)
        highs = grp["high"].to_numpy(dtype=np.float64)
        lows = grp["low"].to_numpy(dtype=np.float64)

        tk_closes: dict[date, float] = {}
        for d, c in zip(dates_list, closes.tolist(), strict=True):
            if math.isfinite(c) and c > 0.0:
                tk_closes[d] = float(c)
        if not tk_closes:
            continue
        closes_by_tk[str(sym)] = tk_closes

        tk_atr: dict[date, float] = {}
        n = len(closes)
        if n >= 15:
            for i in range(14, n):
                c_ref = closes[i]
                if not math.isfinite(c_ref) or c_ref <= 0.0:
                    continue
                prev_c = closes[i - 14 : i]
                h14 = highs[i - 13 : i + 1]
                l14 = lows[i - 13 : i + 1]
                if np.all(np.isfinite(prev_c)) and np.all(np.isfinite(h14)) and np.all(np.isfinite(l14)):
                    tr = np.maximum(h14 - l14, np.maximum(np.abs(h14 - prev_c), np.abs(l14 - prev_c)))
                    val = float(np.mean(tr) / c_ref)
                    if math.isfinite(val) and val > 0.0:
                        tk_atr[dates_list[i]] = val
        if tk_atr:
            atr_by_tk[str(sym)] = tk_atr
    return closes_by_tk, atr_by_tk


def enrich_news_summaries_with_decay(
    news_by_ticker: Mapping[str, LiveNewsSummary],
    *,
    bars_df: pd.DataFrame | None,
    industries: Mapping[str, str],
    decision_date: date,
    cutoff_utc: datetime,
    intraday_reactions: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> dict[str, LiveNewsSummary]:
    """Attach causal event-type decay and post-event price absorption to each ticker's ``LiveNewsSummary``."""
    if not news_by_ticker:
        return {}
    closes_by_tk, atr_by_tk = _extract_causal_bars_and_atr(
        bars_df,
        decision_date=decision_date,
        cutoff_utc=cutoff_utc,
    )
    spy_closes = closes_by_tk.get("SPY")

    groups: dict[str, set[str]] = defaultdict(set)
    for tk, ind in industries.items():
        if ind:
            groups[ind].add(tk)

    enriched: dict[str, LiveNewsSummary] = {}
    for tk, summary in news_by_ticker.items():
        events = summary.events
        if events is None:
            enriched[tk] = summary
            continue
        industry = industries.get(tk)
        peers = (groups[industry] - {tk}) if industry else set()

        def _peer_return(anchor_d: date, end_d: date, _peers: set[str] = peers) -> float | None:
            if len(_peers) < 3:
                return None
            moves: list[float] = []
            for peer in _peers:
                p_map = closes_by_tk.get(peer)
                if p_map and anchor_d in p_map and end_d in p_map:
                    p0, p1 = p_map[anchor_d], p_map[end_d]
                    if p0 > 0.0 and p1 > 0.0:
                        moves.append(p1 / p0 - 1.0)
            if len(moves) >= 3 and len(moves) * 2 >= len(_peers):
                return float(median(moves))
            return None

        decay = compute_catalyst_decay_summary(
            events.event_records,
            decision_date=decision_date,
            cutoff_utc=cutoff_utc,
            stock_closes=closes_by_tk.get(tk),
            benchmark_closes=spy_closes,
            peer_return_fn=_peer_return if peers else None,
            atr_by_date=atr_by_tk.get(tk),
            intraday_reaction_by_category=(intraday_reactions or {}).get(tk),
        )
        hard_neg = bool(decay.hard_negative_catalyst_active or summary.guidance_cut_or_miss)
        enriched[tk] = replace(
            summary,
            decay_summary=decay,
            hard_negative_news_flag=hard_neg,
            soft_negative_news_weight=decay.soft_negative_weight,
            net_decayed_catalyst_score=decay.net_decayed_catalyst_score,
        )
    return enriched


__all__ = ["available_daily_bars", "enrich_news_summaries_with_decay"]
