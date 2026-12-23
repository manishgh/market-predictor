"""Tonight's daily bars as the session x stock matrices that the historical code works on."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.cohorts.training.contracts import FloatArray
from market_predictor.cohorts.training.wider_bars_stream import TOP_LIQUID_COUNT, compute_pit_liquidity_eligibility
from market_predictor.core.errors import DataReadinessError
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.sectors import UNKNOWN_SECTOR


def _pivot(bars: pd.DataFrame, column: str, days: pd.Index, tickers: list[str]) -> np.ndarray[Any, np.dtype[np.float32]]:
    table = bars.pivot(index="_day", columns="_ticker", values=column).reindex(index=days, columns=tickers)
    return np.asarray(table.to_numpy(dtype=np.float32))


def panel_from_bars(
    bars: pd.DataFrame, *, decision_date: date, security_id_of: Mapping[str, str], most_traded: int = TOP_LIQUID_COUNT,
) -> tuple[ResearchPanel, FloatArray, tuple[str, ...]]:
    """Panel up to ``decision_date``, unadjusted closes, and the ticker of each column. Sectors are still unknown."""
    symbol = "symbol" if "symbol" in bars.columns else "ticker"
    day = "date" if "date" in bars.columns else "session_date"
    frame = bars.assign(
        _ticker=bars[symbol].astype(str).str.strip().str.upper(), _day=pd.to_datetime(bars[day]).dt.date
    )
    frame = frame.loc[frame["_day"] <= decision_date].drop_duplicates(["_ticker", "_day"], keep="last")
    spy = frame.loc[frame["_ticker"] == "SPY"].sort_values("_day").set_index("_day")
    if spy.empty or spy.index[-1] != decision_date:
        raise DataReadinessError(f"SPY has no completed bar for {decision_date}")
    days = spy.index
    tickers = sorted(t for t in frame["_ticker"].unique() if t in security_id_of)
    if not tickers:
        raise DataReadinessError("no stock with bars is known to the SEC store")
    first = {security_id_of[t]: t for t in reversed(tickers)}  # two share classes: keep the first symbol
    tickers = sorted(first.values())
    frame = frame.loc[frame["_ticker"].isin(tickers)]
    prices = {name: _pivot(frame, name, days, tickers) for name in ("open", "high", "low", "close", "volume")}
    raw = "unadjusted_close" if "unadjusted_close" in frame.columns else "close"
    unadjusted = _pivot(frame, raw, days, tickers).astype(np.float64)
    sessions = np.asarray([np.datetime64(d, "D") for d in days])
    shape = prices["close"].shape
    eligible = compute_pit_liquidity_eligibility(
        prices["close"], prices["volume"], unadjusted, np.ones(shape, dtype=bool), sessions,
        decision_start=days[0], top_n=most_traded,
    )
    spy_open, spy_close = (spy[name].to_numpy(dtype=np.float32) for name in ("open", "close"))
    panel = ResearchPanel(
        sessions=sessions, security_ids=tuple(security_id_of[t] for t in tickers), eligible=eligible,
        sector=np.full(shape, -1, dtype=np.int16), sector_names=(UNKNOWN_SECTOR,), spy_open=spy_open, spy_close=spy_close,
        qqq_open=np.full_like(spy_open, np.nan), qqq_close=np.full_like(spy_close, np.nan),
        development_end=decision_date, open=prices["open"], high=prices["high"], low=prices["low"],
        close=prices["close"], volume=prices["volume"],
    )
    return panel, unadjusted, tuple(tickers)


__all__ = ["panel_from_bars"]
