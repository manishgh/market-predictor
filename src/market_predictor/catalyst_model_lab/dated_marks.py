"""Compatibility facade re-exporting rename-safe mark resolvers from ``universe.dated_marks``."""

from __future__ import annotations

from market_predictor.universe.dated_marks import (
    DEFAULT_ADJUSTED_BARS_ROOT,
    DEFAULT_SEC_IDENTITY_PATH,
    MARKET_TIMEZONE,
    DatedTickerResolution,
    HoldingMarkResolution,
    HoldingSeriesResolution,
    IdentityResolutionStatus,
    MarkResolutionStatus,
    PriceBasis,
    load_canonical_bars_for_tickers,
    load_identity_spans,
    resolve_dated_ticker,
    resolve_entry_exit_marks,
    resolve_holding_mark_series,
)

__all__ = [
    "DEFAULT_ADJUSTED_BARS_ROOT",
    "DEFAULT_SEC_IDENTITY_PATH",
    "DatedTickerResolution",
    "HoldingMarkResolution",
    "HoldingSeriesResolution",
    "IdentityResolutionStatus",
    "MARKET_TIMEZONE",
    "MarkResolutionStatus",
    "PriceBasis",
    "load_canonical_bars_for_tickers",
    "load_identity_spans",
    "resolve_dated_ticker",
    "resolve_entry_exit_marks",
    "resolve_holding_mark_series",
]
