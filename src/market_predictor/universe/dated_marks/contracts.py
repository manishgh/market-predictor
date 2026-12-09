"""Contracts, constants, and fail-closed result builders for rename-safe daily mark resolution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import pandas as pd

MARKET_TIMEZONE: Final[ZoneInfo] = ZoneInfo("America/New_York")
DEFAULT_SEC_IDENTITY_PATH: Final[Path] = Path(
    "data/canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
)
DEFAULT_ADJUSTED_BARS_ROOT: Final[Path] = Path("data/raw/swing_initial_fit_adjusted_canonical")

IdentityResolutionStatus = Literal[
    "resolved",
    "missing_identity_span",
    "ambiguous_identity_span",
    "invalid_security_id",
]

MarkResolutionStatus = Literal[
    "resolved",
    "invalid_date_order",
    "missing_entry_identity_span",
    "ambiguous_entry_identity_span",
    "missing_exit_identity_span",
    "ambiguous_exit_identity_span",
    "missing_identity_span",
    "ambiguous_identity_span",
    "invalid_security_id",
    "missing_entry_bar",
    "missing_exit_bar",
    "missing_bar",
    "invalid_entry_price",
    "invalid_exit_price",
    "invalid_price",
    "conflicting_bars",
    "unbridgeable_adjustment_basis",
    "unverified_overlap_volume_mismatch",
]

PriceBasis = Literal[
    "same_ticker_series",
    "cross_ticker_raw_unadjusted",
    "rebased_via_continuous_exit_adjusted_series",
    "rebased_via_overlap_link_date",
    "cross_ticker_unbridged",
    "unresolved",
]

ADJUSTED_MODES: Final[frozenset[str]] = frozenset({"all", "split", "dividend"})
RAW_MODES: Final[frozenset[str]] = frozenset({"raw", "none", "unadjusted"})


@dataclass(frozen=True, slots=True)
class DatedTickerResolution:
    """Point-in-time ticker resolution for one security identifier on one trading session date."""

    status: IdentityResolutionStatus
    security_id_query: str
    session_date: date
    ticker: str | None
    matched_security_id: str | None
    sec_cik: str | None
    candidate_tickers: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class HoldingMarkResolution:
    """Resolved entry and exit daily close marks and gross return across a holding window."""

    status: MarkResolutionStatus
    security_id_query: str
    entry_date: date
    exit_date: date
    entry_ticker: str | None
    exit_ticker: str | None
    renamed_during_holding: bool
    entry_close: float | None
    exit_close: float | None
    entry_close_observed: float | None
    adjustment_bridge_factor: float | None
    bridge_link_date: date | None
    gross_return: float | None
    price_basis: PriceBasis
    detail: str


@dataclass(frozen=True, slots=True)
class HoldingSeriesResolution:
    """Resolved daily close mark path across all sessions in a holding window."""

    status: MarkResolutionStatus
    security_id_query: str
    dates: tuple[date, ...]
    tickers: tuple[str, ...]
    closes: tuple[float, ...]
    gross_return: float | None
    price_basis: PriceBasis
    adjustment_bridge_factor: float | None
    bridge_link_date: date | None
    detail: str


@dataclass(frozen=True, slots=True)
class BarPoint:
    """Normalized daily close mark with optional volume and adjustment metadata."""

    close: float
    volume: float | None
    adjustment: str | None


def coerce_session_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = value.strip()
    if len(text) >= 10:
        return date.fromisoformat(text[:10])
    raise ValueError(f"Invalid session_date: {value!r}")


def session_close_utc(session_date: date) -> pd.Timestamp:
    """Return ``16:00 America/New_York`` on ``session_date`` converted to timezone-aware UTC."""
    ny_close = datetime.combine(session_date, time(16, 0), tzinfo=MARKET_TIMEZONE)
    return pd.Timestamp(ny_close.astimezone(UTC))


def unresolved_holding_mark(
    *,
    status: MarkResolutionStatus,
    security_id_query: str,
    entry_date: date,
    exit_date: date,
    detail: str,
    entry_ticker: str | None = None,
    exit_ticker: str | None = None,
    renamed_during_holding: bool = False,
    exit_close: float | None = None,
    entry_close_observed: float | None = None,
    bridge_link_date: date | None = None,
) -> HoldingMarkResolution:
    return HoldingMarkResolution(
        status=status,
        security_id_query=security_id_query,
        entry_date=entry_date,
        exit_date=exit_date,
        entry_ticker=entry_ticker,
        exit_ticker=exit_ticker,
        renamed_during_holding=renamed_during_holding,
        entry_close=None,
        exit_close=exit_close,
        entry_close_observed=entry_close_observed,
        adjustment_bridge_factor=None,
        bridge_link_date=bridge_link_date,
        gross_return=None,
        price_basis="unresolved",
        detail=detail,
    )


def unresolved_holding_series(
    *,
    status: MarkResolutionStatus,
    security_id_query: str,
    dates: tuple[date, ...],
    detail: str,
    tickers: tuple[str, ...] = (),
    bridge_link_date: date | None = None,
) -> HoldingSeriesResolution:
    return HoldingSeriesResolution(
        status=status,
        security_id_query=security_id_query,
        dates=dates,
        tickers=tickers,
        closes=(),
        gross_return=None,
        price_basis="unresolved",
        adjustment_bridge_factor=None,
        bridge_link_date=bridge_link_date,
        detail=detail,
    )


__all__ = [
    "ADJUSTED_MODES",
    "BarPoint",
    "DEFAULT_ADJUSTED_BARS_ROOT",
    "DEFAULT_SEC_IDENTITY_PATH",
    "DatedTickerResolution",
    "HoldingMarkResolution",
    "HoldingSeriesResolution",
    "IdentityResolutionStatus",
    "MARKET_TIMEZONE",
    "MarkResolutionStatus",
    "PriceBasis",
    "RAW_MODES",
    "coerce_session_date",
    "session_close_utc",
    "unresolved_holding_mark",
    "unresolved_holding_series",
]
