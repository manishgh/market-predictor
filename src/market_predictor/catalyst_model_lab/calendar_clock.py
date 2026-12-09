"""Authoritative XNYS exchange calendar and UTC clock helpers.

Delegates to :mod:`market_predictor.core.calendar` so ``catalyst_model_lab`` and
all scheduled pre-close tasks share one canonical XNYS trading calendar.
"""

from __future__ import annotations

from market_predictor.core.calendar import (
    DEFAULT_SETTLEMENT_DELAY_MINUTES,
    MARKET_TIMEZONE,
    XNYS_CALENDAR_NAME,
    OvernightEventWindow,
    XnysSessionClock,
    ensure_utc,
    get_xnys_calendar,
    is_xnys_session,
    latest_settled_xnys_session,
    map_release_timestamp_to_entry_session,
    parse_utc_timestamp,
    resolve_overnight_window,
    resolve_xnys_session_clock,
)

__all__ = [
    "DEFAULT_SETTLEMENT_DELAY_MINUTES",
    "MARKET_TIMEZONE",
    "XNYS_CALENDAR_NAME",
    "OvernightEventWindow",
    "XnysSessionClock",
    "ensure_utc",
    "get_xnys_calendar",
    "is_xnys_session",
    "latest_settled_xnys_session",
    "map_release_timestamp_to_entry_session",
    "parse_utc_timestamp",
    "resolve_overnight_window",
    "resolve_xnys_session_clock",
]
