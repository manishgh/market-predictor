"""Authoritative XNYS trading calendar, session clocks, overnight event windows, and UTC parsing.

Handles regular sessions, weekends, exchange holidays, and early closes
(e.g., 13:00 New York on the day after Thanksgiving, July 3, Christmas Eve).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any, Final

import exchange_calendars as xcals
import pandas as pd

from market_predictor.core.errors import DataReadinessError
from market_predictor.core.time import utc_datetime

XNYS_CALENDAR_NAME: Final = "XNYS"
MARKET_TIMEZONE: Final = "America/New_York"
DEFAULT_SETTLEMENT_DELAY_MINUTES: Final = 20


@lru_cache(maxsize=1)
def get_xnys_calendar() -> Any:
    """Return the cached XNYS exchange calendar."""
    return xcals.get_calendar(XNYS_CALENDAR_NAME)


def ensure_utc(ts: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and convert it to UTC."""
    return utc_datetime(ts)


def parse_utc_timestamp(raw: str | datetime | None) -> datetime | None:
    """Parse an ISO-8601 timezone-aware string or datetime into UTC; raise on invalid/naive inputs."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return ensure_utc(raw)
    text = raw.strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    return ensure_utc(parsed)


def parse_optional_utc_timestamp(raw: object) -> datetime | None:
    """Parse an ISO-8601 timestamp string or aware datetime into UTC, returning None when invalid or naive."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            return None
        return raw.astimezone(UTC)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class XnysSessionClock:
    """Exact XNYS UTC timestamps governing decision cutoff, settlement, and next tradable open."""

    as_of_date: date
    session_open_utc: datetime
    session_close_utc: datetime
    source_cutoff_utc: datetime
    settlement_ready_utc: datetime
    next_tradable_session: date
    next_tradable_open_utc: datetime
    is_early_close: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "calendar": XNYS_CALENDAR_NAME,
            "as_of_date": self.as_of_date.isoformat(),
            "session_open_utc": self.session_open_utc.isoformat(),
            "session_close_utc": self.session_close_utc.isoformat(),
            "source_cutoff_utc": self.source_cutoff_utc.isoformat(),
            "settlement_ready_utc": self.settlement_ready_utc.isoformat(),
            "next_tradable_session": self.next_tradable_session.isoformat(),
            "next_tradable_open_utc": self.next_tradable_open_utc.isoformat(),
            "is_early_close": self.is_early_close,
        }


@lru_cache(maxsize=4096)
def is_xnys_session(day: date) -> bool:
    """Return True if ``day`` is a valid XNYS trading session."""
    cal = get_xnys_calendar()
    return bool(cal.is_session(pd.Timestamp(day)))


def resolve_xnys_session_clock(
    as_of_date: date,
    *,
    settlement_delay_minutes: int = DEFAULT_SETTLEMENT_DELAY_MINUTES,
) -> XnysSessionClock:
    """Compute exact XNYS close, source cutoff, settlement time, and next tradable session open."""
    cal = get_xnys_calendar()
    sess_ts = pd.Timestamp(as_of_date)
    if not bool(cal.is_session(sess_ts)):
        raise DataReadinessError(
            f"date {as_of_date.isoformat()} is not a valid {XNYS_CALENDAR_NAME} trading session"
        )
    s_open = pd.Timestamp(cal.session_open(sess_ts)).tz_convert("UTC").to_pydatetime()
    s_close = pd.Timestamp(cal.session_close(sess_ts)).tz_convert("UTC").to_pydatetime()
    next_sess_ts = cal.next_session(sess_ts)
    next_day = pd.Timestamp(next_sess_ts).date()
    next_open = pd.Timestamp(cal.session_open(next_sess_ts)).tz_convert("UTC").to_pydatetime()
    settlement = s_close + timedelta(minutes=int(settlement_delay_minutes))
    if not (s_close < settlement < next_open):
        raise DataReadinessError(
            f"settlement delay {settlement_delay_minutes}m violates post-close/pre-open interval for {as_of_date.isoformat()}"
        )
    early_close = (s_close - s_open) < timedelta(hours=6)
    return XnysSessionClock(
        as_of_date=as_of_date,
        session_open_utc=s_open,
        session_close_utc=s_close,
        source_cutoff_utc=s_close,
        settlement_ready_utc=settlement,
        next_tradable_session=next_day,
        next_tradable_open_utc=next_open,
        is_early_close=early_close,
    )


def latest_settled_xnys_session(
    now_utc: datetime,
    *,
    settlement_delay_minutes: int = DEFAULT_SETTLEMENT_DELAY_MINUTES,
) -> XnysSessionClock:
    """Return the latest XNYS session whose post-close settlement cutoff has passed."""
    ts_utc = now_utc.astimezone(UTC) if now_utc.tzinfo is not None else now_utc.replace(tzinfo=UTC)
    cal = get_xnys_calendar()
    end_day = pd.Timestamp(ts_utc.date())
    start_day = end_day - pd.Timedelta(days=14)
    sessions = cal.sessions_in_range(start_day, end_day)
    settled: list[XnysSessionClock] = []
    for sess_ts in sessions:
        clk = resolve_xnys_session_clock(
            pd.Timestamp(sess_ts).date(),
            settlement_delay_minutes=settlement_delay_minutes,
        )
        if clk.settlement_ready_utc <= ts_utc:
            settled.append(clk)
    if not settled:
        raise DataReadinessError(
            f"no settled {XNYS_CALENDAR_NAME} trading session found on or before {ts_utc.isoformat()}"
        )
    return settled[-1]


__all__ = [
    "DEFAULT_SETTLEMENT_DELAY_MINUTES", "MARKET_TIMEZONE", "XNYS_CALENDAR_NAME", "XnysSessionClock", "ensure_utc",
    "get_xnys_calendar", "is_xnys_session", "latest_settled_xnys_session", "parse_optional_utc_timestamp",
    "parse_utc_timestamp", "resolve_xnys_session_clock",
]
