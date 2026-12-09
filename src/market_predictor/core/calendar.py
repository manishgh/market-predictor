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


@dataclass(frozen=True, slots=True)
class OvernightEventWindow:
    """Exact UTC bounds of an overnight earnings window for an XNYS entry session."""

    entry_session_date: date
    prior_session_date: date
    prior_session_open_utc: datetime
    prior_session_close_utc: datetime
    prior_session_is_early_close: bool
    predetermined_close_anchor_utc: datetime
    option_window_start_utc: datetime
    option_window_end_utc: datetime
    entry_session_open_utc: datetime
    entry_session_close_utc: datetime
    decision_cutoff_utc: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "calendar": XNYS_CALENDAR_NAME,
            "entry_session_date": self.entry_session_date.isoformat(),
            "prior_session_date": self.prior_session_date.isoformat(),
            "prior_session_open_utc": self.prior_session_open_utc.isoformat(),
            "prior_session_close_utc": self.prior_session_close_utc.isoformat(),
            "prior_session_is_early_close": self.prior_session_is_early_close,
            "predetermined_close_anchor_utc": self.predetermined_close_anchor_utc.isoformat(),
            "option_window_start_utc": self.option_window_start_utc.isoformat(),
            "option_window_end_utc": self.option_window_end_utc.isoformat(),
            "entry_session_open_utc": self.entry_session_open_utc.isoformat(),
            "entry_session_close_utc": self.entry_session_close_utc.isoformat(),
            "decision_cutoff_utc": self.decision_cutoff_utc.isoformat(),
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


@lru_cache(maxsize=4096)
def resolve_overnight_window(
    entry_session_date: date,
    *,
    option_window_minutes: int = 5,
    decision_cutoff_offset_minutes: int = 5,
    closing_anchor_offset_seconds: float = 0.0,
) -> OvernightEventWindow:
    """Resolve prior XNYS close, predetermined close anchor, 5m option window, entry open, and cutoff."""
    if option_window_minutes <= 0:
        raise ValueError("option_window_minutes must be positive")
    if decision_cutoff_offset_minutes < 0:
        raise ValueError("decision_cutoff_offset_minutes must be non-negative")
    if closing_anchor_offset_seconds < 0.0 or closing_anchor_offset_seconds > option_window_minutes * 60.0:
        raise ValueError("closing_anchor_offset_seconds must be within [0, option_window_minutes * 60]")

    cal = get_xnys_calendar()
    entry_ts = pd.Timestamp(entry_session_date)
    if not bool(cal.is_session(entry_ts)):
        raise ValueError(
            f"entry_session_date {entry_session_date.isoformat()} is not a valid {XNYS_CALENDAR_NAME} session"
        )

    prior_ts = cal.previous_session(entry_ts)
    prior_day = pd.Timestamp(prior_ts).date()

    prior_open_utc = pd.Timestamp(cal.session_open(prior_ts)).tz_convert("UTC").to_pydatetime()
    prior_close_utc = pd.Timestamp(cal.session_close(prior_ts)).tz_convert("UTC").to_pydatetime()
    entry_open_utc = pd.Timestamp(cal.session_open(entry_ts)).tz_convert("UTC").to_pydatetime()
    entry_close_utc = pd.Timestamp(cal.session_close(entry_ts)).tz_convert("UTC").to_pydatetime()

    prior_is_early = (prior_close_utc - prior_open_utc) < timedelta(hours=6)
    option_win_start = prior_close_utc - timedelta(minutes=option_window_minutes)
    predetermined_anchor = prior_close_utc - timedelta(seconds=closing_anchor_offset_seconds)
    decision_cutoff = entry_open_utc + timedelta(minutes=decision_cutoff_offset_minutes)

    return OvernightEventWindow(
        entry_session_date=entry_session_date,
        prior_session_date=prior_day,
        prior_session_open_utc=prior_open_utc,
        prior_session_close_utc=prior_close_utc,
        prior_session_is_early_close=prior_is_early,
        predetermined_close_anchor_utc=predetermined_anchor,
        option_window_start_utc=option_win_start,
        option_window_end_utc=prior_close_utc,
        entry_session_open_utc=entry_open_utc,
        entry_session_close_utc=entry_close_utc,
        decision_cutoff_utc=decision_cutoff,
    )


@lru_cache(maxsize=4096)
def _session_open_close_next(ny_day: date) -> tuple[bool, datetime | None, datetime | None, date | None]:
    cal = get_xnys_calendar()
    ny_pd = pd.Timestamp(ny_day)
    if ny_pd < cal.first_session or ny_pd > cal.last_session:
        return False, None, None, None
    if bool(cal.is_session(ny_pd)):
        s_open = pd.Timestamp(cal.session_open(ny_pd)).tz_convert("UTC").to_pydatetime()
        s_close = pd.Timestamp(cal.session_close(ny_pd)).tz_convert("UTC").to_pydatetime()
        next_sess = pd.Timestamp(cal.next_session(ny_pd)).date()
        return True, s_open, s_close, next_sess
    next_sess = pd.Timestamp(cal.date_to_session(ny_pd, direction="next")).date()
    return False, None, None, next_sess


def map_release_timestamp_to_entry_session(release_utc: datetime) -> tuple[date | None, str]:
    """Map an exchange/UTC release timestamp to its candidate XNYS overnight entry session.

    Returns ``(entry_session_date, classification)`` where classification is one of:
    - ``"overnight_before_open"``: trading day before regular session open
    - ``"overnight_after_close"``: trading day at or after regular session close
    - ``"overnight_non_trading_day"``: weekend or exchange holiday
    - ``"intraday_regular_session"``: release >= session_open_utc and < session_close_utc
    - ``"outside_calendar_range"``: timestamp outside XNYS calendar bounds
    """
    ts_utc = ensure_utc(release_utc)
    ny_day = pd.Timestamp(ts_utc).tz_convert(MARKET_TIMEZONE).date()
    is_sess, s_open, s_close, next_sess = _session_open_close_next(ny_day)
    if next_sess is None:
        return None, "outside_calendar_range"

    if is_sess:
        assert s_open is not None and s_close is not None
        if ts_utc < s_open:
            return ny_day, "overnight_before_open"
        if s_open <= ts_utc < s_close:
            return None, "intraday_regular_session"
        return next_sess, "overnight_after_close"

    return next_sess, "overnight_non_trading_day"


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
    "parse_optional_utc_timestamp",
    "parse_utc_timestamp",
    "resolve_overnight_window",
    "resolve_xnys_session_clock",
]
