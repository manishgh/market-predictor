"""Authoritative XNYS exchange calendar and UTC clock helpers.

Handles regular sessions, weekends, exchange holidays, and early closes
(e.g., 13:00 New York on the day after Thanksgiving, July 3, Christmas Eve).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any, Final

import exchange_calendars as xcals
import pandas as pd

from market_predictor.core.time import utc_datetime

XNYS_CALENDAR_NAME: Final = "XNYS"
MARKET_TIMEZONE: Final = "America/New_York"


@lru_cache(maxsize=1)
def get_xnys_calendar() -> Any:
    """Return the cached XNYS exchange calendar."""
    return xcals.get_calendar(XNYS_CALENDAR_NAME)


def ensure_utc(ts: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and convert it to UTC via Market Predictor core."""
    return utc_datetime(ts)


def parse_utc_timestamp(raw: str | datetime | None) -> datetime | None:
    """Parse an ISO-8601 timezone-aware string or datetime into UTC."""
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
    """Return True if `day` is a valid XNYS trading session."""
    cal = get_xnys_calendar()
    return bool(cal.is_session(pd.Timestamp(day)))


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
        raise ValueError(f"entry_session_date {entry_session_date.isoformat()} is not a valid {XNYS_CALENDAR_NAME} session")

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

    Returns `(entry_session_date, classification)` where classification is one of:
    - `"overnight_after_close"`: release >= prior_close_utc and < next_open_utc (includes weekends/holidays)
    - `"intraday_regular_session"`: release >= session_open_utc and < session_close_utc
    - `"outside_calendar_range"`: timestamp outside XNYS calendar bounds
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
