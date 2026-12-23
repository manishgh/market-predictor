"""Strict SEC Form 4 XML parser extracting verified open-market non-derivative purchases."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, cast

import pandas as pd


def parse_iso_date(value: Any) -> date | None:
    """Strictly parse a ``YYYY-MM-DD`` date string or ``date`` (rejecting ``datetime``)."""
    if isinstance(value, datetime):
        return None
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) != 10:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def parse_utc_datetime(value: Any, *, field_name: str, required: bool = True) -> datetime | None:
    """Parse a timezone-aware datetime or ISO-8601 string and convert to UTC."""
    if value is None:
        if required:
            raise ValueError(f"{field_name} must be a timezone-aware UTC datetime, got None")
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            if required:
                raise ValueError(f"{field_name} must be a valid timestamp, got NaT")
            return None
        if value.tzinfo is None:
            raise ValueError(f"{field_name} must be timezone-aware, got naive Timestamp")
        return cast(datetime, value.tz_convert("UTC").to_pydatetime())
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field_name} must be timezone-aware, got naive datetime")
        return value.astimezone(UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if required:
                raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp")
            return None
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            if required:
                raise ValueError(f"{field_name} is not a valid ISO-8601 timestamp: {value!r}") from exc
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{field_name} must include a timezone offset or 'Z': {value!r}")
        return parsed.astimezone(UTC)
    raise ValueError(f"{field_name} must be a timezone-aware datetime or ISO-8601 string, got {type(value).__name__}")


__all__ = ["parse_iso_date", "parse_utc_datetime"]
