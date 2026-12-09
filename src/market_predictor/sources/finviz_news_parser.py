"""Canonical Finviz auth-token redaction and Finviz Elite news CSV parsing."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from datetime import UTC, datetime
from typing import Any, Final
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from market_predictor.core.errors import SealedPeriodError

FINVIZ_ELITE_NEWS_URL: Final[str] = "https://elite.finviz.com/news_export.ashx"
MARKET_TIMEZONE: Final[str] = "America/New_York"
FINVIZ_SEALED_END_UTC: Final[datetime] = datetime(2026, 7, 8, 23, 59, 59, tzinfo=UTC)


def redact_url_query(url: str) -> str:
    """Replace the entire query string of ``url`` with ``<REDACTED>``."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "<REDACTED>", parts.fragment))


def redact_finviz_auth(value: object, token: str | None = None) -> str:
    """Scrub ``auth=`` query tokens and explicit secret strings from transport errors or URLs."""
    text = re.sub(r"(?i)(auth=)[^&\s\"']+", r"\1<REDACTED>", str(value))
    if token:
        text = text.replace(token, "<REDACTED>")
    return text


def parse_finviz_elite_news_csv(
    csv_text: str,
    *,
    ticker: str,
    security_id: str | None = None,
    window_start_utc: datetime,
    cutoff_utc: datetime,
    unseal_final_test_period: bool = False,
) -> list[dict[str, Any]]:
    """Parse Finviz Elite ``news_export.ashx`` (``v=3``) CSV rows strictly inside ``[window_start_utc, cutoff_utc]``."""
    if not unseal_final_test_period and window_start_utc <= FINVIZ_SEALED_END_UTC:
        raise SealedPeriodError("Finviz Elite live window cannot overlap sealed period <= 2026-07-08")

    eastern = ZoneInfo(MARKET_TIMEZONE)
    symbol = ticker.upper().strip()
    resolved_sid = security_id or f"ticker:{symbol}"
    reader = csv.DictReader(io.StringIO(csv_text))
    items: list[dict[str, Any]] = []
    for row in reader:
        title = str(row.get("Title") or "").strip()
        dt_raw = str(row.get("Date") or "").strip()
        if not title or not dt_raw:
            continue
        parsed_ny: datetime | None = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                parsed_ny = datetime.strptime(dt_raw, fmt).replace(tzinfo=eastern)
                break
            except ValueError:
                continue
        if parsed_ny is None:
            continue
        pub_utc = parsed_ny.astimezone(UTC)
        if not unseal_final_test_period and pub_utc <= FINVIZ_SEALED_END_UTC:
            continue
        if pub_utc < window_start_utc or pub_utc > cutoff_utc:
            continue
        url = str(row.get("Url") or "").strip()
        category = str(row.get("Category") or "").strip()
        provider = str(row.get("Source") or "").strip()
        ev_hash = hashlib.sha256(f"finviz|{symbol}|{pub_utc.isoformat()}|{title}|{url}".encode()).hexdigest()[:20]
        items.append(
            {
                "event_id": f"finviz:{ev_hash}",
                "security_id": resolved_sid,
                "ticker": symbol,
                "source_family": "finviz",
                "provider_source": provider,
                "provider_category": category,
                "sec_form": "",
                "structured_catalyst": "",
                "feature_available_at_utc": pub_utc.isoformat(),
                "title": title,
                "url": url,
            }
        )
    return items


__all__ = [
    "FINVIZ_ELITE_NEWS_URL",
    "FINVIZ_SEALED_END_UTC",
    "MARKET_TIMEZONE",
    "parse_finviz_elite_news_csv",
    "redact_finviz_auth",
    "redact_url_query",
]
