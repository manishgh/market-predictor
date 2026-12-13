"""Canonical Alpaca trailing 5-day news fetcher for nightly live shadow scoring.

Lives under ``collection/free_feeds`` (permitted to import ``sources``) so ``cohorts/``
remains strictly isolated from broker/vendor HTTP clients and settings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from market_predictor.core.calendar import parse_optional_utc_timestamp, resolve_xnys_session_clock
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured

NewsFetchSource = Literal[
    "alpaca_news",
    "alpaca_credentials_missing",
    "alpaca_news_failed",
    "alpaca_news_empty",
]


@dataclass(frozen=True, slots=True)
class AlpacaNewsItem:
    """Normalized causal Alpaca news article record free of downstream catalyst-layer imports."""

    event_id: str
    ticker: str
    headline: str
    summary: str
    available_at_utc: datetime
    source: str
    relation_channel: str = "direct_issuer"


@dataclass(frozen=True, slots=True)
class AlpacaNewsFetchResult:
    """Fetched trailing causal news articles plus explicit coverage and failure audit metadata."""

    articles: tuple[AlpacaNewsItem, ...]
    news_source: NewsFetchSource
    batches_attempted: int
    batches_failed: int
    symbols_requested: int
    articles_returned: int

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "news_source": self.news_source,
            "batches_attempted": self.batches_attempted,
            "batches_failed": self.batches_failed,
            "symbols_requested": self.symbols_requested,
            "articles_returned": self.articles_returned,
        }


def _conservative_available_utc(item: dict[str, Any]) -> datetime | None:
    created = parse_optional_utc_timestamp(item.get("created_at"))
    updated = parse_optional_utc_timestamp(item.get("updated_at"))
    if created is not None and updated is not None:
        return max(created, updated)
    return created or updated


def fetch_alpaca_trailing_news(
    symbols: Sequence[str],
    *,
    decision_date: date,
    lookback_calendar_days: int = 5,
    batch_size: int = 50,
    max_pages_per_batch: int = 15,
    alpaca_source: AlpacaSource | None = None,
) -> AlpacaNewsFetchResult:
    """Fetch trailing 5-day Alpaca news strictly with ``available_at_utc <= session_close_utc``."""
    cleaned = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    source = alpaca_source if alpaca_source is not None else build_alpaca_source_if_configured()
    if source is None:
        return AlpacaNewsFetchResult(
            articles=(),
            news_source="alpaca_credentials_missing",
            batches_attempted=0,
            batches_failed=0,
            symbols_requested=len(cleaned),
            articles_returned=0,
        )
    if not cleaned:
        return AlpacaNewsFetchResult(
            articles=(),
            news_source="alpaca_news_empty",
            batches_attempted=0,
            batches_failed=0,
            symbols_requested=0,
            articles_returned=0,
        )

    end_utc = resolve_xnys_session_clock(decision_date).session_close_utc.astimezone(UTC)
    start_utc = end_utc - timedelta(days=max(1, lookback_calendar_days))
    requested_set = set(cleaned)

    records: list[AlpacaNewsItem] = []
    seen_keys: set[tuple[str, str]] = set()
    batches_attempted = 0
    batches_failed = 0

    for i in range(0, len(cleaned), max(1, batch_size)):
        batch = cleaned[i : i + max(1, batch_size)]
        batches_attempted += 1
        page_token: str | None = None
        seen_tokens: set[str] = set()
        pages_read = 0
        try:
            while pages_read < max(1, max_pages_per_batch):
                page = source.fetch_news_page(
                    ",".join(batch),
                    start_utc,
                    end_utc,
                    page_token=page_token,
                    include_content=False,
                    limit=50,
                )
                pages_read += 1
                for item in page.news:
                    avail = _conservative_available_utc(item)
                    if avail is None or avail > end_utc or avail < start_utc:
                        continue
                    raw_id = str(item.get("id") or "").strip()
                    headline = str(item.get("headline") or "").strip()
                    summary = str(item.get("summary") or "").strip()
                    src_name = str(item.get("source") or "alpaca").strip() or "alpaca"
                    raw_syms = item.get("symbols") or ()
                    matched_syms = [
                        str(s).strip().upper()
                        for s in raw_syms
                        if str(s).strip().upper() in requested_set
                    ]
                    if not matched_syms or not headline:
                        continue
                    for sym in matched_syms:
                        eid = raw_id or f"{sym}:{avail.isoformat()}:{headline[:32]}"
                        dedup_key = (eid, sym)
                        if dedup_key in seen_keys:
                            continue
                        seen_keys.add(dedup_key)
                        records.append(
                            AlpacaNewsItem(
                                event_id=eid,
                                ticker=sym,
                                headline=headline,
                                summary=summary,
                                available_at_utc=avail,
                                source=src_name,
                                relation_channel="direct_issuer",
                            )
                        )
                page_token = page.next_page_token
                if not page_token or page_token in seen_tokens:
                    break
                seen_tokens.add(page_token)
        except Exception:
            batches_failed += 1
            continue

    if not records and batches_failed > 0:
        status: NewsFetchSource = "alpaca_news_failed"
    elif not records:
        status = "alpaca_news_empty"
    else:
        status = "alpaca_news"

    return AlpacaNewsFetchResult(
        articles=tuple(records),
        news_source=status,
        batches_attempted=batches_attempted,
        batches_failed=batches_failed,
        symbols_requested=len(cleaned),
        articles_returned=len(records),
    )


__all__ = [
    "AlpacaNewsFetchResult",
    "AlpacaNewsItem",
    "NewsFetchSource",
    "fetch_alpaca_trailing_news",
]
