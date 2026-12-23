"""Canonical taxonomy, contracts, causal clock parsing, and deduplication for news catalysts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Final, Literal

SentimentLabel = Literal["positive", "negative", "mixed", "neutral"]

NEWS_CATALYST_CATEGORIES: Final[tuple[str, ...]] = (
    "guidance_raise",
    "guidance_cut",
    "earnings_beat",
    "earnings_miss",
    "contract_win",
    "contract_loss",
    "acquisition_ma",
    "analyst_upgrade",
    "analyst_downgrade",
    "product_milestone",
    "lawsuit_regulatory",
    "financing_dilution",
    "buyback_capital_return",
    "management_incident",
    "fda_clinical_event",
    "other_material",
)

BINARY_BIOTECH_PHARMA_SICS: Final[frozenset[int]] = frozenset({2834, 2836})


def parse_utc_timestamp(value: datetime | str, *, field_name: str) -> datetime:
    """Parse or normalize a timezone-aware timestamp to UTC, failing closed on naive values."""
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp")
        if raw.endswith("Z") or raw.endswith("z"):
            raw = f"{raw[:-1]}+00:00"
        parsed = datetime.fromisoformat(raw)
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"{field_name} must be datetime or ISO-8601 str, got {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (naive timestamps are rejected fail-closed)")
    return parsed.astimezone(UTC)


def normalize_ticker(ticker: str) -> str:
    cleaned = ticker.strip().upper()
    if not cleaned:
        raise ValueError("ticker must be a non-empty string")
    return cleaned


@dataclass(frozen=True, slots=True)
class NewsArticleRecord:
    """Point-in-time direct-issuer news article with explicit separated timestamps."""

    event_id: str
    ticker: str
    headline: str
    available_at_utc: datetime
    summary: str = ""
    source: str = "unknown"
    published_at_utc: datetime | None = None
    first_observed_utc: datetime | None = None
    described_event_date: date | None = None
    reporting_period: str | None = None
    relation_channel: str = "direct_issuer"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("NewsArticleRecord.event_id must be non-empty")
        object.__setattr__(self, "event_id", self.event_id.strip())
        object.__setattr__(self, "ticker", normalize_ticker(self.ticker))
        avail = parse_utc_timestamp(self.available_at_utc, field_name="available_at_utc")
        object.__setattr__(self, "available_at_utc", avail)
        if self.published_at_utc is not None:
            pub = parse_utc_timestamp(self.published_at_utc, field_name="published_at_utc")
            if avail < pub:
                raise ValueError(
                    f"available_at_utc ({avail.isoformat()}) cannot precede published_at_utc ({pub.isoformat()})"
                )
            object.__setattr__(self, "published_at_utc", pub)
        if self.first_observed_utc is not None:
            obs = parse_utc_timestamp(self.first_observed_utc, field_name="first_observed_utc")
            object.__setattr__(self, "first_observed_utc", obs)
        object.__setattr__(self, "source", self.source.strip() or "unknown")
        object.__setattr__(self, "relation_channel", self.relation_channel.strip() or "unknown")


@dataclass(frozen=True, slots=True)
class ClassifiedNewsCatalyst:
    """Multi-label catalyst and mixed-sentiment classification result for one article."""

    categories: tuple[str, ...]
    positive_categories: tuple[str, ...]
    negative_categories: tuple[str, ...]
    neutral_categories: tuple[str, ...]
    has_positive_signal: bool
    has_negative_signal: bool
    mixed_sentiment: bool
    sentiment_label: SentimentLabel
    is_uncertain: bool
    matched_rules: tuple[str, ...]
    is_retrospective_noise: bool = False
    event_id: str | None = None
    source: str | None = None
    available_at_utc: datetime | None = None
    published_at_utc: datetime | None = None
    first_observed_utc: datetime | None = None
    described_event_date: date | None = None


def deduplicate_causal_articles(
    articles: Sequence[NewsArticleRecord],
    *,
    decision_cutoff_utc: datetime | None,
    ticker: str | None = None,
    direct_issuer_only: bool = True,
) -> list[NewsArticleRecord]:
    """Filter strictly by causal clock (``available_at_utc <= cutoff``) and deduplicate by ``event_id``."""
    cutoff = (
        parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
        if decision_cutoff_utc is not None
        else None
    )
    target_ticker = normalize_ticker(ticker) if ticker is not None else None

    by_id: dict[str, NewsArticleRecord] = {}
    for article in articles:
        if direct_issuer_only and article.relation_channel != "direct_issuer":
            continue
        if target_ticker is not None and article.ticker != target_ticker:
            continue
        if cutoff is not None and article.available_at_utc > cutoff:
            continue
        existing = by_id.get(article.event_id)
        if existing is None or (
            article.available_at_utc,
            article.headline,
            article.summary,
        ) > (
            existing.available_at_utc,
            existing.headline,
            existing.summary,
        ):
            by_id[article.event_id] = article

    return sorted(by_id.values(), key=lambda a: (a.available_at_utc, a.event_id))


__all__ = [
    "BINARY_BIOTECH_PHARMA_SICS", "ClassifiedNewsCatalyst", "NEWS_CATALYST_CATEGORIES", "NewsArticleRecord",
    "SentimentLabel", "deduplicate_causal_articles", "normalize_ticker", "parse_utc_timestamp",
]
