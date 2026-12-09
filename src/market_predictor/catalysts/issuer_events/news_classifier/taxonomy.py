"""Canonical taxonomy, contracts, causal clock parsing, and deduplication for news catalysts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Final, Literal

NEWS_CATALYST_SCHEMA_VERSION: Final[str] = "market_predictor.research_lane.news_catalyst_classifier.v1"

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

DEFAULT_SHORT_WINDOW_DAYS: Final[int] = 5
DEFAULT_LONG_WINDOW_DAYS: Final[int] = 21
DEFAULT_BINARY_RISK_LOOKBACK_DAYS: Final[int] = 90
DEFAULT_QA_MAX_PER_BUCKET: Final[int] = 25
DEFAULT_QA_SEED: Final[int] = 20261008

_CORE_SNAPSHOT_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "news_volume_5d",
    "news_volume_21d",
    "positive_catalyst_count_5d",
    "negative_catalyst_count_5d",
    "positive_catalyst_count_21d",
    "negative_catalyst_count_21d",
    "mixed_sentiment_flag_5d",
    "mixed_sentiment_flag_21d",
    "net_catalyst_sentiment_5d",
    "net_catalyst_sentiment_21d",
    "multi_category_article_count_5d",
    "other_material_count_21d",
)

NEWS_CATALYST_FEATURE_NAMES: Final[tuple[str, ...]] = (
    *_CORE_SNAPSHOT_FEATURE_NAMES,
    *(f"cat_{cat}_count_5d" for cat in NEWS_CATALYST_CATEGORIES),
    *(f"cat_{cat}_flag_21d" for cat in NEWS_CATALYST_CATEGORIES),
)


def news_catalyst_feature_contract_sha256() -> str:
    """Return deterministic SHA-256 hex digest of the ordered news catalyst feature contract."""
    payload = json.dumps(
        {
            "schema_version": NEWS_CATALYST_SCHEMA_VERSION,
            "categories": list(NEWS_CATALYST_CATEGORIES),
            "feature_names": list(NEWS_CATALYST_FEATURE_NAMES),
        },
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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


def normalize_sic_code(sic_code: int | str | None) -> int | None:
    """Normalize a 4-digit SEC SIC code; return None fail-closed on missing or malformed values."""
    if sic_code is None or isinstance(sic_code, bool):
        return None
    if isinstance(sic_code, int):
        return sic_code if 100 <= sic_code <= 9999 else None
    cleaned = sic_code.strip()
    if not cleaned or not cleaned.isdigit():
        return None
    parsed = int(cleaned)
    return parsed if 100 <= parsed <= 9999 else None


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
class SecFilingMention:
    """Point-in-time SEC 8-K (or related filing) mention with explicit UTC acceptance timestamp."""

    event_id: str
    ticker: str
    available_at_utc: datetime
    text: str
    form_type: str = "8-K"
    items: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("SecFilingMention.event_id must be non-empty")
        object.__setattr__(self, "event_id", self.event_id.strip())
        object.__setattr__(self, "ticker", normalize_ticker(self.ticker))
        avail = parse_utc_timestamp(self.available_at_utc, field_name="available_at_utc")
        object.__setattr__(self, "available_at_utc", avail)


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


@dataclass(frozen=True, slots=True)
class BinaryEventRiskAssessment:
    """Causal assessment of binary clinical-biotech / FDA regulatory event exposure."""

    is_binary_clinical_biotech_risk: bool
    risk_reasons: tuple[str, ...]
    matched_event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QaSampleItem:
    """One deterministic QA review item selected strictly via ``(event_id, seed)`` hashing."""

    event_id: str
    ticker: str
    source: str
    year: int
    available_at_utc: datetime
    headline: str
    summary: str
    categories: tuple[str, ...]
    sentiment_label: SentimentLabel
    mixed_sentiment: bool
    is_uncertain: bool
    selection_hash: str


@dataclass(frozen=True, slots=True)
class QaSampleBuckets:
    """Bounded, reproducible QA review buckets stratified across categories, sources, years, and edge cases."""

    seed: int
    max_per_bucket: int
    total_input_articles: int
    by_category: dict[str, tuple[QaSampleItem, ...]]
    by_source: dict[str, tuple[QaSampleItem, ...]]
    by_year: dict[int, tuple[QaSampleItem, ...]]
    mixed_sentiment: tuple[QaSampleItem, ...]
    uncertain_or_other_material: tuple[QaSampleItem, ...]
    multi_category: tuple[QaSampleItem, ...]


def is_article_causally_available(
    article: NewsArticleRecord | SecFilingMention,
    decision_cutoff_utc: datetime,
) -> bool:
    """Return True iff ``article.available_at_utc <= decision_cutoff_utc`` (strict UTC causal clock)."""
    cutoff = parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
    return article.available_at_utc <= cutoff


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
    "BINARY_BIOTECH_PHARMA_SICS",
    "BinaryEventRiskAssessment",
    "ClassifiedNewsCatalyst",
    "DEFAULT_BINARY_RISK_LOOKBACK_DAYS",
    "DEFAULT_LONG_WINDOW_DAYS",
    "DEFAULT_QA_MAX_PER_BUCKET",
    "DEFAULT_QA_SEED",
    "DEFAULT_SHORT_WINDOW_DAYS",
    "NEWS_CATALYST_CATEGORIES",
    "NEWS_CATALYST_FEATURE_NAMES",
    "NEWS_CATALYST_SCHEMA_VERSION",
    "NewsArticleRecord",
    "QaSampleBuckets",
    "QaSampleItem",
    "SecFilingMention",
    "SentimentLabel",
    "deduplicate_causal_articles",
    "is_article_causally_available",
    "news_catalyst_feature_contract_sha256",
    "normalize_sic_code",
    "normalize_ticker",
    "parse_utc_timestamp",
]
