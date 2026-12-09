"""Deterministic, outcome-blind QA review sample bucketer for classified issuer news."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime

from market_predictor.catalysts.issuer_events.news_classifier.scoring import (
    classify_news_headline_and_summary,
)
from market_predictor.catalysts.issuer_events.news_classifier.taxonomy import (
    DEFAULT_QA_MAX_PER_BUCKET,
    DEFAULT_QA_SEED,
    NEWS_CATALYST_CATEGORIES,
    NewsArticleRecord,
    QaSampleBuckets,
    QaSampleItem,
    deduplicate_causal_articles,
)


def _deterministic_qa_hash(event_id: str, seed: int) -> str:
    """Compute SHA-256 selection key strictly from ``(event_id, seed)`` — never price outcomes."""
    payload = f"{seed}:{event_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_qa_sample_buckets(
    articles: Sequence[NewsArticleRecord],
    *,
    max_per_bucket: int = DEFAULT_QA_MAX_PER_BUCKET,
    seed: int = DEFAULT_QA_SEED,
    decision_cutoff_utc: datetime | None = None,
) -> QaSampleBuckets:
    """Build deterministic, bounded QA review buckets stratified across dimensions.

    Selection order inside every bucket is determined strictly by ``SHA-256(f"{seed}:{event_id}")``
    (with ``event_id`` tie-breaker). The bucketer never inspects ``article.metadata``, prices, or
    future returns, and is completely invariant to input ordering and outcome annotations.
    """
    if max_per_bucket < 1:
        raise ValueError(f"max_per_bucket must be >= 1, got {max_per_bucket}")

    eligible = deduplicate_causal_articles(
        articles,
        decision_cutoff_utc=decision_cutoff_utc,
        ticker=None,
        direct_issuer_only=True,
    )

    items: list[QaSampleItem] = []
    for article in eligible:
        classified = classify_news_headline_and_summary(
            article.headline,
            article.summary,
            event_id=article.event_id,
            source=article.source,
            available_at_utc=article.available_at_utc,
            published_at_utc=article.published_at_utc,
            first_observed_utc=article.first_observed_utc,
            described_event_date=article.described_event_date,
        )
        items.append(
            QaSampleItem(
                event_id=article.event_id,
                ticker=article.ticker,
                source=article.source,
                year=article.available_at_utc.year,
                available_at_utc=article.available_at_utc,
                headline=article.headline,
                summary=article.summary,
                categories=classified.categories,
                sentiment_label=classified.sentiment_label,
                mixed_sentiment=classified.mixed_sentiment,
                is_uncertain=classified.is_uncertain,
                selection_hash=_deterministic_qa_hash(article.event_id, seed),
            )
        )

    def _bound(bucket_items: Sequence[QaSampleItem]) -> tuple[QaSampleItem, ...]:
        ordered = sorted(bucket_items, key=lambda item: (item.selection_hash, item.event_id))
        return tuple(ordered[:max_per_bucket])

    by_category_raw: dict[str, list[QaSampleItem]] = {cat: [] for cat in NEWS_CATALYST_CATEGORIES}
    by_source_raw: dict[str, list[QaSampleItem]] = {}
    by_year_raw: dict[int, list[QaSampleItem]] = {}
    mixed_raw: list[QaSampleItem] = []
    uncertain_raw: list[QaSampleItem] = []
    multi_cat_raw: list[QaSampleItem] = []

    for item in items:
        for cat in item.categories:
            by_category_raw[cat].append(item)
        by_source_raw.setdefault(item.source, []).append(item)
        by_year_raw.setdefault(item.year, []).append(item)
        if item.mixed_sentiment:
            mixed_raw.append(item)
        if item.is_uncertain or "other_material" in item.categories:
            uncertain_raw.append(item)
        if len(item.categories) >= 2:
            multi_cat_raw.append(item)

    by_category = {cat: _bound(by_category_raw[cat]) for cat in NEWS_CATALYST_CATEGORIES}
    by_source = {src: _bound(by_source_raw[src]) for src in sorted(by_source_raw)}
    by_year = {yr: _bound(by_year_raw[yr]) for yr in sorted(by_year_raw)}

    return QaSampleBuckets(
        seed=seed,
        max_per_bucket=max_per_bucket,
        total_input_articles=len(eligible),
        by_category=by_category,
        by_source=by_source,
        by_year=by_year,
        mixed_sentiment=_bound(mixed_raw),
        uncertain_or_other_material=_bound(uncertain_raw),
        multi_category=_bound(multi_cat_raw),
    )


__all__ = ["build_qa_sample_buckets"]
