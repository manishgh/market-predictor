"""How headlines become risk flags."""

from datetime import UTC, datetime

import pytest

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.live_market_metrics import summarize_causal_news_by_ticker

NOW = datetime(2026, 12, 17, 18, 30, tzinfo=UTC)
COMMITMENT = "Two firms expand strategic partnership with $2.5 billion purchase commitment"
DOWNGRADE = "Broker downgrades XYZ to Equalweight"


def article(text: str, ticker: str = "XYZ", at: datetime = NOW, key: str = "1") -> NewsArticleRecord:
    return NewsArticleRecord(event_id=key, ticker=ticker, headline=text, available_at_utc=at)


def test_target_is_separate_and_true_downgrade_survives() -> None:
    target = article("Broker cuts price target on XYZ, maintains Outperform")
    positive = article(COMMITMENT, key="2")
    summary = summarize_causal_news_by_ticker([target, positive, positive], decision_cutoff_utc=NOW)["XYZ"]
    assert summary.positive_news_flag and not summary.negative_news_flag
    assert summary.net_catalyst_sentiment_5d == 1
    assert summary.events and summary.events.target_only_ids == ("1",)
    real = article(DOWNGRADE + " and cuts price target to $100")
    assert summarize_causal_news_by_ticker([real], decision_cutoff_utc=NOW)["XYZ"].negative_news_flag


@pytest.mark.parametrize("headline", [
    "Acme plans to expand partnership with $500 million commitment",
    "Acme may expand strategic partnership with $500 million commitment",
    "Acme expands partnership with non-binding $500 million commitment",
    "Acme commits $500 million to roadway investment",
    "Acme expands its partnership",
])
def test_unconfirmed_or_capex_is_not_a_commercial_win(headline: str) -> None:
    n = summarize_causal_news_by_ticker([article(headline)], decision_cutoff_utc=NOW)["XYZ"]
    assert n.events and "commercial_commitment" not in n.events.positives
