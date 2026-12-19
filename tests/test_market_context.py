from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.live_market_metrics import summarize_causal_news_by_ticker
from market_predictor.cohorts.shadow.market_context import (
    downgrade_reaction,
    intraday_market_context,
    market_context,
    nightly_context,
    observed_industries,
    session_returns,
)

NOW = datetime(2026, 12, 17, 18, 30, tzinfo=UTC)
MIN = timedelta(minutes=1)
GROUPS = dict.fromkeys(["XYZ", "A", "B", "C"], "hardware")
RETURNS = {"XYZ": 0.04, "A": 0.07, "B": 0.05, "C": 0.06, "SPY": 0.02}
COMMITMENT = "Two firms expand strategic partnership with $2.5 billion purchase commitment"
DOWNGRADE = "Broker downgrades XYZ to Equalweight"
EASING = "Reports of potential easing of US chip export restrictions to China"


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


def test_cross_issuer_policy_is_context_only_and_excludes_future_news() -> None:
    articles = [article(EASING, "A"), article(DOWNGRADE, at=NOW + MIN),
                article("Firm halts chip shipments to China", "B", NOW - timedelta(hours=25)),
                NewsArticleRecord("3", "XYZ", DOWNGRADE, NOW - MIN, first_observed_utc=NOW + MIN)]
    news = summarize_causal_news_by_ticker(articles, decision_cutoff_utc=NOW)
    assert "XYZ" not in news
    data = market_context(RETURNS, GROUPS, news, cutoff=NOW)
    assert data["XYZ"]["signal"] == "positive_market_and_catalysts"
    assert data["XYZ"]["peer_count"] == 3 and data["XYZ"]["peer_median"] == 0.06
    assert data["XYZ"]["negative_events"] is None
    assert [r["ticker"] for r in data["XYZ"]["peer_policy_reports_24h"]] == ["A"]
    assert data["A"]["peer_policy_reports_24h"] == []
    assert not data["XYZ"]["actionable"]
    assert market_context(RETURNS, {}, news, cutoff=NOW)["XYZ"]["signal"] == "insufficient_market_data"
    assert market_context({**RETURNS, "SPY": -0.02}, GROUPS, news, cutoff=NOW)["XYZ"]["signal"] == "mixed_market"


def test_adverse_news_survives_market_rally() -> None:
    news = summarize_causal_news_by_ticker([article("XYZ cuts guidance for full year"), article(COMMITMENT, key="2")],
                                           decision_cutoff_utc=NOW)
    assert market_context(RETURNS, GROUPS, news, cutoff=NOW)["XYZ"]["signal"] == "adverse_company_event"


def test_minute_recovery_respects_benchmark_and_availability() -> None:
    ticker = [(NOW - 3 * MIN, 100.0), (NOW - 2 * MIN, 95.0), (NOW, 104.0), (NOW + MIN, 400.0)]
    index = [(NOW - 3 * MIN, 100.0), (NOW - 2 * MIN, 99.0), (NOW, 107.0)]
    r = downgrade_reaction(ticker, index, event=NOW - 3 * MIN, cutoff=NOW, interval=MIN)
    assert r and r["recovered"] and not r["relative_recovery"] and r["excess"] == pytest.approx(-0.03)
    assert downgrade_reaction(ticker, index[:-1], event=NOW - 3 * MIN, cutoff=NOW, interval=MIN) is None
    screen = pd.DataFrame([{"ticker": t, "industry": g, "observed_at_utc": NOW} for t, g in GROUPS.items()])
    assert not observed_industries(screen, NOW - MIN)
    bars = {k: [(NOW, 100 * (1 + v))] for k, v in RETURNS.items()}
    bars.update({"XYZ": ticker, "ETF": index})
    args = [article(DOWNGRADE, at=NOW - 3 * MIN), article(COMMITMENT, key="2")]
    for end, expected in [(107.0, "positive_market_mixed_news"), (102.0, "positive_market_and_catalysts")]:
        bars["ETF"] = [*index[:-1], (NOW, end)]
        ctx = intraday_market_context(prior_close=dict.fromkeys(bars, 100.0), prior_session=date(2026, 12, 16),
                                      completed_minutes=bars, screener=screen, articles=args, cutoff=NOW,
                                      benchmarks={"XYZ": "ETF"})
        assert ctx["XYZ"]["signal"] == expected
        assert ctx["XYZ"]["negative_events"] == ["analyst_downgrade"]
        assert ctx["XYZ"]["return"] == pytest.approx(0.04)


def test_session_pair_is_exact_and_future_poison_is_excluded() -> None:
    prior = date(2026, 12, 16)
    frame = pd.DataFrame({"symbol": ["A", "A", "A", "B", "B"], "date": [prior, NOW.date(), NOW.date(), prior, NOW.date()],
                          "close": [100, 105, 900, 100, 888], "available_at_utc": [NOW-MIN, NOW, NOW+10*60*MIN, NOW, NOW+10*60*MIN]})
    assert session_returns(frame, prior=prior, session=NOW.date()) == {"A": pytest.approx(0.05)}


def test_daily_recovery_requires_post_event_close_and_rebound() -> None:
    news = summarize_causal_news_by_ticker([article(DOWNGRADE, at=NOW - timedelta(days=1))], decision_cutoff_utc=NOW)
    bars = pd.DataFrame([{"symbol": t, "date": date(2026, 12, day), "close": price}
                         for t, prices in (("XYZ", [100, 92, 103, 1]), ("SPY", [100, 101, 102, 300]))
                         for day, price in enumerate(prices, 15)])
    result = nightly_context(bars, GROUPS, news, prior=date(2026, 12, 16), session=NOW.date())
    reaction = result["XYZ"]["downgrade_reaction"]
    assert reaction["relative_recovery"] and reaction["benchmark"] == "SPY"
    assert reaction["low_close"] == 92 and reaction["last"] == 103


@pytest.mark.parametrize("headline", [
    "Oppenheimer anticipates an earnings miss for Nike ahead of Q2 results",
    "Analyst warns NKE could miss Q2 earnings estimates",
    "Countdown to Nike Q2 earnings: analysts brace for potential revenue miss",
    "Broker sees possible earnings miss into earnings tonight",
])
def test_speculative_earnings_preview_is_not_reported_miss(headline: str) -> None:
    target = article("Telsey maintains Hold, reduces price target to $35", ticker="NKE", key="t1")
    preview = article(headline, ticker="NKE", key="p1")
    news = summarize_causal_news_by_ticker([target, preview], decision_cutoff_utc=NOW)
    summary = news["NKE"]
    assert not summary.negative_news_flag
    assert not summary.guidance_cut_or_miss
    assert summary.events and "earnings_miss" not in summary.events.negatives
    assert summary.events.speculative_earnings_ids == ("p1",)
    assert summary.events.target_only_ids == ("t1",)
    groups = {"NKE": "footwear", "A": "footwear", "B": "footwear", "C": "footwear"}
    rets = {"NKE": 0.01, "A": 0.02, "B": 0.01, "C": 0.015, "SPY": 0.02}
    ctx = market_context(rets, groups, news, cutoff=NOW)["NKE"]
    assert ctx["signal"] == "positive_market"
    assert ctx["speculative_earnings_ids"] == ["p1"]


@pytest.mark.parametrize("headline", [
    "Nike reports Q2 EPS of $0.30, misses $0.38 estimate",
    "Nike misses Q2 earnings and cuts full-year guidance",
    "XYZ posts surprise earnings miss as China sales fall",
])
def test_reported_earnings_miss_remains_adverse_event(headline: str) -> None:
    news = summarize_causal_news_by_ticker([article(headline, ticker="NKE", key="r1")], decision_cutoff_utc=NOW)
    summary = news["NKE"]
    assert summary.negative_news_flag
    assert summary.guidance_cut_or_miss
    assert summary.events and "earnings_miss" in summary.events.negatives
    assert summary.events.speculative_earnings_ids == ()
    groups = {"NKE": "footwear", "A": "footwear", "B": "footwear", "C": "footwear"}
    rets = {"NKE": 0.01, "A": 0.02, "B": 0.01, "C": 0.015, "SPY": 0.02}
    assert market_context(rets, groups, news, cutoff=NOW)["NKE"]["signal"] == "adverse_company_event"
