"""Exchange clock and completeness checks for nightly Alpaca inputs."""

from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from market_predictor.cohorts.shadow.live_data_loader import _resolve_news_input
from market_predictor.collection.free_feeds.alpaca_bars_fetcher import fetch_alpaca_trailing_daily_bars
from market_predictor.collection.free_feeds.alpaca_news_fetcher import fetch_alpaca_trailing_news
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.alpaca import AlpacaSource

DAY = date(2026, 11, 27)


def _page(event_id: str, next_token: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        next_page_token=next_token,
        news=[{
            "id": event_id, "symbols": ["ABC"], "headline": "ABC cuts guidance",
            "created_at": "2026-11-27T17:59:00Z" if event_id == "fresh" else "2026-11-04T12:00:00Z",
        }],
    )


def test_long_news_sequence_keeps_recent_page_and_deduplicates() -> None:
    source = Mock(spec=AlpacaSource)
    source.fetch_news_page.side_effect = [*(_page("old", str(i)) for i in range(26)), _page("fresh", None)]
    result = fetch_alpaca_trailing_news(["ABC"], decision_date=DAY, alpaca_source=source)
    assert result.news_source == "alpaca_news"
    assert [r.event_id for r in result.articles] == ["old", "fresh"]
    assert source.fetch_news_page.call_count == 27


@pytest.mark.parametrize("failure", ["cycle", "limit", "network"])
def test_partial_history_never_becomes_a_successful_shadow_snapshot(failure: str) -> None:
    source = Mock(spec=AlpacaSource)
    source.fetch_news_page.side_effect = [
        _page("old", "token"),
        TimeoutError() if failure == "network" else _page("old2", "token" if failure == "cycle" else "more"),
    ]
    result = fetch_alpaca_trailing_news(["ABC"], decision_date=DAY, max_pages_per_batch=2, alpaca_source=source)
    assert result.news_source == "alpaca_news_failed"
    assert result.batches_failed == 1
    assert result.articles == ()
    with pytest.raises(DataReadinessError, match="Incomplete Alpaca news"):
        _resolve_news_input(
            decision_date=DAY, news_articles=(), fetch_live_news=True,
            news_fetcher=lambda *_: result, req_syms=["ABC"],
        )


def test_daily_bar_clock_uses_actual_early_close() -> None:
    source = Mock(spec=AlpacaSource)
    source.fetch_bars_page.return_value = SimpleNamespace(
        bars={"ABC": [{"t": "2026-11-27T05:00:00Z", "c": 42.0}]}, next_page_token=None,
    )
    result = fetch_alpaca_trailing_daily_bars(["ABC"], decision_date=DAY, alpaca_source=source)
    assert result.bars_df["available_at_utc"].tolist() == [datetime(2026, 11, 27, 18, tzinfo=UTC)]


def test_decay_bars_fail_closed_on_missing_or_unparseable_available_at_utc() -> None:
    """When bars_df includes available_at_utc, missing/NaT/unparseable rows must be rejected fail-closed."""
    from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
    from market_predictor.cohorts.shadow.live_catalyst_decay import enrich_news_summaries_with_decay
    from market_predictor.cohorts.shadow.live_market_metrics import summarize_causal_news_by_ticker

    day = date(2026, 12, 17)
    cutoff = datetime(2026, 12, 17, 21, tzinfo=UTC)
    t_prev = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)
    raw_news = summarize_causal_news_by_ticker(
        [NewsArticleRecord(event_id="dg1", ticker="MU", headline="Wells Fargo downgrades MU to Sell", summary="", available_at_utc=t_prev)],
        decision_cutoff_utc=cutoff,
    )
    bars_missing_avail = pd.DataFrame([
        {"symbol": "MU", "date": date(2026, 12, 15), "close": 100.0, "available_at_utc": "2026-12-15T21:00:00Z"},
        {"symbol": "MU", "date": date(2026, 12, 16), "close": 93.0, "available_at_utc": "2026-12-16T21:00:00Z"},
        {"symbol": "MU", "date": day, "close": 110.0, "available_at_utc": None},
        {"symbol": "SPY", "date": date(2026, 12, 15), "close": 100.0, "available_at_utc": "2026-12-15T21:00:00Z"},
        {"symbol": "SPY", "date": date(2026, 12, 16), "close": 100.0, "available_at_utc": "2026-12-16T21:00:00Z"},
        {"symbol": "SPY", "date": day, "close": 101.0, "available_at_utc": "not-a-timestamp"},
    ])
    enriched_missing = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars_missing_avail, industries={}, decision_date=day, cutoff_utc=cutoff,
    )
    ds_missing = enriched_missing["MU"].decay_summary
    assert ds_missing is not None
    assert ds_missing.scored_events[0].relative_recovery is None

    no_clock = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars_missing_avail.drop(columns="available_at_utc"),
        industries={}, decision_date=day, cutoff_utc=cutoff,
    )["MU"]
    assert no_clock.decay_summary is not None
    assert no_clock.decay_summary.scored_events[0].post_event_return is None

    bars_valid_avail = bars_missing_avail.copy()
    bars_valid_avail["available_at_utc"] = [
        "2026-12-15T21:00:00Z", "2026-12-16T21:00:00Z", "2026-12-17T21:00:00Z",
    ] * 2
    enriched_valid = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars_valid_avail, industries={}, decision_date=day, cutoff_utc=cutoff,
    )
    ds_valid = enriched_valid["MU"].decay_summary
    assert ds_valid is not None
    assert ds_valid.scored_events[0].post_event_excess_return == pytest.approx(0.09)
    assert ds_valid.scored_events[0].relative_recovery is True


def test_repeated_daily_bar_token_discards_incomplete_history() -> None:
    source = Mock(spec=AlpacaSource)
    source.fetch_bars_page.return_value = SimpleNamespace(
        bars={"SPY": [{"t": "2026-11-27T05:00:00Z", "c": 42.0}]}, next_page_token="stuck",
    )
    result = fetch_alpaca_trailing_daily_bars(["SPY"], decision_date=DAY, alpaca_source=source)
    assert result.batches_failed == 1
    assert result.bars_df.empty
    assert result.bars_source == "alpaca_sip_failed"
