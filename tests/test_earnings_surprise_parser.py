"""Unit & future-poison tests for structured EPS/Revenue surprise parsing and advisory Desk earnings scoring."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from market_predictor.catalysts.issuer_events.earnings_surprise_parser import (
    extract_structured_earnings_surprise,
)
from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.contracts import LIVE_SCORES_FILENAME
from market_predictor.cohorts.shadow.live_data_loader import LiveMacroState
from market_predictor.cohorts.shadow.live_scorer import run_live_three_cohort_shadow
from tests.test_cohorts_live_shadow_scorer import _create_synthetic_bundle, _make_fixture_universe


def test_structured_earnings_surprise_big_double_beat_and_future_poison() -> None:
    cutoff = datetime(2026, 12, 9, 21, 0, tzinfo=UTC)
    articles = [
        NewsArticleRecord(
            event_id="ev1",
            ticker="APP",
            headline="AppLovin Q3 Adj. EPS $2.50 Beats $2.00 Estimate, Sales $1.45B Beat $1.35B Estimate; Raises FY Guidance",
            summary="Strong software platform growth.",
            available_at_utc=datetime(2026, 12, 9, 13, 0, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        ),
        # Future-poison guidance cut AFTER cutoff must be ignored strictly!
        NewsArticleRecord(
            event_id="ev_future",
            ticker="APP",
            headline="AppLovin cuts full-year guidance after cutoff",
            summary="Should never leak before cutoff.",
            available_at_utc=datetime(2026, 12, 9, 21, 5, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        ),
    ]
    res = extract_structured_earnings_surprise(articles, decision_cutoff_utc=cutoff)
    assert res.eps_beat is True
    assert res.revenue_beat is True
    assert res.guidance_raise is True
    assert res.guidance_cut is False
    assert res.double_beat is True
    assert res.big_double_beat is True
    assert res.eps_surprise_pct == pytest.approx(25.0)
    assert res.revenue_surprise_pct == pytest.approx((1450.0 - 1350.0) / 1350.0 * 100.0)


def test_structured_earnings_surprise_vetoes_revenue_miss() -> None:
    cutoff = datetime(2026, 12, 9, 21, 0, tzinfo=UTC)
    articles = [
        NewsArticleRecord(
            event_id="ev_miss",
            ticker="FAKE",
            headline="FAKE Q3 EPS $1.10 Beats $1.00 Estimate, Sales $950M Miss $1.00B Estimate",
            summary="",
            available_at_utc=datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        ),
    ]
    res = extract_structured_earnings_surprise(articles, decision_cutoff_utc=cutoff)
    assert res.eps_beat is True
    assert res.revenue_miss is True
    assert res.double_beat is False
    assert res.big_double_beat is False


def test_catalyst_earnings_live_prioritizes_big_double_beat_with_pullback_zone(tmp_path: Path) -> None:
    bundle_dir, shadow_dir = tmp_path / "bundle", tmp_path / "shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()
    # Replace EBET headline with a structured Big Double Beat
    upgraded_news = [
        n for n in news if n.ticker != "EBET"
    ] + [
        NewsArticleRecord(
            event_id="ev_ebet_big",
            ticker="EBET",
            headline="EBET Q3 Adj. EPS $2.40 Beats $2.00 Estimate, Sales $1.20B Beat $1.10B Estimate; Raises Guidance",
            summary="Strong quarter.",
            available_at_utc=datetime(2026, 12, 9, 13, 0, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        )
    ]
    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(datetime(2026, 12, 9, tzinfo=UTC).date(), False, False, True, None, {}),
        news_articles=upgraded_news,
    )
    ls_df = pd.read_parquet(shadow_dir / "2026-12-09" / LIVE_SCORES_FILENAME)
    ce = ls_df.loc[ls_df["cohort"] == "catalyst_earnings"].set_index("ticker")
    assert ce.loc["EBET", "combined_signal_action"] == "BUY_PULLBACK_EARNINGS_CONFIRMATION"
    assert "Big Double Beat" in str(ce.loc["EBET", "explanation"])
    assert "Pullback zone (D1 mid):" in str(ce.loc["EBET", "explanation"])
    assert bool(ce.loc["EBET", "actionable"]) is False


def test_alpaca_trailing_news_fetcher_causal_cutoff_and_dedup() -> None:
    from datetime import date
    from typing import Any

    from market_predictor.collection.free_feeds.alpaca_news_fetcher import fetch_alpaca_trailing_news
    from market_predictor.sources.alpaca import AlpacaNewsPage

    class _FakeAlpacaSource:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []
            self.windows: list[tuple[datetime, datetime]] = []

        def fetch_news_page(
            self,
            ticker: str,
            start: datetime,
            end: datetime,
            *,
            page_token: str | None = None,
            include_content: bool = True,
            limit: int = 50,
        ) -> AlpacaNewsPage:
            self.calls.append((ticker, page_token))
            self.windows.append((start, end))
            if page_token is None:
                return AlpacaNewsPage(
                    request_page_token=None,
                    next_page_token="p2",
                    news=(
                        {
                            "id": "n1",
                            "headline": "MSFT Q2 EPS $3.60 Beats $3.10 Estimate, Sales $70B Beat $67B Estimate",
                            "summary": "Cloud strength",
                            "created_at": "2026-12-09T14:00:00Z",
                            "updated_at": "2026-12-09T14:05:00Z",
                            "source": "benzinga",
                            "symbols": ["MSFT", "UNREQUESTED"],
                        },
                        {
                            # Updated AFTER session close (21:00 UTC) -> MUST be filtered out!
                            "id": "n_future_update",
                            "headline": "MSFT cuts guidance after close",
                            "summary": "Post-cutoff edit",
                            "created_at": "2026-12-09T14:00:00Z",
                            "updated_at": "2026-12-09T21:01:00Z",
                            "source": "benzinga",
                            "symbols": ["MSFT"],
                        },
                    ),
                    response_headers={},
                    raw_payload={},
                )
            return AlpacaNewsPage(
                request_page_token="p2",
                next_page_token=None,
                news=(
                    # Duplicate id for MSFT must be deduped
                    {
                        "id": "n1",
                        "headline": "MSFT Q2 EPS $3.60 Beats $3.10 Estimate, Sales $70B Beat $67B Estimate",
                        "summary": "Cloud strength",
                        "created_at": "2026-12-09T14:00:00Z",
                        "updated_at": "2026-12-09T14:05:00Z",
                        "source": "benzinga",
                        "symbols": ["MSFT"],
                    },
                ),
                response_headers={},
                raw_payload={},
            )

    fake: Any = _FakeAlpacaSource()
    res = fetch_alpaca_trailing_news(["msft", "NVDA"], decision_date=date(2026, 12, 9), alpaca_source=fake)
    assert res.news_source == "alpaca_news"
    assert res.batches_attempted == 1
    assert res.batches_failed == 0
    assert res.articles_returned == 1
    assert len(res.articles) == 1
    assert res.articles[0].ticker == "MSFT"
    assert res.articles[0].available_at_utc == datetime(2026, 12, 9, 14, 5, tzinfo=UTC)
    from market_predictor.core.calendar import get_xnys_calendar

    first, last = fake.windows[0]
    assert len(get_xnys_calendar().sessions_in_range(first.date().isoformat(), last.date().isoformat())) == 62


def test_alpaca_trailing_news_fetcher_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    from market_predictor.collection.free_feeds import alpaca_news_fetcher as mod

    monkeypatch.setattr(mod, "build_alpaca_source_if_configured", lambda: None)
    res = mod.fetch_alpaca_trailing_news(["MSFT"], decision_date=date(2026, 12, 9))
    assert res.news_source == "alpaca_credentials_missing"
    assert res.articles == ()
    assert res.articles_returned == 0


def test_live_shadow_scorer_invokes_news_fetcher_callback(tmp_path: Path) -> None:
    import json
    from datetime import date

    from market_predictor.collection.free_feeds.alpaca_news_fetcher import (
        AlpacaNewsFetchResult,
        AlpacaNewsItem,
    )

    bundle_dir, shadow_dir = tmp_path / "bundle", tmp_path / "shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, _ = _make_fixture_universe()
    fetched_calls: list[tuple[list[str], date]] = []

    from collections.abc import Sequence

    def _fake_news_fetcher(symbols: Sequence[str], d: date) -> AlpacaNewsFetchResult:
        fetched_calls.append((list(symbols), d))
        rec = AlpacaNewsItem(
            event_id="ev_live_cb",
            ticker="EBET",
            headline="EBET Q3 EPS $2.50 Beats $2.00 Estimate, Sales $1.30B Beat $1.15B Estimate",
            summary="Beat",
            available_at_utc=datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        )
        return AlpacaNewsFetchResult(
            articles=(rec,),
            news_source="alpaca_news",
            batches_attempted=1,
            batches_failed=0,
            symbols_requested=len(symbols),
            articles_returned=1,
        )

    result = run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}),
        fetch_live_news=True,
        news_fetcher=_fake_news_fetcher,
    )
    assert len(fetched_calls) == 1
    assert result["macro_regime_summary"]["news_source"] == "alpaca_news"
    assert result["macro_regime_summary"]["news_audit"]["articles_returned"] == 1
    manifest = json.loads((shadow_dir / "2026-12-09" / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["macro_regime_summary"]["news_source"] == "alpaca_news"
    ls_df = pd.read_parquet(shadow_dir / "2026-12-09" / LIVE_SCORES_FILENAME)
    ce = ls_df.loc[ls_df["cohort"] == "catalyst_earnings"].set_index("ticker")
    assert ce.loc["EBET", "combined_signal_action"] == "BUY_PULLBACK_EARNINGS_CONFIRMATION"


def test_structured_earnings_parser_rejects_cross_article_stitch_and_honors_correction() -> None:
    cutoff = datetime(2026, 12, 9, 21, 0, tzinfo=UTC)
    split_articles = [
        NewsArticleRecord(
            event_id="art_eps",
            ticker="APP",
            headline="APP Q3 EPS $2.50 Beats $2.00 Estimate",
            summary="",
            available_at_utc=datetime(2026, 12, 9, 13, 0, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        ),
        NewsArticleRecord(
            event_id="art_rev",
            ticker="APP",
            headline="APP Q3 Sales $1.45B Beat $1.35B Estimate",
            summary="",
            available_at_utc=datetime(2026, 12, 9, 13, 5, tzinfo=UTC),
            source="wire2",
            relation_channel="direct_issuer",
        ),
    ]
    stitched = extract_structured_earnings_surprise(split_articles, decision_cutoff_utc=cutoff)
    assert stitched.same_article_double_beat is False
    assert stitched.double_beat is False
    assert stitched.big_double_beat is False

    corrected_articles = [
        NewsArticleRecord(
            event_id="art_1",
            ticker="APP",
            headline="APP Q3 EPS $2.50 Beats $2.00 Estimate, Sales $1.45B Beat $1.35B Estimate",
            summary="",
            available_at_utc=datetime(2026, 12, 9, 13, 0, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        ),
        NewsArticleRecord(
            event_id="art_2_correction",
            ticker="APP",
            headline="CORRECTION: APP Q3 EPS $2.05 Beats $2.00 Estimate, Sales $1.36B Beat $1.35B Estimate",
            summary="",
            available_at_utc=datetime(2026, 12, 9, 13, 15, tzinfo=UTC),
            source="benzinga",
            relation_channel="direct_issuer",
        ),
    ]
    corr = extract_structured_earnings_surprise(corrected_articles, decision_cutoff_utc=cutoff)
    assert corr.double_beat is True
    assert corr.big_double_beat is False
    assert corr.eps_surprise_pct == pytest.approx(2.5)

    partial_corr = extract_structured_earnings_surprise(
        [
            corrected_articles[0],
            NewsArticleRecord(
                event_id="art_3_eps_only_corr",
                ticker="APP",
                headline="CORRECTION: APP Q3 EPS $2.05 Beats $2.00 Estimate",
                summary="",
                available_at_utc=datetime(2026, 12, 9, 13, 20, tzinfo=UTC),
                source="benzinga",
                relation_channel="direct_issuer",
            ),
        ],
        decision_cutoff_utc=cutoff,
    )
    assert partial_corr.same_article_double_beat is False
    assert partial_corr.double_beat is False
    assert partial_corr.big_double_beat is False
    assert partial_corr.eps_surprise_pct == pytest.approx(2.5)


def test_catalyst_earnings_live_fails_closed_when_bars_missing(tmp_path: Path) -> None:
    bundle_dir, shadow_dir = tmp_path / "bundle", tmp_path / "shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()
    bars_no_ebet = bars.loc[bars["symbol"] != "EBET"].copy()

    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        finviz_df=screener, bars_df=bars_no_ebet, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(datetime(2026, 12, 9, tzinfo=UTC).date(), False, False, True, None, {}),
        news_articles=news,
    )
    ls_df = pd.read_parquet(shadow_dir / "2026-12-09" / LIVE_SCORES_FILENAME)
    ce = ls_df.loc[ls_df["cohort"] == "catalyst_earnings"].set_index("ticker")
    assert ce.loc["EBET", "combined_signal_action"] == "HOLD"
    assert float(ce.loc["EBET", "target_weight"]) == 0.0


def test_fetch_alpaca_trailing_news_bisects_overflow_batch_and_fails_single_overflow() -> None:
    import inspect
    from datetime import date
    from types import SimpleNamespace
    from unittest.mock import Mock

    from market_predictor.collection.free_feeds.alpaca_news_fetcher import fetch_alpaca_trailing_news
    from market_predictor.sources.alpaca import AlpacaSource

    assert inspect.signature(fetch_alpaca_trailing_news).parameters["batch_size"].default == 20
    day = date(2026, 12, 9)

    def _mk_page(eid: str, sym: str, next_tok: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            next_page_token=next_tok,
            news=[{"id": eid, "symbols": [sym], "headline": f"{sym} update", "created_at": "2026-12-09T18:00:00Z"}],
        )

    src_ok = Mock(spec=AlpacaSource)
    src_ok.fetch_news_page.side_effect = lambda syms, *_, page_token=None, **__: (
        _mk_page("ab1", "AAA", "p2") if syms == "AAA,BBB" and page_token is None
        else _mk_page("ab2", "BBB", "p3_overflow") if syms == "AAA,BBB"
        else _mk_page("aaa_ok", "AAA", None) if syms == "AAA"
        else _mk_page("bbb_1", "BBB", "b2") if syms == "BBB" and page_token is None
        else _mk_page("bbb_2", "BBB", None)
    )
    res_ok = fetch_alpaca_trailing_news(
        ["AAA", "BBB"], decision_date=day, batch_size=2, max_pages_per_batch=2, alpaca_source=src_ok,
    )
    assert res_ok.news_source == "alpaca_news"
    assert res_ok.batches_failed == 0
    assert res_ok.batches_attempted == 3
    assert [(a.event_id, a.ticker) for a in res_ok.articles] == [("aaa_ok", "AAA"), ("bbb_1", "BBB"), ("bbb_2", "BBB")]

    src_single_overflow = Mock(spec=AlpacaSource)
    src_single_overflow.fetch_news_page.side_effect = lambda syms, *_, page_token=None, **__: (
        _mk_page("aaa_ok", "AAA", None) if syms == "AAA" else _mk_page("bbb_inf", "BBB", f"next_{page_token}")
    )
    res_fail = fetch_alpaca_trailing_news(
        ["AAA", "BBB"], decision_date=day, batch_size=2, max_pages_per_batch=2, alpaca_source=src_single_overflow,
    )
    assert res_fail.news_source == "alpaca_news_failed"
    assert res_fail.batches_failed == 1
