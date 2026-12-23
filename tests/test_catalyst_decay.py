"""Unit, causality, future-poison, and MU/NKE replay tests for priced-in catalyst decay."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from market_predictor.catalysts.issuer_events.catalyst_decay import (
    CatalystEventInput,
    compute_catalyst_decay_summary,
)
from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.live_catalyst_decay import enrich_news_summaries_with_decay
from market_predictor.cohorts.shadow.live_market_metrics import (
    summarize_causal_news_by_ticker,
)
from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.features.signals.catalyst_signal import evaluate_catalyst_news_signal

DEC_17 = date(2026, 12, 17)
CUTOFF_DEC17 = resolve_xnys_session_clock(DEC_17).session_close_utc.astimezone(UTC)


def _article(
    event_id: str,
    ticker: str,
    headline: str,
    at: datetime,
    summary: str = "",
) -> NewsArticleRecord:
    return NewsArticleRecord(
        event_id=event_id,
        ticker=ticker,
        headline=headline,
        summary=summary,
        available_at_utc=at,
    )


def test_exponential_decay_across_all_four_tiers_and_max_age() -> None:
    """Fast=1.5d, Medium=5d, Slow=10d, Structural=40d half-lives with strict max-age cutoffs."""
    # Dec 17 is Thursday; Dec 15 is 2 XNYS sessions prior (Dec 16=1, Dec 15=2).
    t_2d = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)
    events = [
        CatalystEventInput("e_fast", "analyst_downgrade", -1, t_2d),
        CatalystEventInput("e_med", "commercial_commitment", 1, t_2d),
        CatalystEventInput("e_slow", "earnings_beat", 1, t_2d),
        CatalystEventInput("e_struct", "financing_dilution", -1, t_2d),
        # Older than fast max_age=5 sessions (Nov 30 is >10 XNYS sessions before Dec 17).
        CatalystEventInput("e_expired_fast", "analyst_downgrade", -1, datetime(2026, 11, 30, 15, 0, tzinfo=UTC)),
    ]
    summary = compute_catalyst_decay_summary(
        events,
        decision_date=DEC_17,
        cutoff_utc=CUTOFF_DEC17,
    )
    by_id = {ev.event_id: ev for ev in summary.scored_events}
    assert "e_expired_fast" not in by_id
    assert by_id["e_fast"].age_sessions == 2
    assert by_id["e_fast"].time_weight == pytest.approx(2.0 ** (-2.0 / 1.5))
    assert by_id["e_fast"].status == "unavailable"
    assert by_id["e_med"].time_weight == pytest.approx(2.0 ** (-2.0 / 5.0))
    assert by_id["e_slow"].time_weight == pytest.approx(2.0 ** (-2.0 / 10.0))
    assert by_id["e_struct"].time_weight == pytest.approx(2.0 ** (-2.0 / 40.0))
    assert by_id["e_struct"].status == "structural_no_waiver"
    assert summary.hard_negative_catalyst_active is True
    # Missing bars leave absorption fields explicitly None (never zero-filled).
    assert by_id["e_fast"].post_event_excess_return is None
    assert by_id["e_fast"].absorption_in_atr is None


def test_syndication_burst_collapses_to_single_episode() -> None:
    """Five rewrites of the same downgrade within 1 session collapse into 1 episode anchored at earliest time."""
    t0 = datetime(2026, 12, 16, 14, 0, tzinfo=UTC)
    events = [
        CatalystEventInput(f"dup_{i}", "analyst_downgrade", -1, t0 + timedelta(minutes=15 * i))
        for i in range(5)
    ]
    closes = {date(2026, 12, 15): 100.0, date(2026, 12, 16): 93.0, DEC_17: 103.0}
    spy = {date(2026, 12, 15): 100.0, date(2026, 12, 16): 100.5, DEC_17: 102.0}
    summary = compute_catalyst_decay_summary(
        events,
        decision_date=DEC_17,
        cutoff_utc=CUTOFF_DEC17,
        stock_closes=closes,
        benchmark_closes=spy,
        atr_by_date={date(2026, 12, 15): 0.04},
    )
    assert len(summary.scored_events) == 1
    ev = summary.scored_events[0]
    assert ev.episode_article_count == 5
    assert ev.available_at_utc == t0
    assert ev.relative_recovery is True
    assert ev.status == "absorbed_relative_recovery"
    # Even with 5 syndicated articles, soft weight stays ~0.095 (< 0.50).
    assert summary.soft_negative_weight == pytest.approx((2.0 ** (-1.0 / 1.5)) * 0.15)
    assert summary.soft_negative_weight < 0.50


def test_fast_downgrade_absorbed_by_price_drop_prevents_bottom_sell() -> None:
    """1-day-old analyst downgrade that already caused a -2.0x ATR drop is attenuated below hard-sell threshold."""
    t_prev = datetime(2026, 12, 16, 14, 0, tzinfo=UTC)
    closes = {date(2026, 12, 15): 100.0, date(2026, 12, 16): 92.0, DEC_17: 92.0}
    spy = {date(2026, 12, 15): 100.0, date(2026, 12, 16): 100.0, DEC_17: 100.0}
    summary = compute_catalyst_decay_summary(
        [CatalystEventInput("dg1", "analyst_downgrade", -1, t_prev)],
        decision_date=DEC_17,
        cutoff_utc=CUTOFF_DEC17,
        stock_closes=closes,
        benchmark_closes=spy,
        atr_by_date={date(2026, 12, 15): 0.04},
    )
    ev = summary.scored_events[0]
    assert ev.age_sessions == 1
    assert ev.absorption_in_atr == pytest.approx(-2.0)
    assert ev.status == "absorbed_price_move"
    assert summary.soft_negative_weight < 0.50
    sig = evaluate_catalyst_news_signal(
        negative_news_flag=True,
        hard_negative_news_flag=summary.hard_negative_catalyst_active,
        soft_negative_news_weight=summary.soft_negative_weight,
        absorbed_catalyst_reasons=summary.absorbed_reasons,
    )
    assert sig.state == "NEUTRAL"
    assert sig.negative_news_or_filing_trigger is False
    assert any("Absorbed/decayed catalyst" in r for r in sig.reasons)


def test_slow_pead_earnings_beat_not_inverted_while_structural_dilution_never_waived() -> None:
    """PEAD earnings continuation stays full weight; structural dilution stays hard sell even after +8% bounce."""
    t_prev = datetime(2026, 12, 16, 14, 0, tzinfo=UTC)
    closes = {date(2026, 12, 15): 100.0, date(2026, 12, 16): 106.0, DEC_17: 108.0}
    spy = {date(2026, 12, 15): 100.0, date(2026, 12, 16): 100.0, DEC_17: 100.0}
    atr = {date(2026, 12, 15): 0.04}

    pead = compute_catalyst_decay_summary(
        [CatalystEventInput("eb1", "earnings_beat", 1, t_prev)],
        decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
        stock_closes=closes, benchmark_closes=spy, atr_by_date=atr,
    )
    assert pead.scored_events[0].absorption_weight == pytest.approx(1.0)
    assert pead.scored_events[0].status == "active"

    # Market rejects an earnings beat (-1.5x ATR drop) -> attenuated to 0.35.
    rejected = compute_catalyst_decay_summary(
        [CatalystEventInput("eb2", "earnings_beat", 1, t_prev)],
        decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
        stock_closes={date(2026, 12, 15): 100.0, date(2026, 12, 16): 95.0, DEC_17: 94.0},
        benchmark_closes=spy, atr_by_date=atr,
    )
    assert rejected.scored_events[0].absorption_weight == pytest.approx(0.35)
    assert rejected.scored_events[0].status == "rejected_by_price"

    # Structural financing dilution stays hard negative even on a +8% bounce.
    struct = compute_catalyst_decay_summary(
        [CatalystEventInput("dil1", "financing_dilution", -1, t_prev)],
        decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
        stock_closes=closes, benchmark_closes=spy, atr_by_date=atr,
    )
    assert struct.scored_events[0].absorption_weight == pytest.approx(1.0)
    assert struct.scored_events[0].status == "structural_no_waiver"
    assert struct.hard_negative_catalyst_active is True
    sig = evaluate_catalyst_news_signal(
        hard_negative_news_flag=struct.hard_negative_catalyst_active,
        soft_negative_news_weight=struct.soft_negative_weight,
    )
    assert sig.state == "NEGATIVE_SELL"


def test_strict_causality_future_poison_is_ignored() -> None:
    """Mutating bars or articles strictly after cutoff_utc must yield bit-for-bit identical output."""
    t_prev = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)
    base_articles = [_article("dg", "MU", "Wells Fargo downgrades MU to Sell", t_prev)]
    poison_articles = [
        *base_articles,
        _article("fut1", "MU", "MU cuts full-year guidance and misses earnings", CUTOFF_DEC17 + timedelta(seconds=1)),
    ]
    base_bars = pd.DataFrame([
        {"symbol": "MU", "date": date(2026, 12, 15), "close": 100.0},
        {"symbol": "MU", "date": date(2026, 12, 16), "close": 95.0},
        {"symbol": "MU", "date": DEC_17, "close": 102.0},
        {"symbol": "SPY", "date": date(2026, 12, 15), "close": 100.0},
        {"symbol": "SPY", "date": date(2026, 12, 16), "close": 100.0},
        {"symbol": "SPY", "date": DEC_17, "close": 101.0},
    ])
    base_bars["available_at_utc"] = [resolve_xnys_session_clock(d).session_close_utc for d in base_bars["date"]]
    poison_bars = pd.concat([
        base_bars,
        pd.DataFrame([
            {"symbol": "MU", "date": date(2026, 12, 18), "close": 10.0},
            {"symbol": "SPY", "date": date(2026, 12, 18), "close": 500.0},
        ]),
    ], ignore_index=True)

    clean = enrich_news_summaries_with_decay(
        summarize_causal_news_by_ticker(base_articles, decision_cutoff_utc=CUTOFF_DEC17),
        bars_df=base_bars, industries={}, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )["MU"].decay_summary
    poisoned = enrich_news_summaries_with_decay(
        summarize_causal_news_by_ticker(poison_articles, decision_cutoff_utc=CUTOFF_DEC17),
        bars_df=poison_bars, industries={}, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )["MU"].decay_summary
    assert clean is not None and poisoned is not None
    assert clean.to_dict() == poisoned.to_dict()


def test_stale_news_beyond_5d_does_not_trigger_hard_sell_override() -> None:
    """Routine regulatory/lawsuit news older than 5 sessions must not hold open a 60d hard sell."""
    t_old = datetime(2026, 11, 18, 15, 0, tzinfo=UTC)  # ~20 XNYS sessions prior to Dec 17
    summary = compute_catalyst_decay_summary(
        [CatalystEventInput("reg1", "lawsuit_regulatory", -1, t_old)],
        decision_date=DEC_17,
        cutoff_utc=CUTOFF_DEC17,
    )
    assert summary.scored_events[0].age_sessions > 5
    assert summary.hard_negative_catalyst_active is False
    assert any("Stale news lawsuit_regulatory" in r for r in summary.absorbed_reasons)
    sig = evaluate_catalyst_news_signal(
        hard_negative_news_flag=summary.hard_negative_catalyst_active,
        soft_negative_news_weight=summary.soft_negative_weight,
        absorbed_catalyst_reasons=summary.absorbed_reasons,
    )
    assert sig.state == "NEUTRAL"


def test_decay_bars_reject_naive_timestamps_and_accept_mixed_iso8601_precision() -> None:
    t_prev = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)
    raw_news = summarize_causal_news_by_ticker(
        [_article("dg1", "MU", "Wells Fargo downgrades MU to Sell", t_prev)],
        decision_cutoff_utc=CUTOFF_DEC17,
    )
    bars_naive = pd.DataFrame([
        {"symbol": "MU", "date": date(2026, 12, 15), "close": 100.0, "available_at_utc": "2026-12-15T21:00:00Z"},
        {"symbol": "MU", "date": date(2026, 12, 16), "close": 93.0, "available_at_utc": "2026-12-16T16:00:00.250000-05:00"},
        {"symbol": "MU", "date": DEC_17, "close": 110.0, "available_at_utc": "2026-12-17T21:00:00"},
        {"symbol": "SPY", "date": date(2026, 12, 15), "close": 100.0, "available_at_utc": "2026-12-15T21:00:00Z"},
        {"symbol": "SPY", "date": date(2026, 12, 16), "close": 100.0, "available_at_utc": "2026-12-16T16:00:00.250000-05:00"},
        {"symbol": "SPY", "date": DEC_17, "close": 101.0, "available_at_utc": "2026-12-17T21:00:00.000000Z"},
    ])
    ds_naive = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars_naive, industries={}, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )["MU"].decay_summary
    assert ds_naive is not None and ds_naive.scored_events[0].relative_recovery is None

    bars_mixed = bars_naive.copy()
    bars_mixed.loc[2, "available_at_utc"] = "2026-12-17T21:00:00.123456Z"
    late = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars_mixed, industries={}, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )["MU"].decay_summary
    assert late is not None and late.scored_events[0].post_event_return is None
    bars_mixed.loc[2, "available_at_utc"] = "2026-12-17T16:00:00-05:00"
    ds_mixed = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars_mixed, industries={}, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )["MU"].decay_summary
    assert ds_mixed is not None
    assert ds_mixed.scored_events[0].post_event_excess_return == pytest.approx(0.09)
    assert ds_mixed.scored_events[0].relative_recovery is True
