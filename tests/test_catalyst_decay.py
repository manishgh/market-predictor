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
from market_predictor.cohorts.shadow.live_cohort_scorers import score_catalyst_earnings_live
from market_predictor.cohorts.shadow.live_data_loader import LiveSnapshotInputs
from market_predictor.cohorts.shadow.live_market_metrics import (
    LiveTickerMetrics,
    summarize_causal_news_by_ticker,
)
from market_predictor.cohorts.shadow.live_risk_guards_loader import LiveMacroState
from market_predictor.cohorts.shadow.market_context import market_context
from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.features.signals.catalyst_signal import evaluate_catalyst_news_signal
from market_predictor.features.signals.technical_signal import TechnicalSignal
from market_predictor.features.signals.two_signal_evaluator import combine_two_signals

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


def test_mu_and_nke_dec17_end_to_end_replay() -> None:
    """MU absorbed downgrade + Apple deal stays BUY; NKE speculative miss is ignored while real miss sells."""
    t_prev = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)
    t_day = datetime(2026, 12, 17, 15, 0, tzinfo=UTC)
    articles = [
        _article("m1", "MU", "Wells Fargo downgrades Micron to Equalweight on supply concerns", t_prev),
        _article("m2", "MU", "Wedbush cuts price target on MU to $1,200, maintains Outperform", t_day),
        _article(
            "m3", "MU",
            "Micron and Apple expand strategic partnership with $8.5 billion purchase commitment",
            t_day,
        ),
        _article("n1", "NKE", "Oppenheimer anticipates an earnings miss for Nike ahead of Q2 results", t_day),
        _article("n2", "NKE", "Telsey maintains Hold, reduces price target on Nike to $35", t_day),
    ]
    bars = pd.DataFrame([
        {"symbol": tk, "date": d, "available_at_utc": resolve_xnys_session_clock(d).session_close_utc,
         "open": p, "high": p * 1.02, "low": p * 0.98, "close": p, "volume": 1e6}
        for tk, prices in (
            ("MU", [100.0, 95.0, 104.5]),
            ("NVDA", [100.0, 100.0, 103.0]),
            ("AMD", [100.0, 100.0, 102.0]),
            ("AVGO", [100.0, 100.0, 102.5]),
            ("NKE", [33.5, 33.6, 33.85]),
            ("SPY", [100.0, 100.0, 102.9]),
        )
        for d, p in zip((date(2026, 12, 15), date(2026, 12, 16), DEC_17), prices, strict=True)
    ])
    industries = {"MU": "semiconductors", "NVDA": "semiconductors", "AMD": "semiconductors", "AVGO": "semiconductors", "NKE": "footwear"}
    raw_news = summarize_causal_news_by_ticker(articles, decision_cutoff_utc=CUTOFF_DEC17)
    enriched = enrich_news_summaries_with_decay(
        raw_news, bars_df=bars, industries=industries, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )

    mu = enriched["MU"]
    assert mu.decay_summary is not None
    assert mu.hard_negative_news_flag is False
    assert mu.soft_negative_news_weight is not None and mu.soft_negative_news_weight < 0.50
    assert mu.net_decayed_catalyst_score is not None and mu.net_decayed_catalyst_score > 0.5
    dg_ev = next(e for e in mu.decay_summary.scored_events if e.category == "analyst_downgrade")
    assert dg_ev.benchmark_used == "industry_peers"
    assert dg_ev.relative_recovery is True

    tech_buy = TechnicalSignal(score=0.9, momentum_rank_pct=0.92, above_sma50=True, above_sma200=True, action="BUY", reason="Strong trend")
    mu_cat = evaluate_catalyst_news_signal(
        negative_news_flag=mu.negative_news_flag,
        positive_news_flag=mu.positive_news_flag,
        hard_negative_news_flag=mu.hard_negative_news_flag,
        soft_negative_news_weight=mu.soft_negative_news_weight,
        absorbed_catalyst_reasons=mu.decay_summary.absorbed_reasons,
    )
    assert mu_cat.state == "POSITIVE"
    assert combine_two_signals(tech_buy, mu_cat).combined_action == "BUY"

    ctx = market_context(
        {"MU": 0.045, "NVDA": 0.03, "AMD": 0.02, "AVGO": 0.025, "SPY": 0.029},
        industries,
        enriched,
        cutoff=CUTOFF_DEC17,
    )
    assert ctx["MU"]["signal"] == "positive_market_and_catalysts"
    assert ctx["MU"]["catalyst_decay"] is not None

    nke = enriched["NKE"]
    assert nke.hard_negative_news_flag is False
    assert nke.soft_negative_news_weight == pytest.approx(0.0)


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


def test_live_earnings_scorer_ignores_absorbed_downgrade_but_vetoes_guidance_cut() -> None:
    """An absorbed prior downgrade must not veto a fresh Big Double Beat; a guidance cut still vetoes."""
    t_prev = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)
    t_day = datetime(2026, 12, 17, 13, 0, tzinfo=UTC)
    articles = [
        _article("dg1", "MU", "Wells Fargo downgrades Micron to Sell", t_prev),
        _article(
            "beat1", "MU",
            "Micron reports Q1 EPS of $2.50 beating $2.00 estimate by 25%, revenue beats by 8% and raises guidance",
            t_day,
        ),
        _article("cut1", "NKE", "Nike misses Q2 earnings and cuts full-year guidance", t_day),
    ]
    bars = pd.DataFrame([
        {"symbol": tk, "date": d, "available_at_utc": resolve_xnys_session_clock(d).session_close_utc, "close": p}
        for tk, prices in (("MU", [100.0, 94.0, 108.0]), ("NKE", [40.0, 40.0, 36.0]), ("SPY", [100.0, 100.0, 101.0]))
        for d, p in zip((date(2026, 12, 15), date(2026, 12, 16), DEC_17), prices, strict=True)
    ])
    enriched = enrich_news_summaries_with_decay(
        summarize_causal_news_by_ticker(articles, decision_cutoff_utc=CUTOFF_DEC17),
        bars_df=bars, industries={}, decision_date=DEC_17, cutoff_utc=CUTOFF_DEC17,
    )
    metrics = {
        "MU": LiveTickerMetrics(
            ref_close_usd=108.0, median_dollar_volume_20d=2e9, atr_14_pct=0.04,
            above_sma50=True, above_sma200=True, day1_gap_pct=0.06,
            day1_intraday_follow_through=0.01, day1_close_location=0.80,
            day1_high_usd=109.0, day1_low_usd=105.0, day1_midpoint_usd=107.0,
            bars_available=True, has_decision_day_bar=True,
        ),
        "NKE": LiveTickerMetrics(
            ref_close_usd=36.0, median_dollar_volume_20d=1e9, atr_14_pct=0.04,
            above_sma50=False, above_sma200=False, day1_gap_pct=-0.08,
            day1_intraday_follow_through=-0.02, day1_close_location=0.15,
            bars_available=True, has_decision_day_bar=True,
        ),
    }
    inputs = LiveSnapshotInputs(
        decision_date=DEC_17, intended_entry_date=date(2026, 12, 18),
        prior_session_date=date(2026, 12, 16), session_after_entry_date=date(2026, 12, 21),
        screener_df=pd.DataFrame(), screener_audit={}, sp500_tickers=frozenset({"MU", "NKE"}),
        sp500_meta={}, excluded_tickers=frozenset(), exclusions_sha256=None,
        macro_state=LiveMacroState(
            decision_date=DEC_17, available=True, reason="ok", input_sha256={"test": "0" * 64},
            vix_backwardation=False, macro_2of3_stress=False,
        ),
        finra_dtc_by_symbol={}, finra_dtc_veto_symbols=frozenset(), finra_audit={},
        metrics_by_ticker=metrics, news_by_ticker=enriched, bars_source="test", bars_audit={},
    )
    screener = {
        "MU": {
            "earnings_date": "2026-12-17", "earnings_session": "BMO",
            "sector": "Technology", "industry": "Semiconductors", "eps_surprise_pct": 18.0,
        },
        "NKE": {
            "earnings_date": "2026-12-17", "earnings_session": "BMO",
            "sector": "Consumer Cyclical", "industry": "Footwear", "eps_surprise_pct": -12.0,
        },
    }
    scored, _ = score_catalyst_earnings_live(inputs, top_k=5, screener_by_tk=screener)
    by_tk = {r["ticker"]: r for r in scored}
    assert by_tk["MU"]["combined_signal_action"] in {"BUY_POST_EARNINGS_DRIFT", "BUY_PULLBACK_EARNINGS_CONFIRMATION"}
    assert by_tk["MU"]["catalyst_news_signal"]["state"] == "POSITIVE"
    assert by_tk["NKE"]["combined_signal_action"] == "VETO_NEGATIVE_CATALYST"
    assert by_tk["NKE"]["catalyst_news_signal"]["state"] == "NEGATIVE_SELL"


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
