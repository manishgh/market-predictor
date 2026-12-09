"""Unit tests for the pure Two-Signal Engine (technical + catalyst/news)."""
from __future__ import annotations

import math

import pytest

from market_predictor.research_lane.two_signal_engine import (
    CatalystNewsSignal,
    TechnicalSignal,
    TwoSignalDecision,
    combine_two_signals,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)


def test_technical_signal_unavailable_preserves_none_and_handles_non_finite() -> None:
    sig_none = evaluate_technical_signal(score=None, momentum_rank_pct=None)
    assert sig_none.action == "UNAVAILABLE"
    assert sig_none.score is None
    assert sig_none.momentum_rank_pct is None
    assert sig_none.above_sma50 is None
    assert sig_none.above_sma200 is None
    assert sig_none.to_dict() == {
        "score": None,
        "momentum_rank_pct": None,
        "above_sma50": None,
        "above_sma200": None,
        "action": "UNAVAILABLE",
        "reason": sig_none.reason,
    }

    sig_nan = evaluate_technical_signal(score=float("nan"), momentum_rank_pct=float("inf"))
    assert sig_nan.action == "UNAVAILABLE"
    assert sig_nan.score is None
    assert sig_nan.momentum_rank_pct is None


def test_technical_signal_buy_hold_sell_and_sma_filters() -> None:
    buy_sig = evaluate_technical_signal(
        score=0.25,
        momentum_rank_pct=0.90,
        above_sma50=True,
        above_sma200=True,
    )
    assert buy_sig.action == "BUY"
    assert buy_sig.score == pytest.approx(0.25)
    assert buy_sig.momentum_rank_pct == pytest.approx(0.90)

    # Missing SMA flags remain None and do not fail-block a high-rank BUY
    buy_missing_sma = evaluate_technical_signal(
        score=0.10,
        momentum_rank_pct=0.85,
        above_sma50=None,
        above_sma200=None,
    )
    assert buy_missing_sma.action == "BUY"
    assert buy_missing_sma.above_sma50 is None
    assert buy_missing_sma.above_sma200 is None

    # Explicitly below SMA50 or SMA200 defers BUY to HOLD
    hold_below_sma50 = evaluate_technical_signal(
        score=0.20,
        momentum_rank_pct=0.92,
        above_sma50=False,
        above_sma200=True,
    )
    assert hold_below_sma50.action == "HOLD"
    assert "SMA50" in hold_below_sma50.reason

    hold_below_sma200 = evaluate_technical_signal(
        score=0.20,
        momentum_rank_pct=0.92,
        above_sma50=True,
        above_sma200=False,
    )
    assert hold_below_sma200.action == "HOLD"
    assert "SMA200" in hold_below_sma200.reason

    # Mid-band rank -> HOLD; below hold threshold -> SELL
    hold_band = evaluate_technical_signal(score=0.05, momentum_rank_pct=0.70)
    assert hold_band.action == "HOLD"

    sell_low_rank = evaluate_technical_signal(score=0.05, momentum_rank_pct=0.64)
    assert sell_low_rank.action == "SELL"

    # Currently held position uses hold threshold directly
    held_keep = evaluate_technical_signal(
        score=0.30,
        momentum_rank_pct=0.95,
        currently_held=True,
    )
    assert held_keep.action == "HOLD"

    held_exit = evaluate_technical_signal(
        score=0.10,
        momentum_rank_pct=0.50,
        currently_held=True,
    )
    assert held_exit.action == "SELL"


def test_technical_signal_score_only_and_validation() -> None:
    pos_score = evaluate_technical_signal(score=0.01, momentum_rank_pct=None)
    assert pos_score.action == "BUY"
    assert pos_score.momentum_rank_pct is None
    assert "not supplied" in pos_score.reason.lower()

    zero_score = evaluate_technical_signal(score=0.0, momentum_rank_pct=None)
    assert zero_score.action == "SELL"
    assert zero_score.momentum_rank_pct is None

    neg_score = evaluate_technical_signal(score=-0.12, momentum_rank_pct=None)
    assert neg_score.action == "SELL"

    with pytest.raises(ValueError, match="momentum_rank_pct"):
        evaluate_technical_signal(score=0.1, momentum_rank_pct=1.05)
    with pytest.raises(ValueError, match="buy_rank_threshold"):
        evaluate_technical_signal(score=0.1, momentum_rank_pct=0.5, buy_rank_threshold=0.5, hold_rank_threshold=0.7)


def test_catalyst_signal_unavailable_and_explicit_none_preservation() -> None:
    unavail = evaluate_catalyst_news_signal()
    assert unavail.state == "UNAVAILABLE"
    assert unavail.positive_catalyst_score is None
    assert unavail.negative_news_or_filing_trigger is None
    assert unavail.negative_shock_trigger is None
    assert unavail.macro_vix_panic_trigger is None
    assert unavail.binary_biotech is False
    assert len(unavail.reasons) == 1

    # Partial inputs keep unsupplied trigger categories explicitly None
    partial = evaluate_catalyst_news_signal(dilutive_offering=False)
    assert partial.state == "NEUTRAL"
    assert partial.negative_news_or_filing_trigger is False
    assert partial.negative_shock_trigger is None
    assert partial.macro_vix_panic_trigger is None
    assert partial.positive_catalyst_score is None


def test_catalyst_signal_positive_neutral_veto_and_negative_triggers() -> None:
    neutral = evaluate_catalyst_news_signal(
        dilutive_offering=False,
        accounting_distress=False,
        activist_13d=False,
        sec_8k_202_reaction=0.005,
        negative_news_flag=False,
        positive_news_flag=False,
        single_day_excess_return=-0.02,
        volume_ratio_20d=1.2,
        vix_backwardation=False,
    )
    assert neutral.state == "NEUTRAL"
    assert neutral.positive_catalyst_score == pytest.approx(0.0)
    assert neutral.negative_news_or_filing_trigger is False
    assert neutral.negative_shock_trigger is False
    assert neutral.macro_vix_panic_trigger is False

    pos_activist = evaluate_catalyst_news_signal(activist_13d=True)
    assert pos_activist.state == "POSITIVE"
    assert pos_activist.positive_catalyst_score == pytest.approx(1.0)
    assert pos_activist.negative_news_or_filing_trigger is None

    pos_news = evaluate_catalyst_news_signal(positive_news_flag=True)
    assert pos_news.state == "POSITIVE"
    assert pos_news.positive_catalyst_score == pytest.approx(1.0)

    pos_8k = evaluate_catalyst_news_signal(sec_8k_202_reaction=0.035)
    assert pos_8k.state == "POSITIVE"
    assert pos_8k.positive_catalyst_score == pytest.approx(0.035)
    assert pos_8k.negative_news_or_filing_trigger is False

    # Binary biotech triggers NEGATIVE_VETO even if positive catalyst is present
    veto_bio = evaluate_catalyst_news_signal(binary_biotech=True, positive_news_flag=True)
    assert veto_bio.state == "NEGATIVE_VETO"
    assert veto_bio.binary_biotech is True

    # Negative filing / news / 8-K triggers NEGATIVE_SELL (overrides binary_biotech)
    neg_dil = evaluate_catalyst_news_signal(dilutive_offering=True, binary_biotech=True)
    assert neg_dil.state == "NEGATIVE_SELL"
    assert neg_dil.negative_news_or_filing_trigger is True

    neg_distress = evaluate_catalyst_news_signal(accounting_distress=True)
    assert neg_distress.state == "NEGATIVE_SELL"
    assert neg_distress.negative_news_or_filing_trigger is True

    neg_news = evaluate_catalyst_news_signal(negative_news_flag=True)
    assert neg_news.state == "NEGATIVE_SELL"
    assert neg_news.negative_news_or_filing_trigger is True

    neg_8k = evaluate_catalyst_news_signal(sec_8k_202_reaction=-0.05)
    assert neg_8k.state == "NEGATIVE_SELL"
    assert neg_8k.negative_news_or_filing_trigger is True

    # Macro VIX backwardation triggers NEGATIVE_SELL
    vix_panic = evaluate_catalyst_news_signal(vix_backwardation=True)
    assert vix_panic.state == "NEGATIVE_SELL"
    assert vix_panic.macro_vix_panic_trigger is True
    assert vix_panic.negative_news_or_filing_trigger is None
    assert vix_panic.negative_shock_trigger is None


def test_catalyst_negative_shock_threshold_and_volume_ratio() -> None:
    # Exact -7% drop on 2.0x 20d volume -> shock triggered
    shock_exact = evaluate_catalyst_news_signal(
        single_day_excess_return=-0.07,
        volume_ratio_20d=2.0,
    )
    assert shock_exact.negative_shock_trigger is True
    assert shock_exact.state == "NEGATIVE_SELL"

    # Severe drop with unavailable volume ratio -> still triggers fail-closed shock
    shock_no_vol = evaluate_catalyst_news_signal(
        single_day_excess_return=-0.09,
        volume_ratio_20d=None,
    )
    assert shock_no_vol.negative_shock_trigger is True
    assert shock_no_vol.state == "NEGATIVE_SELL"

    # Drop >= 7% but low volume (1.5x < 2.0x) -> not a high-volume shock
    low_vol_drop = evaluate_catalyst_news_signal(
        single_day_excess_return=-0.08,
        volume_ratio_20d=1.5,
    )
    assert low_vol_drop.negative_shock_trigger is False
    assert low_vol_drop.state == "NEUTRAL"

    # Small drop on high volume -> not a shock
    small_drop_high_vol = evaluate_catalyst_news_signal(
        single_day_excess_return=-0.04,
        volume_ratio_20d=3.5,
    )
    assert small_drop_high_vol.negative_shock_trigger is False
    assert small_drop_high_vol.state == "NEUTRAL"

    # Non-finite shock inputs stay unavailable
    nan_shock = evaluate_catalyst_news_signal(
        single_day_excess_return=math.nan,
        volume_ratio_20d=math.nan,
    )
    assert nan_shock.state == "UNAVAILABLE"
    assert nan_shock.negative_shock_trigger is None


def test_combine_two_signals_priority_and_serialization() -> None:
    tech_buy = evaluate_technical_signal(score=0.35, momentum_rank_pct=0.92, above_sma50=True, above_sma200=True)
    tech_hold = evaluate_technical_signal(score=0.10, momentum_rank_pct=0.72)
    tech_sell = evaluate_technical_signal(score=-0.10, momentum_rank_pct=0.25)
    tech_unavail = evaluate_technical_signal(score=None, momentum_rank_pct=None)

    cat_vix = evaluate_catalyst_news_signal(vix_backwardation=True, dilutive_offering=True, binary_biotech=True)
    cat_neg = evaluate_catalyst_news_signal(single_day_excess_return=-0.08, volume_ratio_20d=2.5)
    cat_veto = evaluate_catalyst_news_signal(binary_biotech=True)
    cat_pos = evaluate_catalyst_news_signal(activist_13d=True)
    cat_unavail = evaluate_catalyst_news_signal()

    # 1. Macro VIX panic has highest priority
    d_vix = combine_two_signals(tech_buy, cat_vix)
    assert d_vix.combined_action == "SELL_MACRO_PANIC"

    # 2. Negative news / shock sell overrides technical BUY
    d_neg = combine_two_signals(tech_buy, cat_neg)
    assert d_neg.combined_action == "SELL_NEGATIVE_NEWS"

    # 3. Negative veto blocks technical BUY
    d_veto = combine_two_signals(tech_buy, cat_veto)
    assert d_veto.combined_action == "VETO_NEGATIVE_CATALYST"

    # 4. Technical UNAVAILABLE propagates when catalyst has no override
    d_unavail = combine_two_signals(tech_unavail, cat_pos)
    assert d_unavail.combined_action == "UNAVAILABLE"

    # 5-7. Technical SELL / BUY / HOLD
    assert combine_two_signals(tech_sell, cat_pos).combined_action == "SELL_TECHNICAL"
    d_buy = combine_two_signals(tech_buy, cat_pos)
    assert d_buy.combined_action == "BUY"
    assert combine_two_signals(tech_hold, cat_unavail).combined_action == "HOLD"

    # Frozen dataclasses and JSON-serializable dict structure
    assert isinstance(d_buy, TwoSignalDecision)
    assert isinstance(d_buy.technical_signal, TechnicalSignal)
    assert isinstance(d_buy.catalyst_news_signal, CatalystNewsSignal)
    payload = d_buy.to_dict()
    assert payload["combined_action"] == "BUY"
    assert payload["technical_signal"]["action"] == "BUY"
    assert payload["catalyst_news_signal"]["state"] == "POSITIVE"
    assert isinstance(payload["catalyst_news_signal"]["reasons"], list)
    assert isinstance(payload["explanation"], str) and payload["explanation"]
