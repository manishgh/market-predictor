"""Unit tests for the pure Two-Signal Engine (technical + catalyst/news)."""
from __future__ import annotations

import math

import pytest

from market_predictor.features.signals import evaluate_catalyst_news_signal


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
