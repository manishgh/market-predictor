"""Unit tests for the pure Two-Signal Engine (technical + catalyst/news)."""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pytest

from market_predictor.research_lane.two_signal_engine import (
    CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
    CatalystNewsSignal,
    ContinuousMomentumTwoSignalEstimator,
    TechnicalSignal,
    TwoSignalDecision,
    combine_two_signals,
    compute_continuous_momentum_scores,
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


def test_continuous_momentum_estimator_ranking_penalties_nan_and_joblib(tmp_path: Path) -> None:
    feature_names = (
        *CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
        "ind_rsi_14",
        "px_reversal_5d",
        "px_idio_vol_60d",
    )
    est = ContinuousMomentumTwoSignalEstimator(feature_names=feature_names)

    # Row 0: Strong momentum uptrend stock (high RSI, negative reversal, high vol -> must be ignored)
    # Row 1: Oversold low-vol laggard (low momentum, oversold RSI, strong reversal, low vol -> must lose to Row 0)
    # Row 2: Strong momentum stock below SMA50 & SMA200 -> penalized below Row 0
    # Row 3: Strong momentum stock with dilutive offering flag -> penalized below Row 0
    # Row 4: Strong momentum stock with accounting distress flag -> penalized below Row 0
    # Row 5: Missing all momentum features -> must stay np.nan (never 0.0)
    x = np.asarray(
        [
            [0.45, 0.40, 0.48, 0.12, 0.25, 0.0, 0.0, 0.90, -0.45, 0.45],
            [-0.35, -0.30, -0.40, 0.02, 0.05, 0.0, 0.0, -0.45, 0.45, -0.45],
            [0.45, 0.40, 0.48, -0.10, -0.15, 0.0, 0.0, 0.50, 0.00, 0.00],
            [0.45, 0.40, 0.48, 0.12, 0.25, 1.0, 0.0, 0.50, 0.00, 0.00],
            [0.45, 0.40, 0.48, 0.12, 0.25, 0.0, 1.0, 0.50, 0.00, 0.00],
            [np.nan, np.nan, np.nan, 0.10, 0.10, 0.0, 0.0, 0.50, 0.50, 0.50],
        ],
        dtype=np.float64,
    )
    y = np.asarray([0.1, -0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    fitted = est.fit(x, y)
    assert fitted is est

    preds = fitted.predict(x)
    assert preds.shape == (6,)
    assert preds[0] > preds[1]
    assert preds[0] > preds[2]
    assert preds[0] > preds[3]
    assert preds[0] > preds[4]
    assert np.isnan(preds[5])

    # Changing RSI, reversal, and low-vol columns must produce bit-identical scores.
    x_perturbed = x.copy()
    x_perturbed[:, 7:] = -99.0
    np.testing.assert_array_equal(preds, fitted.predict(x_perturbed))

    # Joblib serialization round-trip must be bit-identical.
    model_path = tmp_path / "cm_est.joblib"
    joblib.dump(fitted, model_path)
    loaded = joblib.load(model_path)
    assert isinstance(loaded, ContinuousMomentumTwoSignalEstimator)
    np.testing.assert_array_equal(preds, loaded.predict(x))


def test_compute_continuous_momentum_scores_causality_and_ordering() -> None:
    n_sess = 270
    n_sec = 4
    t = np.arange(n_sess, dtype=np.float64)
    # Sec 0: strong steady uptrend; Sec 1: mild uptrend; Sec 2: flat; Sec 3: downtrend
    close = np.column_stack(
        [
            100.0 * np.exp(0.0020 * t),
            100.0 * np.exp(0.0008 * t),
            np.full(n_sess, 100.0, dtype=np.float64),
            100.0 * np.exp(-0.0012 * t),
        ]
    )
    eligible = np.ones((n_sess, n_sec), dtype=bool)
    eligible[:, 2] = True

    res = compute_continuous_momentum_scores(close, eligible, sma50_window=50, sma200_window=200)

    # Warm-up rows (< 252) must stay NaN for composite score; SMA50 warm-up (< 49) stays NaN.
    assert np.all(np.isnan(res.score[:252, :]))
    assert np.all(np.isnan(res.above_sma50[:49, :]))
    assert np.all(np.isnan(res.above_sma200[:199, :]))

    # At row 260: Sec 0, 1, 2 are all tied at prox_52w=1.0 (avg rank 0.75), while ret_126 & ret_252
    # rank Sec 0 (1.0) > Sec 1 (0.75) > Sec 2 (0.50) > Sec 3 (0.25).
    row = 260
    assert res.score[row, 0] == pytest.approx((1.0 + 1.0 + 0.75) / 3.0)
    assert res.score[row, 0] > res.score[row, 1] > res.score[row, 2] > res.score[row, 3]
    assert res.above_sma50[row, 0] == 1.0
    assert res.above_sma200[row, 0] == 1.0
    assert res.above_sma50[row, 3] == 0.0
    assert res.above_sma200[row, 3] == 0.0

    # Strict causality: poisoning prices after row 260 leaves rows <= 260 bit-identical.
    poisoned = close.copy()
    poisoned[row + 1 :, :] *= 5.0
    res_poison = compute_continuous_momentum_scores(poisoned, eligible, sma50_window=50, sma200_window=200)
    np.testing.assert_array_equal(res.score[: row + 1, :], res_poison.score[: row + 1, :])
    np.testing.assert_array_equal(res.above_sma50[: row + 1, :], res_poison.above_sma50[: row + 1, :])
    np.testing.assert_array_equal(res.above_sma200[: row + 1, :], res_poison.above_sma200[: row + 1, :])
