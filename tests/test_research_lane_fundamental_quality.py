"""Unit and causality tests for Fundamental Quality, Positive News Precursor Booster, and Post-Earnings Momentum."""

from __future__ import annotations

import numpy as np
import pytest

from market_predictor.research_lane.fundamental_quality import (
    FundamentalSignal,
    compute_fundamental_quality_matrices,
    evaluate_earnings_momentum_signal,
    evaluate_fundamental_signal,
    evaluate_positive_precursor_boost,
    summarize_precursor_categories,
)
from market_predictor.research_lane.fundamentals import FundamentalResult


def test_fundamental_signal_preserves_explicit_none_and_flags_hygiene_violations() -> None:
    empty = evaluate_fundamental_signal()
    assert empty.hygiene_ok is None
    assert empty.fundamental_growth_rank is None
    assert len(empty.unavailable_metrics) == 7

    diluter = evaluate_fundamental_signal(
        operating_profitability=0.18,
        net_share_issuance=0.14,
        earnings_surprise=1.2,
        fundamental_growth_rank=0.82,
    )
    assert diluter.hygiene_ok is False
    assert "dilution" in diluter.summary.lower()
    assert "free_cash_flow_yield" in diluter.unavailable_metrics

    healthy = evaluate_fundamental_signal(
        operating_profitability=0.22,
        free_cash_flow_yield=0.05,
        gross_profit_to_assets=0.38,
        accruals=-0.02,
        net_share_issuance=-0.01,
        earnings_surprise=1.5,
        revenue_surprise=1.1,
        fundamental_growth_rank=0.88,
        fundamental_quality_rank=0.91,
    )
    assert healthy.hygiene_ok is True
    assert healthy.unavailable_metrics == ()
    assert healthy.to_dict()["fundamental_growth_rank"] == pytest.approx(0.88)


def test_compute_fundamental_quality_matrices_is_strictly_cross_sectional_causal() -> None:
    shape = (4, 3)
    base_vals = {
        "earnings_surprise": np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0]]),
        "revenue_surprise": np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0]]),
        "gross_profit_to_assets": np.array([[0.2, 0.3, 0.4], [0.2, 0.3, 0.4], [0.4, 0.2, 0.3], [0.3, 0.4, 0.2]]),
        "free_cash_flow_yield": np.array([[0.01, 0.03, 0.05], [0.01, 0.03, 0.05], [0.05, 0.01, 0.03], [0.03, 0.05, 0.01]]),
        "operating_profitability": np.array([[-0.05, 0.10, 0.25], [-0.05, 0.10, 0.25], [0.20, 0.10, 0.05], [0.10, 0.20, 0.30]]),
        "accruals": np.array([[0.10, 0.0, -0.05], [0.10, 0.0, -0.05], [-0.05, 0.10, 0.0], [0.0, -0.05, 0.10]]),
        "net_share_issuance": np.array([[0.12, 0.01, -0.02], [0.12, 0.01, -0.02], [0.0, 0.02, 0.01], [0.01, 0.0, 0.0]]),
    }
    elig = np.ones(shape, dtype=bool)
    res_clean = FundamentalResult(
        values=base_vals,
        reasons={},
        split_blanked=np.zeros(shape, dtype=bool),
        share_tag=np.zeros(shape, dtype=np.int8),
        reaction_source_event=np.full(shape, -1, dtype=np.int64),
    )
    out_clean = compute_fundamental_quality_matrices(res_clean, elig)

    # Future poison check: overwrite row 3 dramatically; rows 0..2 must remain bit-identical
    poisoned_vals = {k: v.copy() for k, v in base_vals.items()}
    for arr in poisoned_vals.values():
        arr[3, :] = [999.0, -999.0, 500.0]
    res_poison = FundamentalResult(
        values=poisoned_vals,
        reasons={},
        split_blanked=np.zeros(shape, dtype=bool),
        share_tag=np.zeros(shape, dtype=np.int8),
        reaction_source_event=np.full(shape, -1, dtype=np.int64),
    )
    out_poison = compute_fundamental_quality_matrices(res_poison, elig)

    np.testing.assert_array_equal(out_clean.fundamental_growth_rank[:3], out_poison.fundamental_growth_rank[:3])
    np.testing.assert_array_equal(out_clean.fundamental_quality_rank[:3], out_poison.fundamental_quality_rank[:3])
    assert bool(out_clean.hygiene_ok[0, 0]) is False  # op_prof < 0 & share_iss > 8%
    assert bool(out_clean.hygiene_ok[0, 2]) is True


def test_positive_precursor_boost_respects_missingness_and_caps_at_max_boost() -> None:
    unqueried = evaluate_positive_precursor_boost(category_counts_21d=None, news_queried=False)
    assert unqueried.precursor_event_score is None
    assert unqueried.rank_boost == 0.0

    counts = summarize_precursor_categories(["analyst_upgrade", "contract_win", "other_material"])
    assert counts == {"analyst_upgrade": 1, "contract_win": 1}

    boosted = evaluate_positive_precursor_boost(category_counts_21d=counts, news_queried=True, max_boost=0.05)
    assert boosted.precursor_event_score == pytest.approx(3.0)
    assert boosted.rank_boost == pytest.approx(0.05)
    assert set(boosted.matched_categories) == {"analyst_upgrade", "contract_win"}


def test_earnings_momentum_signal_blocks_overnight_binary_and_qualifies_post_earnings_drift() -> None:
    fund_ok: FundamentalSignal = evaluate_fundamental_signal(
        operating_profitability=0.20,
        net_share_issuance=0.01,
        fundamental_growth_rank=0.72,
    )
    overnight = evaluate_earnings_momentum_signal(
        phase="pre_earnings_overnight",
        momentum_rank_pct=0.90,
        fundamental_signal=fund_ok,
    )
    assert overnight.action == "AVOID_OVERNIGHT_BINARY"

    post_buy = evaluate_earnings_momentum_signal(
        phase="post_earnings",
        signed_gap=0.045,
        momentum_rank_pct=0.80,
        fundamental_signal=fund_ok,
        precursor_boost=0.05,
    )
    assert post_buy.action == "BUY_POST_EARNINGS_DRIFT"

    post_veto = evaluate_earnings_momentum_signal(
        phase="post_earnings",
        signed_gap=0.045,
        momentum_rank_pct=0.80,
        fundamental_signal=fund_ok,
        negative_catalyst_veto=True,
    )
    assert post_veto.action == "VETO_NEGATIVE_CATALYST"

    guidance_cut_veto = evaluate_earnings_momentum_signal(
        phase="post_earnings",
        signed_gap=0.05,
        momentum_rank_pct=0.85,
        fundamental_signal=fund_ok,
        guidance_cut=True,
        earnings_beat=True,
    )
    assert guidance_cut_veto.action == "VETO_NEGATIVE_CATALYST"
    assert guidance_cut_veto.guidance_cut is True

    faded_uptrend = evaluate_earnings_momentum_signal(
        phase="post_earnings",
        signed_gap=0.04,
        momentum_rank_pct=0.85,
        fundamental_signal=fund_ok,
        day1_gap_held=False,
    )
    assert faded_uptrend.action == "WATCH"

    pullback_fund = evaluate_fundamental_signal(
        operating_profitability=0.25,
        net_share_issuance=0.0,
        fundamental_growth_rank=0.40,
        fundamental_quality_rank=0.85,
    )
    # Without Day-1 hold confirmation, pulled-back bounce stays WATCH (avoiding trapped-seller fade)
    pullback_unconfirmed = evaluate_earnings_momentum_signal(
        phase="post_earnings",
        signed_gap=0.06,
        momentum_rank_pct=0.35,
        fundamental_signal=pullback_fund,
        pullback_from_3m_high=-0.14,
        day1_gap_held=False,
        day1_close_location=0.25,
    )
    assert pullback_unconfirmed.action == "WATCH"

    # With Day-1 gap held AND strong close near high, pulled-back quality rebound confirms!
    pullback_confirmed = evaluate_earnings_momentum_signal(
        phase="post_earnings",
        signed_gap=0.06,
        momentum_rank_pct=0.35,
        fundamental_signal=pullback_fund,
        pullback_from_3m_high=-0.14,
        day1_gap_held=True,
        day1_close_location=0.82,
        guidance_raise=True,
    )
    assert pullback_confirmed.action == "BUY_PULLBACK_EARNINGS_CONFIRMATION"
    assert pullback_confirmed.to_dict()["day1_gap_held"] is True
