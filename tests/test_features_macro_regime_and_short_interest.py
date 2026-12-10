"""Point-in-time causality, future-poison, macro stress, SGOV carry, and short-borrow guard tests."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from market_predictor.core.errors import DataReadinessError
from market_predictor.features.macro_regime import (
    MacroStressConfig,
    build_causal_macro_regime_features,
    compute_cash_carry_daily_returns,
    evaluate_adaptive_macro_stress,
)
from market_predictor.features.short_interest import (
    ShortBorrowGuardConfig,
    build_causal_finra_short_interest_features,
    build_causal_finra_short_volume_features,
    evaluate_short_borrow_eligibility,
)


def _business_dates(start: date, count: int) -> list[date]:
    return [ts.date() for ts in pd.bdate_range(start=start, periods=count)]


def test_macro_regime_future_poison_invariance() -> None:
    days = _business_dates(date(2024, 1, 2), 75)
    cutoff_idx = 59
    cutoff_date = days[cutoff_idx]

    hy_oas = pd.DataFrame(
        {
            "available_date": days,
            "value": [3.0 + 0.01 * i for i in range(len(days))],
        }
    )
    t10y2y = pd.DataFrame(
        {
            "available_date": days,
            "value": [-0.25 + 0.005 * i for i in range(len(days))],
        }
    )
    etf_rows = []
    for i, d in enumerate(days):
        etf_rows.extend(
            [
                {"symbol": "HYG", "available_date": d, "close": 77.0 + 0.02 * i},
                {"symbol": "IEF", "available_date": d, "close": 95.0 - 0.01 * i},
                {"symbol": "RSP", "available_date": d, "close": 160.0 + 0.05 * i},
                {"symbol": "SPY", "available_date": d, "close": 480.0 + 0.25 * i},
            ]
        )
    etf_df = pd.DataFrame(etf_rows)
    vix_df = pd.DataFrame(
        {
            "available_date": days,
            "vix": [15.0 + 0.05 * i for i in range(len(days))],
            "vix3m": [17.0 + 0.02 * i for i in range(len(days))],
        }
    )

    baseline = build_causal_macro_regime_features(
        days,
        fred_hy_oas=hy_oas,
        fred_t10y2y=t10y2y,
        etf_closes=etf_df,
        vix_df=vix_df,
    )

    # Poison every single input strictly AFTER cutoff_date with extreme shocks
    hy_poison = hy_oas.copy()
    hy_poison.loc[hy_poison["available_date"] > cutoff_date, "value"] = 18.5
    t10y2y_poison = t10y2y.copy()
    t10y2y_poison.loc[t10y2y_poison["available_date"] > cutoff_date, "value"] = -4.0
    etf_poison = etf_df.copy()
    etf_poison.loc[etf_poison["available_date"] > cutoff_date, "close"] = 1.0
    vix_poison = vix_df.copy()
    vix_poison.loc[vix_poison["available_date"] > cutoff_date, "vix"] = 85.0

    poisoned = build_causal_macro_regime_features(
        days,
        fred_hy_oas=hy_poison,
        fred_t10y2y=t10y2y_poison,
        etf_closes=etf_poison,
        vix_df=vix_poison,
    )

    base_pre = baseline[baseline["decision_date"] <= cutoff_date].reset_index(drop=True)
    pois_pre = poisoned[poisoned["decision_date"] <= cutoff_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_pre, pois_pre, check_exact=True)

    # Sanity-check after cutoff: poisoned data actually changed post-cutoff values
    assert poisoned.loc[cutoff_idx + 1, "hy_oas_bps"] == pytest.approx(1850.0)


def test_adaptive_macro_stress_two_of_three_confirmation_rules() -> None:
    d = date(2024, 5, 15)

    # 0 of 3 -> RISK_ON
    r0 = evaluate_adaptive_macro_stress(
        decision_date=d,
        vix_to_vix3m_3d_avg=0.92,
        hyg_ief_zscore_20d=0.4,
        hy_oas_change_20d_bps=10.0,
        rsp_spy_below_sma50_flag=False,
    )
    assert r0.recommendation == "RISK_ON"
    assert r0.stress_votes == 0

    # 1 of 3 (VIX only) -> RISK_ON
    r1 = evaluate_adaptive_macro_stress(
        decision_date=d,
        vix_3d_avg=24.0,
        vix3m_3d_avg=21.0,
        hyg_ief_zscore_20d=-0.8,
        hy_oas_change_20d_bps=25.0,
        rsp_spy_below_sma50_flag=False,
    )
    assert r1.vix_term_stress is True
    assert r1.credit_stress is False
    assert r1.stress_votes == 1
    assert r1.recommendation == "RISK_ON"

    # 2 of 3 (VIX + HY OAS widening >= 50 bps) -> ROTATE_TO_SGOV_OR_SPY
    r2_oas = evaluate_adaptive_macro_stress(
        decision_date=d,
        vix_to_vix3m_3d_avg=1.06,
        hyg_ief_zscore_20d=-0.5,
        hy_oas_change_20d_bps=55.0,
        rsp_spy_below_sma50_flag=False,
    )
    assert r2_oas.credit_stress is True
    assert r2_oas.stress_votes == 2
    assert r2_oas.recommendation == "ROTATE_TO_SGOV_OR_SPY"

    # 2 of 3 (HYG/IEF z < -1.5 + RSP/SPY below SMA50, VIX unavailable) -> ROTATE_TO_SGOV_OR_SPY
    r2_credit_breadth = evaluate_adaptive_macro_stress(
        decision_date=d,
        vix_to_vix3m_3d_avg=None,
        hyg_ief_zscore_20d=-1.8,
        rsp_spy_below_sma50_flag=True,
    )
    assert r2_credit_breadth.vix_term_stress is None
    assert r2_credit_breadth.available_signals == 2
    assert r2_credit_breadth.stress_votes == 2
    assert r2_credit_breadth.recommendation == "ROTATE_TO_SGOV_OR_SPY"

    # Custom config respected
    strict_cfg = MacroStressConfig(min_signals_for_stress=3)
    assert (
        evaluate_adaptive_macro_stress(
            decision_date=d,
            vix_to_vix3m_3d_avg=1.08,
            hyg_ief_zscore_20d=-2.0,
            rsp_spy_below_sma50_flag=False,
            config=strict_cfg,
        ).recommendation
        == "RISK_ON"
    )


def test_sgov_cash_carry_pre_launch_nan_honesty_and_future_poison() -> None:
    index = [
        date(2020, 5, 26),
        date(2020, 5, 27),
        date(2020, 5, 28),
        date(2020, 5, 29),
        date(2020, 6, 1),
        date(2020, 6, 2),
    ]
    series = pd.Series([np.nan, np.nan, np.nan, 100.00, 100.02, 100.05], index=index)

    # Default: NO silent 0-coercion when SGOV is absent before May 29, 2020
    res = compute_cash_carry_daily_returns(series)
    assert res.loc[0, "cash_carry_source"] == "unavailable"
    assert bool(res.loc[0, "sgov_available"]) is False
    assert np.isnan(res.loc[0, "sgov_daily_return"])
    assert np.isnan(res.loc[0, "effective_carry_return"])
    # First trading day (2020-05-29) has close but no prior close -> still NaN return
    assert np.isnan(res.loc[3, "sgov_daily_return"])
    # Second trading day (2020-06-01) has exact observed return
    assert bool(res.loc[4, "sgov_available"]) is True
    assert res.loc[4, "cash_carry_source"] == "sgov_observed"
    assert res.loc[4, "sgov_daily_return"] == pytest.approx(0.0002)

    # Explicit fallback_daily_rate=0.0 keeps sgov_daily_return NaN and tags explicit fallback
    res_fb = compute_cash_carry_daily_returns(series, fallback_daily_rate=0.0)
    assert res_fb.loc[0, "cash_carry_source"] == "explicit_fallback_rate"
    assert np.isnan(res_fb.loc[0, "sgov_daily_return"])
    assert res_fb.loc[0, "effective_carry_return"] == pytest.approx(0.0)

    # Future-poison check: poisoning 2020-06-02 produces 0.0 change on <= 2020-06-01
    poisoned = series.copy()
    poisoned.iloc[-1] = 250.0
    res_p = compute_cash_carry_daily_returns(poisoned)
    pd.testing.assert_frame_equal(res.iloc[:5], res_p.iloc[:5], check_exact=True)


def test_finra_short_volume_causality_and_future_poison() -> None:
    days = _business_dates(date(2024, 1, 2), 30)
    rows = []
    for i, d in enumerate(days):
        # FINRA publishes at 22:00 UTC (after 20:00/21:00 UTC close)
        avail = datetime(d.year, d.month, d.day, 22, 0, tzinfo=UTC)
        rows.append(
            {
                "symbol": "AAPL",
                "session_date": d,
                "short_volume": 400 + 5 * i,
                "total_volume": 1000,
                "available_at_utc": avail,
            }
        )
    df = pd.DataFrame(rows)

    # Decision cutoff at 20:00 UTC on days[24] (market close) MUST NOT see days[24] FINRA volume (avail 22:00 UTC)!
    decision_day = days[24]
    close_cutoff = datetime(decision_day.year, decision_day.month, decision_day.day, 20, 0, tzinfo=UTC)
    post_pub_cutoff = datetime(decision_day.year, decision_day.month, decision_day.day, 22, 30, tzinfo=UTC)

    feat_at_close = build_causal_finra_short_volume_features(
        df, decision_cutoffs={decision_day: close_cutoff}
    )
    assert feat_at_close.loc[0, "latest_short_vol_session_date"] == days[23]

    feat_after_pub = build_causal_finra_short_volume_features(
        df, decision_cutoffs={decision_day: post_pub_cutoff}
    )
    assert feat_after_pub.loc[0, "latest_short_vol_session_date"] == days[24]
    assert np.isfinite(feat_after_pub.loc[0, "short_vol_ratio_20d"])
    assert np.isfinite(feat_after_pub.loc[0, "short_vol_ratio_zscore_60d"])

    # Future poison: corrupt every row with available_at_utc > close_cutoff
    poisoned_df = df.copy()
    poisoned_df.loc[poisoned_df["available_at_utc"] > close_cutoff, "short_volume"] = 999
    feat_poisoned = build_causal_finra_short_volume_features(
        poisoned_df, decision_cutoffs={decision_day: close_cutoff}
    )
    pd.testing.assert_frame_equal(feat_at_close, feat_poisoned, check_exact=True)


def test_finra_short_interest_dissemination_causality_and_future_poison() -> None:
    si_df = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "settlement_date": date(2024, 4, 30),
                "dissemination_date": date(2024, 5, 9),
                "current_short_position_quantity": 100_000_000,
                "average_daily_volume_quantity": 50_000_000,
            },
            {
                "symbol": "AAPL",
                "settlement_date": date(2024, 5, 15),
                "dissemination_date": date(2024, 5, 24),
                "current_short_position_quantity": 120_000_000,
                "average_daily_volume_quantity": 50_000_000,
            },
        ]
    )

    # On 2024-05-20 (AFTER 2024-05-15 settlement, BEFORE 2024-05-24 dissemination),
    # ONLY the 2024-04-30/2024-05-09 record may be visible!
    dec_dates = [date(2024, 5, 20), date(2024, 5, 24)]
    feats = build_causal_finra_short_interest_features(si_df, decision_dates=dec_dates)
    row_may20 = feats[feats["decision_date"] == date(2024, 5, 20)].iloc[0]
    row_may24 = feats[feats["decision_date"] == date(2024, 5, 24)].iloc[0]
    assert row_may20["short_interest_shares"] == pytest.approx(100_000_000.0)
    assert row_may20["short_interest_dissemination_date"] == date(2024, 5, 9)
    assert row_may24["short_interest_shares"] == pytest.approx(120_000_000.0)
    assert row_may24["short_interest_change_pct"] == pytest.approx(20.0)
    assert row_may24["days_to_cover"] == pytest.approx(2.4)

    # Future poison: corrupt the 2024-05-24 dissemination row; 2024-05-20 must be 0.0 difference
    si_poison = si_df.copy()
    si_poison.loc[1, "current_short_position_quantity"] = 999_000_000
    feats_poison = build_causal_finra_short_interest_features(si_poison, decision_dates=[date(2024, 5, 20)])
    pd.testing.assert_frame_equal(
        feats[feats["decision_date"] == date(2024, 5, 20)].reset_index(drop=True),
        feats_poison.reset_index(drop=True),
        check_exact=True,
    )

    # Missing dissemination_date fails closed
    with pytest.raises(DataReadinessError, match="dissemination_date"):
        build_causal_finra_short_interest_features(
            si_df.drop(columns=["dissemination_date"]),
            decision_dates=[date(2024, 5, 20)],
        )


def test_short_borrow_guard_blocks_high_fee_squeeze_low_shares_and_missing_inputs() -> None:
    cfg = ShortBorrowGuardConfig(
        max_annual_borrow_fee_pct=3.5,
        max_short_interest_pct_float=15.0,
        min_available_shares=50_000,
    )

    ok = evaluate_short_borrow_eligibility(
        fee_rate_pct=0.75,
        available_shares=250_000,
        short_interest_pct_float=4.2,
        config=cfg,
    )
    assert ok.eligible is True
    assert ok.reasons == ()

    high_fee = evaluate_short_borrow_eligibility(
        fee_rate_pct=8.5,
        available_shares=250_000,
        short_interest_pct_float=4.2,
        config=cfg,
    )
    assert high_fee.eligible is False
    assert any("borrow_fee_exceeds_limit" in r for r in high_fee.reasons)

    crowded = evaluate_short_borrow_eligibility(
        fee_rate_pct=1.0,
        available_shares=250_000,
        short_interest_pct_float=22.0,
        config=cfg,
    )
    assert crowded.eligible is False
    assert any("short_interest_crowded" in r for r in crowded.reasons)

    scarce = evaluate_short_borrow_eligibility(
        fee_rate_pct=1.0,
        available_shares=10_000,
        short_interest_pct_float=5.0,
        config=cfg,
    )
    assert scarce.eligible is False
    assert any("available_shares_below_minimum" in r for r in scarce.reasons)

    # Fail-closed when borrow fee is None (NA in IBKR file)
    missing = evaluate_short_borrow_eligibility(
        fee_rate_pct=None,
        available_shares=float("nan"),
        short_interest_pct_float=None,
        config=cfg,
    )
    assert missing.eligible is False
    assert len(missing.reasons) == 3


def test_macro_mapping_input_and_finra_snapshot_deduplication() -> None:
    etf_map = {
        "HYG": pd.DataFrame({"session_date": [date(2024, 5, 1), date(2024, 5, 2)], "close": [77.0, 77.5]}),
        "IEF": pd.DataFrame({"session_date": [date(2024, 5, 1), date(2024, 5, 2)], "close": [92.0, 92.2]}),
    }
    macro = build_causal_macro_regime_features(
        decision_dates=[date(2024, 5, 2)],
        etf_closes=etf_map,
    )
    assert np.isfinite(float(macro.loc[0, "hyg_ief_ratio"]))

    duped_si = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "settlement_date": date(2024, 4, 15),
                "dissemination_date": date(2024, 4, 24),
                "current_short_position_quantity": 100.0,
            },
            {
                "symbol": "AAA",
                "settlement_date": date(2024, 4, 30),
                "dissemination_date": date(2024, 5, 9),
                "current_short_position_quantity": 120.0,
            },
            {
                "symbol": "AAA",
                "settlement_date": date(2024, 4, 30),
                "dissemination_date": date(2024, 5, 9),
                "current_short_position_quantity": 120.0,
            },
        ]
    )
    feats = build_causal_finra_short_interest_features(duped_si, decision_dates=[date(2024, 5, 10)])
    assert pytest.approx(float(feats.loc[0, "short_interest_change_pct"]), rel=1e-6) == 20.0
