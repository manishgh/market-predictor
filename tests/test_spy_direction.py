import numpy as np
import pandas as pd
import pytest

from market_predictor.research_lane.spy_direction import ARMS, HORIZON, TEST_START, funded_returns, make_panel, score


def test_causal_panel_purged_fit_and_future_label_poisoning() -> None:
    dates = pd.bdate_range("2021-08-02", periods=155).strftime("%Y-%m-%d")
    t = np.arange(len(dates))
    price = 100 + 3 * np.sin(t / 4) + t * 0.02
    raw = pd.DataFrame({"open": price, "close": price + 0.2}, index=dates)
    indices = pd.DataFrame({"skew": 120 + t, "vix": 20 + t % 7, "vix3m": 22.0}, index=dates)
    indices.loc[dates[60], "skew"] = np.nan
    panel = make_panel(raw, raw, indices, pd.Index(dates))
    assert pd.isna(panel.loc[dates[62], "skew"])
    assert panel.loc[dates[63], "skew"] == indices.loc[dates[61], "skew"]
    assert panel.loc[dates[60], "return_1"] == pytest.approx((price[59] + 0.2) / (price[58] + 0.2) - 1)
    assert panel.loc[dates[60], "price_return_10"] == pytest.approx(price[70] / price[60] - 1)
    before, info = score(panel)
    assert info["latest_training_exit"] < TEST_START
    panel.loc[panel["exit_session"].fillna(TEST_START).ge(TEST_START), "price_return_10"] = -0.5
    after, _ = score(panel)
    pd.testing.assert_frame_equal(before[list(ARMS)], after[list(ARMS)])
    with pytest.raises(ValueError, match="Missing or invalid SPY"):
        make_panel(raw.drop(dates[70]), raw, indices, pd.Index(dates))


def test_funded_policy_holds_one_slot_and_charges_only_transitions() -> None:
    days = pd.bdate_range("2022-01-03", periods=3 * HORIZON + 1)
    price = np.linspace(100, 130, len(days))
    rows = pd.DataFrame({"adjusted_open": price, **dict.fromkeys(ARMS, 1.0)}, index=days)
    rows.loc[days[2 * HORIZON], "price"] = np.nan
    navs, result = funded_returns(rows, 0.001)
    assert result["price"]["total_periods"] == 3
    assert result["price"]["long_periods"] == 2
    assert result["price"]["one_way_trades"] == 2
    assert result["price"]["net_return"] == pytest.approx((120 / 100) * 0.999 / 1.001 - 1)
    assert navs["buy_hold"].iloc[-1] == pytest.approx((130 / 100) * 0.999 / 1.001)
