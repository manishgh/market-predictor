"""Unit tests for WP-C2 unified funded Core-SPY + Catalyst Sleeve portfolio engine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from market_predictor.research_lane.cohort_portfolio import (
    CostModel,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    simulate_funded_portfolio,
    simulate_with_concentration_sensitivity,
)
from market_predictor.research_lane.settlement_ledger import DocumentarySettlement

VALID_SHA256 = "a" * 64
VALID_SHA256_B = "b" * 64


# ---------------------------------------------------------------------------
# 1. Exact hand-verified cash-and-shares NAV reconciliation (< 1e-12)
# ---------------------------------------------------------------------------


def test_exact_reconciliation_idle_mode_cash() -> None:
    """Hand-verified daily NAV, costs, weights, and issuer P&L for idle_mode='cash'."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    spy_close = np.array([100.0, 102.0, 101.0, 105.0], dtype=np.float64)
    security_ids = ["SEC_A", "SEC_B"]
    close_prices = np.array(
        [
            [50.0, 20.0],  # 2024-01-02: enter A and B
            [55.0, 18.0],  # 2024-01-03: mid-hold mark
            [60.0, 22.0],  # 2024-01-04: exit A and B
            [62.0, 25.0],  # 2024-01-05: 100% idle cash (0% yield)
        ],
        dtype=np.float64,
    )
    candidates = [
        ScheduledPosition(
            entry_date="2024-01-02",
            exit_date="2024-01-04",
            security_id="SEC_A",
            ticker="AAA",
            cohort="sp500",
            score=2.0,
        ),
        ScheduledPosition(
            entry_date="2024-01-02",
            exit_date="2024-01-04",
            security_id="SEC_B",
            ticker="BBB",
            cohort="sp500",
            score=1.0,
        ),
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=10,
        max_single_name_weight=0.25,  # $2,500 cap per name -> $5,000 deployed, $5,000 idle cash
        overlapping_tranches=1,
    )
    cost_model = CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, spy_cost_bps=2.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
    )

    # Hand derivation:
    # Day 0: buy $2,500 A (50 sh @ $50, fee $2.50) and $2,500 B (125 sh @ $20, fee $2.50).
    # Cash after Day 0 = 10,000 - 5,005 = 4,995.0; Stock = 5,000.0; NAV = 9,995.0
    r_sp = 0.001
    cash_0 = 10_000.0 - 2_500.0 * (1.0 + r_sp) - 2_500.0 * (1.0 + r_sp)
    sh_a = 2_500.0 / 50.0
    sh_b = 2_500.0 / 20.0
    nav_0 = cash_0 + sh_a * 50.0 + sh_b * 20.0
    nav_1 = cash_0 + sh_a * 55.0 + sh_b * 18.0

    # Day 2: sell A (50 * 60 = 3,000, fee 3.0 -> net 2,997) & B (125 * 22 = 2,750, fee 2.75 -> net 2,747.25)
    sell_a = sh_a * 60.0
    sell_b = sh_b * 22.0
    cash_2 = cash_0 + sell_a * (1.0 - r_sp) + sell_b * (1.0 - r_sp)
    nav_2 = cash_2
    nav_3 = cash_2  # idle cash earns 0%

    expected_nav = np.array([nav_0, nav_1, nav_2, nav_3], dtype=np.float64)
    np.testing.assert_allclose(res.daily_nav_usd, expected_nav, rtol=0.0, atol=1e-12)
    assert math.isclose(res.total_return, nav_3 / 10_000.0 - 1.0, abs_tol=1e-12)
    assert math.isclose(
        res.total_transaction_costs_usd,
        2_500.0 * r_sp * 2.0 + (sell_a + sell_b) * r_sp,
        abs_tol=1e-12,
    )
    assert math.isclose(res.total_turnover_notional_usd, 5_000.0 + sell_a + sell_b, abs_tol=1e-12)
    assert math.isclose(res.issuer_pnl_usd["SEC_A"], sell_a * (1.0 - r_sp) - 2_500.0 * (1.0 + r_sp), abs_tol=1e-12)
    assert math.isclose(res.issuer_pnl_usd["SEC_B"], sell_b * (1.0 - r_sp) - 2_500.0 * (1.0 + r_sp), abs_tol=1e-12)
    # Exact portfolio reconciliation: sum(issuer_pnl) == final_nav - initial_capital (since 0 SPY held)
    assert math.isclose(
        sum(res.issuer_pnl_usd.values()),
        res.daily_nav_usd[-1] - config.initial_capital_usd,
        abs_tol=1e-12,
    )
    assert res.average_spy_weight == 0.0
    assert math.isclose(res.spy_buy_hold_gross_return, 105.0 / 100.0 - 1.0, abs_tol=1e-12)
    assert math.isclose(res.spy_buy_hold_net_return, (105.0 / 100.0) / 1.0002 - 1.0, abs_tol=1e-12)
    assert math.isclose(res.excess_return_vs_spy, res.total_return - res.spy_buy_hold_gross_return, abs_tol=1e-12)


def test_exact_reconciliation_idle_mode_spy_with_spy_liquidation() -> None:
    """Hand-verified idle_mode='spy': sweeps day-0 cash into SPY, then sells only needed SPY on day-1 entry."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    spy_close = np.array([100.0, 110.0, 105.0], dtype=np.float64)
    security_ids = ["SEC_A"]
    close_prices = np.array([[50.0], [50.0], [60.0]], dtype=np.float64)
    candidates = [
        ScheduledPosition(
            entry_date="2024-01-03",
            exit_date="2024-01-04",
            security_id="SEC_A",
            ticker="AAA",
            cohort="sp500",
            score=1.0,
        )
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="spy",
        core_spy_weight=0.0,
        max_names=10,
        max_single_name_weight=0.40,
        overlapping_tranches=1,
    )
    cost_model = CostModel(sp500_cost_bps=10.0, spy_cost_bps=2.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
    )

    r_sp = 0.001
    r_spy = 0.0002

    # Day 0: no entries -> sweep all $10,000 into SPY at $100
    spy_buy_0 = 10_000.0 / (1.0 + r_spy)
    spy_sh_0 = spy_buy_0 / 100.0
    nav_0 = spy_sh_0 * 100.0

    # Day 1: SPY at $110 -> pre-entry nav = spy_sh_0 * 110
    nav_1_pre = spy_sh_0 * 110.0
    # Buy SEC_A up to 40% cap: buy_notional = 0.40 * nav_1_pre
    buy_a = 0.40 * nav_1_pre
    cash_needed = buy_a * (1.0 + r_sp)
    # Sell only needed SPY shares so net proceeds == cash_needed
    spy_sell_1 = cash_needed / (1.0 - r_spy)
    spy_sh_1 = spy_sh_0 - spy_sell_1 / 110.0
    sh_a = buy_a / 50.0
    nav_1 = spy_sh_1 * 110.0 + sh_a * 50.0

    # Day 2: exit SEC_A at $60 -> net proceeds swept into SPY at $105
    sell_a = sh_a * 60.0
    net_a = sell_a * (1.0 - r_sp)
    spy_buy_2 = net_a / (1.0 + r_spy)
    spy_sh_2 = spy_sh_1 + spy_buy_2 / 105.0
    nav_2 = spy_sh_2 * 105.0

    expected_nav = np.array([nav_0, nav_1, nav_2], dtype=np.float64)
    np.testing.assert_allclose(res.daily_nav_usd, expected_nav, rtol=0.0, atol=1e-12)
    assert math.isclose(res.average_cash_weight, 0.0, abs_tol=1e-12)


@pytest.mark.parametrize("idle_mode", ["spy", "cash"])
def test_exact_reconciliation_core_70_spy_30_catalyst_sleeve(idle_mode: str) -> None:
    """Hand-verified 70% Core SPY + 30% Catalyst Sleeve under both idle_mode='spy' and 'cash'."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    spy_close = np.array([100.0, 102.0, 101.0], dtype=np.float64)
    security_ids = ["CAT_1"]
    close_prices = np.array([[50.0], [55.0], [52.0]], dtype=np.float64)
    candidates = [
        ScheduledPosition(
            entry_date="2024-01-02",
            exit_date="2024-01-04",
            security_id="CAT_1",
            ticker="CAT1",
            cohort="sp500",
            score=5.0,
        )
    ]
    assert idle_mode in ("spy", "cash")
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode=idle_mode,
        core_spy_weight=0.70,
        max_names=10,
        max_single_name_weight=0.30,
        overlapping_tranches=1,
    )
    cost_model = CostModel(sp500_cost_bps=10.0, spy_cost_bps=2.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
    )

    r_sp = 0.001
    r_spy = 0.0002

    # Day 0: Buy $3,000 of CAT_1 (30% sleeve), fee $3.00 -> cash = $6,997.00
    sh_cat = 3_000.0 / 50.0
    cash_after_buy = 10_000.0 - 3_000.0 * (1.0 + r_sp)  # 6,997.00
    # In BOTH idle_mode="spy" and idle_mode="cash" (since 0.70 * 9,997 = 6,997.90 > cash / (1+r_spy)),
    # all $6,997.00 goes into SPY on Day 0.
    spy_buy_0 = cash_after_buy / (1.0 + r_spy)
    spy_sh_0 = spy_buy_0 / 100.0
    nav_0 = 3_000.0 + spy_buy_0

    # Day 1: CAT_1 up +10% ($3,300), SPY up +2%. Cash = 0 -> no SPY buy possible in either mode.
    nav_1 = sh_cat * 55.0 + spy_sh_0 * 102.0

    # Day 2: Exit CAT_1 @ $52 -> sell $3,120, net $3,116.88 cash.
    net_cat_2 = (sh_cat * 52.0) * (1.0 - r_sp)
    if idle_mode == "spy":
        spy_buy_2 = net_cat_2 / (1.0 + r_spy)
        spy_sh_2 = spy_sh_0 + spy_buy_2 / 101.0
        nav_2 = spy_sh_2 * 101.0
        expected_cash_w_2 = 0.0
    else:
        # idle_mode == "cash" with core_spy_weight == 0.70: top up SPY to 70% of post-exit NAV,
        # keep remaining ~30% in cash.
        post_exit_spy = spy_sh_0 * 101.0
        post_exit_nav = net_cat_2 + post_exit_spy
        target_spy_2 = 0.70 * post_exit_nav
        delta_spy_2 = target_spy_2 - post_exit_spy
        assert delta_spy_2 > 0.0
        spy_buy_2 = delta_spy_2
        spy_sh_2 = spy_sh_0 + spy_buy_2 / 101.0
        cash_2 = net_cat_2 - spy_buy_2 * (1.0 + r_spy)
        nav_2 = cash_2 + spy_sh_2 * 101.0
        expected_cash_w_2 = cash_2 / nav_2

    expected_nav = np.array([nav_0, nav_1, nav_2], dtype=np.float64)
    np.testing.assert_allclose(res.daily_nav_usd, expected_nav, rtol=0.0, atol=1e-12)
    assert math.isclose(res.daily_cash_weight[2], expected_cash_w_2, abs_tol=1e-12)
    if idle_mode == "cash":
        assert res.daily_cash_weight[2] > 0.25  # ~30% unused sleeve stays in cash


# ---------------------------------------------------------------------------
# 2. Exact daily-close max drawdown catches intra-holding-period trough
# ---------------------------------------------------------------------------


def test_daily_close_max_drawdown_captures_intra_holding_trough() -> None:
    """Endpoint-only snapshots see +20% (100->120), but daily-close MDD captures -40% mid-hold crash."""
    sessions = [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
        "2024-01-08",
    ]
    spy_close = np.array([100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    security_ids = ["VOL_STOCK"]
    # Entry 100 -> peak 100 -> crashes to 60 (-40%) -> recovers to 90 -> exits at 120 (+20%)
    close_prices = np.array([[100.0], [100.0], [60.0], [90.0], [120.0]], dtype=np.float64)
    candidates = [
        ScheduledPosition(
            entry_date="2024-01-02",
            exit_date="2024-01-08",
            security_id="VOL_STOCK",
            ticker="VOL",
            cohort="sp500",
            score=1.0,
        )
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=1,
        max_single_name_weight=1.0,
        overlapping_tranches=1,
    )
    zero_cost = CostModel(sp500_cost_bps=0.0, midcap_cost_bps=0.0, spy_cost_bps=0.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=zero_cost,
    )

    assert math.isclose(res.total_return, 0.20, abs_tol=1e-12)
    # Endpoint-only drawdown would be 0.0, but true daily-close max drawdown is -40.0%.
    assert math.isclose(res.daily_close_max_drawdown, -0.40, abs_tol=1e-12)
    assert math.isclose(res.spy_buy_hold_max_drawdown, 0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. Tiered cost model (sp500 vs midcap_liquid) + 2x cost stress test
# ---------------------------------------------------------------------------


def test_tiered_cost_model_and_2x_cost_stress() -> None:
    """Verify exact tiered rates (10 bps sp500 vs 25 bps midcap_liquid) and 2x stress doubling."""
    base_cm = CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, spy_cost_bps=2.0)
    assert math.isclose(base_cm.one_way_rate("sp500"), 0.0010, abs_tol=1e-15)
    assert math.isclose(base_cm.one_way_rate("midcap_liquid"), 0.0025, abs_tol=1e-15)
    assert math.isclose(base_cm.one_way_rate("catalyst_earnings"), 0.0025, abs_tol=1e-15)
    assert math.isclose(base_cm.one_way_rate("spy"), 0.0002, abs_tol=1e-15)

    sessions = ["2024-01-02", "2024-01-03"]
    spy_close = np.array([100.0, 100.0], dtype=np.float64)
    security_ids = ["LARGE", "MID"]
    close_prices = np.array([[100.0, 100.0], [100.0, 100.0]], dtype=np.float64)  # flat prices
    candidates = [
        ScheduledPosition("2024-01-02", "2024-01-03", "LARGE", "LRG", "sp500", 2.0),
        ScheduledPosition("2024-01-02", "2024-01-03", "MID", "MID", "midcap_liquid", 1.0),
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=10,
        max_single_name_weight=0.40,  # $4,000 each -> total $8,000 + fees <= $10,000
    )

    sens = simulate_with_concentration_sensitivity(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=base_cm,
        run_2x_cost_stress=True,
    )

    # Base costs: LARGE round-trip = 4,000 * 0.001 * 2 = $8.00; MID round-trip = 4,000 * 0.0025 * 2 = $20.00
    expected_base_cost = 4_000.0 * 0.0010 * 2.0 + 4_000.0 * 0.0025 * 2.0
    assert math.isclose(sens.base.total_transaction_costs_usd, expected_base_cost, abs_tol=1e-12)
    assert math.isclose(sens.base.issuer_pnl_usd["LARGE"], -8.0, abs_tol=1e-12)
    assert math.isclose(sens.base.issuer_pnl_usd["MID"], -20.0, abs_tol=1e-12)

    # 2x stress: exact doubling of transaction costs on identical flat notionals
    assert sens.cost_stress_2x is not None
    assert math.isclose(
        sens.cost_stress_2x.total_transaction_costs_usd,
        expected_base_cost * 2.0,
        abs_tol=1e-12,
    )
    assert math.isclose(sens.cost_stress_2x.issuer_pnl_usd["LARGE"], -16.0, abs_tol=1e-12)
    assert math.isclose(sens.cost_stress_2x.issuer_pnl_usd["MID"], -40.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 4. Binary-biotech veto (0.0) and cap (> 0.0)
# ---------------------------------------------------------------------------


def test_binary_biotech_veto_and_cap() -> None:
    """max_binary_biotech_weight=0.0 strictly vetoes biotech; >0.0 caps cumulative biotech weight."""
    sessions = ["2024-01-02", "2024-01-03"]
    spy_close = np.array([100.0, 100.0], dtype=np.float64)
    security_ids = ["BIO_1", "BIO_2", "IND_1"]
    close_prices = np.array(
        [[10.0, 20.0, 50.0], [30.0, 40.0, 55.0]], dtype=np.float64
    )
    candidates = [
        ScheduledPosition("2024-01-02", "2024-01-03", "BIO_1", "BIO1", "midcap_liquid", 10.0, binary_biotech=True),
        ScheduledPosition("2024-01-02", "2024-01-03", "BIO_2", "BIO2", "midcap_liquid", 9.0, binary_biotech=True),
        ScheduledPosition("2024-01-02", "2024-01-03", "IND_1", "IND1", "sp500", 5.0, binary_biotech=False),
    ]
    zero_cost = CostModel(sp500_cost_bps=0.0, midcap_cost_bps=0.0, spy_cost_bps=0.0)

    # Case A: strict veto (max_binary_biotech_weight == 0.0)
    veto_cfg = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=10,
        max_single_name_weight=0.50,
        max_binary_biotech_weight=0.0,
    )
    veto_res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=veto_cfg,
        cost_model=zero_cost,
    )
    assert "BIO_1" not in veto_res.issuer_pnl_usd
    assert "BIO_2" not in veto_res.issuer_pnl_usd
    assert "IND_1" in veto_res.issuer_pnl_usd
    # IND_1 gets full 50% single-name cap ($5,000), +10% -> +$500 P&L
    assert math.isclose(veto_res.issuer_pnl_usd["IND_1"], 500.0, abs_tol=1e-12)

    # Case B: capped at 10% total across BOTH binary-biotech names ($1,000 total -> $500 each)
    cap_cfg = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=10,
        max_single_name_weight=0.40,
        max_binary_biotech_weight=0.10,
    )
    cap_res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=cap_cfg,
        cost_model=zero_cost,
    )
    # 3 selected names: equal_target = 10,000 / 3 = 3,333.333... each (<= 4,000 cap).
    # BIO_1 + BIO_2 total capped at 10% ($1,000) -> $500 each!
    # IND_1 gets $3,333.333... (+10% -> +$333.333...)
    # BIO_1 triples (+200% on $500 -> +$1,000), BIO_2 doubles (+100% on $500 -> +$500)
    assert math.isclose(cap_res.issuer_pnl_usd["BIO_1"], 1_000.0, abs_tol=1e-12)
    assert math.isclose(cap_res.issuer_pnl_usd["BIO_2"], 500.0, abs_tol=1e-12)
    assert math.isclose(cap_res.issuer_pnl_usd["IND_1"], (10_000.0 / 3.0) * 0.10, abs_tol=1e-12)
    # Day-0 stock weight = (500 + 500 + 3333.3333...) / 10000
    expected_w0 = (1_000.0 + 10_000.0 / 3.0) / 10_000.0
    assert math.isclose(cap_res.daily_stock_weight[0], expected_w0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 5. Concentration sensitivity (ex-top-1 and ex-top-3) catching +400% outlier
# ---------------------------------------------------------------------------


def test_concentration_sensitivity_catches_single_outlier_winner() -> None:
    """Excluding top-1 (+400% outlier) and top-3 winners reveals true underlying sleeve performance."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    spy_close = np.array([100.0, 102.0, 104.0], dtype=np.float64)  # SPY +4%
    security_ids = ["OUTLIER", "WIN_2", "WIN_3", "LOSER_1", "LOSER_2"]
    close_prices = np.array(
        [
            [10.0, 10.0, 10.0, 10.0, 10.0],
            [30.0, 10.5, 10.2, 9.5, 9.0],
            [50.0, 11.0, 10.5, 9.0, 8.5],  # +400%, +10%, +5%, -10%, -15%
        ],
        dtype=np.float64,
    )
    candidates = [
        ScheduledPosition("2024-01-02", "2024-01-04", "OUTLIER", "OUT", "midcap_liquid", 5.0),
        ScheduledPosition("2024-01-02", "2024-01-04", "WIN_2", "W2", "midcap_liquid", 4.0),
        ScheduledPosition("2024-01-02", "2024-01-04", "WIN_3", "W3", "midcap_liquid", 3.0),
        ScheduledPosition("2024-01-02", "2024-01-04", "LOSER_1", "L1", "midcap_liquid", 2.0),
        ScheduledPosition("2024-01-02", "2024-01-04", "LOSER_2", "L2", "midcap_liquid", 1.0),
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=10,
        max_single_name_weight=0.20,  # $2,000 cap per name
    )
    zero_cost = CostModel(sp500_cost_bps=0.0, midcap_cost_bps=0.0, spy_cost_bps=0.0)

    sens = simulate_with_concentration_sensitivity(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=zero_cost,
        run_2x_cost_stress=False,
    )

    assert sens.cost_stress_2x is None
    assert sens.top_1_excluded_ids == ("OUTLIER",)
    assert sens.top_3_excluded_ids == ("OUTLIER", "WIN_2", "WIN_3")

    # Base: $2k each -> +$8,000 + $200 + $100 - $200 - $300 = +$7,800 (+78% return, beats SPY +4%)
    assert math.isclose(sens.base.total_return, 0.78, abs_tol=1e-12)
    assert sens.base.excess_return_vs_spy > 0.70

    # Ex-top-1: 4 remaining names, each capped at $2,000 ($8,000 deployed, $2,000 cash):
    # +$200 + $100 - $200 - $300 = -$200 (-2.0% return, UNDERPERFORMS SPY +4%!)
    assert "OUTLIER" not in sens.ex_top_1.issuer_pnl_usd
    assert math.isclose(sens.ex_top_1.total_return, -0.02, abs_tol=1e-12)
    assert sens.ex_top_1.excess_return_vs_spy < 0.0

    # Ex-top-3: 2 losers, each capped at $2,000 ($4,000 deployed, $6,000 cash):
    # -$200 - $300 = -$500 (-5.0% return)
    assert set(sens.ex_top_3.issuer_pnl_usd.keys()) == {"LOSER_1", "LOSER_2"}
    assert math.isclose(sens.ex_top_3.total_return, -0.05, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 6. Fail-closed UnresolvedExitError & verified DocumentarySettlement resolution
# ---------------------------------------------------------------------------


def test_unresolved_exit_raises_fail_closed_error() -> None:
    """Missing exit close without a verified DocumentarySettlement must raise UnresolvedExitError."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    spy_close = np.array([100.0, 101.0, 102.0], dtype=np.float64)
    security_ids = ["DELISTED"]
    close_prices = np.array([[50.0], [52.0], [np.nan]], dtype=np.float64)
    candidates = [
        ScheduledPosition(
            entry_date="2024-01-02",
            exit_date="2024-01-04",
            security_id="DELISTED",
            ticker="DLST",
            cohort="midcap_liquid",
            score=1.0,
            entry_unadjusted_price_usd=50.0,
        )
    ]
    config = SleeveConfig(initial_capital_usd=10_000.0, idle_mode="cash", max_single_name_weight=0.50)

    with pytest.raises(UnresolvedExitError) as exc_info:
        simulate_funded_portfolio(
            sessions=sessions,
            spy_close=spy_close,
            security_ids=security_ids,
            close_prices=close_prices,
            candidates=candidates,
            config=config,
        )

    err = exc_info.value
    assert err.security_id == "DELISTED"
    assert err.entry_date == "2024-01-02"
    assert err.exit_date == "2024-01-04"
    assert "DELISTED" in str(err)
    assert "2024-01-02" in str(err)
    assert "2024-01-04" in str(err)


def test_verified_cash_merger_settlement_resolves_exact_proceeds_with_zero_interest_to_exit() -> None:
    """Cash merger effective before exit_date settles at exact unadjusted ratio and holds 0% until exit_date."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    # SPY jumps +20% on 2024-01-04 and another +10% on 2024-01-05 so we prove settled cash
    # is NOT swept into SPY before exit_date (strictly 0% interest from effective_date to exit_date).
    spy_close = np.array([100.0, 100.0, 120.0, 132.0, 132.0], dtype=np.float64)
    security_ids = ["ACQUIRED"]
    # Adjusted price is 25.0 (e.g., due to prior dividend/split adjustments), while unadjusted entry is 50.0.
    close_prices = np.array([[25.0], [27.0], [np.nan], [np.nan], [np.nan]], dtype=np.float64)
    candidates = [
        ScheduledPosition(
            entry_date="2024-01-02",
            exit_date="2024-01-05",
            security_id="ACQUIRED",
            ticker="ACQ",
            cohort="sp500",
            score=1.0,
            entry_unadjusted_price_usd=50.0,
        )
    ]
    settlement = DocumentarySettlement(
        security_id="ACQUIRED",
        ticker="ACQ",
        effective_date="2024-01-04",
        action_type="cash_merger",
        cash_per_share_usd=65.0,  # +30% vs unadjusted entry 50.0
        source_reference="sec_edgar:8k:2024-01-04",
        source_sha256=VALID_SHA256,
    )
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="spy",
        core_spy_weight=0.0,
        max_names=1,
        max_single_name_weight=0.50,
    )
    cost_model = CostModel(sp500_cost_bps=10.0, spy_cost_bps=0.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
        settlements=[settlement],
    )

    # Day 0: buy $5,000 ACQUIRED (fee $5.00), sweep remaining $4,995 into SPY @ $100 (49.95 SPY sh).
    buy_notional = 5_000.0
    buy_fee = 5.0
    spy_sh_0 = (10_000.0 - buy_notional - buy_fee) / 100.0  # 49.95

    # Day 2 (effective_date 2024-01-04): cash merger ratio 65 / 50 = 1.30 -> proceeds = $6,500.00
    # Held as locked cash earning 0% until exit_date 2024-01-05!
    proceeds = buy_notional * (65.0 / 50.0)
    expected_nav_day2 = spy_sh_0 * 120.0 + proceeds
    # Day 3 (exit_date 2024-01-05): SPY rose 120->132, locked cash stayed EXACTLY $6,500 (0% return),
    # then releases into free cash and sweeps into SPY at $132 at end of day 3.
    expected_nav_day3 = spy_sh_0 * 132.0 + proceeds
    expected_nav_day4 = expected_nav_day3  # SPY flat 132 -> 132

    assert res.settlement_events_applied == 1
    assert math.isclose(res.daily_nav_usd[2], expected_nav_day2, abs_tol=1e-12)
    assert math.isclose(res.daily_nav_usd[3], expected_nav_day3, abs_tol=1e-12)
    assert math.isclose(res.daily_nav_usd[4], expected_nav_day4, abs_tol=1e-12)
    # On Day 2 (between effective_date and exit_date), cash weight reflects the locked $6,500 proceeds.
    assert math.isclose(res.daily_cash_weight[2], proceeds / expected_nav_day2, abs_tol=1e-12)
    # On Day 3 (exit_date), released cash swept into SPY -> cash weight back to 0.
    assert math.isclose(res.daily_cash_weight[3], 0.0, abs_tol=1e-12)
    assert math.isclose(res.issuer_pnl_usd["ACQUIRED"], proceeds - buy_notional - buy_fee, abs_tol=1e-12)


def test_settlement_missing_unadjusted_price_or_ambiguous_fails_closed() -> None:
    """Cash merger without entry_unadjusted_price_usd or with ambiguous duplicate window settlements fails closed."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    spy_close = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    security_ids = ["ACQ"]
    close_prices = np.array([[50.0], [50.0], [np.nan]], dtype=np.float64)
    config = SleeveConfig(initial_capital_usd=10_000.0, idle_mode="cash", max_single_name_weight=0.50)

    # 1. Missing entry_unadjusted_price_usd for cash_merger -> UnresolvedExitError
    cand_no_unadj = [
        ScheduledPosition("2024-01-02", "2024-01-04", "ACQ", "ACQ", "sp500", 1.0, entry_unadjusted_price_usd=None)
    ]
    settlement_1 = DocumentarySettlement(
        security_id="ACQ",
        ticker="ACQ",
        effective_date="2024-01-04",
        action_type="cash_merger",
        cash_per_share_usd=55.0,
        source_reference="sec:1",
        source_sha256=VALID_SHA256,
    )
    with pytest.raises(UnresolvedExitError, match="entry_unadjusted_price_usd"):
        simulate_funded_portfolio(
            sessions=sessions,
            spy_close=spy_close,
            security_ids=security_ids,
            close_prices=close_prices,
            candidates=cand_no_unadj,
            config=config,
            settlements=[settlement_1],
        )

    # 2. Ambiguous: two distinct verified settlements inside (entry_date, exit_date] -> UnresolvedExitError
    cand_with_unadj = [
        ScheduledPosition("2024-01-02", "2024-01-04", "ACQ", "ACQ", "sp500", 1.0, entry_unadjusted_price_usd=50.0)
    ]
    settlement_2 = DocumentarySettlement(
        security_id="ACQ",
        ticker="ACQ",
        effective_date="2024-01-03",
        action_type="redemption",
        cash_per_share_usd=52.0,
        source_reference="sec:2",
        source_sha256=VALID_SHA256_B,
    )
    with pytest.raises(UnresolvedExitError, match="ambiguous"):
        simulate_funded_portfolio(
            sessions=sessions,
            spy_close=spy_close,
            security_ids=security_ids,
            close_prices=close_prices,
            candidates=cand_with_unadj,
            config=config,
            settlements=[settlement_1, settlement_2],
        )


def test_worthless_removal_and_temporary_mid_hold_nan_behavior() -> None:
    """Worthless removal zeroes lot proceeds cleanly; temporary mid-hold NaN that recovers exits cleanly; terminal NaN fails closed."""
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04"]
    spy_close = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    security_ids = ["BANKRUPT", "HALTED_OK"]
    close_prices = np.array(
        [
            [10.0, 20.0],
            [np.nan, np.nan],  # both NaN mid-hold
            [np.nan, 24.0],    # BANKRUPT worthless removal, HALTED_OK recovers to $24
        ],
        dtype=np.float64,
    )
    candidates = [
        ScheduledPosition("2024-01-02", "2024-01-04", "BANKRUPT", "BK", "midcap_liquid", 2.0),
        ScheduledPosition("2024-01-02", "2024-01-04", "HALTED_OK", "HLT", "sp500", 1.0),
    ]
    worthless = DocumentarySettlement(
        security_id="BANKRUPT",
        ticker="BK",
        effective_date="2024-01-04",
        action_type="worthless_removal",
        cash_per_share_usd=0.0,
        source_reference="sec:worthless",
        source_sha256=VALID_SHA256,
    )
    config = SleeveConfig(initial_capital_usd=10_000.0, idle_mode="cash", max_single_name_weight=0.20)
    zero_cost = CostModel(sp500_cost_bps=0.0, midcap_cost_bps=0.0, spy_cost_bps=0.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=zero_cost,
        settlements=[worthless],
    )
    assert res.settlement_events_applied == 1
    assert math.isclose(res.issuer_pnl_usd["BANKRUPT"], -2_000.0, abs_tol=1e-12)
    assert math.isclose(res.issuer_pnl_usd["HALTED_OK"], 400.0, abs_tol=1e-12)
    assert math.isclose(res.daily_nav_usd[-1], 8_400.0, abs_tol=1e-12)

    # Open lot still carrying stale NaN at final simulation session (exit_date beyond sessions[-1]) fails closed.
    open_stale_candidates = [
        ScheduledPosition("2024-01-02", "2024-01-10", "BANKRUPT", "BK", "midcap_liquid", 2.0)
    ]
    with pytest.raises(UnresolvedExitError, match="final session"):
        simulate_funded_portfolio(
            sessions=sessions,
            spy_close=spy_close,
            security_ids=security_ids,
            close_prices=close_prices,
            candidates=open_stale_candidates,
            config=config,
            cost_model=zero_cost,
        )


# ---------------------------------------------------------------------------
# 7. Overlapping tranches, multi-year calendar returns, and strict validation
# ---------------------------------------------------------------------------


def test_overlapping_tranches_and_multi_year_calendar_reconciliation() -> None:
    """Overlapping tranches deploy (1 - core_spy_weight)/overlapping_tranches and calendar years chain exactly."""
    sessions = ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"]
    spy_close = np.array([100.0, 102.0, 105.0, 100.0], dtype=np.float64)
    security_ids = ["S1", "S2"]
    close_prices = np.array(
        [
            [50.0, 40.0],
            [55.0, 40.0],
            [60.0, 44.0],
            [60.0, 48.0],
        ],
        dtype=np.float64,
    )
    candidates = [
        ScheduledPosition("2023-12-28", "2024-01-02", "S1", "S1", "sp500", 1.0),
        ScheduledPosition("2023-12-29", "2024-01-03", "S2", "S2", "sp500", 1.0),
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="spy",
        core_spy_weight=0.40,  # 60% sleeve / 2 tranches = 30% per tranche
        max_names=10,
        max_single_name_weight=0.50,
        overlapping_tranches=2,
    )
    zero_cost = CostModel(sp500_cost_bps=0.0, spy_cost_bps=0.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=zero_cost,
    )

    # Day 0: S1 gets 30% ($3,000), SPY gets 70% ($7,000)
    assert math.isclose(res.daily_stock_weight[0], 0.30, abs_tol=1e-12)
    assert math.isclose(res.daily_spy_weight[0], 0.70, abs_tol=1e-12)
    # Day 1: S1 is worth $3,300, SPY is worth $7,140 -> NAV = $10,440.
    # Sleeve cap = 0.60 * 10,440 = 6,264; available = 6,264 - 3,300 = 2,964 < 3,132 (30% tranche budget).
    # So S2 gets exact available_sleeve_capacity = 2,964 -> total stock weight = exact 60%!
    assert math.isclose(res.daily_stock_weight[1], 0.60, abs_tol=1e-12)
    assert math.isclose(res.daily_spy_weight[1], 0.40, abs_tol=1e-12)

    # Multi-year calendar returns chain multiplicatively to exact total_return & spy_buy_hold_gross_return
    assert len(res.calendar_year_returns) == 2
    assert [yr.year for yr in res.calendar_year_returns] == [2023, 2024]
    chained_port = (1.0 + res.calendar_year_returns[0].portfolio_return) * (
        1.0 + res.calendar_year_returns[1].portfolio_return
    ) - 1.0
    chained_spy = (1.0 + res.calendar_year_returns[0].spy_return) * (
        1.0 + res.calendar_year_returns[1].spy_return
    ) - 1.0
    assert math.isclose(chained_port, res.total_return, abs_tol=1e-12)
    assert math.isclose(chained_spy, res.spy_buy_hold_gross_return, abs_tol=1e-12)
    assert res.positive_excess_year_share == 1.0


def test_input_validation_rejects_invalid_configurations_and_arrays() -> None:
    """Strict input validation rejects malformed configs, unsorted sessions, bad SPY, and shape mismatches."""
    with pytest.raises(ValueError, match="core_spy_weight"):
        SleeveConfig(core_spy_weight=0.96)
    with pytest.raises(ValueError, match="max_names"):
        SleeveConfig(max_names=0)
    with pytest.raises(ValueError, match="max_single_name_weight"):
        SleeveConfig(max_single_name_weight=0.0)
    with pytest.raises(ValueError, match="overlapping_tranches"):
        SleeveConfig(overlapping_tranches=0)
    with pytest.raises(ValueError, match="exit_date"):
        ScheduledPosition("2024-01-02", "2024-01-02", "A", "A", "sp500", 1.0)
    with pytest.raises(ValueError, match="unsupported cohort"):
        ScheduledPosition("2024-01-02", "2024-01-03", "A", "A", "crypto", 1.0)
    with pytest.raises(ValueError, match="unsupported cohort"):
        CostModel().one_way_rate("unknown")

    cfg = SleeveConfig()
    # Unsorted sessions
    with pytest.raises(ValueError, match="strictly increasing"):
        simulate_funded_portfolio(
            sessions=["2024-01-03", "2024-01-02"],
            spy_close=np.array([100.0, 101.0]),
            security_ids=["A"],
            close_prices=np.array([[10.0], [11.0]]),
            candidates=[],
            config=cfg,
        )
    # Non-positive SPY
    with pytest.raises(ValueError, match="spy_close"):
        simulate_funded_portfolio(
            sessions=["2024-01-02", "2024-01-03"],
            spy_close=np.array([100.0, 0.0]),
            security_ids=["A"],
            close_prices=np.array([[10.0], [11.0]]),
            candidates=[],
            config=cfg,
        )
    # Shape mismatch
    with pytest.raises(ValueError, match="close_prices shape"):
        simulate_funded_portfolio(
            sessions=["2024-01-02", "2024-01-03"],
            spy_close=np.array([100.0, 101.0]),
            security_ids=["A", "B"],
            close_prices=np.array([[10.0], [11.0]]),
            candidates=[],
            config=cfg,
        )


def test_full_deployment_with_buy_fees_never_borrows_margin_and_unrealized_pnl_reconciles() -> None:
    """100% sleeve deployment scales buy notional by 1/(1+buy_rate) so cash stays >= 0; open-lot unrealized P&L reconciles."""
    sessions = ["2024-01-02", "2024-01-03"]
    spy_close = np.array([100.0, 100.0], dtype=np.float64)
    security_ids = ["SEC_Z", "SEC_A"]
    close_prices = np.array([[50.0, 100.0], [55.0, 115.0]], dtype=np.float64)
    # Identical scores -> deterministic tie-break picks SEC_A over SEC_Z when max_names=1.
    candidates = [
        ScheduledPosition("2024-01-02", "2024-01-10", "SEC_Z", "ZZZ", "sp500", 5.0),
        ScheduledPosition("2024-01-02", "2024-01-10", "SEC_A", "AAA", "sp500", 5.0),
    ]
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=1,
        max_single_name_weight=1.0,
    )
    cost_model = CostModel(sp500_cost_bps=10.0, spy_cost_bps=2.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
    )

    assert list(res.issuer_pnl_usd.keys()) == ["SEC_A"]
    r_sp = 0.001
    buy_notional = 10_000.0 / (1.0 + r_sp)
    buy_cost = buy_notional * r_sp
    expected_nav_0 = buy_notional
    expected_nav_1 = buy_notional * (115.0 / 100.0)
    np.testing.assert_allclose(
        res.daily_nav_usd, np.array([expected_nav_0, expected_nav_1]), rtol=1e-12, atol=1e-12
    )
    assert math.isclose(res.daily_cash_weight[0], 0.0, abs_tol=1e-12)
    assert math.isclose(
        res.issuer_pnl_usd["SEC_A"],
        expected_nav_1 - buy_notional - buy_cost,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        res.issuer_pnl_usd["SEC_A"],
        res.daily_nav_usd[-1] - config.initial_capital_usd,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_core_spy_idle_cash_trims_excess_spy_when_spy_drifts_above_target() -> None:
    """In idle_mode='cash' with core_spy_weight=0.70, SPY rallying above 70% trims excess SPY back to cash."""
    sessions = ["2024-01-02", "2024-01-03"]
    spy_close = np.array([100.0, 150.0], dtype=np.float64)  # SPY surges +50% on Day 1
    security_ids = ["FLAT"]
    close_prices = np.array([[50.0], [50.0]], dtype=np.float64)
    config = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.70,
        max_names=10,
        max_single_name_weight=0.30,
    )
    cost_model = CostModel(sp500_cost_bps=10.0, spy_cost_bps=2.0)

    res = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=[],
        config=config,
        cost_model=cost_model,
    )

    r_spy = 0.0002
    # Day 0: buy $7,000 SPY, fee = $1.40, cash = $2,998.60, NAV = $9,998.60
    spy_sh_0 = 7_000.0 / 100.0
    cash_0 = 10_000.0 - 7_000.0 * (1.0 + r_spy)
    nav_0 = cash_0 + 7_000.0

    # Day 1: SPY surges to $150 -> spy_val = 10,500, pre-sweep nav = 10,500 + cash_0 = 13,498.60
    # target_spy = 0.70 * 13,498.60 = 9,449.02 -> trim 1,050.98 of SPY back to cash (paying 2 bps sell fee)
    pre_spy_1 = spy_sh_0 * 150.0
    pre_nav_1 = cash_0 + pre_spy_1
    target_spy_1 = 0.70 * pre_nav_1
    sell_spy_1 = pre_spy_1 - target_spy_1
    cash_1 = cash_0 + sell_spy_1 * (1.0 - r_spy)
    nav_1 = cash_1 + target_spy_1

    np.testing.assert_allclose(res.daily_nav_usd, np.array([nav_0, nav_1]), rtol=0.0, atol=1e-12)
    assert res.total_trades == 2  # initial SPY buy + Day-1 SPY trim
    assert res.daily_cash_weight[1] > 0.29

