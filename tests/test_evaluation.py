from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.training.midcap_inputs import MidcapInputs
from market_predictor.cohorts.training.short_interest_guard_loader import load_causal_midcap_dtc_guard_sets
from market_predictor.collection.noon_prices import collect_noon_prices
from market_predictor.collection.quote_spreads import collect_quote_spreads, summarize_quotes
from market_predictor.collection.short_interest_history import collect_short_interest_history, settlement_days
from market_predictor.core.run_config import StrategyJudgingRunConfig, load_run_config
from market_predictor.evaluation.costs import TradingCosts
from market_predictor.evaluation.inputs import (
    load_noon_prices,
    noon_market,
    prices_lost_after_leaving_the_index,
    prices_of_another_company,
)
from market_predictor.evaluation.judge import acceptance, judge_cost_case, newey_west_alpha, selection_skill
from market_predictor.evaluation.reports import save_run
from market_predictor.evaluation.runner import cost_cases, judge_all, load_real_quotes
from market_predictor.evaluation.settlements import (
    PriceHistory,
    Settlement,
    broker_payouts,
    completed_takeovers,
    continued_companies,
    documented_payouts,
)
from market_predictor.evaluation.signals import (
    FIRST_FIT_SESSIONS,
    TrainingRows,
    fundamental_scores,
    published_measure_scores,
    sector_rank,
    training_targets,
    walk_forward_model_scores,
)
from market_predictor.evaluation.simulator import AccountRules, Market, equal_weight_basket, run_account
from market_predictor.evaluation.spreads import edge_squared_spread, trailing_half_spreads
from market_predictor.evaluation.strategies import ALL_STRATEGIES, strategy_scores
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.trial_log import count_experiments
from market_predictor.features.panel import ResearchPanel
from market_predictor.modeling.portfolio.settlement_ledger import DocumentarySettlement
from market_predictor.sources.finra_short import FinraShortInterestFetchResult, FinraShortSource, parse_finra_short_interest_records

FREE = TradingCosts(fee_per_order_usd=0.0, impact_coefficient=0.0, spy_half_spread=0.0)
EVERY_FIVE = TrainingRows(every=5)


def _market(open_: np.ndarray, close: np.ndarray, **changes: object) -> Market:
    rows, stocks = open_.shape
    days = tuple(np.datetime_as_string(np.datetime64("2021-01-04") + np.arange(rows)))
    base = Market(
        sessions=days, open=open_, close=close, unadjusted_close=close.copy(), spy_open=np.full(rows, 100.0),
        spy_close=np.full(rows, 100.0), half_spread=np.full((rows, stocks), 0.001), dollar_volume=np.full((rows, stocks), 1e8),
        volatility=np.full((rows, stocks), 0.02), atr_pct=np.full((rows, stocks), 0.02),
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def test_order_cost_is_fee_plus_half_spread_plus_impact() -> None:
    costs = TradingCosts(fee_per_order_usd=1.0, impact_coefficient=1.0)
    paid = costs.order_cost(4_000.0, half_spread=0.0005, dollar_volume=40_000_000.0, daily_volatility=0.02)
    assert paid == pytest.approx((1.0, 4_000.0 * 0.0005, 4_000.0 * 0.02 * 0.01))
    assert TradingCosts(minimum_rate=0.0025).order_cost(
        4_000.0, half_spread=0.0, dollar_volume=1e12, daily_volatility=0.02
    ).total == pytest.approx(11.0)
    with pytest.raises(ValueError, match="half-spread"):
        costs.order_cost(4_000.0, half_spread=float("nan"), dollar_volume=1e8, daily_volatility=0.02)


def test_spread_estimate_recovers_a_known_spread_and_never_goes_below_half_a_cent() -> None:
    rng = np.random.default_rng(1)
    paths = []
    for spread in (0.01, 0.03):
        middle = np.cumsum(rng.normal(0.0, 0.02 / np.sqrt(390), 300 * 390))
        paths.append(np.exp(middle + rng.choice([-1, 1], middle.size) * spread / 2).reshape(300, 390))
    day = np.stack(paths, axis=2)
    bars = (day[:, 0], day.max(axis=1), day.min(axis=1), day[:, -1])
    assert np.sqrt(edge_squared_spread(*bars)) == pytest.approx([0.01, 0.03], rel=0.15)
    flat = tuple(np.full((130, 1), 10.0) for _ in range(4))
    assert trailing_half_spreads(*flat, np.full((130, 1), 10.0))[-1, 0] == pytest.approx(0.0005)
    changed = [bar.copy() for bar in bars]
    for bar in changed:
        bar[200:] *= 1.5
    before, after = (trailing_half_spreads(*b, np.full((300, 2), 20.0)) for b in (bars, changed))
    np.testing.assert_array_equal(before[:200], after[:200])


def test_account_buys_at_the_next_open_and_pays_every_cost() -> None:
    open_, close = np.full((5, 1), 10.0), np.full((5, 1), 10.0)
    close[1:] = 11.0
    open_[2:] = 11.0
    rules = AccountRules(starting_cash_usd=3_500.0, names=1, maximum_weight=1.0)
    run = run_account(_market(open_, close), np.ones((5, 1)), first_decision=0, last_row=4, rules=rules, costs=TradingCosts())
    (order,) = run.orders
    assert (order.row, order.stock, order.side, order.quoted) == (1, 0, "buy", False)
    assert run.cost.total == pytest.approx(TradingCosts().order_cost(
        order.notional, half_spread=0.001, dollar_volume=1e8, daily_volatility=0.02
    ).total)
    assert run.value[-1] == pytest.approx(3_500.0 - run.cost.total + order.notional * 0.1)
    assert run.in_stocks[-1] + run.in_spy[-1] <= run.value[-1]


def test_scores_and_stress_flag_act_only_on_the_day_after_they_are_known() -> None:
    rng = np.random.default_rng(3)
    prices = 20.0 * np.cumprod(1 + rng.normal(0, 0.02, (60, 6)), axis=0)
    scores = rng.normal(size=(60, 6))
    rules = AccountRules(names=3, maximum_weight=0.5)
    parked = np.zeros(60, dtype=bool)

    def run(market: Market, park: np.ndarray, signal: np.ndarray = scores) -> object:
        return run_account(market, signal, first_decision=0, last_row=59, rules=rules, costs=FREE, parked=park).orders

    base = run(_market(prices, prices), parked)
    # The old engine read the entry day's own stress flag, which needs that day's close. Entry is row 1, decision row 0.
    entry_day_only = parked.copy()
    entry_day_only[1] = True
    assert run(_market(prices, prices), entry_day_only) == base
    decision_day = parked.copy()
    decision_day[0] = True
    assert not [order for order in run(_market(prices, prices), decision_day) if order[0] == 1]  # type: ignore[attr-defined]
    later = scores.copy()
    later[1:21] = -later[1:21]
    assert [o for o in run(_market(prices, prices), parked, later) if o[0] <= 21] == [o for o in base if o[0] <= 21]  # type: ignore[attr-defined]


def test_orders_below_the_minimum_are_never_sent() -> None:
    rng = np.random.default_rng(5)
    prices = 20.0 * np.cumprod(1 + rng.normal(0, 0.01, (200, 30)), axis=0)
    run = run_account(
        _market(prices, prices), rng.normal(size=prices.shape), first_decision=0, last_row=199, rules=AccountRules(), costs=TradingCosts()
    )
    assert len(run.orders) > 40
    assert min(o.notional for o in run.orders if o.side == "buy" or o.reason == "above its target size") >= 3_000.0 - 1e-6


def test_stop_loss_uses_yesterdays_close_and_dead_stock_is_counted() -> None:
    prices = np.full((40, 1), 50.0)
    prices[5:] = 40.0
    rules = AccountRules(starting_cash_usd=3_500.0, names=1, maximum_weight=1.0)
    run = run_account(_market(prices, prices), np.ones((40, 1)), first_decision=0, last_row=15, rules=rules, costs=FREE)
    assert [order[0] for order in run.orders] == [1, 6]


def _ending(prices: np.ndarray, rows: int = 40) -> dict[str, object]:
    return {"scores": np.ones((rows, 1)), "first_decision": 0, "last_row": 20, "costs": FREE,
            "rules": AccountRules(starting_cash_usd=3_500.0, names=1, maximum_weight=1.0)}


def test_an_ended_holding_pays_only_what_is_known_and_only_when_it_is_known() -> None:
    gone = np.full((40, 1), 50.0)
    gone[5:] = np.nan
    plan = _ending(gone)
    lost = run_account(_market(gone, gone), **plan)  # type: ignore[arg-type]
    assert [p.documented for p in lost.undocumented] == [False] and not lost.payouts
    assert lost.in_stocks[-1] == pytest.approx(0.7 * lost.in_stocks[0])  # marked down, and never turned into cash
    assert lost.in_spy[-1] == lost.in_spy[0]
    late = run_account(_market(gone, gone, settlements={0: Settlement(18, 1.2, True, "8-K")}), **plan)  # type: ignore[arg-type]
    np.testing.assert_array_equal(late.value[:17], lost.value[:17])  # a payout known on day 18 changes nothing earlier
    np.testing.assert_array_equal(late.in_spy[:17], lost.in_spy[:17])
    assert late.value[-1] / late.value[0] == pytest.approx(1.2, rel=0.002) and not late.undocumented


def test_an_unproven_payout_blocks_promotion() -> None:
    rng = np.random.default_rng(7)
    close = 50.0 * np.cumprod(1 + rng.normal(0.002, 0.01, (300, 20)), axis=0)
    close[150:, :3] = np.nan
    settled = {0: Settlement(151, 1.0, False, "last price"), 1: Settlement(151, 1.0, True, "8-K"), 2: Settlement(151, 1.0, True, "8-K")}
    case = judge_cost_case(
        _market(close, close, spy_close=100.0 * np.cumprod(1 + rng.normal(0, 0.01, 300)), settlements=settled), np.ones(close.shape),
        np.ones(close.shape, dtype=bool), first_decision=0, last_row=299, rules=AccountRules(), costs=FREE,
    )
    assert case.undocumented_exits > 0
    assert acceptance(case, case)["checks"]["every_ended_holding_has_a_documented_payout"] is False


def test_the_benchmark_receives_the_same_payouts_as_the_account() -> None:
    close = np.full((30, 2), 10.0)
    close[5:, 0] = np.nan
    member = np.ones((30, 2), dtype=bool)
    plan = {"first_decision": 0, "last_row": 21, "rebalance_sessions": 21}
    paid = equal_weight_basket(_market(close, close, settlements={0: Settlement(8, 1.5, True, "8-K")}), member, **plan)
    assert paid[6] == pytest.approx(1.0) and paid[7] == pytest.approx(1.25)
    assert equal_weight_basket(_market(close, close), member, **plan)[-1] == pytest.approx(0.85)


def _history(close: np.ndarray, days: Sequence[date], names: Sequence[str]) -> PriceHistory:
    return PriceHistory(close, close * 2.0, close * 2.0, tuple(days), tuple(names))


def test_a_takeover_pays_after_its_proof_is_public_and_a_bankruptcy_never_does() -> None:
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(20)]
    close = np.full((20, 4), 20.0)
    close[4:, :3] = np.nan  # three stocks stop trading, the fourth goes on
    before_open, after_open = datetime(2024, 1, 5, 13, 0, tzinfo=UTC), datetime(2024, 1, 9, 18, 0, tzinfo=UTC)
    events = {
        "a": [(before_open, "3.01"), (after_open, "2.01")], "b": [(before_open, "1.03,3.01,5.01")],
        "c": [(before_open, "3.01,5.01")], "d": [(before_open, "2.01,3.01")],
    }
    found = completed_takeovers(_history(close, days, "abcd"), events)
    assert {stock: (s.row, s.ratio, s.documented) for stock, s in found.items()} == {0: (9, 1.0, False), 2: (4, 1.0, False)}
    later = {**events, "c": [(before_open, "3.01"), (after_open, "5.01")]}
    assert completed_takeovers(_history(close, days, "abcd"), later)[2].row == 9  # proof filed later, cash later


def test_recorded_payouts_use_the_recorded_amount_after_the_payment_date() -> None:
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(10)]
    close = np.full((10, 3), 20.0)
    close[4:, :2] = np.nan
    close[6, 2] = 30.0
    history = _history(close, days, ("cik:1", "cik:2", "cik:3"))
    record = DocumentarySettlement(
        "cik:1", "AAA", "2024-01-04", "cash_merger", 50.0, "https://sec.gov", "a" * 64, payable_date="2024-01-06"
    )
    assert documented_payouts(history, (record,), {"cik:1": 0})[0] == Settlement(6, 1.25, True, "https://sec.gov")
    broker = {"BBB": [{
        "id": "x", "kind": "stock_and_cash_mergers", "process_date": "2024-01-07", "effective_date": "2024-01-05", "cash_rate": 4,
        "acquirer_rate": 1, "acquiree_rate": 2, "acquirer_symbol": "CCC",
    }]}
    paid = broker_payouts(history, broker, lambda sid, _: {"cik:2": "BBB"}.get(sid, "?"), lambda ticker, _: 2 if ticker == "CCC" else None)
    assert paid == {1: Settlement(7, (4 + 0.5 * 60.0) / 40.0, True, "alpaca:x")}
    unpriced = replace(history, unadjusted=np.where(np.arange(3) == 1, np.nan, history.unadjusted))
    assert broker_payouts(unpriced, broker, lambda sid, _: "BBB" if sid == "cik:2" else "?", lambda *_: 2) == {}


def test_sell_rules_come_before_the_rebalance_and_bar_the_stock_that_day() -> None:
    prices = np.full((60, 2), 50.0)
    prices[21:, 0] = 40.0  # falls at the close before the second rebalance, on row 22
    plan = {"scores": np.tile([2.0, 1.0], (60, 1)), "first_decision": 0, "last_row": 30, "costs": FREE}
    rules = AccountRules(starting_cash_usd=7_000.0, names=1, maximum_weight=1.0)
    sold = run_account(_market(prices, prices), rules=rules, **plan).orders  # type: ignore[arg-type]
    assert [(o.row, o.stock, o.reason) for o in sold[1:]] == [(22, 0, "stop loss"), (22, 1, "ranked high enough")]
    kept = run_account(_market(prices, prices), rules=replace(rules, sell_rules_on_rebalance_days=False), **plan)  # type: ignore[arg-type]
    assert [o.row for o in kept.orders] == [1]
    flat, adverse = np.full((60, 2), 50.0), np.zeros((60, 2), dtype=bool)
    adverse[21, 0] = True
    warned = run_account(_market(flat, flat), rules=rules, adverse=adverse, **plan).orders  # type: ignore[arg-type]
    assert [(o.row, o.stock, o.reason) for o in warned[1:]] == [(22, 0, "adverse filing"), (22, 1, "ranked high enough")]


def test_the_stop_restarts_with_each_holding_period_unless_told_otherwise() -> None:
    prices = np.full((60, 1), 50.0)
    prices[10:], prices[30:] = 48.0, 46.0  # -4% in each period, -8% in all; the stop is at -6%
    plan = {"scores": np.ones((60, 1)), "first_decision": 0, "last_row": 35, "costs": FREE}
    rules = AccountRules(starting_cash_usd=3_500.0, names=1, maximum_weight=1.0)
    assert len(run_account(_market(prices, prices), rules=rules, **plan).orders) == 1  # type: ignore[arg-type]
    first_price = run_account(_market(prices, prices), rules=replace(rules, restart_stop_at_rebalance=False), **plan)  # type: ignore[arg-type]
    assert [(o.row, o.reason) for o in first_price.orders[1:]] == [(31, "stop loss")]


def test_a_small_or_cash_poor_account_never_sends_a_small_order() -> None:
    prices = np.full((30, 20), 50.0)
    prices[2:, :5] = np.nan  # a third of the money is frozen in ended companies
    scores = np.tile(np.arange(20.0, 0.0, -1.0), (30, 1))
    for cash in (12_500.0, 30_000.0, 46_000.0):
        run = run_account(
            _market(prices, prices), scores, first_decision=0, last_row=29, rules=AccountRules(starting_cash_usd=cash), costs=TradingCosts()
        )
        buys = [o.notional for o in run.orders if o.side == "buy"]
        assert buys and min(buys) >= 3_000.0 - 1e-6


def test_collected_quotes_price_an_order_but_never_choose_it(tmp_path: Path) -> None:
    path = tmp_path / "quotes.parquet"
    orders = pd.DataFrame([{"session_date": "2021-01-05", "security_id": "cik:1", "ticker": "AAA"}])
    calls: list[tuple[str, date]] = []

    def fetch(symbol: str, day: date) -> list[dict[str, object]]:
        calls.append((symbol, day))
        return [{"bp": 9.99, "ap": 10.01, "t": "2021-01-05T14:31:01Z"}, {"bp": 0.0, "ap": 10.0}, {"bp": 10.0, "ap": 9.0}]

    collect_quote_spreads(orders, path, fetch=fetch)
    saved = collect_quote_spreads(orders, path, fetch=fetch).iloc[0]
    assert calls == [("AAA", date(2021, 1, 5))]
    assert (saved["quotes"], saved["quotes_ignored"], bool(saved["complete"])) == (1, 2, True)
    assert saved["first_quote_utc"] == "2021-01-05T14:31:01Z"
    assert summarize_quotes([])["half_spread"] is None
    quotes = load_real_quotes(path, ("2021-01-04", "2021-01-05", "2021-01-07"), {"cik:1": 0})
    assert quotes[1, 0] == pytest.approx(0.001) and np.isnan(quotes[[0, 2], 0]).all()
    prices = np.full((30, 1), 50.0)
    plan = {"scores": np.ones((30, 1)), "first_decision": 0, "last_row": 10, "costs": TradingCosts(),
            "rules": AccountRules(starting_cash_usd=3_500.0, names=1, maximum_weight=1.0)}
    measured = np.full((30, 1), np.nan)
    measured[1, 0] = 0.01  # on the day of the order itself
    (order,) = run_account(_market(prices, prices, quoted_half_spread=measured), **plan).orders  # type: ignore[arg-type]
    assert order.quoted and order.cost.spread == pytest.approx(order.notional * 0.01)


def test_every_start_day_is_judged_and_only_a_real_edge_passes() -> None:
    rng = np.random.default_rng(11)
    rows, stocks = 700, 60
    market_move = rng.normal(0.0002, 0.008, rows)
    spy = 100.0 * np.cumprod(1 + market_move)
    noise = rng.normal(0, 0.01, (rows, stocks))
    member = np.ones((rows, stocks), dtype=bool)
    verdicts = {}
    for name, extra in (("edge", np.where(np.arange(stocks) < 20, 0.0025, 0.0)), ("no_edge", np.zeros(stocks))):
        prices = 50.0 * np.cumprod(1 + market_move[:, None] + extra + noise, axis=0)
        case = judge_cost_case(
            _market(prices, prices, spy_open=spy, spy_close=spy), extra + rng.normal(0, 1e-6, (rows, stocks)), member,
            first_decision=0, last_row=rows - 1, rules=AccountRules(), costs=TradingCosts(),
        )
        assert len(case.account_returns) == 21
        verdicts[name] = acceptance(case, case)["passed"]
        if name == "no_edge":  # with nothing to find, an account can only lose its trading costs
            assert case.alpha_vs_spy_and_basket.yearly == pytest.approx(-0.012, abs=0.012)
    assert verdicts == {"edge": True, "no_edge": False}


def test_newey_west_matches_ordinary_regression_without_lags() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, 4_000)
    y = 0.0004 + 1.2 * x + rng.normal(0, 0.005, x.size)
    alpha = newey_west_alpha(y, x[:, None], lag=0)
    fit = np.linalg.lstsq(np.column_stack([np.ones(x.size), x]), y, rcond=None)[0]
    assert (alpha.yearly / 252, alpha.betas[0]) == pytest.approx(tuple(fit))
    assert alpha.t == pytest.approx(fit[0] / (0.005 / np.sqrt(x.size)), rel=0.05)


@pytest.fixture
def learnable() -> Callable[[], tuple[MidcapInputs, ResearchPanel]]:
    def build() -> tuple[MidcapInputs, ResearchPanel]:
        rng = np.random.default_rng(4)
        rows, stocks = 420, 40
        prices = (30.0 * np.cumprod(1 + rng.normal(0, 0.02, (rows, stocks)), axis=0)).astype(np.float32)
        ones = np.ones(rows, dtype=np.float32)
        panel = ResearchPanel(
            sessions=np.busday_offset("2019-01-01", np.arange(rows), roll="forward").astype("datetime64[D]"),
            security_ids=tuple(f"cik:{i:010d}" for i in range(stocks)), open=prices, high=prices, low=prices, close=prices,
            volume=prices, eligible=np.ones((rows, stocks), dtype=bool), sector=np.zeros((rows, stocks), dtype=np.int16),
            sector_names=("A",), spy_open=ones, spy_close=ones, qqq_open=ones, qqq_close=ones, development_end=date(2024, 5, 28),
        )
        shape = (rows, stocks)
        return MidcapInputs(
            rows=np.arange(rows), eligible=np.ones(shape, dtype=bool), stage1=rng.uniform(-0.5, 0.5, shape),
            catalysts=rng.normal(size=(*shape, 10)).astype(np.float32), rates=rng.normal(size=(*shape, 6)).astype(np.float32),
            beta=rng.normal(size=shape), idio_vol=rng.normal(size=shape), sector=np.zeros(shape, dtype=np.int16),
            sector_names=("A",), dollar_volume_20d=np.ones(shape), volatility_20d=np.ones(shape), rate_history=None,
        ), panel
    return build


def test_model_scores_never_see_a_later_price(learnable: Callable[[], tuple[MidcapInputs, ResearchPanel]]) -> None:
    inputs, panel = learnable()
    base = walk_forward_model_scores(inputs, panel, EVERY_FIVE)
    assert not np.isfinite(base[:FIRST_FIT_SESSIONS]).any()
    assert np.isfinite(base[FIRST_FIT_SESSIONS:]).all()
    changed = panel.open.copy()
    changed[FIRST_FIT_SESSIONS + 1 :] *= np.linspace(0.5, 2.0, changed.shape[1], dtype=np.float32)
    later = walk_forward_model_scores(inputs, replace(panel, open=changed), EVERY_FIVE)
    second_fit = FIRST_FIT_SESSIONS + 63
    np.testing.assert_array_equal(base[:second_fit], later[:second_fit])
    assert not np.array_equal(base[second_fit:], later[second_fit:])


def test_fundamental_score_needs_two_of_three_and_points_up(learnable: Callable[[], tuple[MidcapInputs, ResearchPanel]]) -> None:
    inputs, _ = learnable()
    inputs.catalysts[:, 0, 5:7] = np.nan
    inputs.catalysts[:, 1, 5:7] = 100.0
    inputs.rates[:, 1, 5] = 100.0
    scores = fundamental_scores(inputs)
    assert np.isnan(scores[:, 0]).all()
    assert (np.nanargmax(scores, axis=1) == 1).all()


def test_repository_judging_config_charges_one_dollar_and_keeps_the_sealed_period() -> None:
    config = load_run_config(Path("configs/runs/judge_strategies.toml"), StrategyJudgingRunConfig)
    assert (config.fee_per_order_usd, config.minimum_order_usd, config.development_end) == (1.0, 3_000.0, date(2024, 5, 28))
    assert config.account_usd / config.names > config.minimum_order_usd


def test_repeated_runs_are_not_new_experiments(tmp_path: Path) -> None:
    log = tmp_path / "trials.jsonl"
    old = {"command": "score", "settings": {"a": 1}, "headline": {}}
    judged = {"command": "judge-strategies", "settings": {"names": 15}, "headline": {"price_only": {}, "fundamentals": {}}}
    log.write_text("".join(json.dumps(run) + "\n" for run in (old, old, {**old, "settings": {"a": 2}}, judged, judged)))
    assert count_experiments(log) == 4
    assert count_experiments(log, ["fundamentals", "accruals"]) == 5
    assert count_experiments(tmp_path / "missing.jsonl") == 0


def test_short_interest_history_uses_both_settlement_days_and_keeps_only_known_symbols(tmp_path: Path) -> None:
    assert settlement_days(date(2018, 3, 1), date(2018, 4, 20)) == [date(2018, 3, 15), date(2018, 3, 29), date(2018, 4, 13)]
    row = {"currentShortPositionQuantity": 100, "daysToCoverQuantity": 2.0}

    class Finra(FinraShortSource):
        def fetch_short_interest(self, *, settlement_date: date | None = None, **_: object) -> FinraShortInterestFetchResult:
            assert settlement_date is not None
            records = parse_finra_short_interest_records(
                [{**row, "symbolCode": s, "settlementDate": settlement_date.isoformat()} for s in ("GONE", "OTHER")],
                dissemination_lag_sessions=9,
            )
            return FinraShortInterestFetchResult("url", datetime(2026, 1, 1, tzinfo=UTC), b"", "", tuple(records))

    frame = collect_short_interest_history(
        frozenset({"GONE"}), tmp_path / "history.parquet", first=date(2018, 3, 1), last=date(2018, 3, 31), source=Finra()
    )
    assert frame["symbol"].tolist() == ["GONE", "GONE"]
    assert frame["available_date"].tolist() == ["2018-03-28", "2018-04-12"]


def test_a_renamed_company_is_not_a_loss_but_a_vanished_one_is() -> None:
    roster = pd.DataFrame([
        {"cik": "1", "ticker": "AAN", "valid_from": "2021-01-01", "valid_to": "2021-01-05"},
        {"cik": "2", "ticker": "AAN", "valid_from": "2021-01-06", "valid_to": "2021-01-08"},
        {"cik": "3", "ticker": "GONE", "valid_from": "2021-01-01", "valid_to": "2021-01-05"},
        {"cik": "4", "ticker": "GONE", "valid_from": "2021-06-01", "valid_to": "2021-12-31"},
    ])
    close = np.array([[10.0, np.nan, 10.0], [11.0, np.nan, 9.0], [np.nan, 11.0, np.nan]])
    stock_of = {"cik:1": 0, "cik:2": 1, "cik:3": 2}
    days = [date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6)]
    history = PriceHistory(close, close * 2.0, close * 2.0, tuple(days), tuple(stock_of))
    assert continued_companies(history, stock_of, roster) == {0: Settlement(2, 1.0, True, "the ticker trades on as cik:2")}
    another = replace(history, unadjusted_open=close * 6.0)  # a price this different is not the same company
    assert continued_companies(another, stock_of, roster) == {}


def test_naming_the_symbols_does_not_change_the_short_interest_rule(tmp_path: Path) -> None:
    path = tmp_path / "si.parquet"
    pd.DataFrame([
        {"symbol": s, "settlement_date": "2021-01-15", "dissemination_date": "2021-01-28", "current_short_position_quantity": 10,
         "days_to_cover_quantity": dtc}
        for s, dtc in (("LOW", 2.0), ("HIGH", 30.0), ("OTHER", 1.0))
    ]).to_parquet(path)
    days = [date(2021, 1, 27), date(2021, 1, 28), date(2021, 6, 1)]
    allowed, veto, _ = load_causal_midcap_dtc_guard_sets(tmp_path, decision_dates=days, short_interest_parquet=path)
    assert allowed == {("2021-01-28", "LOW"), ("2021-01-28", "OTHER")} and veto == {("2021-01-28", "HIGH")}
    named, named_veto, _ = load_causal_midcap_dtc_guard_sets(
        tmp_path, decision_dates=days, short_interest_parquet=path, symbols={"LOW", "HIGH"}
    )
    assert named == {("2021-01-28", "LOW")} and named_veto == veto


def test_sector_rank_favours_no_small_sector_and_ignores_tiny_ones() -> None:
    sector = np.asarray([[0] * 10 + [1] * 5 + [2] * 4], dtype=np.int16)
    values = np.arange(19, dtype=np.float64)[None, :]
    include = np.ones((1, 19), dtype=bool)
    ranks = sector_rank(values, include, sector)
    assert ranks[0, 9] == pytest.approx(0.45) and ranks[0, 14] == pytest.approx(0.40)
    assert np.isnan(ranks[0, 15:]).all()  # only four stocks
    include[0, 9] = False
    assert np.isnan(sector_rank(values, include, sector)[0, 9])


def test_published_measures_point_the_published_way(learnable: Callable[[], tuple[MidcapInputs, ResearchPanel]]) -> None:
    inputs, _ = learnable()
    shape = inputs.eligible.shape
    rising = np.broadcast_to(np.arange(shape[1], dtype=np.float32), shape).copy()
    measures = {name: rising.copy() for name in ("gross_profit_to_assets", "asset_growth", "accruals")}
    measures["accruals"][:, 0] = np.nan
    one_sector = replace(inputs, sector=np.zeros(shape, dtype=np.int16), eligible=np.ones(shape, dtype=bool), company_measures=measures)
    assert (np.argmax(published_measure_scores(one_sector, ("gross_profit_to_assets",)), axis=1) == shape[1] - 1).all()
    assert (np.argmax(published_measure_scores(one_sector, ("asset_growth",)), axis=1) == 0).all()
    assert np.isnan(published_measure_scores(one_sector, ("accruals",))[:, 0]).all()
    both = published_measure_scores(one_sector, ("asset_growth", "accruals"))
    assert np.isfinite(both[:, 0]).all()  # one of two known is enough


def test_noon_orders_use_the_first_noon_bar_on_the_adjusted_scale(tmp_path: Path) -> None:
    roster = pd.DataFrame([
        {"cik": "1", "ticker": "AAA", "valid_from": date(2020, 1, 1), "valid_to": date(2021, 1, 5)},
        {"cik": "1", "ticker": "NEW", "valid_from": date(2021, 1, 6), "valid_to": date(2021, 12, 31)},
        {"cik": "2", "ticker": "BRK-B", "valid_from": date(2020, 1, 1), "valid_to": date(2021, 12, 31)},
    ])
    asked: dict[date, list[str]] = {}

    def fetch(symbols: Sequence[str], day: date) -> dict[str, list[dict[str, object]]]:
        asked[day] = list(symbols)
        bars = [{"t": f"{day}T17:05:00Z", "vw": 99.0, "v": 5}, {"t": f"{day}T17:00:00Z", "vw": 20.0, "v": 700, "n": 9}]
        return {symbol: bars for symbol in symbols if symbol != "BRK.B"}

    collect_noon_prices(roster, tmp_path, first=date(2021, 1, 5), last=date(2021, 1, 6), fetch=fetch)
    assert asked == {date(2021, 1, 5): ["AAA", "BRK.B", "SPY"], date(2021, 1, 6): ["BRK.B", "NEW", "SPY"]}
    saved = pd.read_parquet(tmp_path / "2021.parquet").set_index(["session_date", "ticker"]).loc[("2021-01-05", "AAA")]
    assert (saved["volume"], saved["delay_minutes"], saved["bar_start_new_york"][11:16]) == (700.0, 0, "12:00")
    prices = np.full((2, 2), 11.0)
    market = replace(_market(prices, prices), sessions=("2021-01-05", "2021-01-06"), unadjusted_close=np.full((2, 2), 22.0))
    table = load_noon_prices([tmp_path], market.sessions, {"cik:1": 0, "cik:2": 1})
    assert table.dollar_volume[0, 0] == 14_000.0 and table.delay_minutes[0, 0] == 0.0
    noon = noon_market(market, table, np.array([200.0, 200.0]))
    assert noon.open[:, 0] == pytest.approx([10.0, 10.0]) and np.isnan(noon.open[:, 1]).all()  # no trade, no fill
    assert noon.spy_open == pytest.approx([10.0, 10.0])
    assert (market.open == 11.0).all()


def test_noon_fills_change_the_account_but_not_the_benchmarks() -> None:
    rng = np.random.default_rng(3)
    close = 50.0 * np.cumprod(1 + rng.normal(0, 0.01, (200, 20)), axis=0)
    market = _market(close, close, spy_close=100.0 * np.cumprod(1 + rng.normal(0, 0.01, 200)))
    ranked, member = rng.normal(size=close.shape), np.ones(close.shape, dtype=bool)
    plan = {"first_decision": 0, "last_row": 199, "rules": AccountRules(), "costs": FREE}
    at_open = judge_cost_case(market, ranked, member, **plan)  # type: ignore[arg-type]
    cheaper = judge_cost_case(market, ranked, member, fills=replace(market, open=close * 0.99), **plan)  # type: ignore[arg-type]
    assert cheaper.basket_returns == at_open.basket_returns and cheaper.spy_returns == at_open.spy_returns
    assert cheaper.account_returns != at_open.account_returns


def test_noon_strategies_share_the_score_of_their_open_twin() -> None:
    for name, strategy in ALL_STRATEGIES.items():
        if name.endswith("_noon"):
            twin = ALL_STRATEGIES[name.removesuffix("_noon")]
            assert strategy.trade_at == "noon" and twin.trade_at == "open"
            assert (strategy.score, strategy.measures, strategy.names) == (twin.score, twin.measures, twin.names)


def test_a_month_of_noon_prices_far_from_the_close_belongs_to_another_company() -> None:
    close = np.full((63, 2), 100.0)
    noon = close * 1.002
    noon[:42, 0] = 5.0  # the ticker's earlier owner
    noon[10, 1] = 70.0  # one wild day is real trading
    wrong = prices_of_another_company(noon, close)
    assert wrong[:42, 0].all() and not wrong[42:, 0].any() and not wrong[:, 1].any()


def test_index_stocks_only_teach_the_model(learnable: Callable[[], tuple[MidcapInputs, ResearchPanel]]) -> None:
    inputs, panel = learnable()
    shape = inputs.eligible.shape
    index, midcaps = np.zeros(shape, dtype=bool), np.ones(shape, dtype=bool)
    index[:, :15], midcaps[:, :15] = True, False
    inputs = replace(inputs, eligible=midcaps, index_members=index, biotech_midcaps=np.zeros(shape, dtype=bool))
    returns = np.random.default_rng(1).normal(size=shape)
    pooled = training_targets(inputs, returns, TrainingRows(every=21, index_members=True))
    alone = training_targets(inputs, returns, TrainingRows(every=21))
    assert np.isfinite(pooled[::21]).all() and not np.isfinite(pooled[1:21]).any()
    np.testing.assert_array_equal(pooled[:, 15:], alone[:, 15:])  # each group is ranked among itself
    scores = walk_forward_model_scores(inputs, panel, TrainingRows(every=21, index_members=True))
    assert np.isnan(scores[:, :15]).all() and np.isfinite(scores[FIRST_FIT_SESSIONS:, 15:]).all()
    without = walk_forward_model_scores(inputs, panel, TrainingRows(every=21))
    assert not np.array_equal(scores[FIRST_FIT_SESSIONS:, 15:], without[FIRST_FIT_SESSIONS:, 15:])


def test_costs_are_added_one_at_a_time() -> None:
    config = load_run_config(Path("configs/runs/judge_strategies.toml"), StrategyJudgingRunConfig)
    paid = {
        name: costs.order_cost(4_000.0, half_spread=0.003, dollar_volume=4e7, daily_volatility=0.02)
        for name, costs in cost_cases(config, None).items()
    }
    assert paid["no_costs"] == (0.0, 0.0, 0.0) and paid["fee_only"] == (1.0, 0.0, 0.0)
    assert paid["fee_and_spread"] == pytest.approx((1.0, 12.0, 0.0)) and paid["normal"] == pytest.approx((1.0, 12.0, 0.8))


def test_selection_skill_compares_the_top_names_with_their_peers() -> None:
    returns = np.tile(np.linspace(0.0, 0.19, 20), (60, 1))
    days = [f"{2020 + i // 30}-01-01" for i in range(60)]
    skill = selection_skill(returns, np.ones((60, 20), dtype=bool), returns, np.zeros(60), days, names=5, lag=3)
    assert skill["mean_return_above_all_midcaps"] == pytest.approx(0.17 - 0.095) and skill["mean_return_above_spy"] == pytest.approx(0.17)
    assert set(skill["by_year_above_spy"]) == {"2020", "2021"}


def test_each_run_gets_its_own_folder_with_every_order(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    close = 50.0 * np.cumprod(1 + rng.normal(0.0005, 0.01, (320, 25)), axis=0)
    market = _market(close, close, spy_close=100.0 * np.cumprod(1 + rng.normal(0.0004, 0.01, 320)))
    market = replace(market, sessions=tuple((date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(320)))
    config = StrategyJudgingRunConfig(report_dir=Path("reports"), purpose="reconciliation", with_index_companies=False)
    cases = judge_all(
        {"open": market, "noon": market}, {"price_only": rng.normal(size=close.shape)}, {"midcaps": np.ones(close.shape, dtype=bool)},
        first_decisions={"price_only": 0}, config=config, parked=np.zeros(320, dtype=bool), adverse=np.zeros(close.shape, dtype=bool),
    )
    ids = tuple(f"cik:{i}" for i in range(25))

    def save() -> tuple[Path, dict[str, object]]:
        return save_run(
            tmp_path, cases, config, sessions=market.sessions, first_decisions={"price_only": 0}, skill={"price_only": {}},
            scored={"price_only": 1.0}, estimated_half_spreads=np.full(4, 0.001), experiments=1, security_ids=ids,
            ticker_of=lambda sid, _: sid, bar_volume={}, input_sha256={"prices": "a"}, code_hash="0" * 64,
        )

    folder, report = save()
    orders = pd.read_parquet(folder / "orders.parquet")
    assert len(orders) == sum(len(run.orders) for run in cases["price_only"]["normal"].runs)
    assert (orders["fee_usd"] == 1.0).all() and not orders["real_quote"].any()
    assert report["research_only"] is True and report["actionable"] is False
    assert file_sha256(folder / "orders.parquet") == report["files_sha256"]["orders.parquet"]  # type: ignore[index]
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with patch("market_predictor.evaluation.reports.datetime") as clock:
        clock.now.return_value = datetime.fromisoformat(str(report["recorded_at_utc"]))
        with pytest.raises(FileExistsError):
            save()
    assert before == {path.name: path.read_bytes() for path in folder.iterdir()}


def test_only_a_gap_in_our_prices_drops_a_company_never_a_delisting() -> None:
    close, member = np.full((10, 4), 10.0), np.zeros((10, 4), dtype=bool)
    close[5:, :3] = np.nan
    member[:5, :2] = True  # both stop on their last index day; the second one was bought
    dropped = prices_lost_after_leaving_the_index(close, member, {1}, ("a", "b", "c", "d"))
    assert dropped.tolist() == [True, False, False, False]  # the third was delisted as a mid-cap and stays


def test_the_model_and_fundamentals_count_equally_and_both_must_be_known(
    learnable: Callable[[], tuple[MidcapInputs, ResearchPanel]],
) -> None:
    inputs, panel = learnable()
    margin = inputs.catalysts.copy()
    margin[:, 0, :] = np.nan
    inputs = replace(inputs, catalysts=margin, rates=np.where(np.arange(inputs.eligible.shape[1])[:, None] == 0, np.nan, inputs.rates))
    both = strategy_scores(ALL_STRATEGIES["model_and_fundamentals"], inputs, panel)
    model = strategy_scores(ALL_STRATEGIES["current_model"], inputs, panel)
    basics = strategy_scores(ALL_STRATEGIES["fundamentals"], inputs, panel)
    assert np.isnan(both[:FIRST_FIT_SESSIONS]).all()  # nothing before the model has closed trades to learn from
    np.testing.assert_array_equal(np.isfinite(both), np.isfinite(model) & np.isfinite(basics))
    assert np.isnan(both[:, 0]).all() and np.isfinite(both[FIRST_FIT_SESSIONS:, 1:]).any()
    day = both.shape[0] - 1
    known = np.isfinite(both[day])
    ranks = [pd.Series(score[day]).rank().to_numpy() for score in (model, basics)]
    sizes = [np.isfinite(score[day]).sum() - 1 for score in (model, basics)]
    expected = sum((rank - 1) / size - 0.5 for rank, size in zip(ranks, sizes, strict=True)) / 2
    np.testing.assert_allclose(both[day, known], expected[known])


def test_stress_sells_everything_the_next_session_and_stocks_return_at_the_next_rebalance() -> None:
    prices = np.full((60, 4), 20.0)
    stress = np.zeros(60, dtype=bool)
    stress[[5, 30]] = True
    rules = AccountRules(names=3, maximum_weight=0.4, unused_money="cash", sell_all_on_stress=True)

    def run(flag: np.ndarray, **changes: object) -> object:
        return run_account(
            _market(prices, prices), np.ones((60, 4)), first_decision=0, last_row=59, rules=replace(rules, **changes),  # type: ignore[arg-type]
            costs=FREE, parked=flag,
        )

    account = run(stress)
    assert {(o.row, o.side) for o in account.orders} == {(1, "buy"), (6, "sell"), (22, "buy"), (31, "sell"), (43, "buy")}  # type: ignore[attr-defined]
    assert (account.in_stocks[5:21] == 0.0).all() and (account.in_spy == 0.0).all()  # type: ignore[attr-defined]
    assert {o.row for o in run(stress, sell_all_on_stress=False).orders} == {1}  # type: ignore[attr-defined]
    later = stress.copy()
    later[31:] = True
    assert [o for o in run(later).orders if o.row <= 31] == [o for o in account.orders if o.row <= 31]  # type: ignore[attr-defined]


def test_unused_money_enters_spy_only_after_a_close_above_its_long_average() -> None:
    rows = 260
    prices, spy = np.full((rows, 1), 20.0), np.full(rows, 100.0)
    spy[220:240], spy[240:] = 110.0, 80.0
    stress = np.zeros(rows, dtype=bool)
    stress[229] = True
    rules = AccountRules(unused_money="spy_in_uptrend", sell_all_on_stress=True)

    def in_spy(path: np.ndarray) -> np.ndarray:
        market = _market(prices, prices, spy_open=path, spy_close=path)
        run = run_account(market, np.full((rows, 1), np.nan), first_decision=99, last_row=rows - 1, rules=rules, costs=FREE, parked=stress)
        return np.flatnonzero(run.in_spy > 0.0) + run.first_row

    held = [*range(221, 230), *range(231, 241)]  # known at the close of 220, out for stress, out after the close of 240
    assert in_spy(spy).tolist() == held
    changed = spy.copy()
    changed[235:] = 300.0
    assert [r for r in in_spy(changed) if r <= 235] == [r for r in held if r <= 235]


def test_only_the_midcaps_only_strategy_ignores_market_stress() -> None:
    rng = np.random.default_rng(5)
    close = 20.0 * np.cumprod(1 + rng.normal(0, 0.01, (320, 25)), axis=0)
    market = _market(close, close, spy_close=100.0 * np.cumprod(1 + rng.normal(0, 0.01, 320)))
    names = ("fundamentals_noon", "fundamentals_midcaps_only")
    cases = judge_all(
        {"open": market, "noon": market}, {name: np.ones(close.shape) for name in names},
        {"midcaps": np.ones(close.shape, dtype=bool)}, first_decisions=dict.fromkeys(names, 0),
        config=StrategyJudgingRunConfig(report_dir=Path("reports")), parked=np.ones(320, dtype=bool),
        adverse=np.zeros(close.shape, dtype=bool),
    )
    bought = {name: [len(run.orders) for run in cases[name]["normal"].runs] for name in names}
    assert set(bought["fundamentals_noon"]) == {0} and min(bought["fundamentals_midcaps_only"]) >= 15
    assert all((run.in_spy == 0.0).all() for run in cases["fundamentals_midcaps_only"]["normal"].runs)
