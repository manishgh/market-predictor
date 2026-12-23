"""The years after 2024-05-28: how they are collected, and that they open only once and only on purpose."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.training.wider_panel_loader import LATER_YEARS, universe_folders
from market_predictor.collection.later_years import (
    continue_filings,
    continue_prices,
    dated_tickers,
    doubtful_companies,
)
from market_predictor.core.errors import SealedPeriodError
from market_predictor.core.run_config import StrategyJudgingRunConfig, load_run_config
from market_predictor.evaluation.costs import TradingCosts
from market_predictor.evaluation.runner import refuse_a_second_look, run_strategy_judging
from market_predictor.evaluation.simulator import AccountRules, Market, run_account
from market_predictor.features.technical.index_momentum import sp500_momentum_scores

FIRST, LAST = date(2024, 5, 29), date(2024, 5, 31)
DAYS = ("2024-05-28", "2024-05-29", "2024-05-30", "2024-05-31")


def _bars(prices: Mapping[str, tuple[list[float], list[float]]]) -> Any:
    def fetch(ticker: str, first: date, last: date, named_on: date, adjustment: str) -> list[Mapping[str, Any]]:
        assert named_on == date(2024, 5, 28)  # the company is named by the last saved day, also when it is renamed later
        closes = prices.get(ticker, ([], []))[0 if adjustment == "all" else 1]
        return [{"t": f"{d}T04:00:00Z", "o": c, "h": c, "l": c, "c": c, "v": 100.0} for d, c in zip(DAYS, closes, strict=False)]

    return fetch


def test_later_prices_join_the_saved_scale_and_bad_joins_are_left_out() -> None:
    live = pd.DataFrame({"cik": ["1", "2", "3", "4", "5"], "ticker": ["OLD", "SPLIT", "WRONG", "NONE", "GONE"]})
    fetch = _bars({
        "OLD": ([10.0, 11.0, 12.0, 13.0], [20.0, 22.0, 24.0, 26.0]),
        "SPLIT": ([30.0, 33.0, 36.0, 39.0], [90.0, 99.0, 108.0, 117.0]),  # split 3:1 after the history was saved
        "WRONG": ([5.0, 5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0]),
        "GONE": ([8.0, 8.0], [8.0, 8.0]),
    })
    bars, closes, roster, left_out = continue_prices(
        live, {"OLD": 9.0, "SPLIT": 90.0, "WRONG": 50.0, "GONE": 8.0}, {"SPLIT": 90.0, "WRONG": 50.0},
        [("OLD", "NEW", date(2024, 5, 31))], first=FIRST, last=LAST, fetch=fetch,
    )
    assert set(left_out) == {"3", "4"}
    assert bars[bars["cik"] == "1"]["close"].tolist() == pytest.approx([9.9, 10.8, 11.7])
    assert bars[bars["cik"] == "1"]["ticker"].tolist() == ["OLD", "OLD", "NEW"]
    assert bars[bars["cik"] == "2"]["close"].tolist() == pytest.approx([99.0, 108.0, 117.0])
    assert closes[closes["cik"] == "1"]["close"].tolist() == [22.0, 24.0, 26.0]
    assert roster[roster["cik"] == "5"]["valid_to"].tolist() == [date(2024, 5, 29)]  # its last price, not the end of the test


def test_two_companies_with_one_ticker_are_both_left_out() -> None:
    same = ([10.0, 10.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0])
    bars, _, _, left_out = continue_prices(
        pd.DataFrame({"cik": ["1", "2", "3"], "ticker": ["A", "B", "C"]}), {"A": 10.0, "B": 10.0, "C": 10.0}, {},
        [("A", "B", date(2024, 5, 30))], first=FIRST, last=LAST, fetch=_bars({"A": same, "B": same, "C": same}),
    )
    assert set(left_out) == {"1", "2"} and set(bars["cik"]) == {"3"}


def test_ticker_changes_are_followed_in_order() -> None:
    changes = [("A", "B", date(2024, 6, 3)), ("X", "Y", date(2024, 6, 4)), ("B", "C", date(2024, 6, 5))]
    assert dated_tickers("A", changes, FIRST, date(2024, 6, 10)) == [
        ("A", FIRST, date(2024, 6, 2)), ("B", date(2024, 6, 3), date(2024, 6, 4)), ("C", date(2024, 6, 5), date(2024, 6, 10)),
    ]


def test_new_shares_and_bankruptcies_end_the_old_company() -> None:
    live = pd.DataFrame({"cik": ["1", "2", "3"], "ticker": ["REBORN", "BROKE", "FINE"]})
    _, _, roster, left_out = continue_prices(
        live, {"REBORN": 1.0, "BROKE": 1.0, "FINE": 1.0}, {}, [("BROKE", "BROKQ", date(2024, 5, 31))], first=FIRST, last=LAST,
        fetch=_bars({
            "REBORN": ([1.0, 1.0, 17.0, 17.0], [1.0, 1.0, 17.0, 17.0]), "BROKE": ([1.0, 0.5, 0.4, 0.3], [1.0, 0.5, 0.4, 0.3]),
            "FINE": ([1.0, 1.1, 3.9, 3.9], [1.0, 1.1, 3.9, 3.9]),
        }),
    )
    assert not left_out
    assert roster.set_index("cik")["valid_to"].to_dict() == {"1": date(2024, 5, 29), "2": date(2024, 5, 30), "3": LAST}


def test_silent_companies_and_known_wrong_numbers_are_left_out_but_never_a_bankruptcy() -> None:
    doubtful = doubtful_companies({"0001575828": 500, "silent": 500, "bankrupt": 500, "bought": 80}, {"0001575828", "bankrupt"})
    assert set(doubtful) == {"0001575828", "silent"}


def test_filings_keep_only_the_new_york_dates_of_the_later_years() -> None:
    block = {
        "form": ["8-K", "8-K", "10-Q", "S-3"], "accessionNumber": ["a", "b", "c", "d"], "items": ["2.02", "8.01", "", ""],
        "acceptanceDateTime": [f"2024-05-{when}:00:00.000Z" for when in ("28T23", "29T12", "30T12", "30T12")],
    }
    frame = continue_filings(["0000000001"], first=FIRST, last=LAST, fetch=lambda cik, since: [block])
    assert frame["accession_number"].tolist() == ["b", "d"]
    assert (frame["available_at_utc"] >= datetime(2024, 5, 29, tzinfo=UTC)).all()


def test_the_later_folder_is_read_only_when_the_period_is_opened(tmp_path: Path) -> None:
    before = universe_folders(tmp_path, development_end=date(2024, 5, 28), with_index_companies=True)
    after = universe_folders(tmp_path, development_end=date(2026, 7, 8), with_index_companies=True)
    assert tmp_path / LATER_YEARS not in before and after == [*before, tmp_path / LATER_YEARS]
    with pytest.raises(SealedPeriodError):
        run_strategy_judging(tmp_path, StrategyJudgingRunConfig(development_end=date(2026, 7, 8)))
    with pytest.raises(ValueError, match="first_decision"):
        StrategyJudgingRunConfig(purpose="reserved_period", development_end=date(2026, 7, 8))


def test_the_reserved_years_are_used_for_one_list_of_strategies(tmp_path: Path) -> None:
    config = load_run_config(Path("configs/runs/check_reserved_period.toml"), StrategyJudgingRunConfig)
    assert config.first_decision == FIRST and config.purpose == "reserved_period"
    log = tmp_path / "trials.jsonl"
    refuse_a_second_look(log, config)
    log.write_text(json.dumps({"command": "judge-reserved-period", "headline": dict.fromkeys(config.strategies)}) + "\n", encoding="utf-8")
    refuse_a_second_look(log, config)  # the same four again, once real quotes are collected
    with pytest.raises(ValueError, match="already used"):
        refuse_a_second_look(log, config.model_copy(update={"strategies": ("price_only",)}))


def test_momentum_uses_past_prices_and_separates_buying_from_keeping() -> None:
    rng = np.random.default_rng(5)
    close = 50.0 * np.cumprod(1 + rng.normal(np.linspace(-0.001, 0.002, 40), 0.004, (300, 40)), axis=0)
    close[299, 39] *= 0.7  # still a strong year, but now below its averages
    rows, member = np.arange(280, 300), np.ones((20, 40), dtype=bool)
    member[:, 38] = False
    scores = sp500_momentum_scores(close, rows, member)
    assert np.isnan(scores[:, 38]).all() and np.isnan(scores[-1, 0])
    assert scores[-2, 39] > 1.0 and not scores[-1, 39] > 0.0
    assert ((scores[-1] >= 1.0).sum(), np.isfinite(scores[-1]).sum()) <= (6, 14)
    future = close.copy()
    future[295:] *= rng.uniform(0.5, 2.0, (5, 40))
    np.testing.assert_array_equal(sp500_momentum_scores(future, rows, member)[:15], scores[:15])


def test_a_stock_below_the_buying_score_is_kept_but_never_bought() -> None:
    flat = np.full((60, 3), 10.0)
    market = Market(
        sessions=tuple(str(i) for i in range(60)), open=flat, close=flat, unadjusted_close=flat, spy_open=flat[:, 0],
        spy_close=flat[:, 0], half_spread=np.full(flat.shape, 0.001), dollar_volume=np.full(flat.shape, 1e9),
        volatility=np.full(flat.shape, 0.01), atr_pct=np.full(flat.shape, 0.02),
    )
    scores = np.tile([1.5, -0.2, np.nan], (60, 1))
    scores[20:, 0] = -0.5  # bought earlier, may now only be kept
    run = run_account(
        market, scores, first_decision=0, last_row=59, costs=TradingCosts(fee_per_order_usd=1.0),
        rules=AccountRules(names=2, maximum_weight=0.5, lowest_score_to_buy=1.0, sells_between_rebalances=False),
    )
    assert {(order.stock, order.side) for order in run.orders} == {(0, "buy")} and run.in_stocks[-1] > 0.0
