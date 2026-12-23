"""Every strategy the judge knows: how it scores stocks, how many it holds, and when and how it trades.

``STRATEGIES`` holds the candidates. ``RECONCILIATION`` repeats the model of 14 December 2026 and changes one thing at a
time, only to explain where its result went. Nothing is chosen from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final, Literal

import numpy as np

from market_predictor.cohorts.training.contracts import FloatArray
from market_predictor.cohorts.training.midcap_inputs import MidcapInputs
from market_predictor.evaluation.signals import (
    TrainingRows,
    fundamental_scores,
    published_measure_scores,
    walk_forward_model_scores,
)
from market_predictor.evaluation.simulator import UnusedMoney
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical.index_momentum import sp500_momentum_scores
from market_predictor.features.technical.predictors import centered_rank

TradeTime = Literal["open", "noon"]
ShortInterestHistory = Literal["all", "first_download"]
Universe = Literal["midcaps", "sp500"]


@dataclass(frozen=True, slots=True)
class Strategy:
    """``None`` means the value from the run settings."""

    score: str  # which score ranks the stocks; strategies may share one
    description: str
    measures: tuple[str, ...] = ()
    training: TrainingRows | None = None
    universe: Universe = "midcaps"  # the stocks it may own, and the ones the benchmark owns equally
    trade_at: TradeTime = "open"
    names: int | None = None
    minimum_order_usd: float | None = None
    keep_rank: int = 50
    short_interest: ShortInterestHistory = "all"
    sell_rules_on_rebalance_days: bool = True
    restart_stop_at_rebalance: bool = True
    unused_money: UnusedMoney = "spy"
    sell_all_on_stress: bool = False
    lowest_score_to_buy: float = -math.inf  # a held stock below it stays while it is ranked
    sells_between_rebalances: bool = True  # stop loss and adverse filings
    uses_stress_rule: bool = True  # off: buys and holds through market stress
    fixed_cost_rate: float | None = None  # replaces fee, spread and impact; only to repeat the older test


def _measure(name: str, text: str) -> Strategy:
    return Strategy(name, f"{text}, ranked inside the sector.", (name,))


def _changed(strategy: Strategy, text: str, **changes: object) -> Strategy:
    return replace(strategy, description=f"{strategy.description} {text}", **changes)  # type: ignore[arg-type]


def _model(score: str, text: str, rows: TrainingRows) -> Strategy:
    return Strategy(score, f"Two-stage ridge model trained on {text}, refitted each quarter on trades already closed.", training=rows)


_NOON: Final = "Every order is filled at 12:00."
_CASH: Final = "Unused money stays in cash. All stocks are sold the session after market stress appears."
_CURRENT = _model("current_model", "mid-caps every 5 sessions, without clinical-trial companies", TrainingRows(every=5))
_FUNDAMENTALS = Strategy(
    "fundamentals", "Equal average of gross-margin change, revenue acceleration and free cash flow. Nothing fitted."
)
_ORIGINAL = _model(
    "original_model", "S&P 500 and mid-cap stocks every 21 sessions, as on 14 December 2026",
    TrainingRows(every=21, index_members=True, biotech=True),
)
_COMBINED = Strategy(
    "combined_measures", "Equal average of the four published measures. All four were fixed in advance; none was picked for its result.",
    ("gross_profit_to_assets", "net_share_issuance", "asset_growth", "accruals"),
)
STRATEGIES: Final[dict[str, Strategy]] = {
    "price_only": Strategy(
        "price_only", "Price-and-quality rank with sector, beta and volatility effects removed. Nothing fitted."
    ),
    "current_model": _CURRENT,
    "fundamentals": _FUNDAMENTALS,
    "gross_profit_to_assets": _measure("gross_profit_to_assets", "High twelve-month gross profit over total assets"),
    "net_share_issuance": _measure("net_share_issuance", "Low one-year change in the share count"),
    "asset_growth": _measure("asset_growth", "Low one-year change in total assets"),
    "accruals": _measure("accruals", "Low twelve-month profit not backed by cash, over total assets"),
    "combined_measures": _COMBINED,
    "combined_measures_25": _changed(
        _COMBINED, "25 names, held until rank 100, orders from $1,500.", names=25, keep_rank=100, minimum_order_usd=1_500.0
    ),
    "combined_measures_noon": _changed(_COMBINED, _NOON, trade_at="noon"),
    "current_model_noon": _changed(_CURRENT, _NOON, trade_at="noon"),
    "fundamentals_noon": _changed(_FUNDAMENTALS, _NOON, trade_at="noon"),
    "fundamentals_cash": _changed(
        _FUNDAMENTALS, f"{_NOON} {_CASH}", trade_at="noon", unused_money="cash", sell_all_on_stress=True
    ),
    "fundamentals_cash_or_strong_spy": _changed(
        _FUNDAMENTALS, f"{_NOON} {_CASH} Without stress it goes into SPY while SPY is above its 200-session average.",
        trade_at="noon", unused_money="spy_in_uptrend", sell_all_on_stress=True,
    ),
    "fundamentals_midcaps_only": _changed(
        _FUNDAMENTALS, f"{_NOON} Always in stocks, also in market stress. Never SPY.",
        trade_at="noon", unused_money="cash", uses_stress_rule=False,
    ),
    "current_model_cash": _changed(_CURRENT, f"{_NOON} {_CASH}", trade_at="noon", unused_money="cash", sell_all_on_stress=True),
    "model_and_fundamentals": Strategy(
        "model_and_fundamentals", f"Equal average of the ranks of current_model and fundamentals; both must be known. {_NOON}",
        training=_CURRENT.training, trade_at="noon",
    ),
    "sp500_momentum": Strategy(
        "sp500_momentum",
        "Retired rule, for comparison: S&P 500 members by 126- and 252-session return and closeness to the 252-session high. Buys from "
        f"the top 15% above their 50- and 200-session averages, holds in the top 35%. No stop loss, no news. {_NOON}",
        universe="sp500", trade_at="noon", keep_rank=500, lowest_score_to_buy=1.0, sells_between_rebalances=False,
        uses_stress_rule=False,
    ),
}
_FIRST_ACCOUNT_RULES: Final[dict[str, object]] = {"minimum_order_usd": 1.0, "sell_rules_on_rebalance_days": False}
RECONCILIATION: Final[dict[str, Strategy]] = {
    "original_model": _ORIGINAL,
    "midcap_rows_only": _model(
        "midcap_rows_only", "mid-cap stocks every 21 sessions", TrainingRows(every=21, biotech=True)
    ),
    "original_rows_every_5": _model(
        "original_rows_every_5", "S&P 500 and mid-cap stocks every 5 sessions", TrainingRows(every=5, index_members=True, biotech=True)
    ),
    "midcap_rows_every_5": _model("midcap_rows_every_5", "mid-cap stocks every 5 sessions", TrainingRows(every=5, biotech=True)),
    "current_model": _CURRENT,
    "original_first_short_interest": _changed(
        _ORIGINAL, "Short interest from the first download of 1,108 symbols.", short_interest="first_download"
    ),
    "current_first_short_interest": _changed(
        _CURRENT, "Short interest from the first download of 1,108 symbols.", short_interest="first_download"
    ),
    "original_first_account_rules": _changed(
        _ORIGINAL, "Orders of any size, no sell rules on rebalance days.", **_FIRST_ACCOUNT_RULES
    ),
    "original_first_account_rules_and_cost": _changed(
        _ORIGINAL, "Orders of any size, no sell rules on rebalance days, 0.05% per side.", fixed_cost_rate=0.0005, **_FIRST_ACCOUNT_RULES
    ),
    "original_stop_from_first_price": _changed(
        _ORIGINAL, "The stop loss is always measured from the first purchase.", restart_stop_at_rebalance=False
    ),
    "original_model_noon": _changed(_ORIGINAL, _NOON, trade_at="noon"),
    "current_model_noon": STRATEGIES["current_model_noon"],
    "price_only": STRATEGIES["price_only"],
}
ALL_STRATEGIES: Final[dict[str, Strategy]] = {**RECONCILIATION, **STRATEGIES}


def strategy_scores(strategy: Strategy, inputs: MidcapInputs, panel: ResearchPanel) -> FloatArray:
    if strategy.training is not None:
        model = walk_forward_model_scores(inputs, panel, strategy.training)
        if strategy.score != "model_and_fundamentals":
            return model
        return (centered_rank(model, inputs.eligible) + centered_rank(fundamental_scores(inputs), inputs.eligible)) / 2.0
    if strategy.measures:
        return published_measure_scores(inputs, strategy.measures)
    if strategy.score == "sp500_momentum":
        assert inputs.index_members is not None
        return sp500_momentum_scores(panel.close.astype(np.float64), inputs.rows, inputs.index_members)
    if strategy.score == "price_only":
        return np.where(inputs.eligible, inputs.stage1, np.nan)
    return fundamental_scores(inputs)


__all__ = ["ALL_STRATEGIES", "RECONCILIATION", "STRATEGIES", "ShortInterestHistory", "Strategy", "TradeTime", "Universe", "strategy_scores"]
