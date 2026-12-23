"""Judge one strategy on every possible start day, against SPY and against owning all mid-caps equally."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.evaluation.costs import TradingCosts
from market_predictor.evaluation.simulator import (
    AccountRules,
    AccountRun,
    BoolArray,
    FloatArray,
    Market,
    equal_weight_basket,
    run_account,
)

SESSIONS_PER_YEAR: Final = 252
MINIMUM_ALPHA_T: Final = 3.0
MINIMUM_SELECTION_T: Final = 2.0  # after also removing the return of simply owning every mid-cap
MINIMUM_SHARE_OF_STARTS: Final = 2 / 3


@dataclass(frozen=True)
class Alpha:
    """Return left after removing exposure to the benchmarks, with a Newey-West t-statistic."""

    yearly: float
    t: float
    betas: tuple[float, ...]


def newey_west_alpha(returns: FloatArray, benchmarks: npt.NDArray[np.float64], *, lag: int) -> Alpha:
    design = np.column_stack([np.ones(returns.size), benchmarks])
    inverse = np.linalg.inv(design.T @ design)
    coefficients = inverse @ design.T @ returns
    scores = design * (returns - design @ coefficients)[:, None]
    middle = scores.T @ scores
    for step in range(1, min(lag, returns.size - 1) + 1):
        cross = scores[step:].T @ scores[:-step]
        middle += (1.0 - step / (lag + 1.0)) * (cross + cross.T)
    error = math.sqrt(float((inverse @ middle @ inverse)[0, 0]))
    t = float(coefficients[0]) / error if error > 0.0 else 0.0
    return Alpha(float(coefficients[0]) * SESSIONS_PER_YEAR, t, tuple(float(b) for b in coefficients[1:]))


def _daily(path: FloatArray) -> FloatArray:
    return path[1:] / path[:-1] - 1.0


def deepest_fall(path: FloatArray) -> float:
    """Largest drop from an earlier daily closing peak."""
    return float(np.min(path / np.maximum.accumulate(path) - 1.0))


@dataclass(frozen=True)
class CostCase:
    """All start days of one strategy under one cost assumption."""

    runs: tuple[AccountRun, ...]
    spy_paths: tuple[FloatArray, ...]  # value of one dollar at each close, bought when the account starts
    basket_paths: tuple[FloatArray, ...]
    starting_cash: float
    alpha_vs_spy: Alpha
    alpha_vs_spy_and_basket: Alpha

    @property
    def account_returns(self) -> tuple[float, ...]:
        return tuple(float(run.value[-1]) / self.starting_cash - 1.0 for run in self.runs)

    @property
    def spy_returns(self) -> tuple[float, ...]:
        return tuple(float(path[-1]) - 1.0 for path in self.spy_paths)

    @property
    def basket_returns(self) -> tuple[float, ...]:
        return tuple(float(path[-1]) - 1.0 for path in self.basket_paths)

    @property
    def worst_drawdown(self) -> float:
        return min(deepest_fall(run.value) for run in self.runs)

    @property
    def undocumented_exits(self) -> int:
        return sum(len(run.undocumented) for run in self.runs)

    def share_beating(self, benchmark: tuple[float, ...]) -> float:
        return float(np.mean([a > b for a, b in zip(self.account_returns, benchmark, strict=True)]))

    def to_dict(self) -> dict[str, Any]:
        accounts, runs = np.asarray(self.account_returns), self.runs
        falls = {
            "": [deepest_fall(run.value) for run in runs], "spy_": [deepest_fall(path) for path in self.spy_paths],
            "all_midcaps_": [deepest_fall(path) for path in self.basket_paths],
        }
        value = float(np.mean([run.value.mean() for run in runs]))
        years = float(np.mean([run.value.size for run in runs])) / SESSIONS_PER_YEAR
        traded = sum(run.traded_usd for run in runs)
        orders = [order for run in runs for order in run.orders]
        stocks, spy = (float(np.mean([np.mean(part / run.value) for run, part in zip(runs, parts, strict=True)])) for parts in (
            [run.in_stocks for run in runs], [run.in_spy for run in runs],
        ))
        cost = {part: sum(getattr(run.cost, part) for run in runs) for part in ("fee", "spread", "impact")}
        beaten = {
            "spy": sum(a > b for a, b in zip(accounts, self.spy_returns, strict=True)),
            "all_midcaps": sum(a > b for a, b in zip(accounts, self.basket_returns, strict=True)),
        }
        return {
            "start_days": len(runs),
            "total_return_median": float(np.median(accounts)),
            "total_return_worst": float(accounts.min()),
            "total_return_best": float(accounts.max()),
            "spy_total_return_median": float(np.median(self.spy_returns)),
            "all_midcaps_total_return_median": float(np.median(self.basket_returns)),
            "starts_beating_spy": int(beaten["spy"]),
            "starts_beating_all_midcaps": int(beaten["all_midcaps"]),
            "alpha_vs_spy_per_year": self.alpha_vs_spy.yearly,
            "alpha_vs_spy_t": self.alpha_vs_spy.t,
            "beta_to_spy": self.alpha_vs_spy.betas[0],
            "alpha_vs_spy_and_midcaps_per_year": self.alpha_vs_spy_and_basket.yearly,
            "alpha_vs_spy_and_midcaps_t": self.alpha_vs_spy_and_basket.t,
            **{f"{who}drawdown_median": float(np.median(fall)) for who, fall in falls.items()},
            **{f"{who}drawdown_worst": float(np.min(fall)) for who, fall in falls.items()},
            "yearly_turnover_one_side": traded / len(runs) / 2.0 / value / years,
            "average_cost_per_side": sum(cost.values()) / traded if traded > 0.0 else 0.0,
            "cost_usd_per_account": {part: paid / len(runs) for part, paid in cost.items()},
            "average_share_in_stocks": stocks, "average_share_in_spy": spy, "average_share_in_cash": 1.0 - stocks - spy,
            "stock_orders_per_account": len(orders) / len(runs),
            "share_of_orders_with_real_quotes": sum(order.quoted for order in orders) / max(len(orders), 1),
            "share_of_orders_with_real_quotes_by_start": [
                sum(order.quoted for order in run.orders) / max(len(run.orders), 1) for run in runs
            ],
            "ended_companies_paid_from_records": sum(p.documented for run in runs for p in run.payouts),
            "ended_companies_without_a_documented_payout": self.undocumented_exits,
        }


def judge_cost_case(
    market: Market, scores: FloatArray, member: BoolArray, *, first_decision: int, last_row: int,
    rules: AccountRules, costs: TradingCosts, parked: BoolArray | None = None, adverse: BoolArray | None = None,
    fills: Market | None = None,
) -> CostCase:
    """Run one account for each of the ``rebalance_sessions`` possible start days.

    ``fills`` holds the prices and spreads of orders not sent at the open. The benchmarks always start at the open.
    """
    starts = range(first_decision, first_decision + rules.rebalance_sessions)
    if last_row <= starts[-1] + 2 * rules.rebalance_sessions:
        raise ValueError("not enough sessions to judge every start day")
    runs: list[AccountRun] = []
    baskets: list[FloatArray] = []
    for start in starts:
        runs.append(run_account(
            fills or market, scores, first_decision=start, last_row=last_row, rules=rules, costs=costs,
            parked=parked, adverse=adverse,
        ))
        baskets.append(equal_weight_basket(
            market, member, first_decision=start, last_row=last_row, rebalance_sessions=rules.rebalance_sessions,
        ))
    common = starts[-1] + 1  # first session on which every account is open
    pooled = np.mean([_daily(run.value[common - run.first_row :]) for run in runs], axis=0)
    basket = np.mean([_daily(path[common - run.first_row :]) for path, run in zip(baskets, runs, strict=True)], axis=0)
    spy = _daily(market.spy_close[common : last_row + 1])
    return CostCase(
        runs=tuple(runs), basket_paths=tuple(baskets), starting_cash=rules.starting_cash_usd,
        spy_paths=tuple(market.spy_close[run.first_row : last_row + 1] / market.spy_open[run.first_row] for run in runs),
        alpha_vs_spy=newey_west_alpha(pooled, spy[:, None], lag=rules.rebalance_sessions),
        alpha_vs_spy_and_basket=newey_west_alpha(
            pooled, np.column_stack([spy, basket]), lag=rules.rebalance_sessions
        ),
    )


def selection_skill(
    scores: FloatArray, eligible: BoolArray, returns: FloatArray, spy_returns: FloatArray, days: Sequence[str], *, names: int, lag: int,
) -> dict[str, Any]:
    """Average 21-session return of the top ``names`` before any cost or account rule, minus all eligible stocks and SPY.

    ``returns`` runs from the next open to the open 21 sessions later. Every decision day counts once.
    """
    above_peers, above_spy, years = [], [], []
    for day in range(scores.shape[0]):
        peers = returns[day, eligible[day] & np.isfinite(returns[day])]
        known = np.flatnonzero(np.isfinite(scores[day]) & np.isfinite(returns[day]))
        if known.size < names or not np.isfinite(spy_returns[day]):
            continue
        best = float(np.mean(returns[day, known[np.argsort(-scores[day, known], kind="stable")[:names]]]))
        above_peers.append(best - float(np.mean(peers)))
        above_spy.append(best - float(spy_returns[day]))
        years.append(days[day][:4])
    if len(above_peers) <= lag + 2:
        return {"decision_days": len(above_peers)}
    out: dict[str, Any] = {"decision_days": len(above_peers)}
    for name, lift in (("all_midcaps", np.asarray(above_peers)), ("spy", np.asarray(above_spy))):
        average = newey_west_alpha(lift, np.empty((lift.size, 0)), lag=lag)
        by_year = pd.Series(lift).groupby(years).mean()
        out[f"mean_return_above_{name}"] = float(lift.mean())
        out[f"t_above_{name}"] = average.t
        out[f"by_year_above_{name}"] = {str(year): float(value) for year, value in by_year.items()}
    return out


def acceptance(normal: CostCase, stress: CostCase) -> dict[str, Any]:
    """Every check must pass. The high t-value allows for the many ideas already tried on this data."""
    checks = {
        "alpha_vs_spy_t_at_least_3": normal.alpha_vs_spy.t >= MINIMUM_ALPHA_T,
        "alpha_vs_spy_and_midcaps_t_at_least_2": normal.alpha_vs_spy_and_basket.t >= MINIMUM_SELECTION_T,
        "beats_spy_on_two_thirds_of_starts": normal.share_beating(normal.spy_returns) >= MINIMUM_SHARE_OF_STARTS,
        "beats_all_midcaps_on_two_thirds_of_starts": normal.share_beating(normal.basket_returns) >= MINIMUM_SHARE_OF_STARTS,
        "alpha_stays_positive_at_stress_cost": stress.alpha_vs_spy.yearly > 0.0,
        "every_ended_holding_has_a_documented_payout": normal.undocumented_exits == 0,
    }
    return {"passed": all(checks.values()), "checks": checks}


__all__ = ["Alpha", "CostCase", "acceptance", "deepest_fall", "judge_cost_case", "newey_west_alpha", "selection_skill"]
