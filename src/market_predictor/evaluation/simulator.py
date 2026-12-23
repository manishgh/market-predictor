"""One funded account: buy the top-ranked stocks, rebalance every 21 sessions, pay estimated costs, keep the rest in SPY or cash."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from market_predictor.evaluation.costs import OrderCost, TradingCosts
from market_predictor.evaluation.settlements import Settlement

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
STALE_SESSIONS: Final = 10
UNRESOLVED_HAIRCUT: Final = 0.30
SPY_TREND_SESSIONS: Final = 200
UnusedMoney = Literal["spy", "cash", "spy_in_uptrend"]


@dataclass(frozen=True)
class Market:
    """Sessions x stocks price and cost inputs.

    Every row holds only what was known by that session's close, except ``open`` (the price orders are filled at) and
    ``quoted_half_spread`` (measured while that session's orders are filled). Those two price an order; they never help
    to choose one.
    """

    sessions: tuple[str, ...]
    open: FloatArray
    close: FloatArray
    unadjusted_close: FloatArray
    spy_open: FloatArray
    spy_close: FloatArray
    half_spread: FloatArray  # estimate from past daily prices
    dollar_volume: FloatArray
    volatility: FloatArray
    atr_pct: FloatArray
    settlements: Mapping[int, Settlement] = field(default_factory=dict)
    quoted_half_spread: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class AccountRules:
    starting_cash_usd: float = 50_000.0
    names: int = 15
    keep_rank: int = 50
    maximum_weight: float = 0.08
    minimum_order_usd: float = 3_000.0
    rebalance_sessions: int = 21
    stop_atr_multiple: float = 3.0
    stale_sessions: int = STALE_SESSIONS
    unresolved_haircut: float = UNRESOLVED_HAIRCUT
    sell_rules_on_rebalance_days: bool = True
    restart_stop_at_rebalance: bool = True  # each 21-session holding period measures its stop from its own first price
    unused_money: UnusedMoney = "spy"
    sell_all_on_stress: bool = False  # on any day, not only on a rebalance day; stocks return at the next rebalance
    lowest_score_to_buy: float = -float("inf")  # a held stock below it stays while it is ranked
    sells_between_rebalances: bool = True  # stop loss and adverse filings


class Order(NamedTuple):
    row: int
    stock: int
    notional: float
    side: str  # buy or sell
    reason: str
    cost: OrderCost
    quoted: bool  # priced with a collected quote, not with the daily-price estimate


class Payout(NamedTuple):
    row: int
    stock: int
    value: float
    documented: bool
    source: str


@dataclass(slots=True)
class _Holding:
    shares: float
    entry_price: float
    atr_pct: float
    last_price: float
    stale: int = 0
    markdown: float = 0.0

    @property
    def worth(self) -> float:
        return self.shares * self.last_price * (1.0 - self.markdown)


@dataclass(frozen=True)
class AccountRun:
    first_row: int
    value: FloatArray  # account value at each close, from ``first_row``
    in_stocks: FloatArray  # dollars in stocks at each close; the rest is SPY and cash
    in_spy: FloatArray
    cost: OrderCost  # all orders, SPY too
    traded_usd: float
    orders: tuple[Order, ...]
    payouts: tuple[Payout, ...]
    frozen: tuple[Payout, ...]  # holdings without a price or a payout when the test ends

    @property
    def undocumented(self) -> tuple[Payout, ...]:
        return tuple(p for p in self.payouts if not p.documented) + self.frozen


class _Account:
    def __init__(self, market: Market, rules: AccountRules, costs: TradingCosts) -> None:
        self.market, self.rules, self.costs = market, rules, costs
        self.cash = rules.starting_cash_usd
        self.spy = 0.0
        self.held: dict[int, _Holding] = {}
        self.fees = self.spreads = self.impacts = self.traded = 0.0
        self.orders: list[Order] = []
        self.payouts: list[Payout] = []

    def _pay(self, cost: OrderCost, notional: float) -> float:
        self.fees += cost.fee
        self.spreads += cost.spread
        self.impacts += cost.impact
        self.traded += notional
        return cost.total

    def _charge(self, row: int, stock: int, notional: float, side: str, reason: str) -> float:
        # The order is sent before today's volume is known. After a trading gap the last known values still apply.
        def known(table: FloatArray) -> float:
            past = table[:row, stock]
            finite = np.flatnonzero(np.isfinite(past))
            return float(past[finite[-1]]) if finite.size else float("nan")

        quote = float("nan") if self.market.quoted_half_spread is None else float(self.market.quoted_half_spread[row, stock])
        quoted = bool(np.isfinite(quote))
        cost = self.costs.order_cost(
            notional, half_spread=quote if quoted else known(self.market.half_spread),
            dollar_volume=known(self.market.dollar_volume), daily_volatility=known(self.market.volatility),
        )
        self.orders.append(Order(row, stock, notional, side, reason, cost, quoted))
        return self._pay(cost, notional)

    def sell(self, row: int, stock: int, reason: str, notional: float | None = None) -> None:
        holding, price = self.held[stock], float(self.market.open[row, stock])
        value = holding.shares * price
        amount = value if notional is None else min(notional, value)
        self.cash += amount - self._charge(row, stock, amount, "sell", reason)
        holding.shares -= amount / price
        if notional is None or holding.shares * price <= 1e-6:
            del self.held[stock]

    def buy(self, row: int, stock: int, notional: float) -> None:
        price = float(self.market.open[row, stock])
        self.cash -= notional + self._charge(row, stock, notional, "buy", "ranked high enough")
        if stock in self.held:
            self.held[stock].shares += notional / price
        else:
            self.held[stock] = _Holding(notional / price, price, float(self.market.atr_pct[row - 1, stock]), price)

    def raise_cash(self, row: int, needed: float) -> None:
        price = float(self.market.spy_open[row])
        if needed <= self.cash or self.spy <= 0.0:
            return
        amount = min(self.spy * price, max(needed - self.cash, self.rules.minimum_order_usd) * 1.001 + 2.0)
        self.spy -= amount / price
        self.cash += amount - self._pay(self.costs.spy_order_cost(amount), amount)

    def place_unused_money(self, row: int, stressed: bool) -> None:
        """Hold what is not in stocks as the rules say, judged by the previous close."""
        if self.rules.unused_money == "cash":
            return
        if self.rules.unused_money == "spy_in_uptrend":
            past = self.market.spy_close[max(0, row - SPY_TREND_SESSIONS) : row]
            if stressed or past.size < SPY_TREND_SESSIONS or not past[-1] > past.mean():
                self.sell_spy(row)
                return
        self.park_cash_in_spy(row)

    def sell_spy(self, row: int) -> None:
        amount = self.spy * float(self.market.spy_open[row])
        if amount > 0.0:
            self.spy = 0.0
            self.cash += amount - self._pay(self.costs.spy_order_cost(amount), amount)

    def park_cash_in_spy(self, row: int) -> None:
        price = float(self.market.spy_open[row])
        amount = self.cash - self.costs.spy_order_cost(self.cash).total
        if amount < self.rules.minimum_order_usd or not np.isfinite(price):
            return
        self.spy += amount / price
        self.cash -= amount + self._pay(self.costs.spy_order_cost(amount), amount)

    def tradable(self, row: int, stock: int) -> bool:
        price = float(self.market.open[row, stock])
        return bool(np.isfinite(price) and price > 0.0)

    def collect_payouts(self, row: int) -> None:
        """Turn an ended holding into cash once its payout is known. Without one the shares stay, marked down."""
        for stock, holding in list(self.held.items()):
            payout = self.market.settlements.get(stock)
            if payout is not None and payout.row <= row and not self.tradable(row, stock):
                value = holding.shares * holding.last_price * payout.ratio
                self.cash += value
                self.payouts.append(Payout(row, stock, value, payout.documented, payout.source))
                del self.held[stock]

    def rebalance(self, row: int, scores: FloatArray, parked: bool, barred: set[int]) -> None:
        ranked: list[int] = []
        if not parked:
            usable = np.flatnonzero(np.isfinite(scores))
            order = usable[np.lexsort((usable, -scores[usable]))]
            ranked = [int(s) for s in order if int(s) not in barred and self.tradable(row, int(s))]
        wealth = self.cash + self.spy * float(self.market.spy_open[row]) + sum(
            h.shares * float(self.market.open[row, s]) if self.tradable(row, s) else h.worth for s, h in self.held.items()
        )
        slots = min(self.rules.names, int(wealth // self.rules.minimum_order_usd))
        frozen = [s for s in self.held if not self.tradable(row, s)]
        chosen = [s for s in ranked[: self.rules.keep_rank] if s in self.held][: max(0, slots - len(frozen))]
        for stock in ranked:
            if len(chosen) + len(frozen) >= slots:
                break
            if stock not in chosen and scores[stock] >= self.rules.lowest_score_to_buy:
                chosen.append(stock)
        for stock in [s for s in self.held if s not in chosen and s not in frozen]:
            self.sell(row, stock, "market stress" if parked else "no longer ranked high enough")
        if not chosen:
            return
        # Below $37,500 an 8% position would be smaller than the minimum order, so the minimum order sets the size.
        target = min(wealth / slots, max(wealth * self.rules.maximum_weight, self.rules.minimum_order_usd))
        wanted: dict[int, float] = {}
        for stock in chosen:
            current = self.held[stock].shares * float(self.market.open[row, stock]) if stock in self.held else 0.0
            gap = target - current
            if gap <= -self.rules.minimum_order_usd:
                self.sell(row, stock, "above its target size", -gap)
            elif stock not in self.held or gap >= self.rules.minimum_order_usd:
                wanted[stock] = gap
            if stock in self.held and self.rules.restart_stop_at_rebalance:
                self.held[stock].entry_price = float(self.market.open[row, stock])
                self.held[stock].atr_pct = float(self.market.atr_pct[row - 1, stock])
        reserve = 1.01  # room for fees and spread
        self.raise_cash(row, sum(wanted.values()) * reserve)
        while wanted:
            scale = min(1.0, self.cash / (sum(wanted.values()) * reserve))
            if min(wanted.values()) * scale >= self.rules.minimum_order_usd * (1.0 - 1e-9):
                break
            wanted.popitem()  # too little cash for all of them: drop the lowest ranked rather than send small orders
        for stock, amount in wanted.items():
            self.buy(row, stock, amount * scale)

    def apply_sell_rules(self, row: int, adverse: BoolArray | None) -> set[int]:
        """Sell at today's price on what yesterday's close and filings showed."""
        sold: set[int] = set()
        for stock, holding in list(self.held.items()):
            if not self.tradable(row, stock):
                continue
            previous = float(self.market.close[row - 1, stock])
            fell = np.isfinite(previous) and np.isfinite(holding.atr_pct) and (
                previous / holding.entry_price - 1.0 <= -self.rules.stop_atr_multiple * holding.atr_pct
            )
            warned = adverse is not None and bool(adverse[row - 1, stock])
            if fell or warned:
                self.sell(row, stock, "adverse filing" if warned else "stop loss")
                sold.add(stock)
        return sold

    def mark(self, row: int) -> tuple[float, float, float]:
        for stock, holding in self.held.items():
            price = float(self.market.close[row, stock])
            if np.isfinite(price) and price > 0.0:
                holding.last_price, holding.stale, holding.markdown = price, 0, 0.0
            else:
                holding.stale += 1
                if holding.stale >= self.rules.stale_sessions:
                    holding.markdown = self.rules.unresolved_haircut
        stocks, spy = sum(h.worth for h in self.held.values()), self.spy * float(self.market.spy_close[row])
        return self.cash + spy + stocks, stocks, spy


def run_account(
    market: Market,
    scores: FloatArray,
    *,
    first_decision: int,
    last_row: int,
    rules: AccountRules,
    costs: TradingCosts,
    parked: BoolArray | None = None,
    adverse: BoolArray | None = None,
) -> AccountRun:
    """``scores[r]``, ``parked[r]`` and ``adverse[r]`` are known at the close of row ``r`` and traded at ``r + 1``."""
    account = _Account(market, rules, costs)
    first_row = first_decision + 1
    marks: list[tuple[float, float, float]] = []
    for row in range(first_row, last_row + 1):
        account.collect_payouts(row)
        rebalancing = (row - first_row) % rules.rebalance_sessions == 0
        stressed = bool(parked[row - 1]) if parked is not None else False
        barred: set[int] = set()
        if stressed and rules.sell_all_on_stress and not rebalancing:
            for stock in [s for s in account.held if account.tradable(row, s)]:
                account.sell(row, stock, "market stress")
        if rules.sells_between_rebalances and (not rebalancing or rules.sell_rules_on_rebalance_days):
            barred = account.apply_sell_rules(row, adverse)
        if rebalancing:
            if adverse is not None and rules.sells_between_rebalances and rules.sell_rules_on_rebalance_days:
                barred |= {int(s) for s in np.flatnonzero(adverse[row - 1])}
            account.rebalance(row, scores[row - 1], stressed, barred)
        account.place_unused_money(row, stressed)
        marks.append(account.mark(row))
    value, stocks, spy = (np.asarray(column, dtype=np.float64) for column in zip(*marks, strict=True))
    return AccountRun(
        first_row, value, stocks, spy, OrderCost(account.fees, account.spreads, account.impacts), account.traded,
        tuple(account.orders), tuple(account.payouts),
        tuple(
            Payout(last_row, stock, held.worth, False, "no price and no payout on record")
            for stock, held in account.held.items() if held.stale >= rules.stale_sessions
        ),
    )


def equal_weight_basket(
    market: Market, member: BoolArray, *, first_decision: int, last_row: int, rebalance_sessions: int,
    stale_sessions: int = STALE_SESSIONS, unresolved_haircut: float = UNRESOLVED_HAIRCUT,
) -> FloatArray:
    """Cost-free value of owning every eligible stock equally, on the same trading days as the account.

    An ended company pays what the account would receive: its payout once known, otherwise the same markdown.
    """
    first_row, wealth = first_decision + 1, 1.0
    out = np.empty(last_row - first_row + 1, dtype=np.float64)
    for row in range(first_row, last_row + 1, rebalance_sessions):
        buy = market.open[row]
        stocks = np.flatnonzero(member[row - 1] & np.isfinite(buy) & (buy > 0.0))
        end = min(row + rebalance_sessions, last_row + 1)
        path = np.empty(end - row, dtype=np.float64)
        price, stale = buy[stocks].copy(), np.zeros(stocks.size, dtype=np.int64)
        worth = price.copy()
        for offset, day in enumerate(range(row, end)):
            seen = market.close[day, stocks]
            fresh = np.isfinite(seen) & (seen > 0.0)
            price, stale = np.where(fresh, seen, price), np.where(fresh, 0, stale + 1)
            worth = price * np.where(stale >= stale_sessions, 1.0 - unresolved_haircut, 1.0)
            for i in np.flatnonzero(~fresh):
                payout = market.settlements.get(int(stocks[i]))
                if payout is not None and payout.row <= day:
                    worth[i] = price[i] * payout.ratio
            path[offset] = float(np.mean(worth / buy[stocks])) if stocks.size else 1.0
        out[row - first_row : end - first_row] = wealth * path
        if end <= last_row and stocks.size:  # switch baskets at the next open
            seen = market.open[end, stocks]
            worth = np.where(np.isfinite(seen) & (seen > 0.0), seen, worth)
            wealth *= float(np.mean(worth / buy[stocks]))
    return out


__all__ = ["AccountRules", "AccountRun", "Market", "Order", "Payout", "UnusedMoney", "equal_weight_basket", "run_account"]
