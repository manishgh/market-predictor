"""Estimated cost of one order placed in market hours: broker fee, half the bid-ask spread, and market impact.

These are estimates from public quotes, not fills reported by a broker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple


class OrderCost(NamedTuple):
    fee: float
    spread: float
    impact: float

    @property
    def total(self) -> float:
        return self.fee + self.spread + self.impact


@dataclass(frozen=True, slots=True)
class TradingCosts:
    """``cost = fee + notional x (half_spread + impact)`` where ``half_spread = (ask - bid) / 2 / mid``.

    Impact follows the square-root rule: ``coefficient x daily volatility x sqrt(notional / daily dollar volume)``.
    ``minimum_rate`` is a floor per side, used only for the stress run. ``spread_share`` is 0 only to split the total cost.
    ``fixed_rate`` replaces spread and impact with one rate, used only to repeat an older test.
    """

    fee_per_order_usd: float = 1.0
    impact_coefficient: float = 1.0
    minimum_rate: float = 0.0
    spy_half_spread: float = 0.0001
    spread_share: float = 1.0
    fixed_rate: float | None = None

    def __post_init__(self) -> None:
        for name in ("fee_per_order_usd", "impact_coefficient", "minimum_rate", "spy_half_spread", "spread_share"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")

    def order_cost(self, notional: float, *, half_spread: float, dollar_volume: float, daily_volatility: float) -> OrderCost:
        """Dollar cost of one stock order. Missing market data raises rather than pricing the order as free."""
        if not (math.isfinite(half_spread) and half_spread >= 0.0):
            raise ValueError("an order needs a known half-spread")
        if not (math.isfinite(dollar_volume) and dollar_volume > 0.0 and math.isfinite(daily_volatility)):
            raise ValueError("an order needs known dollar volume and volatility")
        if self.fixed_rate is not None:
            return OrderCost(self.fee_per_order_usd, notional * self.fixed_rate, 0.0)
        impact = self.impact_coefficient * daily_volatility * math.sqrt(notional / dollar_volume)
        spread = max(self.minimum_rate - impact, self.spread_share * half_spread)
        return OrderCost(self.fee_per_order_usd, notional * spread, notional * impact)

    def spy_order_cost(self, notional: float) -> OrderCost:
        return OrderCost(self.fee_per_order_usd, notional * self.spy_half_spread * self.spread_share, 0.0)


__all__ = ["OrderCost", "TradingCosts"]
