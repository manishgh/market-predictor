"""Tiered one-way transaction cost model for funded portfolio simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from market_predictor.modeling.portfolio.contracts import ALLOWED_COHORTS


@dataclass(frozen=True, slots=True)
class CostModel:
    """Tiered one-way transaction cost model (basis points per side) with stress multiplier."""

    sp500_cost_bps: float = 10.0
    midcap_cost_bps: float = 25.0
    spy_cost_bps: float = 2.0
    cost_multiplier: float = 1.0
    catalyst_earnings_cost_bps: float | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("sp500_cost_bps", self.sp500_cost_bps),
            ("midcap_cost_bps", self.midcap_cost_bps),
            ("spy_cost_bps", self.spy_cost_bps),
            ("cost_multiplier", self.cost_multiplier),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
        if self.catalyst_earnings_cost_bps is not None and (
            not math.isfinite(self.catalyst_earnings_cost_bps)
            or self.catalyst_earnings_cost_bps < 0.0
        ):
            raise ValueError(
                f"catalyst_earnings_cost_bps must be finite and >= 0.0, got {self.catalyst_earnings_cost_bps!r}"
            )
        for cohort in ("sp500", "midcap_liquid", "catalyst_earnings", "spy"):
            if self.one_way_rate(cohort) >= 1.0:
                raise ValueError(
                    f"effective one-way cost rate for {cohort!r} must be < 1.0, "
                    f"got {self.one_way_rate(cohort)!r}"
                )

    def one_way_rate(self, cohort: str) -> float:
        """Return effective one-way fractional cost rate for a cohort or ``'spy'``."""
        if cohort == "sp500":
            base_bps = self.sp500_cost_bps
        elif cohort == "midcap_liquid":
            base_bps = self.midcap_cost_bps
        elif cohort == "catalyst_earnings":
            base_bps = (
                self.catalyst_earnings_cost_bps
                if self.catalyst_earnings_cost_bps is not None
                else self.midcap_cost_bps
            )
        elif cohort == "spy":
            base_bps = self.spy_cost_bps
        else:
            raise ValueError(
                f"unsupported cohort {cohort!r}; expected one of "
                f"{sorted(ALLOWED_COHORTS | {'spy'})}"
            )
        return float(base_bps * self.cost_multiplier / 10_000.0)


DEFAULT_COST_MODEL: Final[CostModel] = CostModel()

__all__ = ["DEFAULT_COST_MODEL", "CostModel"]
