"""Compatibility facade re-exporting canonical portfolio engine from ``modeling.portfolio``."""

from __future__ import annotations

from market_predictor.modeling.portfolio import (
    ALLOWED_COHORTS,
    DEFAULT_COST_MODEL,
    SESSIONS_PER_YEAR,
    CalendarYearReturn,
    ConcentrationSensitivityResult,
    CostModel,
    PortfolioSimulationResult,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    simulate_funded_portfolio,
    simulate_with_concentration_sensitivity,
)

__all__ = [
    "ALLOWED_COHORTS",
    "DEFAULT_COST_MODEL",
    "SESSIONS_PER_YEAR",
    "CalendarYearReturn",
    "ConcentrationSensitivityResult",
    "CostModel",
    "PortfolioSimulationResult",
    "ScheduledPosition",
    "SleeveConfig",
    "UnresolvedExitError",
    "simulate_funded_portfolio",
    "simulate_with_concentration_sensitivity",
]
