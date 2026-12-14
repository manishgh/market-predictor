"""Unified funded daily-close cash-and-shares portfolio engine and documentary settlement ledger."""

from __future__ import annotations

from market_predictor.modeling.portfolio.contracts import (
    ALLOWED_COHORTS,
    SESSIONS_PER_YEAR,
    CalendarYearReturn,
    ConcentrationSensitivityResult,
    ContinuousWindows,
    PortfolioSimulationResult,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
)
from market_predictor.modeling.portfolio.cost_model import DEFAULT_COST_MODEL, CostModel
from market_predictor.modeling.portfolio.intra_window_exits import compute_causal_atr14_pct_matrix
from market_predictor.modeling.portfolio.lot_simulator import (
    simulate_funded_portfolio,
    simulate_with_concentration_sensitivity,
)
from market_predictor.modeling.portfolio.settlement_ledger import (
    ALLOWED_SETTLEMENT_ACTIONS,
    DocumentarySettlement,
    SettlementAuditSummary,
    SettlementResolutionRecord,
    apply_documentary_settlements_to_windows,
    build_alpaca_cash_merger_settlements,
    load_verified_settlement_ledger,
)

__all__ = [
    "ALLOWED_COHORTS",
    "ALLOWED_SETTLEMENT_ACTIONS",
    "DEFAULT_COST_MODEL",
    "SESSIONS_PER_YEAR",
    "CalendarYearReturn",
    "ConcentrationSensitivityResult",
    "ContinuousWindows",
    "CostModel",
    "DocumentarySettlement",
    "PortfolioSimulationResult",
    "ScheduledPosition",
    "SettlementAuditSummary",
    "SettlementResolutionRecord",
    "SleeveConfig",
    "UnresolvedExitError",
    "apply_documentary_settlements_to_windows",
    "build_alpaca_cash_merger_settlements",
    "compute_causal_atr14_pct_matrix",
    "load_verified_settlement_ledger",
    "simulate_funded_portfolio",
    "simulate_with_concentration_sensitivity",
]
