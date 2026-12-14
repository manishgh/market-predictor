"""Pure causal macro regime (credit spreads, yield curve, breadth, cash carry) features."""

from __future__ import annotations

from market_predictor.features.macro_regime.cash_carry import (
    SGOV_INCEPTION_DATE,
    compute_cash_carry_daily_returns,
)
from market_predictor.features.macro_regime.credit_and_breadth import (
    AdaptiveMacroStressDecision,
    HyOasUnit,
    MacroRegimeRecommendation,
    MacroStressConfig,
    build_causal_macro_regime_features,
    evaluate_adaptive_macro_stress,
)
from market_predictor.features.macro_regime.rate_transmission import (
    RATE_BALANCE_SHEET_TAGS,
    RATE_TRANSMISSION_FEATURE_NAMES,
    IssuerBalanceSheetTimeline,
    compute_rate_transmission_matrix_for_rows,
    extract_issuer_rate_balance_sheet_timeline,
    load_causal_fred_rate_panel,
)

__all__ = [
    "AdaptiveMacroStressDecision",
    "HyOasUnit",
    "IssuerBalanceSheetTimeline",
    "MacroRegimeRecommendation",
    "MacroStressConfig",
    "RATE_BALANCE_SHEET_TAGS",
    "RATE_TRANSMISSION_FEATURE_NAMES",
    "SGOV_INCEPTION_DATE",
    "build_causal_macro_regime_features",
    "compute_cash_carry_daily_returns",
    "compute_rate_transmission_matrix_for_rows",
    "evaluate_adaptive_macro_stress",
    "extract_issuer_rate_balance_sheet_timeline",
    "load_causal_fred_rate_panel",
]
