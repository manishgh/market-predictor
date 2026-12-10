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

__all__ = [
    "AdaptiveMacroStressDecision",
    "HyOasUnit",
    "MacroRegimeRecommendation",
    "MacroStressConfig",
    "SGOV_INCEPTION_DATE",
    "build_causal_macro_regime_features",
    "compute_cash_carry_daily_returns",
    "evaluate_adaptive_macro_stress",
]
