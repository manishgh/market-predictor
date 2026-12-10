"""Canonical pure causal feature transforms (zero ``sklearn`` / ``xgboost`` dependencies).

Subpackages:
- ``panel``: Dense session x security matrices and next-open-to-close research labels.
- ``technical``: Cross-sectional return predictors and technical indicators.
- ``fundamentals``: Point-in-time SEC company-facts extraction, quality scoring, and earnings confirmation.
- ``intraday``: Day-1 gap confirmation and risk-normalization features.
- ``signals``: Pure Two-Signal technical/catalyst evaluators and zero-fit continuous momentum estimator.
- ``options_regime``: CBOE VIX term-structure features and OPRA Black-Scholes pricing / bar helpers.
- ``macro_regime``: Causal FRED/ETF credit, yield-curve, breadth, and SGOV cash-carry features.
- ``short_interest``: Causal FINRA short-volume/short-interest features and short-borrow crowding guards.
"""

from __future__ import annotations

from market_predictor.features import (
    fundamentals,
    intraday,
    macro_regime,
    options_regime,
    panel,
    short_interest,
    signals,
    technical,
)

__all__ = [
    "fundamentals",
    "intraday",
    "macro_regime",
    "options_regime",
    "panel",
    "short_interest",
    "signals",
    "technical",
]
