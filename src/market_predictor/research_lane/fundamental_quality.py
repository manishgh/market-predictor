"""Compatibility facade re-exporting from ``market_predictor.features.fundamentals``."""

from __future__ import annotations

from market_predictor.features.fundamentals.earnings_confirmation import (
    DEFAULT_DAY1_MIN_CLOSE_LOCATION,
    DEFAULT_POSITIVE_PRECURSOR_BOOST,
    DEFAULT_POST_EARNINGS_MIN_GAP,
    DEFAULT_POST_EARNINGS_MIN_GROWTH,
    DEFAULT_POST_EARNINGS_MIN_MOMENTUM,
    DEFAULT_PULLBACK_MIN_QUALITY,
    DEFAULT_PULLBACK_REBOUND_THRESHOLD,
    PRECURSOR_HIGH_CONVICTION_CATEGORIES,
    PRECURSOR_SUPPORTING_CATEGORIES,
    EarningsMomentumAction,
    EarningsMomentumDecision,
    PositivePrecursorSignal,
    evaluate_earnings_momentum_signal,
    evaluate_positive_precursor_boost,
    summarize_precursor_categories,
)
from market_predictor.features.fundamentals.quality_scorer import (
    DEFAULT_MAX_SHARE_ISSUANCE,
    FUNDAMENTAL_GROWTH_SPECS,
    FUNDAMENTAL_QUALITY_SPECS,
    FundamentalQualityMatrices,
    FundamentalSignal,
    compute_fundamental_quality_matrices,
    evaluate_fundamental_signal,
)

__all__ = [
    "DEFAULT_DAY1_MIN_CLOSE_LOCATION",
    "DEFAULT_MAX_SHARE_ISSUANCE",
    "DEFAULT_POSITIVE_PRECURSOR_BOOST",
    "DEFAULT_POST_EARNINGS_MIN_GAP",
    "DEFAULT_POST_EARNINGS_MIN_GROWTH",
    "DEFAULT_POST_EARNINGS_MIN_MOMENTUM",
    "DEFAULT_PULLBACK_MIN_QUALITY",
    "DEFAULT_PULLBACK_REBOUND_THRESHOLD",
    "EarningsMomentumAction",
    "EarningsMomentumDecision",
    "FUNDAMENTAL_GROWTH_SPECS",
    "FUNDAMENTAL_QUALITY_SPECS",
    "FundamentalQualityMatrices",
    "FundamentalSignal",
    "PRECURSOR_HIGH_CONVICTION_CATEGORIES",
    "PRECURSOR_SUPPORTING_CATEGORIES",
    "PositivePrecursorSignal",
    "compute_fundamental_quality_matrices",
    "evaluate_earnings_momentum_signal",
    "evaluate_fundamental_signal",
    "evaluate_positive_precursor_boost",
    "summarize_precursor_categories",
]
