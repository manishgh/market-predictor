"""Compatibility facade re-exporting Two-Signal symbols from ``market_predictor.features.signals``.

CRITICAL PICKLE GUARD: Retains ``ContinuousMomentumTwoSignalEstimator`` importable at
``market_predictor.research_lane.two_signal_engine`` until Wave 3 refits the saved
``sp500/model.joblib`` bundle.
"""

from __future__ import annotations

from market_predictor.features.signals import (
    CONTINUOUS_MOMENTUM_FEATURES,
    CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
    DEFAULT_BUY_RANK_THRESHOLD,
    DEFAULT_HOLD_RANK_THRESHOLD,
    DEFAULT_SHOCK_DROP_THRESHOLD,
    DEFAULT_SHOCK_VOLUME_RATIO,
    NEGATIVE_EARNINGS_REACTION_THRESHOLD,
    POSITIVE_EARNINGS_REACTION_THRESHOLD,
    CatalystNewsSignal,
    CatalystState,
    CombinedAction,
    ContinuousMomentumScores,
    ContinuousMomentumTwoSignalEstimator,
    FloatArray,
    TechnicalAction,
    TechnicalSignal,
    TwoSignalDecision,
    combine_two_signals,
    compute_continuous_momentum_scores,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)

__all__ = [
    "CONTINUOUS_MOMENTUM_FEATURES",
    "CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS",
    "CatalystNewsSignal",
    "CatalystState",
    "CombinedAction",
    "ContinuousMomentumScores",
    "ContinuousMomentumTwoSignalEstimator",
    "DEFAULT_BUY_RANK_THRESHOLD",
    "DEFAULT_HOLD_RANK_THRESHOLD",
    "DEFAULT_SHOCK_DROP_THRESHOLD",
    "DEFAULT_SHOCK_VOLUME_RATIO",
    "FloatArray",
    "NEGATIVE_EARNINGS_REACTION_THRESHOLD",
    "POSITIVE_EARNINGS_REACTION_THRESHOLD",
    "TechnicalAction",
    "TechnicalSignal",
    "TwoSignalDecision",
    "combine_two_signals",
    "compute_continuous_momentum_scores",
    "evaluate_catalyst_news_signal",
    "evaluate_technical_signal",
]
