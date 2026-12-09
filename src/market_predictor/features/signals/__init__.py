"""Pure, fail-closed Two-Signal Engine separating technical momentum and catalyst/news signals."""

from __future__ import annotations

from market_predictor.features.signals.catalyst_signal import (
    DEFAULT_SHOCK_DROP_THRESHOLD,
    DEFAULT_SHOCK_VOLUME_RATIO,
    NEGATIVE_EARNINGS_REACTION_THRESHOLD,
    POSITIVE_EARNINGS_REACTION_THRESHOLD,
    CatalystNewsSignal,
    CatalystState,
    evaluate_catalyst_news_signal,
)
from market_predictor.features.signals.technical_signal import (
    DEFAULT_BUY_RANK_THRESHOLD,
    DEFAULT_HOLD_RANK_THRESHOLD,
    ContinuousMomentumScores,
    FloatArray,
    TechnicalAction,
    TechnicalSignal,
    compute_continuous_momentum_scores,
    evaluate_technical_signal,
)
from market_predictor.features.signals.two_signal_evaluator import (
    CONTINUOUS_MOMENTUM_FEATURES,
    CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
    CombinedAction,
    ContinuousMomentumTwoSignalEstimator,
    TwoSignalDecision,
    combine_two_signals,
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
