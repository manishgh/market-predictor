"""Point-in-time Day-1 confirmation and risk-normalization features for overnight catalyst sessions."""

from __future__ import annotations

from market_predictor.features.intraday.confirmation import (
    compute_day1_confirmation_batch,
    compute_day1_confirmation_single,
    row_to_day1_confirmation_features,
)
from market_predictor.features.intraday.gap_features import (
    DAY1_CONFIRMATION_FEATURE_NAMES,
    MARK_1545_OFFSET_MINUTES,
    TRAILING_WINDOW_SESSIONS,
    Day1ConfirmationFeatures,
    DecisionMode,
    SessionBar,
    feature_contract_sha256,
    resolve_decision_cutoff_utc,
)

__all__ = [
    "DAY1_CONFIRMATION_FEATURE_NAMES",
    "Day1ConfirmationFeatures",
    "DecisionMode",
    "MARK_1545_OFFSET_MINUTES",
    "SessionBar",
    "TRAILING_WINDOW_SESSIONS",
    "compute_day1_confirmation_batch",
    "compute_day1_confirmation_single",
    "feature_contract_sha256",
    "resolve_decision_cutoff_utc",
    "row_to_day1_confirmation_features",
]
