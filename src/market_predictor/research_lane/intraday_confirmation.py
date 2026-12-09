"""Compatibility facade re-exporting from ``market_predictor.features.intraday``."""

from __future__ import annotations

from market_predictor.features.intraday import (
    DAY1_CONFIRMATION_FEATURE_NAMES,
    MARK_1545_OFFSET_MINUTES,
    TRAILING_WINDOW_SESSIONS,
    Day1ConfirmationFeatures,
    DecisionMode,
    SessionBar,
    compute_day1_confirmation_batch,
    compute_day1_confirmation_single,
    feature_contract_sha256,
    resolve_decision_cutoff_utc,
    row_to_day1_confirmation_features,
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
