"""Compatibility facade re-exporting canonical trial logging from ``evidence.trial_log``."""

from __future__ import annotations

from market_predictor.evidence.trial_log import (
    TRIAL_LOG_NAME,
    append_trial,
    git_identity,
    headline,
)

__all__ = ["TRIAL_LOG_NAME", "append_trial", "git_identity", "headline"]
