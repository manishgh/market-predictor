"""Compatibility facade re-exporting from ``market_predictor.features.technical.predictors``."""

from __future__ import annotations

from market_predictor.features.technical.predictors import (
    COMPOSITE_GROUPS,
    EXPECTED_SIGNS,
    PREDICTOR_NAMES,
    FloatArray,
    centered_rank,
    compute_composites,
    compute_predictors,
    daily_returns,
    minimum_present,
    sector_mean,
)

__all__ = [
    "COMPOSITE_GROUPS",
    "EXPECTED_SIGNS",
    "FloatArray",
    "PREDICTOR_NAMES",
    "centered_rank",
    "compute_composites",
    "compute_predictors",
    "daily_returns",
    "minimum_present",
    "sector_mean",
]
