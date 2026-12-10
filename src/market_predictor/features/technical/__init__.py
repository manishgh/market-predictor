"""Causal technical indicators and cross-sectional price return predictors."""

from __future__ import annotations

from market_predictor.features.technical.indicators import (
    FEATURE_SET_NAMES,
    INDICATOR_NAMES,
    SECTOR_MINIMUM_STOCKS,
    SECTOR_SUFFIX,
    STREAK_CAP,
    FeatureSets,
    build_feature_sets,
    compute_indicators,
    feature_set_members,
    mean_absolute_deviation,
    sector_centered_rank,
    sessions_since_extreme,
    smooth,
)
from market_predictor.features.technical.neutralization import cross_sectional_neutralize
from market_predictor.features.technical.predictors import (
    COMPOSITE_GROUPS,
    EXPECTED_SIGNS,
    PREDICTOR_NAMES,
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
    "FEATURE_SET_NAMES",
    "FeatureSets",
    "INDICATOR_NAMES",
    "PREDICTOR_NAMES",
    "SECTOR_MINIMUM_STOCKS",
    "SECTOR_SUFFIX",
    "STREAK_CAP",
    "build_feature_sets",
    "centered_rank",
    "compute_composites",
    "compute_indicators",
    "compute_predictors",
    "cross_sectional_neutralize",
    "daily_returns",
    "feature_set_members",
    "mean_absolute_deviation",
    "minimum_present",
    "sector_centered_rank",
    "sector_mean",
    "sessions_since_extreme",
    "smooth",
]
