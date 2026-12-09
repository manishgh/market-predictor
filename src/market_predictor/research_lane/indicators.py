"""Compatibility facade re-exporting from ``market_predictor.features.technical.indicators``."""

from __future__ import annotations

from market_predictor.features.technical.indicators import (
    FEATURE_SET_NAMES,
    INDICATOR_NAMES,
    SECTOR_MINIMUM_STOCKS,
    SECTOR_SUFFIX,
    STREAK_CAP,
    BoolArray,
    FeatureSets,
    Float32Array,
    FloatArray,
    Statistic,
    build_feature_sets,
    compute_indicators,
    feature_set_members,
    mean_absolute_deviation,
    sector_centered_rank,
    sessions_since_extreme,
    smooth,
)

__all__ = [
    "BoolArray",
    "FEATURE_SET_NAMES",
    "FeatureSets",
    "Float32Array",
    "FloatArray",
    "INDICATOR_NAMES",
    "SECTOR_MINIMUM_STOCKS",
    "SECTOR_SUFFIX",
    "STREAK_CAP",
    "Statistic",
    "build_feature_sets",
    "compute_indicators",
    "feature_set_members",
    "mean_absolute_deviation",
    "sector_centered_rank",
    "sessions_since_extreme",
    "smooth",
]
