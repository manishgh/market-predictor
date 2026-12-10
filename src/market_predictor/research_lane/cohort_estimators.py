"""Compatibility facade re-exporting canonical estimators from ``modeling.estimators``."""

from __future__ import annotations

from market_predictor.modeling.estimators import (
    DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    MODEL_RANDOM_STATE,
    NanSafeHistGradientBoostingRegressor,
    Stage2ResidualEstimator,
    ZeroFitBaselineEstimator,
    _centered_rank_1d_finite,
    _FitPredictEstimator,
    compute_cross_sectional_rank_target,
    compute_factor_neutral_rank_target,
)

__all__ = [
    "DEFAULT_HGBR_MIN_SAMPLES_LEAF",
    "MODEL_RANDOM_STATE",
    "NanSafeHistGradientBoostingRegressor",
    "Stage2ResidualEstimator",
    "ZeroFitBaselineEstimator",
    "_FitPredictEstimator",
    "_centered_rank_1d_finite",
    "compute_cross_sectional_rank_target",
    "compute_factor_neutral_rank_target",
]
