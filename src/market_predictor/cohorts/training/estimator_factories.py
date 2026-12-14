"""Estimator factories, fold-scoped fit/predict loop, and deterministic cohort model selector."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from market_predictor.cohorts.training.contracts import (
    RIDGE_ALPHA,
    AuxiliaryRatePanel,
    CrossSectionalDataset,
    FloatArray,
    IntArray,
    ModelCVOutcome,
)
from market_predictor.modeling.estimators import (
    DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    MODEL_RANDOM_STATE,
    NanSafeHistGradientBoostingRegressor,
    Stage2ResidualEstimator,
    _FitPredictEstimator,
)


def _make_ridge_pipeline(*, alpha: float = RIDGE_ALPHA) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def _make_hgbr_estimator(
    *,
    min_samples_leaf: int = DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    random_state: int = MODEL_RANDOM_STATE,
) -> NanSafeHistGradientBoostingRegressor:
    return NanSafeHistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=120,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=5.0,
        random_state=random_state,
    )


def _fit_predict_folds(
    x_mat: FloatArray,
    y_target: FloatArray,
    folds: Sequence[Any],
    estimator_factory: Callable[[], _FitPredictEstimator],
    *,
    train_target_builder: Callable[[IntArray], FloatArray] | None = None,
) -> tuple[FloatArray, IntArray, Any]:
    """Fit an estimator strictly inside each fold's training indices and score its validation indices."""
    n_rows = x_mat.shape[0]
    oos_scores = np.full(n_rows, np.nan, dtype=np.float64)
    fold_labels = np.full(n_rows, -1, dtype=np.int64)

    for fold in folds:
        tr_idx: IntArray = fold.train_indices
        va_idx: IntArray = fold.val_indices
        fold_labels[va_idx] = int(fold.fold_index)
        if tr_idx.size == 0 or va_idx.size == 0:
            continue
        y_tr_all = train_target_builder(tr_idx) if train_target_builder is not None else y_target[tr_idx]
        valid_mask = np.isfinite(y_tr_all)
        if int(np.count_nonzero(valid_mask)) < 2:
            continue
        est = estimator_factory()
        est.fit(x_mat[tr_idx[valid_mask]], y_tr_all[valid_mask])
        preds = np.asarray(est.predict(x_mat[va_idx]), dtype=np.float64)
        oos_scores[va_idx] = preds

    all_valid = np.flatnonzero(np.isfinite(y_target))
    final_est: Any = None
    if all_valid.size >= 2:
        final_est = estimator_factory()
        final_est.fit(x_mat[all_valid], y_target[all_valid])
    return oos_scores, fold_labels, final_est


def _fit_predict_stage2_folds(
    x_mat: FloatArray,
    y_target: FloatArray,
    folds: Sequence[Any],
    estimator_factory: Callable[[], Stage2ResidualEstimator],
    *,
    dataset: CrossSectionalDataset,
    split_kind: Literal["time_block", "unseen_issuer", "walk_forward"],
    auxiliary_rate_panel: AuxiliaryRatePanel | None = None,
    train_target_builder: Callable[[IntArray], FloatArray] | None = None,
) -> tuple[FloatArray, IntArray, Any]:
    """Fit Stage-2 residual estimator per fold, purging/embargoing the 2017+ auxiliary rate panel identically."""
    if auxiliary_rate_panel is None:
        return _fit_predict_folds(
            x_mat, y_target, folds, estimator_factory, train_target_builder=train_target_builder
        )

    aux = auxiliary_rate_panel
    n_rows = x_mat.shape[0]
    oos_scores = np.full(n_rows, np.nan, dtype=np.float64)
    fold_labels = np.full(n_rows, -1, dtype=np.int64)

    for fold in folds:
        tr_idx: IntArray = fold.train_indices
        va_idx: IntArray = fold.val_indices
        fold_labels[va_idx] = int(fold.fold_index)
        if tr_idx.size == 0 or va_idx.size == 0:
            continue
        y_tr_all = train_target_builder(tr_idx) if train_target_builder is not None else y_target[tr_idx]
        valid_mask = np.isfinite(y_tr_all)
        if int(np.count_nonzero(valid_mask)) < 2:
            continue

        est = estimator_factory()
        if split_kind == "time_block":
            aux_m = (aux.exit_dates < fold.embargo_start_date) | (aux.entry_dates > fold.embargo_end_date)
        elif split_kind == "walk_forward":
            first_val_dec = min(dataset.decision_dates[int(i)] for i in va_idx)
            aux_m = (aux.exit_dates < fold.embargo_start_date) & (aux.exit_dates <= first_val_dec)
        else:
            val_sids = list({dataset.security_ids[int(i)] for i in va_idx})
            aux_m = ~np.isin(aux.security_ids, val_sids)

        if bool(np.any(aux_m)):
            est.fit_auxiliary_rate_panel(
                aux.rate_features[aux_m],
                aux.y_bn_rank[aux_m],
                sample_weight=aux.sample_weights[aux_m],
            )
        est.fit(x_mat[tr_idx[valid_mask]], y_tr_all[valid_mask])
        oos_scores[va_idx] = np.asarray(est.predict(x_mat[va_idx]), dtype=np.float64)

    all_valid = np.flatnonzero(np.isfinite(y_target))
    final_est: Any = None
    if all_valid.size >= 2:
        final_est = estimator_factory()
        final_est.fit_auxiliary_rate_panel(aux.rate_features, aux.y_bn_rank, sample_weight=aux.sample_weights)
        final_est.fit(x_mat[all_valid], y_target[all_valid])
    return oos_scores, fold_labels, final_est


def _select_best_model_for_cohort(
    outcomes: Mapping[str, ModelCVOutcome],
    cohort_key: str,
    candidate_order: Sequence[str],
) -> ModelCVOutcome:
    """Deterministically pick the model with the highest Time-Block CV rank-lift Newey-West t."""
    best: ModelCVOutcome | None = None
    best_score = -math.inf
    for name in candidate_order:
        if name not in outcomes:
            continue
        out = outcomes[name]
        sl = out.time_block_report.overall if cohort_key == "all" else out.time_block_report.get_slice(cohort_key)
        t_val = sl.rank_lift.t_stat
        metric = float(t_val) if (t_val is not None and math.isfinite(t_val)) else -1e9
        if best is None or metric > best_score:
            best = out
            best_score = metric
    assert best is not None
    return best


__all__ = [
    "_fit_predict_folds",
    "_fit_predict_stage2_folds",
    "_make_hgbr_estimator",
    "_make_ridge_pipeline",
    "_select_best_model_for_cohort",
]
