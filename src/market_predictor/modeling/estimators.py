"""Deterministic cross-sectional estimators and rank targets for three-cohort training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from market_predictor.universe.sectors import UNKNOWN_SECTOR

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

MODEL_RANDOM_STATE: Final[int] = 42
DEFAULT_HGBR_MIN_SAMPLES_LEAF: Final[int] = 80


@dataclass(frozen=True)
class ZeroFitBaselineEstimator:
    """Serializable deterministic zero-fit estimator for ``equal_rank_24`` fallback bundles."""

    feature_names: tuple[str, ...]
    random_state: int = MODEL_RANDOM_STATE
    weights: tuple[float, ...] = field(default=())

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {arr.shape}")
        if arr.shape[1] == 0:
            return np.full(arr.shape[0], np.nan, dtype=np.float64)
        finite = np.isfinite(arr)
        counts = finite.sum(axis=1)
        totals = np.where(finite, arr, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan).astype(np.float64)


class _FitPredictEstimator(Protocol):
    def fit(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Any: ...
    def predict(self, x: npt.ArrayLike) -> Any: ...


class NanSafeHistGradientBoostingRegressor:
    """Deterministic HistGradientBoostingRegressor preserving native NaN handling while dropping all-NaN train columns."""

    def __init__(
        self,
        *,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        max_iter: int = 120,
        min_samples_leaf: int = DEFAULT_HGBR_MIN_SAMPLES_LEAF,
        l2_regularization: float = 5.0,
        random_state: int = MODEL_RANDOM_STATE,
    ) -> None:
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state
        self.active_cols_: IntArray = np.empty(0, dtype=np.int64)
        self.fallback_mean_: float = 0.0
        self.estimator_: HistGradientBoostingRegressor | None = None

    def fit(self, x: npt.ArrayLike, y: npt.ArrayLike) -> NanSafeHistGradientBoostingRegressor:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        self.fallback_mean_ = float(np.mean(y_arr)) if y_arr.size > 0 else 0.0
        active = np.flatnonzero(np.any(np.isfinite(x_arr), axis=0)).astype(np.int64)
        self.active_cols_ = active
        if active.size == 0 or y_arr.size < 2:
            self.estimator_ = None
            return self
        est = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
        )
        est.fit(x_arr[:, active], y_arr)
        self.estimator_ = est
        return self

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self.estimator_ is None or self.active_cols_.size == 0:
            return np.full(x_arr.shape[0], self.fallback_mean_, dtype=np.float64)
        return np.asarray(self.estimator_.predict(x_arr[:, self.active_cols_]), dtype=np.float64)


class Stage2ResidualEstimator:
    """Picklable Two-Stage residual estimator with optional structural rate-transmission block.

    Fits ``residual_estimator`` strictly on ``y - X[:, stage1_col]`` using the causal SEC catalyst
    columns, and optionally adds a low-dimensional structural rate-transmission Ridge adjustment
    fit across multi-cycle ``2017+`` rate/balance-sheet interactions.
    """

    def __init__(
        self,
        *,
        residual_estimator: Any,
        stage1_feature_index: int = 0,
        residual_feature_indices: tuple[int, ...] | None = None,
        rate_feature_indices: tuple[int, ...] = (),
        rate_ridge_alpha: float = 50.0,
        rate_blend: float = 1.0,
        feature_names: tuple[str, ...] = (),
    ) -> None:
        self.residual_estimator = residual_estimator
        self.stage1_feature_index = int(stage1_feature_index)
        self.residual_feature_indices = residual_feature_indices
        self.rate_feature_indices = tuple(rate_feature_indices)
        self.rate_ridge_alpha = float(rate_ridge_alpha)
        self.rate_blend = float(rate_blend)
        self.feature_names = tuple(feature_names)
        self.is_fitted_: bool = False
        self.rate_coef_: FloatArray | None = None
        self.rate_intercept_: float = 0.0

    def _residual_slice(self, x_arr: FloatArray) -> FloatArray:
        if self.residual_feature_indices is not None:
            return x_arr[:, list(self.residual_feature_indices)]
        rate_set = set(self.rate_feature_indices)
        cols = [i for i in range(x_arr.shape[1]) if i != self.stage1_feature_index and i not in rate_set]
        return x_arr[:, cols]

    def fit_auxiliary_rate_panel(
        self,
        x_rate: npt.ArrayLike,
        y_target: npt.ArrayLike,
        *,
        sample_weight: npt.ArrayLike | None = None,
    ) -> Stage2ResidualEstimator:
        """Fit the low-dimensional structural rate-transmission Ridge coefficients on purged rate history."""
        xr = np.asarray(x_rate, dtype=np.float64)
        yr = np.asarray(y_target, dtype=np.float64)
        if xr.ndim != 2 or xr.shape[1] == 0:
            self.rate_coef_ = None
            self.rate_intercept_ = 0.0
            return self
        valid = np.isfinite(yr) & np.any(np.isfinite(xr), axis=1)
        if int(valid.sum()) < 10:
            self.rate_coef_ = None
            self.rate_intercept_ = 0.0
            return self
        x_clean = np.nan_to_num(xr[valid], nan=0.0)
        y_clean = yr[valid]
        w_clean = np.asarray(sample_weight, dtype=np.float64)[valid] if sample_weight is not None else None
        reg = Ridge(alpha=self.rate_ridge_alpha, fit_intercept=True)
        reg.fit(x_clean, y_clean, sample_weight=w_clean)
        self.rate_coef_ = np.asarray(reg.coef_, dtype=np.float64).ravel()
        self.rate_intercept_ = float(reg.intercept_)
        return self

    def fit(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Stage2ResidualEstimator:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {x_arr.shape}")
        base = x_arr[:, self.stage1_feature_index]
        valid = np.isfinite(base) & np.isfinite(y_arr)
        if int(valid.sum()) >= 2:
            resid_y = y_arr[valid] - base[valid]
            self.residual_estimator.fit(self._residual_slice(x_arr[valid]), resid_y)
            if self.rate_feature_indices and self.rate_coef_ is None:
                self.fit_auxiliary_rate_panel(x_arr[valid][:, list(self.rate_feature_indices)], resid_y)
            self.is_fitted_ = True
        else:
            self.is_fitted_ = False
        return self

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {x_arr.shape}")
        base = x_arr[:, self.stage1_feature_index].astype(np.float64)
        if not self.is_fitted_:
            return base.copy()
        resid_pred = np.asarray(
            self.residual_estimator.predict(self._residual_slice(x_arr)),
            dtype=np.float64,
        )
        rate_coef = getattr(self, "rate_coef_", None)
        rate_indices = getattr(self, "rate_feature_indices", ())
        if rate_coef is not None and len(rate_indices) == rate_coef.size and rate_coef.size > 0:
            r_slice = x_arr[:, list(rate_indices)]
            has_rate = np.any(np.isfinite(r_slice), axis=1)
            raw_rate = np.nan_to_num(r_slice, nan=0.0) @ rate_coef + float(getattr(self, "rate_intercept_", 0.0))
            resid_pred = resid_pred + np.where(has_rate, float(getattr(self, "rate_blend", 1.0)) * raw_rate, 0.0)
        return np.where(np.isfinite(base), base + resid_pred, np.nan).astype(np.float64)


def _centered_rank_1d_finite(vals: FloatArray) -> FloatArray:
    """Tie-averaged centered percentile rank in ``[-0.5, +0.5]`` for a 1D finite array."""
    k = vals.size
    if k < 2:
        return np.zeros(k, dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    ranks = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i + 1
        while j < k and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return (ranks - 1.0) / float(k - 1) - 0.5


def compute_cross_sectional_rank_target(
    forward_returns: FloatArray,
    decision_dates: Sequence[str],
    cohort_ids: Sequence[str],
) -> FloatArray:
    """Map forward returns to centered percentile ranks ``[-0.5, +0.5]`` within each ``(decision_date, cohort)``.

    Removes macro market timing so learners fit pure within-cohort cross-sectional stock selection.
    """
    n_rows = len(decision_dates)
    fwd = np.asarray(forward_returns, dtype=np.float64)
    if fwd.shape != (n_rows,) or len(cohort_ids) != n_rows:
        raise ValueError("forward_returns, decision_dates, and cohort_ids must share identical length")

    target = np.full(n_rows, np.nan, dtype=np.float64)
    groups: dict[tuple[str, str], list[int]] = {}
    for idx in range(n_rows):
        if np.isfinite(fwd[idx]):
            groups.setdefault((decision_dates[idx], cohort_ids[idx]), []).append(idx)

    for indices in groups.values():
        k = len(indices)
        if k < 2:
            continue
        idx_arr = np.asarray(indices, dtype=np.int64)
        target[idx_arr] = _centered_rank_1d_finite(fwd[idx_arr])
    return target


def compute_factor_neutral_rank_target(
    forward_returns: FloatArray,
    decision_dates: Sequence[str],
    cohort_ids: Sequence[str],
    sectors: Sequence[str],
    beta_252d: FloatArray,
    idio_vol_60d: FloatArray,
) -> FloatArray:
    """Orthogonalize cross-sectional rank targets within each ``(decision_date, cohort)`` against ``[sector, beta_252d, idio_vol_60d]``.

    Uses strictly within-``(decision_date, cohort)`` OLS projection (zero cross-date leakage) so
    Stage-2 learners fit pure idiosyncratic stock selection rather than macro beta/sector timing.
    """
    n_rows = len(decision_dates)
    raw_rank = compute_cross_sectional_rank_target(forward_returns, decision_dates, cohort_ids)
    beta_arr = np.asarray(beta_252d, dtype=np.float64)
    ivol_arr = np.asarray(idio_vol_60d, dtype=np.float64)
    if len(sectors) != n_rows or beta_arr.shape != (n_rows,) or ivol_arr.shape != (n_rows,):
        raise ValueError("sectors, beta_252d, and idio_vol_60d must share length with decision_dates")

    out = np.full(n_rows, np.nan, dtype=np.float64)
    groups: dict[tuple[str, str], list[int]] = {}
    for idx in range(n_rows):
        if np.isfinite(raw_rank[idx]):
            groups.setdefault((decision_dates[idx], cohort_ids[idx]), []).append(idx)

    for indices in groups.values():
        k = len(indices)
        idx_arr = np.asarray(indices, dtype=np.int64)
        y = raw_rank[idx_arr]
        if k < 4:
            out[idx_arr] = y
            continue

        cols: list[FloatArray] = [np.ones(k, dtype=np.float64)]
        sec_vals = [sectors[int(i)] for i in idx_arr]
        uniq_sec = sorted({s for s in sec_vals if s and s != UNKNOWN_SECTOR})
        for sec_name in uniq_sec:
            cols.append(np.asarray([1.0 if s == sec_name else 0.0 for s in sec_vals], dtype=np.float64))

        b_sub = beta_arr[idx_arr]
        b_fin = np.isfinite(b_sub)
        b_rk = np.zeros(k, dtype=np.float64)
        if int(b_fin.sum()) >= 2:
            b_rk[b_fin] = _centered_rank_1d_finite(b_sub[b_fin])
        cols.append(b_rk)

        v_sub = ivol_arr[idx_arr]
        v_fin = np.isfinite(v_sub)
        v_rk = np.zeros(k, dtype=np.float64)
        if int(v_fin.sum()) >= 2:
            v_rk[v_fin] = _centered_rank_1d_finite(v_sub[v_fin])
        cols.append(v_rk)

        x_mat = np.column_stack(cols)
        xtx = x_mat.T @ x_mat
        xtx.flat[:: xtx.shape[0] + 1] += 1e-9
        coef = np.linalg.solve(xtx, x_mat.T @ y)
        resid = y - x_mat @ coef
        out[idx_arr] = _centered_rank_1d_finite(resid)

    return out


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
