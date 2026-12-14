"""Causal rolling matrix features and non-overlapping row sampling for cohort training."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.cohorts.training.contracts import BoolArray, FloatArray, IntArray
from market_predictor.features.technical import predictors
from market_predictor.universe.operating_stocks import ADV_WINDOW_SESSIONS


def _compute_trailing_realized_vol_20d_matrix(
    close: FloatArray,
    *,
    window: int = 20,
) -> FloatArray:
    """Strictly causal trailing ``window``-session daily return std on ``close[r-window..r]``."""
    n_sess, n_sec = close.shape
    if n_sess == 0 or n_sec == 0:
        return np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    rets = predictors.daily_returns(close)
    out: FloatArray = pd.DataFrame(rets).rolling(window, min_periods=window).std(ddof=1).to_numpy(dtype=np.float64)
    return out


def _compute_causal_beta_and_idio_vol(
    close: FloatArray,
    spy_close: FloatArray,
    raw_beta_252d: FloatArray,
    raw_idio_vol_60d: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return strictly causal ``(beta_252d, idio_vol_60d)`` with 60d beta fallback for warm-up rows."""
    beta_mat = np.asarray(raw_beta_252d, dtype=np.float64).copy()
    ivol_mat = np.asarray(raw_idio_vol_60d, dtype=np.float64).copy()

    if not np.all(np.isfinite(beta_mat)):
        stock_ret = predictors.daily_returns(close)
        mkt_ret = predictors.daily_returns(spy_close)
        mkt_mat = np.broadcast_to(mkt_ret.reshape(-1, 1), stock_ret.shape)
        valid = np.isfinite(stock_ret) & np.isfinite(mkt_mat)
        r_clean = np.where(valid, stock_ret, np.nan)
        m_clean = np.where(valid, mkt_mat, np.nan)
        mean_r = pd.DataFrame(r_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)
        mean_m = pd.DataFrame(m_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)
        cov = pd.DataFrame(r_clean * m_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64) - mean_r * mean_m
        var_m = pd.DataFrame(m_clean * m_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64) - mean_m * mean_m
        with np.errstate(invalid="ignore", divide="ignore"):
            beta_60 = np.where(var_m > 0.0, cov / var_m, np.nan)
        beta_mat = np.where(np.isfinite(beta_mat), beta_mat, beta_60)

    return beta_mat, ivol_mat


def _compute_trailing_median_dv_20d_matrix(
    close: FloatArray,
    volume: FloatArray,
    *,
    window: int = ADV_WINDOW_SESSIONS,
) -> FloatArray:
    """Strictly causal trailing ``window``-session median dollar volume ``[t-window+1..t]``."""
    n_sess, n_sec = close.shape
    out = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    if n_sess < window or n_sec == 0:
        return out
    dv = close * volume
    valid = np.isfinite(close) & (close > 0.0) & np.isfinite(volume) & (volume > 0.0) & np.isfinite(dv) & (dv > 0.0)
    dv_clean = np.where(valid, dv, np.nan)
    views = np.lib.stride_tricks.sliding_window_view(dv_clean, window, axis=0)
    chunk = 64
    for start in range(0, views.shape[0], chunk):
        block = views[start : start + chunk]
        complete = np.all(np.isfinite(block), axis=-1)
        if np.any(complete):
            med = np.median(block, axis=-1)
            out[start + window - 1 : start + window - 1 + block.shape[0]] = np.where(
                complete & np.isfinite(med) & (med > 0.0), med, np.nan
            )
    return out


def _compute_8k_causal_features_for_issuer(
    event_sessions: npt.NDArray[np.int64],
    is_202: BoolArray,
    close_col: FloatArray,
    spy_close: FloatArray,
    sample_rows: npt.NDArray[np.int64],
    *,
    queried: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Strictly causal trailing 21-session 8-K count, recency, and Item 2.02 decayed reaction."""
    n_samp = sample_rows.size
    if not queried:
        nan_vec = np.full(n_samp, np.nan, dtype=np.float64)
        return nan_vec.copy(), nan_vec.copy(), nan_vec.copy()

    count_21d = np.zeros(n_samp, dtype=np.float64)
    recency_21d = np.zeros(n_samp, dtype=np.float64)
    rx_202_21d = np.full(n_samp, np.nan, dtype=np.float64)
    if event_sessions.size == 0:
        return count_21d, recency_21d, rx_202_21d

    order = np.argsort(event_sessions, kind="mergesort")
    ev_sorted = event_sessions[order]
    is_202_sorted = is_202[order]

    ev_202_rows = ev_sorted[is_202_sorted]
    rx_202_vals = np.full(ev_202_rows.size, np.nan, dtype=np.float64)
    for idx_e, r_ev in enumerate(ev_202_rows):
        ri = int(r_ev)
        if 1 <= ri < close_col.size:
            c0, c1 = float(close_col[ri - 1]), float(close_col[ri])
            s0, s1 = float(spy_close[ri - 1]), float(spy_close[ri])
            if c0 > 0.0 and c1 > 0.0 and s0 > 0.0 and s1 > 0.0 and all(math.isfinite(v) for v in (c0, c1, s0, s1)):
                rx_202_vals[idx_e] = (c1 / c0 - 1.0) - (s1 / s0 - 1.0)

    for out_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        right = int(np.searchsorted(ev_sorted, r, side="right"))
        left = int(np.searchsorted(ev_sorted, r - 21, side="left"))
        cnt = right - left
        count_21d[out_i] = float(cnt)
        if cnt > 0:
            age = r - int(ev_sorted[right - 1])
            recency_21d[out_i] = float((22 - age) / 22.0)

        if ev_202_rows.size > 0:
            p202 = int(np.searchsorted(ev_202_rows, r, side="right")) - 1
            if p202 >= 0:
                age_202 = r - int(ev_202_rows[p202])
                if 0 <= age_202 <= 21 and np.isfinite(rx_202_vals[p202]):
                    rx_202_21d[out_i] = float(rx_202_vals[p202] * (0.5 ** (age_202 / 5.0)))

    return count_21d, recency_21d, rx_202_21d


def _sample_non_overlapping_rows(
    sessions: npt.NDArray[np.datetime64],
    *,
    decision_start: date,
    horizon_sessions: int,
) -> IntArray:
    """Return strictly non-overlapping decision indices ``r`` whose next-open exit ``r + 1 + horizon < len(sessions)``."""
    n_sess = len(sessions)
    first = int(np.searchsorted(sessions, np.datetime64(decision_start, "D"), side="left"))
    rows: list[int] = []
    cursor = first
    while cursor + 1 + horizon_sessions < n_sess:
        rows.append(cursor)
        cursor += horizon_sessions
    return np.asarray(rows, dtype=np.int64)


__all__ = [
    "_compute_8k_causal_features_for_issuer",
    "_compute_causal_beta_and_idio_vol",
    "_compute_trailing_median_dv_20d_matrix",
    "_compute_trailing_realized_vol_20d_matrix",
    "_sample_non_overlapping_rows",
]
