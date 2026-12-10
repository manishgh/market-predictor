"""Cross-sectional rank correlation, Newey-West standard errors, and daily CV series computation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from market_predictor.modeling.purged_cv.contracts import (
    FloatArray,
    IntArray,
    NeweyWestSummary,
)


def newey_west(series: Sequence[float] | FloatArray, lag: int) -> dict[str, float | int | None]:
    """Mean, Bartlett-weighted Newey-West standard error of the mean, and t-statistic."""
    values = np.asarray(series, dtype=np.float64)
    values = values[np.isfinite(values)]
    count = int(values.size)
    if count < 2:
        return {"mean": float(values.mean()) if count else None, "standard_error": None, "t": None, "count": count}
    centered = values - values.mean()
    long_run = float(centered @ centered) / count
    for distance in range(1, min(lag, count - 1) + 1):
        weight = 1.0 - distance / (lag + 1.0)
        long_run += 2.0 * weight * float(centered[distance:] @ centered[:-distance]) / count
    error = float(np.sqrt(long_run / count)) if long_run > 0 else None
    mean = float(values.mean())
    return {"mean": mean, "standard_error": error, "t": mean / error if error else None, "count": count}


def _average_ranks(values: FloatArray) -> FloatArray:
    """Compute 1-based average ranks (ties receive their mean rank) for a finite 1D array."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_1d(x: FloatArray, y: FloatArray) -> float:
    """Exact Spearman rank correlation for two equal-length finite 1D arrays (NaN if degenerate)."""
    if x.size < 2:
        return float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    dx = rx - float(rx.mean())
    dy = ry - float(ry.mean())
    denom = float(np.sqrt(float(dx @ dx) * float(dy @ dy)))
    if denom <= 0.0 or not np.isfinite(denom):
        return float("nan")
    return float((dx @ dy) / denom)


def _select_top_indices(
    row_indices: IntArray,
    scores: FloatArray,
    issuer_ids: tuple[str, ...],
    *,
    top_k: int | None,
    top_fraction: float,
) -> IntArray:
    """Select top-ranked rows deterministically (higher score first, tie-break by issuer_id ascending)."""
    n = int(row_indices.size)
    k = min(n, top_k) if top_k is not None else max(1, int(math.floor(n * top_fraction)))
    ordered = sorted(
        (int(idx) for idx in row_indices),
        key=lambda idx: (-float(scores[idx]), issuer_ids[idx], idx),
    )
    return np.asarray(ordered[:k], dtype=np.int64)


def _nw_summary(series: Sequence[float] | FloatArray, lag: int) -> NeweyWestSummary:
    raw = newey_west(series, lag)
    mean_val = raw["mean"]
    se_val = raw["standard_error"]
    t_val = raw["t"]
    count_val = raw["count"]
    return NeweyWestSummary(
        mean=None if mean_val is None else float(mean_val),
        standard_error=None if se_val is None else float(se_val),
        t_stat=None if t_val is None else float(t_val),
        count=int(count_val) if count_val is not None else 0,
        lag=lag,
    )


def _finite_mean(values: FloatArray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size > 0 else None


@dataclass(frozen=True, slots=True)
class _DailySeriesBundle:
    dates: tuple[str, ...]
    scored_rows: int
    rank_ic: FloatArray
    top_basket: FloatArray
    peers: FloatArray
    rank_lift: FloatArray
    matched_spy: FloatArray
    excess_vs_spy: FloatArray
    eq24_top_basket: FloatArray | None
    eq24_ic: FloatArray | None
    top_minus_eq24: FloatArray | None
    ic_minus_eq24: FloatArray | None


def _compute_daily_series(
    subset_indices: IntArray,
    *,
    decision_dates: tuple[str, ...],
    issuer_ids: tuple[str, ...],
    predictions: FloatArray,
    forward_returns: FloatArray,
    spy_returns: FloatArray,
    equal_rank_24_scores: FloatArray | None,
    top_k: int | None,
    top_fraction: float,
    min_stocks_per_date: int,
) -> _DailySeriesBundle:
    """Compute chronologically ordered daily cross-sectional series for a row subset."""
    by_date: dict[str, list[int]] = {}
    for raw_idx in subset_indices:
        idx = int(raw_idx)
        if (
            np.isfinite(predictions[idx])
            and np.isfinite(forward_returns[idx])
            and np.isfinite(spy_returns[idx])
        ):
            by_date.setdefault(decision_dates[idx], []).append(idx)

    scored_dates_list: list[str] = []
    rank_ic_list: list[float] = []
    top_basket_list: list[float] = []
    peers_list: list[float] = []
    rank_lift_list: list[float] = []
    matched_spy_list: list[float] = []
    excess_vs_spy_list: list[float] = []
    eq24_top_list: list[float] = []
    eq24_ic_list: list[float] = []
    top_minus_eq24_list: list[float] = []
    ic_minus_eq24_list: list[float] = []
    scored_rows = 0

    for decision_date in sorted(by_date.keys()):
        day_indices = np.asarray(by_date[decision_date], dtype=np.int64)
        if day_indices.size < min_stocks_per_date:
            continue

        scored_dates_list.append(decision_date)
        scored_rows += int(day_indices.size)

        day_preds = predictions[day_indices]
        day_fwd = forward_returns[day_indices]

        ic_val = _spearman_1d(day_preds, day_fwd)
        top_idx = _select_top_indices(
            day_indices,
            predictions,
            issuer_ids,
            top_k=top_k,
            top_fraction=top_fraction,
        )
        top_ret = float(forward_returns[top_idx].mean())
        peers_ret = float(day_fwd.mean())
        lift = top_ret - peers_ret
        spy_ret = float(spy_returns[top_idx].mean())
        excess_spy = top_ret - spy_ret

        rank_ic_list.append(ic_val)
        top_basket_list.append(top_ret)
        peers_list.append(peers_ret)
        rank_lift_list.append(lift)
        matched_spy_list.append(spy_ret)
        excess_vs_spy_list.append(excess_spy)

        if equal_rank_24_scores is not None:
            eq24_vals = equal_rank_24_scores[day_indices]
            finite_eq24_mask = np.isfinite(eq24_vals)
            eq24_indices = day_indices[finite_eq24_mask]
            if eq24_indices.size >= min_stocks_per_date:
                eq24_top_idx = _select_top_indices(
                    eq24_indices,
                    equal_rank_24_scores,
                    issuer_ids,
                    top_k=top_k,
                    top_fraction=top_fraction,
                )
                eq24_top_ret = float(forward_returns[eq24_top_idx].mean())
                eq24_ic_val = _spearman_1d(
                    equal_rank_24_scores[eq24_indices],
                    forward_returns[eq24_indices],
                )
                eq24_top_list.append(eq24_top_ret)
                eq24_ic_list.append(eq24_ic_val)
                top_minus_eq24_list.append(top_ret - eq24_top_ret)
                ic_minus_eq24_list.append(
                    ic_val - eq24_ic_val
                    if np.isfinite(ic_val) and np.isfinite(eq24_ic_val)
                    else float("nan")
                )
            else:
                eq24_top_list.append(float("nan"))
                eq24_ic_list.append(float("nan"))
                top_minus_eq24_list.append(float("nan"))
                ic_minus_eq24_list.append(float("nan"))

    has_eq24 = equal_rank_24_scores is not None
    return _DailySeriesBundle(
        dates=tuple(scored_dates_list),
        scored_rows=scored_rows,
        rank_ic=np.asarray(rank_ic_list, dtype=np.float64),
        top_basket=np.asarray(top_basket_list, dtype=np.float64),
        peers=np.asarray(peers_list, dtype=np.float64),
        rank_lift=np.asarray(rank_lift_list, dtype=np.float64),
        matched_spy=np.asarray(matched_spy_list, dtype=np.float64),
        excess_vs_spy=np.asarray(excess_vs_spy_list, dtype=np.float64),
        eq24_top_basket=np.asarray(eq24_top_list, dtype=np.float64) if has_eq24 else None,
        eq24_ic=np.asarray(eq24_ic_list, dtype=np.float64) if has_eq24 else None,
        top_minus_eq24=np.asarray(top_minus_eq24_list, dtype=np.float64) if has_eq24 else None,
        ic_minus_eq24=np.asarray(ic_minus_eq24_list, dtype=np.float64) if has_eq24 else None,
    )


__all__ = [
    "_DailySeriesBundle",
    "_average_ranks",
    "_compute_daily_series",
    "_finite_mean",
    "_nw_summary",
    "_select_top_indices",
    "_spearman_1d",
    "newey_west",
]
