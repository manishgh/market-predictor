"""Causal SGOV T-bill cash-carry daily return builder with explicit pre-launch honesty."""

from __future__ import annotations

import math
from datetime import date
from typing import Final

import numpy as np
import pandas as pd

SGOV_INCEPTION_DATE: Final[date] = date(2020, 5, 29)


def compute_cash_carry_daily_returns(
    sgov_close_series: pd.Series,
    *,
    fallback_daily_rate: float | None = None,
) -> pd.DataFrame:
    """Compute causal daily T-bill carry returns from observed ``SGOV`` closes.

    Pre-launch dates (e.g. before May 2020) and any missing observations NEVER fabricate
    synthetic ``SGOV`` prices or silently coerce ``sgov_daily_return`` to ``0.0``:
    - ``sgov_daily_return`` remains ``NaN`` whenever consecutive valid closes are absent.
    - ``cash_carry_source`` explicitly tags ``"sgov_observed"``, ``"explicit_fallback_rate"``
      (only when ``fallback_daily_rate`` is explicitly supplied by the caller), or ``"unavailable"``.
    """
    if fallback_daily_rate is not None and not math.isfinite(fallback_daily_rate):
        raise ValueError("fallback_daily_rate must be finite when provided")

    if sgov_close_series.empty:
        return pd.DataFrame(
            columns=[
                "session_date",
                "sgov_close",
                "sgov_daily_return",
                "effective_carry_return",
                "sgov_available",
                "cash_carry_source",
            ]
        )

    dates = [
        item.date() if isinstance(item, pd.Timestamp) else (item if isinstance(item, date) else pd.Timestamp(item).date())
        for item in sgov_close_series.index
    ]
    closes = pd.to_numeric(sgov_close_series.to_numpy(), errors="coerce").astype(np.float64)
    order = np.argsort(np.array([d.toordinal() for d in dates], dtype=np.int64), kind="mergesort")
    sorted_dates = [dates[int(idx)] for idx in order]
    sorted_closes = closes[order]

    # Deduplicate identical dates keeping the last observed close.
    dedup_dates: list[date] = []
    dedup_closes: list[float] = []
    for d, c in zip(sorted_dates, sorted_closes, strict=True):
        val = float(c) if np.isfinite(c) and c > 0.0 else float("nan")
        if dedup_dates and dedup_dates[-1] == d:
            dedup_closes[-1] = val
        else:
            dedup_dates.append(d)
            dedup_closes.append(val)

    close_arr = np.array(dedup_closes, dtype=np.float64)
    n = len(close_arr)
    sgov_ret = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        prev_c = close_arr[i - 1]
        curr_c = close_arr[i]
        if np.isfinite(prev_c) and prev_c > 0.0 and np.isfinite(curr_c) and curr_c > 0.0:
            sgov_ret[i] = curr_c / prev_c - 1.0

    sgov_avail = np.isfinite(sgov_ret)
    effective = np.full(n, np.nan, dtype=np.float64)
    sources: list[str] = []
    for i in range(n):
        if sgov_avail[i]:
            effective[i] = sgov_ret[i]
            sources.append("sgov_observed")
        elif fallback_daily_rate is not None:
            effective[i] = float(fallback_daily_rate)
            sources.append("explicit_fallback_rate")
        else:
            sources.append("unavailable")

    return pd.DataFrame(
        {
            "session_date": dedup_dates,
            "sgov_close": close_arr,
            "sgov_daily_return": sgov_ret,
            "effective_carry_return": effective,
            "sgov_available": sgov_avail.astype(bool),
            "cash_carry_source": sources,
        }
    )


__all__ = [
    "SGOV_INCEPTION_DATE",
    "compute_cash_carry_daily_returns",
]
