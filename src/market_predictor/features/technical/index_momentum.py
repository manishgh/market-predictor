"""The S&P 500 momentum score, shared by the judge and the nightly run."""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

MOMENTUM_BUY_RANK: Final = 0.85
MOMENTUM_HOLD_RANK: Final = 0.65
SESSIONS_NEEDED: Final = 253


def sp500_momentum_scores(close: FloatArray, rows: npt.NDArray[np.int64], member: npt.NDArray[np.bool_]) -> FloatArray:
    """The retired S&P 500 rule. A stock that may be bought scores above 1, one that may only be kept below 0."""
    past, held = pd.DataFrame(np.where(close > 0.0, close, np.nan)), rows
    high = past.rolling(252, min_periods=252).max().to_numpy()
    prices = past.to_numpy()

    def ranks(values: FloatArray) -> FloatArray:
        known = member & np.isfinite(values)
        ranked: FloatArray = pd.DataFrame(np.where(known, values, np.nan)).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
        return ranked

    earlier = {n: np.where((held >= n)[:, None], prices[np.maximum(held - n, 0)], np.nan) for n in (126, 252)}
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (ranks(prices[held] / earlier[126]) + ranks(prices[held] / earlier[252]) + ranks(prices[held] / high[held])) / 3.0
        falling = np.zeros(score.shape, dtype=bool)
        for window in (50, 200):
            falling |= prices[held] <= past.rolling(window, min_periods=window).mean().to_numpy()[held]
    rank = ranks(score)
    with np.errstate(invalid="ignore"):
        buy, keep = (rank >= MOMENTUM_BUY_RANK) & ~falling, rank >= MOMENTUM_HOLD_RANK
    return np.where(buy, 1.0 + score, np.where(keep, score - 1.0, np.nan))


__all__ = ["MOMENTUM_BUY_RANK", "MOMENTUM_HOLD_RANK", "SESSIONS_NEEDED", "sp500_momentum_scores"]
