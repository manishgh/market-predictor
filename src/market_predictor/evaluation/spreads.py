"""Half-spread per stock and session: real quotes where collected, otherwise a trailing daily-price estimate.

The estimate is EDGE (Ardia, Guidotti and Kroencke, "Efficient estimation of bid-ask spreads from open,
high, low, and close prices", Journal of Financial Economics 161, 2024). It is noisy for liquid stocks, so it is
never allowed below half a cent per share: US stocks at or above $1 quoted in whole cents over the test period.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

SPREAD_WINDOW_SESSIONS: Final = 126
SPREAD_REFRESH_SESSIONS: Final = 21
MINIMUM_OBSERVATIONS: Final = 60
HALF_TICK_USD: Final = 0.005


def _mean(values: FloatArray) -> FloatArray:
    count = np.isfinite(values).sum(axis=0)
    total = np.where(np.isfinite(values), values, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def edge_squared_spread(open_: FloatArray, high: FloatArray, low: FloatArray, close: FloatArray) -> FloatArray:
    """Signed squared proportional spread per column, from one window of daily prices (sessions x stocks)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        o, h, low_log, c = (np.log(np.where(x > 0.0, x, np.nan)) for x in (open_, high, low, close))
        mid = (h + low_log) / 2.0
        h1, l1, c1, m1 = h[:-1], low_log[:-1], c[:-1], mid[:-1]
        o, h, low_log, mid = o[1:], h[1:], low_log[1:], mid[1:]
        r1, r2, r3, r4, r5 = mid - o, o - m1, mid - c1, c1 - m1, o - c1

        def flag(condition: npt.NDArray[np.bool_], *inputs: FloatArray) -> FloatArray:
            known = np.logical_and.reduce([np.isfinite(x) for x in inputs])
            return np.where(known, condition.astype(np.float64), np.nan)

        tau = flag((h != low_log) | (low_log != c1), h, low_log, c1)
        p_open = _mean(tau * flag(o != h, o, h)) + _mean(tau * flag(o != low_log, o, low_log))
        p_close = _mean(tau * flag(c1 != h1, c1, h1)) + _mean(tau * flag(c1 != l1, c1, l1))
        p_trade = _mean(tau)
        d1, d3, d5 = (r - _mean(r) / p_trade * tau for r in (r1, r3, r5))
        x1 = -4.0 / p_open * d1 * r2 - 4.0 / p_close * d3 * r4
        x2 = -4.0 / p_open * d1 * r5 - 4.0 / p_close * d5 * r4
        e1, e2 = _mean(x1), _mean(x2)
        v1, v2 = _mean(x1 * x1) - e1 * e1, _mean(x2 * x2) - e2 * e2
        total = v1 + v2
        squared = np.where(total > 0.0, (v2 * e1 + v1 * e2) / total, (e1 + e2) / 2.0)
    enough = np.isfinite(x1).sum(axis=0) >= MINIMUM_OBSERVATIONS
    usable = enough & (p_open > 0.0) & (p_close > 0.0) & np.isfinite(squared)
    return np.where(usable, squared, np.nan)


def trailing_half_spreads(
    open_: FloatArray, high: FloatArray, low: FloatArray, close: FloatArray, unadjusted_close: FloatArray,
) -> FloatArray:
    """Half-spread as a fraction of price, using only sessions up to and including each row."""
    sessions, stocks = close.shape
    estimate = np.full((sessions, stocks), np.nan, dtype=np.float64)
    for end in range(SPREAD_WINDOW_SESSIONS, sessions + 1, SPREAD_REFRESH_SESSIONS):
        window = slice(end - SPREAD_WINDOW_SESSIONS, end)
        squared = edge_squared_spread(open_[window], high[window], low[window], close[window])
        half = np.sqrt(np.maximum(squared, 0.0)) / 2.0
        estimate[end - 1 : end - 1 + SPREAD_REFRESH_SESSIONS] = half
    with np.errstate(invalid="ignore", divide="ignore"):
        tick = np.where(unadjusted_close > 0.0, HALF_TICK_USD / unadjusted_close, np.nan)
    return np.fmax(estimate, tick)


__all__ = ["HALF_TICK_USD", "SPREAD_WINDOW_SESSIONS", "edge_squared_spread", "trailing_half_spreads"]
