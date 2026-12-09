"""Causal technical momentum, moving-average trend evaluation, and continuous momentum scores."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

TechnicalAction = Literal["BUY", "HOLD", "SELL", "UNAVAILABLE"]

DEFAULT_BUY_RANK_THRESHOLD = 0.85
DEFAULT_HOLD_RANK_THRESHOLD = 0.65


def finite_float_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fv = float(value)
    return fv if math.isfinite(fv) else None


@dataclass(frozen=True, slots=True)
class TechnicalSignal:
    """Technical momentum and trend signal with explicit missingness."""

    score: float | None
    momentum_rank_pct: float | None
    above_sma50: bool | None
    above_sma200: bool | None
    action: TechnicalAction
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "momentum_rank_pct": self.momentum_rank_pct,
            "above_sma50": self.above_sma50,
            "above_sma200": self.above_sma200,
            "action": self.action,
            "reason": self.reason,
        }


def evaluate_technical_signal(
    *,
    score: float | None,
    momentum_rank_pct: float | None = None,
    above_sma50: bool | None = None,
    above_sma200: bool | None = None,
    currently_held: bool = False,
    buy_rank_threshold: float = DEFAULT_BUY_RANK_THRESHOLD,
    hold_rank_threshold: float = DEFAULT_HOLD_RANK_THRESHOLD,
) -> TechnicalSignal:
    """Evaluate technical momentum and moving-average trend without coercing missing inputs."""
    if not (
        math.isfinite(buy_rank_threshold)
        and math.isfinite(hold_rank_threshold)
        and 0.0 <= hold_rank_threshold <= buy_rank_threshold <= 1.0
    ):
        raise ValueError(
            "buy_rank_threshold and hold_rank_threshold must be finite with "
            "0.0 <= hold_rank_threshold <= buy_rank_threshold <= 1.0"
        )

    clean_score = finite_float_or_none(score)
    clean_rank = finite_float_or_none(momentum_rank_pct)
    if clean_rank is not None and not (0.0 <= clean_rank <= 1.0):
        raise ValueError("momentum_rank_pct must be within [0.0, 1.0]")

    if clean_rank is None and clean_score is None:
        return TechnicalSignal(
            score=None,
            momentum_rank_pct=None,
            above_sma50=above_sma50,
            above_sma200=above_sma200,
            action="UNAVAILABLE",
            reason="Technical score and momentum rank percentile are both unavailable.",
        )

    if clean_rank is not None:
        if currently_held:
            if clean_rank >= hold_rank_threshold:
                return TechnicalSignal(
                    score=clean_score,
                    momentum_rank_pct=clean_rank,
                    above_sma50=above_sma50,
                    above_sma200=above_sma200,
                    action="HOLD",
                    reason=(
                        f"Held position momentum rank percentile {clean_rank:.1%} meets or exceeds "
                        f"the {hold_rank_threshold:.0%} hold threshold."
                    ),
                )
            return TechnicalSignal(
                score=clean_score,
                momentum_rank_pct=clean_rank,
                above_sma50=above_sma50,
                above_sma200=above_sma200,
                action="SELL",
                reason=(
                    f"Held position momentum rank percentile {clean_rank:.1%} fell below "
                    f"the {hold_rank_threshold:.0%} hold threshold."
                ),
            )

        if clean_rank >= buy_rank_threshold and above_sma50 is not False and above_sma200 is not False:
            sma_notes: list[str] = []
            if above_sma50 is True:
                sma_notes.append("above SMA50")
            elif above_sma50 is None:
                sma_notes.append("SMA50 unavailable")
            if above_sma200 is True:
                sma_notes.append("above SMA200")
            elif above_sma200 is None:
                sma_notes.append("SMA200 unavailable")
            return TechnicalSignal(
                score=clean_score,
                momentum_rank_pct=clean_rank,
                above_sma50=above_sma50,
                above_sma200=above_sma200,
                action="BUY",
                reason=(
                    f"Momentum rank percentile {clean_rank:.1%} meets or exceeds the "
                    f"{buy_rank_threshold:.0%} buy threshold ({', '.join(sma_notes)})."
                ),
            )

        if clean_rank >= hold_rank_threshold:
            if clean_rank >= buy_rank_threshold:
                failed_filters: list[str] = []
                if above_sma50 is False:
                    failed_filters.append("below SMA50")
                if above_sma200 is False:
                    failed_filters.append("below SMA200")
                return TechnicalSignal(
                    score=clean_score,
                    momentum_rank_pct=clean_rank,
                    above_sma50=above_sma50,
                    above_sma200=above_sma200,
                    action="HOLD",
                    reason=(
                        f"Momentum rank percentile {clean_rank:.1%} meets the {buy_rank_threshold:.0%} "
                        f"buy threshold, but buy is deferred because price is {' and '.join(failed_filters)}."
                    ),
                )
            return TechnicalSignal(
                score=clean_score,
                momentum_rank_pct=clean_rank,
                above_sma50=above_sma50,
                above_sma200=above_sma200,
                action="HOLD",
                reason=(
                    f"Momentum rank percentile {clean_rank:.1%} is in the hold band "
                    f"[{hold_rank_threshold:.0%}, {buy_rank_threshold:.0%})."
                ),
            )

        return TechnicalSignal(
            score=clean_score,
            momentum_rank_pct=clean_rank,
            above_sma50=above_sma50,
            above_sma200=above_sma200,
            action="SELL",
            reason=(
                f"Momentum rank percentile {clean_rank:.1%} is below "
                f"the {hold_rank_threshold:.0%} hold threshold."
            ),
        )

    assert clean_score is not None
    if clean_score > 0.0:
        return TechnicalSignal(
            score=clean_score,
            momentum_rank_pct=None,
            above_sma50=above_sma50,
            above_sma200=above_sma200,
            action="BUY",
            reason=f"Momentum rank percentile was not supplied; technical score {clean_score:.4f} is positive.",
        )
    return TechnicalSignal(
        score=clean_score,
        momentum_rank_pct=None,
        above_sma50=above_sma50,
        above_sma200=above_sma200,
        action="SELL",
        reason=f"Momentum rank percentile was not supplied; technical score {clean_score:.4f} is non-positive.",
    )


@dataclass(frozen=True, slots=True)
class ContinuousMomentumScores:
    """Strictly causal continuous momentum score matrix and moving-average trend indicators."""

    score: FloatArray
    rank_ret_126: FloatArray
    rank_ret_252: FloatArray
    rank_prox_52w: FloatArray
    above_sma50: FloatArray
    above_sma200: FloatArray


def _cross_sectional_pct_rank(values: FloatArray, eligible: npt.NDArray[np.bool_]) -> FloatArray:
    masked = np.where(eligible & np.isfinite(values), values, np.nan)
    ranked: FloatArray = pd.DataFrame(masked).rank(axis=1, method="average", pct=True).to_numpy(dtype=np.float64)
    return ranked


def compute_continuous_momentum_scores(
    close: npt.ArrayLike,
    eligible: npt.ArrayLike,
    *,
    sma50_window: int = 50,
    sma200_window: int = 200,
) -> ContinuousMomentumScores:
    """Compute strictly causal ``(rank(ret_126) + rank(ret_252) + rank(prox_52w)) / 3.0`` and SMA trend masks."""
    if isinstance(sma50_window, bool) or sma50_window < 1:
        raise ValueError(f"sma50_window must be an integer >= 1, got {sma50_window!r}")
    if isinstance(sma200_window, bool) or sma200_window < 1:
        raise ValueError(f"sma200_window must be an integer >= 1, got {sma200_window!r}")

    close_arr = np.asarray(close, dtype=np.float64)
    elig_arr = np.asarray(eligible, dtype=bool)
    if close_arr.ndim != 2:
        raise ValueError(f"close must be a 2D array (sessions x securities), got shape {close_arr.shape}")
    if elig_arr.shape != close_arr.shape:
        raise ValueError(f"eligible shape {elig_arr.shape} must match close shape {close_arr.shape}")

    n_sess, n_sec = close_arr.shape
    clean_close = np.where(np.isfinite(close_arr) & (close_arr > 0.0), close_arr, np.nan)

    ret_126 = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    if n_sess > 126:
        with np.errstate(invalid="ignore", divide="ignore"):
            ret_126[126:, :] = clean_close[126:, :] / clean_close[:-126, :] - 1.0

    ret_252 = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    if n_sess > 252:
        with np.errstate(invalid="ignore", divide="ignore"):
            ret_252[252:, :] = clean_close[252:, :] / clean_close[:-252, :] - 1.0

    roll_max_252: FloatArray = (
        pd.DataFrame(clean_close).rolling(252, min_periods=252).max().to_numpy(dtype=np.float64)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        prox_52w = np.where(
            np.isfinite(clean_close) & np.isfinite(roll_max_252) & (roll_max_252 > 0.0),
            clean_close / roll_max_252,
            np.nan,
        ).astype(np.float64)

    rank_ret_126 = _cross_sectional_pct_rank(ret_126, elig_arr)
    rank_ret_252 = _cross_sectional_pct_rank(ret_252, elig_arr)
    rank_prox_52w = _cross_sectional_pct_rank(prox_52w, elig_arr)
    score = ((rank_ret_126 + rank_ret_252 + rank_prox_52w) / 3.0).astype(np.float64)

    sma50: FloatArray = (
        pd.DataFrame(clean_close).rolling(sma50_window, min_periods=sma50_window).mean().to_numpy(dtype=np.float64)
    )
    sma200: FloatArray = (
        pd.DataFrame(clean_close).rolling(sma200_window, min_periods=sma200_window).mean().to_numpy(dtype=np.float64)
    )
    valid_50 = elig_arr & np.isfinite(clean_close) & np.isfinite(sma50) & (sma50 > 0.0)
    valid_200 = elig_arr & np.isfinite(clean_close) & np.isfinite(sma200) & (sma200 > 0.0)
    above_sma50 = np.where(valid_50, (clean_close > sma50).astype(np.float64), np.nan).astype(np.float64)
    above_sma200 = np.where(valid_200, (clean_close > sma200).astype(np.float64), np.nan).astype(np.float64)

    return ContinuousMomentumScores(
        score=score,
        rank_ret_126=rank_ret_126,
        rank_ret_252=rank_ret_252,
        rank_prox_52w=rank_prox_52w,
        above_sma50=above_sma50,
        above_sma200=above_sma200,
    )


__all__ = [
    "ContinuousMomentumScores",
    "DEFAULT_BUY_RANK_THRESHOLD",
    "DEFAULT_HOLD_RANK_THRESHOLD",
    "FloatArray",
    "TechnicalAction",
    "TechnicalSignal",
    "compute_continuous_momentum_scores",
    "evaluate_technical_signal",
    "finite_float_or_none",
]
