"""Mid-cap eligibility screen and pinned-buyout volatility filter."""

from __future__ import annotations

import numpy as np

from market_predictor.cohorts.training.contracts import BoolArray, FloatArray, IntArray
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import (
    MAX_PLAUSIBLE_COMMON_SHARES,
    MAX_PLAUSIBLE_MARKET_CAP_USD,
    MIN_PLAUSIBLE_COMMON_SHARES,
)


def _evaluate_midcap_eligibility_matrices(
    panel: ResearchPanel,
    *,
    sample_rows: IntArray,
    unadjusted_close: FloatArray,
    causal_shares_samp: FloatArray,
    sp500_member_mask: BoolArray,
    median_dv_20d: FloatArray,
    realized_vol_20d_mat: FloatArray,
    is_us_common_samp: BoolArray,
    min_price_usd: float,
    min_adv_usd: float,
    min_market_cap_usd: float,
    min_realized_vol_20d: float,
) -> BoolArray:
    """Liquid US operating companies outside the S&P 500, on each sampled session (missing data means not eligible)."""
    price = unadjusted_close[sample_rows]
    shares = np.where(
        (causal_shares_samp >= MIN_PLAUSIBLE_COMMON_SHARES) & (causal_shares_samp <= MAX_PLAUSIBLE_COMMON_SHARES),
        causal_shares_samp, np.nan,
    )
    with np.errstate(invalid="ignore"):
        market_cap = price * shares
        volatility = realized_vol_20d_mat[sample_rows]
        pinned = volatility < min_realized_vol_20d  # a stock pinned to a buyout price
        eligible: BoolArray = (
            panel.eligible[sample_rows]
            & ~sp500_member_mask[sample_rows]
            & is_us_common_samp
            & (price >= min_price_usd)
            & (median_dv_20d[sample_rows] >= min_adv_usd)
            & (market_cap >= min_market_cap_usd)
            & (market_cap <= MAX_PLAUSIBLE_MARKET_CAP_USD)
            & ~pinned
        )
    return eligible


__all__ = ["_evaluate_midcap_eligibility_matrices"]
