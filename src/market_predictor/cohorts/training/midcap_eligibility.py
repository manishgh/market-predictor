"""Mid-cap ($2B primary and $5B sensitivity) eligibility screening and pinned-buyout vol filter."""

from __future__ import annotations

import math

import numpy as np

from market_predictor.cohorts.training.contracts import BoolArray, FloatArray, IntArray
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import (
    MAX_PLAUSIBLE_MARKET_CAP_USD,
    evaluate_midcap_liquid_eligibility,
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
    class_reason_samp: list[list[str | None]],
    min_price_usd: float,
    min_adv_usd: float,
    min_market_cap_2b_usd: float,
    min_market_cap_5b_usd: float,
    min_realized_vol_20d: float,
) -> tuple[
    BoolArray,
    BoolArray,
    FloatArray,
    list[tuple[bool, str | None]],
    list[tuple[bool, str | None]],
    int,
]:
    """Evaluate causal ``$2B`` primary and ``$5B`` sensitivity eligibility masks across sampled dates."""
    n_sec = len(panel.security_ids)
    n_samp = int(sample_rows.size)
    midcap_2b_samp = np.zeros((n_samp, n_sec), dtype=bool)
    midcap_5b_samp = np.zeros((n_samp, n_sec), dtype=bool)
    market_cap_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    decisions_2b_audit: list[tuple[bool, str | None]] = []
    decisions_5b_audit: list[tuple[bool, str | None]] = []
    excluded_pinned_low_vol = 0

    for s_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        for col_i in range(n_sec):
            if not bool(panel.eligible[r, col_i]):
                continue
            raw_px = float(unadjusted_close[r, col_i])
            px_opt = raw_px if math.isfinite(raw_px) and raw_px > 0.0 else None
            sh_val = float(causal_shares_samp[s_i, col_i])
            sh_opt = sh_val if math.isfinite(sh_val) and sh_val > 0.0 else None
            if px_opt is not None and sh_opt is not None:
                mcap = px_opt * sh_opt
                if math.isfinite(mcap) and 0.0 < mcap <= MAX_PLAUSIBLE_MARKET_CAP_USD:
                    market_cap_samp[s_i, col_i] = mcap

            if bool(sp500_member_mask[r, col_i]):
                continue

            adv_val = float(median_dv_20d[r, col_i])
            adv_opt = adv_val if math.isfinite(adv_val) and adv_val > 0.0 else None

            if not bool(is_us_common_samp[s_i, col_i]):
                reason = class_reason_samp[s_i][col_i] or "excluded_non_operating_or_non_us"
                decisions_2b_audit.append((False, reason))
                decisions_5b_audit.append((False, reason))
                continue

            rvol_20 = float(realized_vol_20d_mat[r, col_i])
            is_pinned_low_vol = (
                min_realized_vol_20d > 0.0
                and math.isfinite(rvol_20)
                and rvol_20 < min_realized_vol_20d
            )

            dec_2b = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt,
                median_dollar_volume_20d=adv_opt,
                causal_common_shares=sh_opt,
                min_price_usd=min_price_usd,
                min_adv_usd=min_adv_usd,
                min_market_cap_usd=min_market_cap_2b_usd,
            )
            if dec_2b.is_eligible and is_pinned_low_vol:
                excluded_pinned_low_vol += 1
                decisions_2b_audit.append((False, "excluded_pinned_low_vol"))
                midcap_2b_samp[s_i, col_i] = False
            else:
                decisions_2b_audit.append((dec_2b.is_eligible, dec_2b.exclusion_reason))
                midcap_2b_samp[s_i, col_i] = dec_2b.is_eligible

            dec_5b = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt,
                median_dollar_volume_20d=adv_opt,
                causal_common_shares=sh_opt,
                min_price_usd=min_price_usd,
                min_adv_usd=min_adv_usd,
                min_market_cap_usd=min_market_cap_5b_usd,
            )
            if dec_5b.is_eligible and is_pinned_low_vol:
                decisions_5b_audit.append((False, "excluded_pinned_low_vol"))
                midcap_5b_samp[s_i, col_i] = False
            else:
                decisions_5b_audit.append((dec_5b.is_eligible, dec_5b.exclusion_reason))
                midcap_5b_samp[s_i, col_i] = dec_5b.is_eligible

    return (
        midcap_2b_samp,
        midcap_5b_samp,
        market_cap_samp,
        decisions_2b_audit,
        decisions_5b_audit,
        excluded_pinned_low_vol,
    )


__all__ = ["_evaluate_midcap_eligibility_matrices"]
