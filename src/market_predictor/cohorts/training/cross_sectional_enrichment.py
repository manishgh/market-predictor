"""Per-panel ranked technical predictors, beta-neutral Stage 1, and SEC 8-K/filing event matrices."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from market_predictor.catalysts.sec_filings.content_features import (
    DISTRESS_LOOKBACK_DAYS,
    SecFilingRecord,
    compute_dilution_and_distress_features,
)
from market_predictor.cohorts.training.contracts import (
    BoolArray,
    FloatArray,
    IntArray,
)
from market_predictor.cohorts.training.matrix_features import (
    _compute_8k_causal_features_for_issuer,
    _compute_causal_beta_and_idio_vol,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical import cross_sectional_neutralize, predictors


@dataclass(frozen=True)
class Stage1Scores:
    """Price-and-quality rank with sector, market beta and own-volatility effects removed (sessions x stocks)."""

    score: FloatArray
    beta_252d: FloatArray
    idio_vol_60d: FloatArray


def compute_stage1_scores(panel: ResearchPanel, verified_panel: ResearchPanel, quality_slow: FloatArray) -> Stage1Scores:
    """Average the signed ranks of the twelve price predictors and slow quality, then neutralize."""
    eligible = panel.eligible
    raw = predictors.compute_predictors(verified_panel)
    beta, idio_vol = _compute_causal_beta_and_idio_vol(
        panel.close.astype(np.float64), panel.spy_close.astype(np.float64), raw["beta_252d"], raw["idio_vol_60d"]
    )
    total = np.zeros(eligible.shape, dtype=np.float64)
    present = np.zeros(eligible.shape, dtype=np.int32)
    for name in (*predictors.PREDICTOR_NAMES, "quality_slow"):
        values = quality_slow if name == "quality_slow" else predictors.EXPECTED_SIGNS[name] * raw.pop(name)
        rank = predictors.centered_rank(values, eligible)
        known = np.isfinite(rank)
        total += np.where(known, rank, 0.0)
        present += known
    with np.errstate(invalid="ignore", divide="ignore"):
        average = np.where(eligible & (present >= 8), total / np.maximum(present, 1), np.nan)
    n_stocks = len(panel.security_ids)
    score = cross_sectional_neutralize(
        average, eligible, verified_panel.sector,
        predictors.centered_rank(beta, eligible), predictors.centered_rank(idio_vol, eligible),
        rerank=True, min_stocks=20 if n_stocks >= 20 else min(4, n_stocks),
    )
    return Stage1Scores(score, beta, idio_vol)


def _compute_sec_event_matrices(
    panel: ResearchPanel,
    *,
    close_f64: FloatArray,
    spy_f64: FloatArray,
    sample_rows: IntArray,
    sample_cutoffs: list[datetime],
    session_close_utcs: list[datetime],
    midcap_2b_samp: BoolArray,
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]],
    sec_queried_sids: frozenset[str] | None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    n_sess, n_sec = len(panel.sessions), len(panel.security_ids)
    n_samp = int(sample_rows.size)
    sec_8k_count_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    sec_8k_recency_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    sec_8k_202_rx_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    dil_flag_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    dil_cnt_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    distress_flag_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    act13d_flag_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)

    for col_i, sid in enumerate(panel.security_ids):
        queried = True if sec_queried_sids is None else (sid in sec_queried_sids)
        ev_list = sec_8k_events_by_sid.get(sid, ())
        ev_rows_list: list[int] = []
        ev_202_list: list[bool] = []
        if ev_list:
            for avail_dt, items_str in ev_list:
                avail_utc = avail_dt.astimezone(UTC)
                lo, hi = 0, n_sess
                while lo < hi:
                    mid = (lo + hi) // 2
                    if session_close_utcs[mid] < avail_utc:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < n_sess:
                    ev_rows_list.append(lo)
                    tokens = {tok.strip() for tok in items_str.split(",") if tok.strip()}
                    ev_202_list.append("2.02" in tokens)

        c21, r21, rx202 = _compute_8k_causal_features_for_issuer(
            np.asarray(ev_rows_list, dtype=np.int64),
            np.asarray(ev_202_list, dtype=bool),
            close_f64[:, col_i],
            spy_f64,
            sample_rows,
            queried=queried,
        )
        sec_8k_count_samp[:, col_i] = c21
        sec_8k_recency_samp[:, col_i] = r21
        sec_8k_202_rx_samp[:, col_i] = rx202

        filings_for_sid = sorted(sec_filings_by_sid.get(sid, ()), key=lambda filing: filing.available_at_utc)
        times = [filing.available_at_utc for filing in filings_for_sid]
        # The answer changes only when a filing enters or leaves the window, so each window is worked out once.
        known: dict[tuple[int, int], dict[str, float | None]] = {}
        for s_i in range(n_samp):
            if not midcap_2b_samp[s_i, col_i]:
                continue
            cutoff = sample_cutoffs[s_i]
            window = bisect_left(times, cutoff - timedelta(days=DISTRESS_LOOKBACK_DAYS)), bisect_right(times, cutoff)
            if window not in known:
                known[window] = compute_dilution_and_distress_features(
                    filings_for_sid[slice(*window)] if queried else None, decision_cutoff_utc=cutoff, sec_queried=queried,
                )
            dd = known[window]
            if dd["dilutive_offering_flag_60d"] is not None:
                dil_flag_samp[s_i, col_i] = float(dd["dilutive_offering_flag_60d"])
            if dd["dilutive_offering_count_60d"] is not None:
                dil_cnt_samp[s_i, col_i] = float(dd["dilutive_offering_count_60d"])
            if dd["accounting_distress_flag_60d"] is not None:
                distress_flag_samp[s_i, col_i] = float(dd["accounting_distress_flag_60d"])
            if dd["activist_13d_flag_60d"] is not None:
                act13d_flag_samp[s_i, col_i] = float(dd["activist_13d_flag_60d"])

    return (
        sec_8k_count_samp,
        sec_8k_recency_samp,
        sec_8k_202_rx_samp,
        dil_flag_samp,
        dil_cnt_samp,
        distress_flag_samp,
        act13d_flag_samp,
    )


__all__ = ["Stage1Scores", "_compute_sec_event_matrices", "compute_stage1_scores"]
