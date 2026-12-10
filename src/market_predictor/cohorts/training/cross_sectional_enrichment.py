"""Per-panel ranked technical predictors, beta-neutral Stage 1, and SEC 8-K/filing event matrices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

import numpy as np

from market_predictor.catalysts.sec_filings.content_features import (
    SecFilingRecord,
    compute_dilution_and_distress_features,
)
from market_predictor.cohorts.training.contracts import (
    SELECTED_TECHNICAL_INDICATORS,
    BoolArray,
    FloatArray,
    IntArray,
    _decision_cutoff_for_session,
)
from market_predictor.cohorts.training.matrix_features import (
    _compute_8k_causal_features_for_issuer,
    _compute_causal_beta_and_idio_vol,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical import cross_sectional_neutralize, indicators, predictors


def _compute_ranked_base_and_stage1(
    panel: ResearchPanel,
    verified_panel: ResearchPanel,
    *,
    close_f64: FloatArray,
    spy_f64: FloatArray,
    quality_slow_mat: FloatArray,
    session_dates: tuple[date, ...],
    precomputed_panel_cache: dict[str, Any] | None,
) -> tuple[dict[str, FloatArray], FloatArray, FloatArray, FloatArray, FloatArray, list[datetime]]:
    n_sess, n_sec = len(panel.sessions), len(panel.security_ids)
    if precomputed_panel_cache is not None and "ranked_base" in precomputed_panel_cache:
        return (
            precomputed_panel_cache["ranked_base"],
            precomputed_panel_cache["equal_rank_24_mat"],
            precomputed_panel_cache["beta_252d_mat"],
            precomputed_panel_cache["idio_vol_60d_mat"],
            precomputed_panel_cache["stage1_beta_neutral_mat"],
            precomputed_panel_cache["session_close_utcs"],
        )

    active_union_mask = panel.eligible.copy()
    raw_px_preds = predictors.compute_predictors(verified_panel)
    beta_252d_mat, idio_vol_60d_mat = _compute_causal_beta_and_idio_vol(
        close_f64,
        spy_f64,
        raw_px_preds["beta_252d"],
        raw_px_preds["idio_vol_60d"],
    )

    ranked_base: dict[str, FloatArray] = {}
    eq_sum = np.zeros((n_sess, n_sec), dtype=np.float64)
    eq_cnt = np.zeros((n_sess, n_sec), dtype=np.int32)

    for pname in predictors.PREDICTOR_NAMES:
        signed_arr = predictors.EXPECTED_SIGNS[pname] * raw_px_preds.pop(pname)
        rk = predictors.centered_rank(signed_arr, active_union_mask)
        ranked_base[f"px_{pname}"] = rk
        fin = np.isfinite(rk)
        eq_sum += np.where(fin, rk, 0.0)
        eq_cnt += fin.astype(np.int32)
    del raw_px_preds

    raw_inds = indicators.compute_indicators(verified_panel)
    for iname in SELECTED_TECHNICAL_INDICATORS:
        ranked_base[f"ind_{iname}"] = predictors.centered_rank(raw_inds[iname], active_union_mask)
    del raw_inds

    ranked_quality = predictors.centered_rank(quality_slow_mat, active_union_mask)
    ranked_base["quality_slow"] = ranked_quality
    fin_q = np.isfinite(ranked_quality)
    eq_sum += np.where(fin_q, ranked_quality, 0.0)
    eq_cnt += fin_q.astype(np.int32)

    min_eq_present = max(1, min(8, len(predictors.PREDICTOR_NAMES)))
    with np.errstate(invalid="ignore", divide="ignore"):
        equal_rank_24_mat = np.where(
            active_union_mask & (eq_cnt >= min_eq_present),
            eq_sum / np.maximum(eq_cnt, 1),
            np.nan,
        )
    del eq_sum, eq_cnt

    beta_rk = predictors.centered_rank(beta_252d_mat, active_union_mask)
    ivol_rk = predictors.centered_rank(idio_vol_60d_mat, active_union_mask)
    min_stocks_neutral = 20 if n_sec >= 20 else min(4, n_sec)
    stage1_beta_neutral_mat = cross_sectional_neutralize(
        equal_rank_24_mat,
        active_union_mask,
        verified_panel.sector,
        beta_rk,
        ivol_rk,
        rerank=True,
        min_stocks=min_stocks_neutral,
    )
    del beta_rk, ivol_rk

    session_close_utcs = [_decision_cutoff_for_session(d) for d in session_dates]
    if precomputed_panel_cache is not None:
        precomputed_panel_cache["ranked_base"] = ranked_base
        precomputed_panel_cache["equal_rank_24_mat"] = equal_rank_24_mat
        precomputed_panel_cache["beta_252d_mat"] = beta_252d_mat
        precomputed_panel_cache["idio_vol_60d_mat"] = idio_vol_60d_mat
        precomputed_panel_cache["stage1_beta_neutral_mat"] = stage1_beta_neutral_mat
        precomputed_panel_cache["session_close_utcs"] = session_close_utcs

    return (
        ranked_base,
        equal_rank_24_mat,
        beta_252d_mat,
        idio_vol_60d_mat,
        stage1_beta_neutral_mat,
        session_close_utcs,
    )


def _compute_sec_event_matrices(
    panel: ResearchPanel,
    *,
    close_f64: FloatArray,
    spy_f64: FloatArray,
    sample_rows: IntArray,
    sample_cutoffs: list[datetime],
    session_close_utcs: list[datetime],
    sp500_member_mask: BoolArray,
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

        filings_for_sid = sec_filings_by_sid.get(sid, ())
        for s_i in range(n_samp):
            r = int(sample_rows[s_i])
            if not (bool(sp500_member_mask[r, col_i]) or bool(midcap_2b_samp[s_i, col_i])):
                continue
            dd = compute_dilution_and_distress_features(
                filings_for_sid if queried else None,
                decision_cutoff_utc=sample_cutoffs[s_i],
                sec_queried=queried,
            )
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


__all__ = [
    "_compute_ranked_base_and_stage1",
    "_compute_sec_event_matrices",
]
