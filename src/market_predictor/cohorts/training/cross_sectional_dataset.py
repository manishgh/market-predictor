"""Point-in-time cross-sectional dataset builder for ``sp500`` and ``midcap_liquid`` cohorts."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from market_predictor.catalysts.issuer_events.news_classifier import (
    BINARY_BIOTECH_PHARMA_SICS,
    NewsArticleRecord,
    SecFilingMention,
    assess_binary_event_risk,
)
from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.cohorts.training.contracts import (
    BASE_CROSS_SECTIONAL_FEATURE_NAMES,
    DEFAULT_MIN_REALIZED_VOL_20D,
    PRIMARY_DECISION_START,
    PRIMARY_HORIZON_SESSIONS,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    BoolArray,
    CrossSectionalDataset,
    FloatArray,
    _decision_cutoff_for_session,
    _session_date_objects,
    _session_iso_strings,
)
from market_predictor.cohorts.training.cross_sectional_enrichment import (
    _compute_ranked_base_and_stage1,
    _compute_sec_event_matrices,
)
from market_predictor.cohorts.training.matrix_features import _sample_non_overlapping_rows
from market_predictor.cohorts.training.midcap_eligibility import (
    _evaluate_midcap_eligibility_matrices,
)
from market_predictor.cohorts.training.panel_sector_enrichment import (
    _extract_issuer_company_facts_features,
    _prepare_verified_panel_and_liquidity,
)
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import (
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
    SENSITIVITY_MIN_MARKET_CAP_USD,
    summarize_midcap_filter_counts,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR, parse_sic_code


def build_cross_sectional_dataset_from_panel(
    panel: ResearchPanel,
    *,
    unadjusted_close: FloatArray,
    sp500_member_mask: BoolArray,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]],
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    ticker_lookup: Callable[[str, date], str] | None = None,
    articles_by_sid: Mapping[str, Sequence[NewsArticleRecord]] | None = None,
    sec_8k_mentions_by_sid: Mapping[str, Sequence[SecFilingMention]] | None = None,
    horizon_sessions: int = PRIMARY_HORIZON_SESSIONS,
    decision_start: date = PRIMARY_DECISION_START,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_2b_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
    min_market_cap_5b_usd: float = SENSITIVITY_MIN_MARKET_CAP_USD,
    min_realized_vol_20d: float = DEFAULT_MIN_REALIZED_VOL_20D,
    sec_queried_sids: frozenset[str] | None = None,
    unadjusted_volume: FloatArray | None = None,
    precomputed_panel_cache: dict[str, Any] | None = None,
    fred_dir: Path | None = None,
) -> tuple[CrossSectionalDataset, dict[str, Any]]:
    """Build strictly causal ``sp500`` and ``midcap_liquid`` rows, masks, and audit counts."""
    n_sess, n_sec = len(panel.sessions), len(panel.security_ids)
    if unadjusted_close.shape != (n_sess, n_sec) or sp500_member_mask.shape != (n_sess, n_sec):
        raise ValueError("unadjusted_close and sp500_member_mask must match panel shape")

    session_isos = _session_iso_strings(panel.sessions)
    session_dates = _session_date_objects(panel.sessions)
    sample_rows = _sample_non_overlapping_rows(
        panel.sessions,
        decision_start=decision_start,
        horizon_sessions=horizon_sessions,
    )
    if sample_rows.size == 0:
        raise ValueError(
            f"no non-overlapping decision rows available for horizon={horizon_sessions} "
            f"starting at {decision_start.isoformat()}"
        )

    sample_cutoffs = [_decision_cutoff_for_session(session_dates[int(r)]) for r in sample_rows]
    (
        cik_per_col,
        sic_per_col,
        name_per_col,
        sector_mat_names,
        verified_panel,
        median_dv_20d,
        adv_basis,
        realized_vol_20d_mat,
    ) = _prepare_verified_panel_and_liquidity(
        panel,
        session_dates=session_dates,
        unadjusted_close=unadjusted_close,
        unadjusted_volume=unadjusted_volume,
        submissions_meta=submissions_meta,
        precomputed_panel_cache=precomputed_panel_cache,
    )

    (
        causal_shares_samp, sue_samp, rev_acc_samp, gm_delta_samp,
        is_us_common_samp, class_reason_samp, quality_slow_mat, rate_samp,
    ) = _extract_issuer_company_facts_features(
        panel, verified_panel, sample_rows=sample_rows, session_dates=session_dates,
        unadjusted_close=unadjusted_close, cik_per_col=cik_per_col, sic_per_col=sic_per_col,
        name_per_col=name_per_col, sec_filings_by_sid=sec_filings_by_sid,
        company_facts_loader=company_facts_loader, precomputed_panel_cache=precomputed_panel_cache, fred_dir=fred_dir,
    )

    (
        midcap_2b_samp,
        midcap_5b_samp,
        market_cap_samp,
        decisions_2b_audit,
        decisions_5b_audit,
        excluded_pinned_low_vol,
    ) = _evaluate_midcap_eligibility_matrices(
        panel,
        sample_rows=sample_rows,
        unadjusted_close=unadjusted_close,
        causal_shares_samp=causal_shares_samp,
        sp500_member_mask=sp500_member_mask,
        median_dv_20d=median_dv_20d,
        realized_vol_20d_mat=realized_vol_20d_mat,
        is_us_common_samp=is_us_common_samp,
        class_reason_samp=class_reason_samp,
        min_price_usd=min_price_usd,
        min_adv_usd=min_adv_usd,
        min_market_cap_2b_usd=min_market_cap_2b_usd,
        min_market_cap_5b_usd=min_market_cap_5b_usd,
        min_realized_vol_20d=min_realized_vol_20d,
    )

    open_f64 = panel.open.astype(np.float64)
    close_f64 = panel.close.astype(np.float64)
    spy_open_f64 = panel.spy_open.astype(np.float64)
    spy_f64 = panel.spy_close.astype(np.float64)
    (
        ranked_base,
        equal_rank_24_mat,
        beta_252d_mat,
        idio_vol_60d_mat,
        stage1_beta_neutral_mat,
        session_close_utcs,
    ) = _compute_ranked_base_and_stage1(
        panel,
        verified_panel,
        close_f64=close_f64,
        spy_f64=spy_f64,
        quality_slow_mat=quality_slow_mat,
        session_dates=session_dates,
        precomputed_panel_cache=precomputed_panel_cache,
    )

    (
        sec_8k_count_samp,
        sec_8k_recency_samp,
        sec_8k_202_rx_samp,
        dil_flag_samp,
        dil_cnt_samp,
        distress_flag_samp,
        act13d_flag_samp,
    ) = _compute_sec_event_matrices(
        panel,
        close_f64=close_f64,
        spy_f64=spy_f64,
        sample_rows=sample_rows,
        sample_cutoffs=sample_cutoffs,
        session_close_utcs=session_close_utcs,
        sp500_member_mask=sp500_member_mask,
        midcap_2b_samp=midcap_2b_samp,
        sec_filings_by_sid=sec_filings_by_sid,
        sec_8k_events_by_sid=sec_8k_events_by_sid,
        sec_queried_sids=sec_queried_sids,
    )

    dec_dates_out: list[str] = []
    ent_dates_out: list[str] = []
    ext_dates_out: list[str] = []
    sids_out: list[str] = []
    tickers_out: list[str] = []
    cohorts_out: list[str] = []
    sectors_out: list[str] = []
    biotech_out: list[bool] = []
    m5b_out: list[bool] = []
    base_rows_out: list[list[float]] = []
    sec_rows_out: list[list[float]] = []
    rate_rows_out: list[list[float]] = []
    lmc_out: list[float] = []
    eq24_out: list[float] = []
    stage1_bn_out: list[float] = []
    beta252_out: list[float] = []
    ivol60_out: list[float] = []
    fwd_out: list[float] = []
    spy_out: list[float] = []
    unadj_out: list[float] = []

    biotech_flagged_count = 0
    sector_counter: Counter[str] = Counter()
    sp500_row_count = 0
    midcap_2b_row_count = 0
    midcap_5b_row_count = 0

    for s_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        entry_r = r + 1
        exit_r = entry_r + horizon_sessions
        d_iso = session_isos[r]
        e_iso = session_isos[entry_r]
        x_iso = session_isos[exit_r]
        d_day = session_dates[r]
        cutoff_utc = sample_cutoffs[s_i]
        spy_o0 = float(spy_open_f64[entry_r])
        spy_o1 = float(spy_open_f64[exit_r])
        spy_ok = math.isfinite(spy_o0) and spy_o0 > 0.0 and math.isfinite(spy_o1) and spy_o1 > 0.0
        spy_ret = (spy_o1 / spy_o0 - 1.0) if spy_ok else math.nan

        for col_i, sid in enumerate(panel.security_ids):
            if not bool(panel.eligible[r, col_i]):
                continue
            is_sp500 = bool(sp500_member_mask[r, col_i])
            is_mid2b = (not is_sp500) and bool(midcap_2b_samp[s_i, col_i])
            if not is_sp500 and not is_mid2b:
                continue

            cohort_name = "sp500" if is_sp500 else "midcap_liquid"
            is_mid5b = (not is_sp500) and bool(midcap_5b_samp[s_i, col_i])
            if is_sp500:
                sp500_row_count += 1
            else:
                midcap_2b_row_count += 1
                if is_mid5b:
                    midcap_5b_row_count += 1

            ticker = ticker_lookup(sid, d_day) if ticker_lookup is not None else sid
            sector_val = sector_mat_names[r][col_i]
            sector_counter[sector_val] += 1

            sic_val = sic_per_col[col_i]
            parsed_sic = parse_sic_code(sic_val)
            is_sic_biotech = parsed_sic in BINARY_BIOTECH_PHARMA_SICS
            bio_assessment = assess_binary_event_risk(
                sic_code=parsed_sic,
                decision_cutoff_utc=cutoff_utc,
                articles=articles_by_sid.get(sid, ()) if articles_by_sid is not None else (),
                sec_8k_mentions=sec_8k_mentions_by_sid.get(sid, ()) if sec_8k_mentions_by_sid is not None else (),
                ticker=ticker,
            )
            is_biotech = bool(is_sic_biotech or bio_assessment.is_binary_clinical_biotech_risk)
            if is_biotech:
                biotech_flagged_count += 1

            o0 = float(open_f64[entry_r, col_i])
            o1 = float(open_f64[exit_r, col_i])
            fwd_ret = (o1 / o0 - 1.0) if (math.isfinite(o0) and o0 > 0.0 and math.isfinite(o1) and o1 > 0.0) else math.nan
            c_ent = float(close_f64[entry_r, col_i])
            u_ent = float(unadjusted_close[entry_r, col_i])
            unadj_entry_open = (
                o0 * (u_ent / c_ent)
                if (
                    math.isfinite(o0)
                    and o0 > 0.0
                    and math.isfinite(c_ent)
                    and c_ent > 0.0
                    and math.isfinite(u_ent)
                    and u_ent > 0.0
                )
                else math.nan
            )
            mcap = float(market_cap_samp[s_i, col_i])
            lmc_val = math.log(mcap) if (math.isfinite(mcap) and mcap > 0.0) else math.nan

            dec_dates_out.append(d_iso)
            ent_dates_out.append(e_iso)
            ext_dates_out.append(x_iso)
            sids_out.append(sid)
            tickers_out.append(ticker)
            cohorts_out.append(cohort_name)
            sectors_out.append(sector_val)
            biotech_out.append(is_biotech)
            m5b_out.append(is_mid5b)
            base_rows_out.append([float(ranked_base[name][r, col_i]) for name in BASE_CROSS_SECTIONAL_FEATURE_NAMES])
            sec_rows_out.append(
                [
                    float(dil_flag_samp[s_i, col_i]),
                    float(dil_cnt_samp[s_i, col_i]),
                    float(distress_flag_samp[s_i, col_i]),
                    float(act13d_flag_samp[s_i, col_i]),
                    float(sue_samp[s_i, col_i]),
                    float(rev_acc_samp[s_i, col_i]),
                    float(gm_delta_samp[s_i, col_i]),
                    float(sec_8k_count_samp[s_i, col_i]),
                    float(sec_8k_recency_samp[s_i, col_i]),
                    float(sec_8k_202_rx_samp[s_i, col_i]),
                ]
            )
            if rate_samp is not None:
                rate_rows_out.append([float(rate_samp[s_i, col_i, k]) for k in range(rate_samp.shape[2])])
            lmc_out.append(lmc_val)
            eq24_out.append(float(equal_rank_24_mat[r, col_i]))
            stage1_bn_out.append(float(stage1_beta_neutral_mat[r, col_i]))
            beta252_out.append(float(beta_252d_mat[r, col_i]))
            ivol60_out.append(float(idio_vol_60d_mat[r, col_i]))
            fwd_out.append(fwd_ret)
            spy_out.append(spy_ret)
            unadj_out.append(unadj_entry_open)

    dataset = CrossSectionalDataset(
        horizon_sessions=horizon_sessions,
        decision_dates=tuple(dec_dates_out),
        entry_dates=tuple(ent_dates_out),
        exit_dates=tuple(ext_dates_out),
        security_ids=tuple(sids_out),
        tickers=tuple(tickers_out),
        cohorts=tuple(cohorts_out),
        sectors=tuple(sectors_out),
        binary_biotech=np.asarray(biotech_out, dtype=bool),
        midcap_5b_eligible=np.asarray(m5b_out, dtype=bool),
        base_features=np.asarray(base_rows_out, dtype=np.float64).reshape(
            len(dec_dates_out), len(BASE_CROSS_SECTIONAL_FEATURE_NAMES)
        ),
        sec_features=np.asarray(sec_rows_out, dtype=np.float64).reshape(
            len(dec_dates_out), len(SEC_CROSS_SECTIONAL_FEATURE_NAMES)
        ),
        log_market_cap=np.asarray(lmc_out, dtype=np.float64),
        equal_rank_24=np.asarray(eq24_out, dtype=np.float64),
        forward_returns=np.asarray(fwd_out, dtype=np.float64),
        spy_returns=np.asarray(spy_out, dtype=np.float64),
        entry_unadjusted_prices=np.asarray(unadj_out, dtype=np.float64),
        base_feature_names=BASE_CROSS_SECTIONAL_FEATURE_NAMES,
        sec_feature_names=SEC_CROSS_SECTIONAL_FEATURE_NAMES,
        sessions_calendar=session_isos,
        stage1_beta_neutral=np.asarray(stage1_bn_out, dtype=np.float64),
        beta_252d=np.asarray(beta252_out, dtype=np.float64),
        idio_vol_60d=np.asarray(ivol60_out, dtype=np.float64),
        rate_features=(
            np.asarray(rate_rows_out, dtype=np.float64).reshape(len(dec_dates_out), len(RATE_TRANSMISSION_FEATURE_NAMES))
            if rate_samp is not None
            else None
        ),
        rate_feature_names=RATE_TRANSMISSION_FEATURE_NAMES,
    )

    audit = {
        "horizon_sessions": horizon_sessions,
        "label_interval_basis": "next_open_to_open (open[r+1] -> open[r+1+horizon])",
        "decision_start": decision_start.isoformat(),
        "development_end": panel.development_end.isoformat(),
        "sampled_decision_dates_count": int(sample_rows.size),
        "first_sampled_decision_date": session_isos[int(sample_rows[0])],
        "last_sampled_decision_date": session_isos[int(sample_rows[-1])],
        "first_entry_date": session_isos[int(sample_rows[0]) + 1],
        "last_exit_date": session_isos[int(sample_rows[-1]) + 1 + horizon_sessions],
        "adv_basis": adv_basis,
        "min_realized_vol_20d": min_realized_vol_20d,
        "excluded_pinned_low_vol": excluded_pinned_low_vol,
        "sp500_eligible_issuer_sessions": sp500_row_count,
        "midcap_liquid_2b_eligible_issuer_sessions": midcap_2b_row_count,
        "midcap_liquid_5b_eligible_issuer_sessions": midcap_5b_row_count,
        "total_pooled_issuer_sessions": dataset.n_rows,
        "binary_biotech_flagged_issuer_sessions": biotech_flagged_count,
        "sector_counts": dict(sorted(sector_counter.items())),
        "unknown_sector_issuer_sessions": int(sector_counter.get(UNKNOWN_SECTOR, 0)),
        "midcap_2b_filter_summary": summarize_midcap_filter_counts(decisions_2b_audit),
        "midcap_5b_filter_summary": summarize_midcap_filter_counts(decisions_5b_audit),
    }
    return dataset, audit


__all__ = ["build_cross_sectional_dataset_from_panel"]
