"""Zero-ML causal cross-sectional feature builder on ``ResearchPanel`` matching training bit-for-bit."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from market_predictor.catalysts.issuer_events.news_classifier import (
    BINARY_BIOTECH_PHARMA_SICS,
    NewsArticleRecord,
    SecFilingMention,
    assess_binary_event_risk,
)
from market_predictor.catalysts.sec_filings.content_features import (
    SecFilingRecord,
    compute_causal_fundamental_surprise,
    compute_dilution_and_distress_features,
)
from market_predictor.features.live_cohorts.contracts import (
    LIVE_BASE_CROSS_SECTIONAL_FEATURES,
    LIVE_SEC_CROSS_SECTIONAL_FEATURES,
    LIVE_SELECTED_TECHNICAL_INDICATORS,
    BoolArray,
    FloatArray,
    LiveCrossSectionalRow,
    LiveCrossSectionalSlice,
)
from market_predictor.features.live_cohorts.sec_helpers import (
    build_decision_row_quality_and_slim_facts,
    compute_8k_features_at_decision,
    resolve_session_close_cutoff_utc,
)
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical import cross_sectional_neutralize, indicators, predictors
from market_predictor.universe.operating_stocks import (
    ADV_WINDOW_SESSIONS,
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
    MAX_PLAUSIBLE_MARKET_CAP_USD,
    SENSITIVITY_MIN_MARKET_CAP_USD,
    classify_us_operating_common_stock,
    evaluate_midcap_liquid_eligibility,
    latest_causal_common_shares,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR, classify_issuer_sector, normalize_cik, parse_sic_code

_BIOTECH_TOKENS: Final[tuple[str, ...]] = ("biotech", "biotechnology", "pharmaceutical", "drug manufacturers")


def _opt_finite(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _nan_or_float(val: float | int | None) -> float:
    return float(val) if val is not None else math.nan


def compute_live_cross_sectional_slice_from_panel(
    panel: ResearchPanel,
    *,
    decision_date: date,
    unadjusted_close: FloatArray,
    sp500_member_mask: BoolArray,
    submissions_meta: Mapping[str, Mapping[str, Any]] | None = None,
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]] | None = None,
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]] | None = None,
    company_facts_loader: Callable[[str], Mapping[str, Any] | None] | None = None,
    ticker_lookup: Callable[[str, date], str] | None = None,
    excluded_tickers: Collection[str] = (),
    screener_by_tk: Mapping[str, Mapping[str, Any]] | None = None,
    sp500_meta_by_tk: Mapping[str, Mapping[str, str]] | None = None,
    articles_by_sid: Mapping[str, Sequence[NewsArticleRecord]] | None = None,
    sec_8k_mentions_by_sid: Mapping[str, Sequence[SecFilingMention]] | None = None,
    sec_queried_sids: frozenset[str] | None = None,
    allow_screener_market_cap_fallback: bool = False,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_2b_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
    min_market_cap_5b_usd: float = SENSITIVITY_MIN_MARKET_CAP_USD,
    min_realized_vol_20d: float = 0.006,
    exclude_binary_biotech_from_midcap: bool = False,
    fred_dir: Path | None = None,
) -> LiveCrossSectionalSlice:
    """Compute strictly causal ``sp500`` and ``midcap_liquid`` feature rows on ``decision_date``."""
    cutoff_utc = resolve_session_close_cutoff_utc(decision_date)
    target_d64 = np.datetime64(decision_date, "D")
    dec_idx = int(np.searchsorted(panel.sessions, target_d64, side="left"))
    if dec_idx >= len(panel.sessions) or panel.sessions[dec_idx] != target_d64:
        return LiveCrossSectionalSlice(
            decision_date=decision_date, cutoff_utc=cutoff_utc, rows_by_cohort={"sp500": (), "midcap_liquid": ()},
            exclusion_counts={"decision_date_missing_from_panel": 1},
            audit={"available": False, "reason": "decision_date_missing_from_panel"},
        )

    end = dec_idx + 1
    sub_sessions = panel.sessions[:end]
    n_sess, n_sec = len(sub_sessions), len(panel.security_ids)
    sub_unadj = np.asarray(unadjusted_close[:end, :], dtype=np.float64)
    sub_sp500 = np.asarray(sp500_member_mask[:end, :], dtype=bool)
    session_dates = tuple(date.fromisoformat(str(np.datetime_as_string(s, unit="D"))) for s in sub_sessions)
    r_dec = n_sess - 1

    meta_map = submissions_meta or {}
    filings_map = sec_filings_by_sid or {}
    ev8k_map = sec_8k_events_by_sid or {}
    facts_fn = company_facts_loader or (lambda _cik: None)
    scr_map = screener_by_tk or {}
    sp_meta = sp500_meta_by_tk or {}
    excl_set = {str(t).strip().upper() for t in excluded_tickers if str(t).strip()}

    cik_per_col = [normalize_cik(sid) for sid in panel.security_ids]
    tk_per_col = [
        (ticker_lookup(sid, decision_date) if ticker_lookup is not None else sid.split(":")[-1]).strip().upper()
        for sid in panel.security_ids
    ]
    sic_per_col: list[str | int | None] = []
    name_per_col: list[str | None] = []
    all_sectors: set[str] = set()
    sector_mat_names = [[UNKNOWN_SECTOR] * n_sec for _ in range(n_sess)]
    for col_i, sid in enumerate(panel.security_ids):
        cik, tk = cik_per_col[col_i], tk_per_col[col_i]
        m_obj = meta_map.get(cik, {}) if cik is not None else meta_map.get(sid, {})
        sic = m_obj.get("sic")
        sic_per_col.append(sic)
        raw_nm = m_obj.get("name")
        name_per_col.append(str(raw_nm).strip() if isinstance(raw_nm, str) and raw_nm.strip() else None)
        if cik is not None or sic is not None:
            s0 = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[0])
            s1 = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[-1])
            if s0 == s1:
                all_sectors.add(s0)
                for r in range(n_sess):
                    sector_mat_names[r][col_i] = s0
            else:
                for r in range(n_sess):
                    sn = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[r])
                    sector_mat_names[r][col_i] = sn
                    all_sectors.add(sn)
        else:
            raw_sec = str(scr_map.get(tk, {}).get("sector") or sp_meta.get(tk, {}).get("sector") or "").strip()
            sec_val = raw_sec if raw_sec else UNKNOWN_SECTOR
            all_sectors.add(sec_val)
            for r in range(n_sess):
                sector_mat_names[r][col_i] = sec_val

    sorted_sectors = tuple(sorted(all_sectors)) if all_sectors else (UNKNOWN_SECTOR,)
    sec_to_code = {s: idx for idx, s in enumerate(sorted_sectors)}
    unk_code = sec_to_code.get(UNKNOWN_SECTOR, -1)
    sec_code_mat = np.full((n_sess, n_sec), -1, dtype=np.int16)
    for r in range(n_sess):
        for col_i in range(n_sec):
            c = sec_to_code[sector_mat_names[r][col_i]]
            sec_code_mat[r, col_i] = -1 if c == unk_code else c

    verified_panel = ResearchPanel(
        sessions=sub_sessions, security_ids=panel.security_ids,
        open=panel.open[:end, :], high=panel.high[:end, :], low=panel.low[:end, :],
        close=panel.close[:end, :], volume=panel.volume[:end, :], eligible=panel.eligible[:end, :],
        sector=sec_code_mat, sector_names=sorted_sectors,
        spy_open=panel.spy_open[:end], spy_close=panel.spy_close[:end],
        qqq_open=panel.qqq_open[:end], qqq_close=panel.qqq_close[:end],
        development_end=decision_date,
    )

    close_f64 = verified_panel.close.astype(np.float64)
    vol_f64 = verified_panel.volume.astype(np.float64)
    spy_f64 = verified_panel.spy_close.astype(np.float64)
    active_mask = verified_panel.eligible.copy()
    active_dec = active_mask[r_dec : r_dec + 1, :]
    q_row, slim_by_col, rate_row = build_decision_row_quality_and_slim_facts(
        verified_panel, r_dec=r_dec, decision_date=decision_date, sub_unadj=sub_unadj,
        active_dec=active_dec, cik_per_col=cik_per_col, facts_fn=facts_fn, fred_dir=fred_dir,
    )

    raw_px = predictors.compute_predictors(verified_panel)
    beta_row = np.asarray(raw_px["beta_252d"][r_dec : r_dec + 1, :], dtype=np.float64).copy()
    ivol_row = np.asarray(raw_px["idio_vol_60d"][r_dec : r_dec + 1, :], dtype=np.float64).copy()
    if not np.all(np.isfinite(beta_row)) and n_sess >= 61:
        st_ret = predictors.daily_returns(close_f64[-61:, :])[1:, :]
        mk_ret = predictors.daily_returns(spy_f64[-61:])[1:].reshape(-1, 1)
        mk_mat = np.broadcast_to(mk_ret, st_ret.shape)
        val_m = np.isfinite(st_ret) & np.isfinite(mk_mat)
        if np.all(val_m, axis=0).any():
            rc, mc = np.where(val_m, st_ret, np.nan), np.where(val_m, mk_mat, np.nan)
            mr, mm = np.mean(rc, axis=0), np.mean(mc, axis=0)
            cov = np.mean(rc * mc, axis=0) - mr * mm
            vm = np.mean(mc * mc, axis=0) - mm * mm
            comp60 = np.all(val_m, axis=0) & (vm > 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                b60 = np.where(comp60, cov / vm, np.nan).reshape(1, n_sec)
            beta_row = np.where(np.isfinite(beta_row), beta_row, b60)

    ranked_dec: dict[str, FloatArray] = {}
    eq_sum = np.zeros((1, n_sec), dtype=np.float64)
    eq_cnt = np.zeros((1, n_sec), dtype=np.int32)
    for pname in predictors.PREDICTOR_NAMES:
        signed_row = predictors.EXPECTED_SIGNS[pname] * raw_px[pname][r_dec : r_dec + 1, :]
        rk = predictors.centered_rank(signed_row, active_dec)
        ranked_dec[f"px_{pname}"] = rk[0]
        fin = np.isfinite(rk)
        eq_sum += np.where(fin, rk, 0.0)
        eq_cnt += fin.astype(np.int32)

    raw_inds = indicators.compute_indicators(verified_panel)
    for iname in LIVE_SELECTED_TECHNICAL_INDICATORS:
        ranked_dec[f"ind_{iname}"] = predictors.centered_rank(raw_inds[iname][r_dec : r_dec + 1, :], active_dec)[0]

    rk_q = predictors.centered_rank(q_row, active_dec)
    ranked_dec["quality_slow"] = rk_q[0]
    fin_q = np.isfinite(rk_q)
    eq_sum += np.where(fin_q, rk_q, 0.0)
    eq_cnt += fin_q.astype(np.int32)

    min_eq = max(1, min(8, len(predictors.PREDICTOR_NAMES)))
    with np.errstate(invalid="ignore", divide="ignore"):
        eq24_row = np.where(active_dec & (eq_cnt >= min_eq), eq_sum / np.maximum(eq_cnt, 1), np.nan)
    beta_rk = predictors.centered_rank(beta_row, active_dec)
    ivol_rk = predictors.centered_rank(ivol_row, active_dec)
    n_active_dec = int(active_dec.sum())
    min_neutral = 20 if (n_sec >= 20 and n_active_dec >= 20) else min(4, max(1, n_active_dec))
    s1_bn_row = cross_sectional_neutralize(
        eq24_row, active_dec, sec_code_mat[r_dec : r_dec + 1, :],
        beta_rk, ivol_rk, rerank=True, min_stocks=min_neutral,
    )[0]

    med_dv_dec = np.full(n_sec, np.nan, dtype=np.float64)
    if n_sess >= ADV_WINDOW_SESSIONS:
        c_win, v_win = close_f64[n_sess - ADV_WINDOW_SESSIONS :, :], vol_f64[n_sess - ADV_WINDOW_SESSIONS :, :]
        dv_win = c_win * v_win
        ok_dv = np.all(
            np.isfinite(c_win) & (c_win > 0.0) & np.isfinite(v_win) & (v_win > 0.0) & np.isfinite(dv_win) & (dv_win > 0.0),
            axis=0,
        )
        if bool(ok_dv.any()):
            med_dv_dec[ok_dv] = np.median(dv_win[:, ok_dv], axis=0)
    rvol_dec = np.full(n_sec, np.nan, dtype=np.float64)
    if n_sess >= 21:
        rets_20 = predictors.daily_returns(close_f64[-21:, :])[1:, :]
        raw_std = pd.DataFrame(rets_20).std(axis=0, ddof=1).to_numpy(dtype=np.float64)
        rvol_dec = np.where(np.sum(np.isfinite(rets_20), axis=0) >= 20, raw_std, np.nan)

    atr_dec = raw_inds["atr_pct_14"][r_dec, :]
    dist_50_dec, dist_200_dec = raw_inds["dist_sma_50"][r_dec, :], raw_inds["dist_sma_200"][r_dec, :]
    vol20_mean = np.mean(vol_f64[-20:, :], axis=0) if n_sess >= 20 else np.full(n_sec, np.nan, dtype=np.float64)
    spy_ok = n_sess >= 2 and spy_f64[r_dec - 1] > 0.0 and math.isfinite(spy_f64[r_dec]) and math.isfinite(spy_f64[r_dec - 1])
    spy_1d = (float(spy_f64[r_dec]) / float(spy_f64[r_dec - 1]) - 1.0) if spy_ok else math.nan
    session_close_utcs = [resolve_session_close_cutoff_utc(d) for d in session_dates]

    excl_counts: Counter[str] = Counter()
    sp500_rows: list[LiveCrossSectionalRow] = []
    midcap_rows: list[LiveCrossSectionalRow] = []

    for col_i, sid in enumerate(panel.security_ids):
        tk = tk_per_col[col_i]
        if tk in excl_set:
            excl_counts["excluded_forward_registry"] += 1
            continue
        if not bool(active_mask[r_dec, col_i]):
            excl_counts["ineligible_or_missing_decision_bar"] += 1
            continue
        ref_c, raw_px_v = float(close_f64[r_dec, col_i]), float(sub_unadj[r_dec, col_i])
        px_opt = raw_px_v if (math.isfinite(raw_px_v) and raw_px_v > 0.0) else (ref_c if (math.isfinite(ref_c) and ref_c > 0.0) else None)
        if not math.isfinite(ref_c) or ref_c <= 0.0:
            excl_counts["invalid_ref_close"] += 1
            continue

        is_sp500 = bool(sub_sp500[r_dec, col_i])
        cik = cik_per_col[col_i]
        queried = (cik is not None) if sec_queried_sids is None else (sid in sec_queried_sids)
        slim_cls, slim_num = slim_by_col.get(col_i, (None, None))
        filings_sid = [f for f in filings_map.get(sid, ()) if f.available_at_utc.astimezone(UTC) <= cutoff_utc]
        dated_forms = [(f.sec_form, f.available_at_utc.astimezone(UTC).date()) for f in filings_sid]
        filings_sid.extend(
            SecFilingRecord(sec_form="8-K", available_at_utc=dt, item_codes=it)
            for dt, it in ev8k_map.get(sid, ()) if dt.astimezone(UTC) <= cutoff_utc and "4.02" in it
        )

        sh_opt = latest_causal_common_shares(slim_num, as_of_date=decision_date) if slim_num is not None else None
        raw_mc = (px_opt * sh_opt) if (px_opt is not None and sh_opt is not None) else math.nan
        mcap_opt = raw_mc if (math.isfinite(raw_mc) and 0.0 < raw_mc <= MAX_PLAUSIBLE_MARKET_CAP_USD) else None
        if mcap_opt is None and allow_screener_market_cap_fallback:
            scr_mc = scr_map.get(tk, {}).get("market_cap_usd")
            if isinstance(scr_mc, (int, float)) and not isinstance(scr_mc, bool):
                scr_f = float(scr_mc)
                if math.isfinite(scr_f) and 0.0 < scr_f <= MAX_PLAUSIBLE_MARKET_CAP_USD:
                    mcap_opt = scr_f
                    if px_opt is not None and px_opt > 0.0:
                        sh_opt = mcap_opt / px_opt

        adv_opt = _opt_finite(float(med_dv_dec[col_i]))
        if adv_opt is not None and adv_opt <= 0.0:
            adv_opt = None
        rvol_opt = _opt_finite(float(rvol_dec[col_i]))

        is_mid5b = False
        if is_sp500:
            cohort_name = "sp500"
        else:
            if cik is not None or sic_per_col[col_i] is not None or name_per_col[col_i] is not None or dated_forms:
                is_common, c_reason = classify_us_operating_common_stock(
                    entity_name=name_per_col[col_i], sic=sic_per_col[col_i],
                    dated_sec_forms=dated_forms, company_facts_payload=slim_cls, as_of_date=decision_date,
                )
                if not is_common:
                    excl_counts[c_reason or "excluded_non_operating_or_non_us"] += 1
                    continue
            dec_2b = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt, median_dollar_volume_20d=adv_opt, causal_common_shares=sh_opt,
                min_price_usd=min_price_usd, min_adv_usd=min_adv_usd, min_market_cap_usd=min_market_cap_2b_usd,
            )
            if not dec_2b.is_eligible:
                excl_counts[dec_2b.exclusion_reason or "ineligible_midcap"] += 1
                continue
            if min_realized_vol_20d > 0.0 and (rvol_opt is None or rvol_opt < min_realized_vol_20d):
                excl_counts["excluded_pinned_low_vol"] += 1
                continue
            dec_5b = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt, median_dollar_volume_20d=adv_opt, causal_common_shares=sh_opt,
                min_price_usd=min_price_usd, min_adv_usd=min_adv_usd, min_market_cap_usd=min_market_cap_5b_usd,
            )
            is_mid5b, cohort_name = bool(dec_5b.is_eligible), "midcap_liquid"

        parsed_sic = parse_sic_code(sic_per_col[col_i])
        bio_assess = assess_binary_event_risk(
            sic_code=parsed_sic, decision_cutoff_utc=cutoff_utc,
            articles=articles_by_sid.get(sid, ()) if articles_by_sid is not None else (),
            sec_8k_mentions=sec_8k_mentions_by_sid.get(sid, ()) if sec_8k_mentions_by_sid is not None else (),
            ticker=tk,
        )
        ind_txt = str(scr_map.get(tk, {}).get("industry") or sp_meta.get(tk, {}).get("industry") or "").strip().lower()
        is_ind_bio = any(t in ind_txt for t in _BIOTECH_TOKENS)
        is_biotech = bool(parsed_sic in BINARY_BIOTECH_PHARMA_SICS or bio_assess.is_binary_clinical_biotech_risk or is_ind_bio)
        if cohort_name == "midcap_liquid" and exclude_binary_biotech_from_midcap and is_biotech:
            excl_counts["excluded_binary_biotech"] += 1
            continue

        dd = compute_dilution_and_distress_features(filings_sid if queried else None, decision_cutoff_utc=cutoff_utc, sec_queried=queried)
        fund_s = compute_causal_fundamental_surprise(slim_num, as_of_date=decision_date) if slim_num is not None else {
            "sue_eps_surprise": None, "revenue_acceleration_yoy": None, "gross_margin_delta_yoy": None,
        }
        c8k, r8k, rx202 = compute_8k_features_at_decision(
            ev8k_map.get(sid, ()), session_close_utcs, close_f64[:, col_i], spy_f64, r_dec, cutoff_utc, queried=queried,
        )
        feat_dict: dict[str, float] = {
            **{nm: float(ranked_dec[nm][col_i]) for nm in LIVE_BASE_CROSS_SECTIONAL_FEATURES},
            "dilutive_offering_flag_60d": _nan_or_float(dd["dilutive_offering_flag_60d"]),
            "dilutive_offering_count_60d": _nan_or_float(dd["dilutive_offering_count_60d"]),
            "accounting_distress_flag_60d": _nan_or_float(dd["accounting_distress_flag_60d"]),
            "activist_13d_flag_60d": _nan_or_float(dd["activist_13d_flag_60d"]),
            "sue_eps_surprise": _nan_or_float(fund_s["sue_eps_surprise"]),
            "revenue_acceleration_yoy": _nan_or_float(fund_s["revenue_acceleration_yoy"]),
            "gross_margin_delta_yoy": _nan_or_float(fund_s["gross_margin_delta_yoy"]),
            "sec_8k_count_21d": c8k, "sec_8k_recency_21d": r8k, "sec_8k_202_reaction_21d": rx202,
            **{nm: float(rate_row[col_i, k]) for k, nm in enumerate(RATE_TRANSMISSION_FEATURE_NAMES)},
            "stage1_beta_neutral": float(s1_bn_row[col_i]), "equal_rank_24": float(eq24_row[0, col_i]),
            "log_market_cap": math.log(mcap_opt) if (mcap_opt is not None and mcap_opt > 0.0) else math.nan,
            "beta_252d": float(beta_row[0, col_i]), "idio_vol_60d": float(ivol_row[0, col_i]),
        }
        unavail = tuple(sorted(k for k, v in feat_dict.items() if not math.isfinite(v)))
        d50, d200 = _opt_finite(float(dist_50_dec[col_i])), _opt_finite(float(dist_200_dec[col_i]))
        prev_ok = n_sess >= 2 and math.isfinite(spy_1d) and close_f64[r_dec - 1, col_i] > 0.0 and math.isfinite(close_f64[r_dec - 1, col_i])
        exc_1d = ((ref_c / float(close_f64[r_dec - 1, col_i]) - 1.0) - spy_1d) if prev_ok else None
        vol_ok = math.isfinite(vol20_mean[col_i]) and vol20_mean[col_i] > 0.0 and math.isfinite(vol_f64[r_dec, col_i])
        v_ratio = float(vol_f64[r_dec, col_i] / vol20_mean[col_i]) if vol_ok else None

        row_obj = LiveCrossSectionalRow(
            security_id=sid, ticker=tk, cohort=cohort_name, sector=sector_mat_names[r_dec][col_i],
            binary_biotech=is_biotech, midcap_5b_eligible=is_mid5b, ref_close_usd=ref_c,
            unadjusted_close_usd=px_opt, market_cap_usd=mcap_opt, median_dollar_volume_20d=adv_opt,
            realized_vol_20d=rvol_opt, atr_14_pct=_opt_finite(float(atr_dec[col_i])),
            above_sma50=(d50 > 0.0) if d50 is not None else None,
            above_sma200=(d200 > 0.0) if d200 is not None else None,
            single_day_excess_return=exc_1d, volume_ratio_20d=v_ratio,
            features=feat_dict, unavailable_features=unavail,
        )
        (sp500_rows if cohort_name == "sp500" else midcap_rows).append(row_obj)

    return LiveCrossSectionalSlice(
        decision_date=decision_date, cutoff_utc=cutoff_utc,
        rows_by_cohort={"sp500": tuple(sp500_rows), "midcap_liquid": tuple(midcap_rows)},
        exclusion_counts=dict(sorted(excl_counts.items())),
        audit={
            "available": True, "sessions_used": n_sess, "panel_securities": n_sec,
            "active_on_decision_date": n_active_dec,
            "sp500_eligible_count": len(sp500_rows), "midcap_eligible_count": len(midcap_rows),
            "sec_features": list(LIVE_SEC_CROSS_SECTIONAL_FEATURES),
        },
    )


__all__ = ["compute_live_cross_sectional_slice_from_panel", "resolve_session_close_cutoff_utc"]
