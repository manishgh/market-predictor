"""Overnight earnings swing dataset builder combining S&P 500 episodes and mid-cap 8-K Item 2.02."""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.catalysts.issuer_events.news_classifier import BINARY_BIOTECH_PHARMA_SICS
from market_predictor.catalysts.sec_filings.content_features import (
    SecFilingRecord,
    compute_causal_fundamental_surprise,
    compute_dilution_and_distress_features,
)
from market_predictor.cohorts.training.contracts import (
    EARNINGS_BASE_FEATURE_NAMES,
    EARNINGS_DAY1_SEC_FEATURE_NAMES,
    EARNINGS_HORIZON_SESSIONS,
    PRIMARY_DECISION_START,
    BoolArray,
    EarningsDataset,
    FloatArray,
    IntArray,
    _decision_cutoff_for_session,
    _opt_float,
    _session_date_objects,
    _session_iso_strings,
)
from market_predictor.cohorts.training.earnings_midcap_episodes import (
    _append_midcap_8k_202_episodes,
    _extract_day1_features_at_row,
    _load_post_may2024_extension_dataset,
)
from market_predictor.cohorts.training.matrix_features import _compute_trailing_median_dv_20d_matrix
from market_predictor.cohorts.training.source_loaders import _slim_company_facts_for_date_queries
from market_predictor.features.intraday import DAY1_CONFIRMATION_FEATURE_NAMES
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical import predictors
from market_predictor.universe.operating_stocks import (
    ADV_WINDOW_SESSIONS,
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
    MAX_PLAUSIBLE_MARKET_CAP_USD,
    latest_causal_common_shares,
)
from market_predictor.universe.sectors import (
    UNKNOWN_SECTOR,
    classify_issuer_sector,
    normalize_cik,
    parse_sic_code,
)


def _subset_earnings_dataset(dataset: EarningsDataset, indices: IntArray) -> EarningsDataset:
    idx_list = [int(i) for i in indices]
    return EarningsDataset(
        horizon_sessions=dataset.horizon_sessions,
        episode_ids=tuple(dataset.episode_ids[i] for i in idx_list),
        decision_dates=tuple(dataset.decision_dates[i] for i in idx_list),
        entry_dates=tuple(dataset.entry_dates[i] for i in idx_list),
        exit_dates=tuple(dataset.exit_dates[i] for i in idx_list),
        security_ids=tuple(dataset.security_ids[i] for i in idx_list),
        tickers=tuple(dataset.tickers[i] for i in idx_list),
        cohorts=tuple(dataset.cohorts[i] for i in idx_list),
        sectors=tuple(dataset.sectors[i] for i in idx_list),
        binary_biotech=dataset.binary_biotech[indices].copy(),
        gap_features=dataset.gap_features[indices].copy(),
        day1_sec_features=dataset.day1_sec_features[indices].copy(),
        log_market_cap=dataset.log_market_cap[indices].copy(),
        forward_returns=dataset.forward_returns[indices].copy(),
        spy_returns=dataset.spy_returns[indices].copy(),
        entry_unadjusted_prices=dataset.entry_unadjusted_prices[indices].copy(),
        gap_feature_names=dataset.gap_feature_names,
        day1_sec_feature_names=dataset.day1_sec_feature_names,
        sessions_calendar=dataset.sessions_calendar,
        era_labels=tuple(dataset.era_labels[i] for i in idx_list),
    )


def build_earnings_dataset_from_sources(
    panel: ResearchPanel,
    *,
    unadjusted_close: FloatArray,
    sp500_member_mask: BoolArray,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    releases_202: pd.DataFrame,
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    ticker_lookup: Callable[[str, date], str] | None,
    historical_episodes_path: Path | None = None,
    november_extension_path: Path | None = None,
    include_post_may2024_extension: bool = True,
    decision_start: date = PRIMARY_DECISION_START,
    horizon_sessions: int = EARNINGS_HORIZON_SESSIONS,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_2b_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
) -> tuple[EarningsDataset, EarningsDataset | None, dict[str, Any]]:
    """Build development-period pooled S&P 500 + mid-cap earnings dataset and optional extension."""
    if horizon_sessions < 1:
        raise ValueError("Earnings holding period must be positive")
    n_sess = len(panel.sessions)
    session_isos = _session_iso_strings(panel.sessions)
    session_dates = _session_date_objects(panel.sessions)
    iso_to_row = {iso: idx for idx, iso in enumerate(session_isos)}
    sid_to_col = {sid: idx for idx, sid in enumerate(panel.security_ids)}
    close_f64 = panel.close.astype(np.float64)
    open_f64 = panel.open.astype(np.float64)
    vol_f64 = panel.volume.astype(np.float64)
    spy_c = panel.spy_close.astype(np.float64)
    spy_o = panel.spy_open.astype(np.float64)
    median_dv_20d = _compute_trailing_median_dv_20d_matrix(close_f64, vol_f64, window=ADV_WINDOW_SESSIONS)
    daily_ret = predictors.daily_returns(close_f64)
    spy_ret_1d = predictors.daily_returns(spy_c)

    loaded_facts_cache: dict[str, Mapping[str, Any] | None] = {}

    def _get_facts(cik: str | None) -> Mapping[str, Any] | None:
        if cik is None:
            return None
        if cik not in loaded_facts_cache:
            raw_payload = company_facts_loader(cik)
            slim_cls, slim_num = _slim_company_facts_for_date_queries(raw_payload)
            del raw_payload
            if slim_cls is None and slim_num is None:
                loaded_facts_cache[cik] = None
            else:
                merged_facts: dict[str, dict[str, Any]] = {}
                for src in (slim_cls, slim_num):
                    if src is None:
                        continue
                    for tax, concepts in src.get("facts", {}).items():
                        merged_facts.setdefault(str(tax), {}).update(concepts)
                loaded_facts_cache[cik] = {"facts": merged_facts}
        return loaded_facts_cache[cik]

    buffers: dict[str, list[Any]] = {
        k: []
        for k in (
            "ep_ids", "dec", "ent", "ext", "sids", "tks", "cohorts", "sectors",
            "bio", "gap", "d1_sec", "lmc", "fwd", "spy", "unadj", "era",
        )
    }

    sp500_hist_total = 0
    sp500_hist_eligible = 0
    sp500_hist_matched_bars = 0
    seen_dev_keys: set[tuple[str, str]] = set()

    if historical_episodes_path is not None and historical_episodes_path.is_file():
        with historical_episodes_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                rec = json.loads(text)
                sp500_hist_total += 1
                if not rec.get("decision_eligible"):
                    continue
                entry_iso = str(rec.get("entry_session_date") or "").strip()
                # Eligibility must not depend on the obsolete Day-1 trade's outcome or exit.
                if not entry_iso:
                    continue
                ent_row = iso_to_row.get(entry_iso, -1)
                entry_row = ent_row + 1 if ent_row >= 0 else -1
                exit_row = entry_row + horizon_sessions if entry_row >= 0 else -1
                if ent_row < 0 or exit_row >= n_sess:
                    continue
                if session_dates[ent_row] < decision_start or session_dates[exit_row] > panel.development_end:
                    continue
                sp500_hist_eligible += 1
                raw_issuer = str(rec.get("issuer_id") or "").strip()
                cik = normalize_cik(raw_issuer) or normalize_cik(rec.get("sec_cik"))
                sid = f"cik:{cik}" if cik is not None else raw_issuer
                tk = str(rec.get("ticker") or sid).strip().upper()
                key = (entry_iso, sid)
                if key in seen_dev_keys:
                    continue
                seen_dev_keys.add(key)

                gap_vec = [
                    float(rec[name]) if rec.get(name) is not None and math.isfinite(float(rec[name])) else math.nan
                    for name in EARNINGS_BASE_FEATURE_NAMES
                ]

                col_i = sid_to_col.get(sid, -1)
                exec_entry_iso = session_isos[entry_row]
                exec_exit_iso = session_isos[exit_row]
                s0, s1 = float(spy_o[entry_row]), float(spy_o[exit_row])
                spy_ok = math.isfinite(s0) and s0 > 0.0 and math.isfinite(s1) and s1 > 0.0
                spy_ret = (s1 / s0 - 1.0) if spy_ok else math.nan
                if col_i >= 0:
                    o_d1, c_d1 = float(open_f64[ent_row, col_i]), float(close_f64[ent_row, col_i])
                    d1_ok = math.isfinite(o_d1) and o_d1 > 0.0 and math.isfinite(c_d1) and c_d1 > 0.0
                    d1_vec = (
                        _extract_day1_features_at_row(panel, col_i, ent_row, session_dates)
                        if d1_ok else [math.nan] * len(DAY1_CONFIRMATION_FEATURE_NAMES)
                    )
                    u_dec = float(unadjusted_close[ent_row, col_i])
                    raw_open = float(rec["entry_open_raw"]) if rec.get("entry_open_raw") is not None else math.nan
                    dec_px = u_dec if (math.isfinite(u_dec) and u_dec > 0.0) else raw_open
                    o0, o1 = float(open_f64[entry_row, col_i]), float(open_f64[exit_row, col_i])
                    if spy_ok and math.isfinite(o0) and o0 > 0.0 and math.isfinite(o1) and o1 > 0.0:
                        sp500_hist_matched_bars += 1
                        fwd_ret = o1 / o0 - 1.0
                    else:
                        fwd_ret = math.nan
                    c_exec, u_exec = float(close_f64[entry_row, col_i]), float(unadjusted_close[entry_row, col_i])
                    exec_ok = all(math.isfinite(v) and v > 0.0 for v in (o0, c_exec, u_exec))
                    unadj_entry_px = (o0 * (u_exec / c_exec)) if exec_ok else math.nan
                else:
                    fwd_ret = math.nan
                    d1_vec = [math.nan] * len(DAY1_CONFIRMATION_FEATURE_NAMES)
                    dec_px = float(rec["entry_open_raw"]) if rec.get("entry_open_raw") is not None else math.nan
                    unadj_entry_px = math.nan

                ent_day = session_dates[ent_row]
                cutoff_utc = _decision_cutoff_for_session(ent_day)
                meta = submissions_meta.get(cik, {}) if cik is not None else {}
                sic_val = meta.get("sic")
                sector_val = classify_issuer_sector(sic_val, cik=cik, as_of_date=ent_day)
                if sector_val == UNKNOWN_SECTOR and isinstance(rec.get("sector"), str) and rec["sector"].strip():
                    sector_val = str(rec["sector"]).strip()
                parsed_sic = parse_sic_code(sic_val)
                is_biotech = parsed_sic in BINARY_BIOTECH_PHARMA_SICS

                filings_sid = sec_filings_by_sid.get(sid)
                dd = compute_dilution_and_distress_features(
                    filings_sid,
                    decision_cutoff_utc=cutoff_utc,
                    sec_queried=filings_sid is not None,
                )
                payload = _get_facts(cik)
                fund_s = compute_causal_fundamental_surprise(payload, as_of_date=ent_day)
                sh = latest_causal_common_shares(payload, as_of_date=ent_day) if payload is not None else None
                mcap = dec_px * sh if (sh is not None and math.isfinite(dec_px) and dec_px > 0.0) else math.nan
                lmc = math.log(mcap) if (math.isfinite(mcap) and 0.0 < mcap <= MAX_PLAUSIBLE_MARKET_CAP_USD) else math.nan

                sec_tail = [
                    _opt_float(dd[k])
                    for k in (
                        "dilutive_offering_flag_60d",
                        "dilutive_offering_count_60d",
                        "accounting_distress_flag_60d",
                        "activist_13d_flag_60d",
                    )
                ] + [
                    _opt_float(fund_s[k])
                    for k in ("sue_eps_surprise", "revenue_acceleration_yoy", "gross_margin_delta_yoy")
                ]

                buffers["ep_ids"].append(str(rec.get("episode_id") or f"sp500:{sid}:{entry_iso}"))
                buffers["dec"].append(entry_iso)
                buffers["ent"].append(exec_entry_iso)
                buffers["ext"].append(exec_exit_iso)
                buffers["sids"].append(sid)
                buffers["tks"].append(tk)
                buffers["cohorts"].append("sp500")
                buffers["sectors"].append(sector_val)
                buffers["bio"].append(is_biotech)
                buffers["gap"].append(gap_vec)
                buffers["d1_sec"].append(d1_vec + sec_tail)
                buffers["lmc"].append(lmc)
                buffers["fwd"].append(fwd_ret)
                buffers["spy"].append(spy_ret)
                buffers["unadj"].append(unadj_entry_px)
                buffers["era"].append("development_pre_2024_05_28")

    midcap_202_candidates, midcap_202_overnight, midcap_202_eligible = _append_midcap_8k_202_episodes(
        panel,
        releases_202=releases_202,
        session_isos=session_isos,
        session_dates=session_dates,
        sid_to_col=sid_to_col,
        close_f64=close_f64,
        open_f64=open_f64,
        spy_c=spy_c,
        spy_o=spy_o,
        unadjusted_close=unadjusted_close,
        median_dv_20d=median_dv_20d,
        daily_ret=daily_ret,
        spy_ret_1d=spy_ret_1d,
        sp500_member_mask=sp500_member_mask,
        submissions_meta=submissions_meta,
        sec_filings_by_sid=sec_filings_by_sid,
        get_facts=_get_facts,
        ticker_lookup=ticker_lookup,
        decision_start=decision_start,
        horizon_sessions=horizon_sessions,
        min_price_usd=min_price_usd,
        min_adv_usd=min_adv_usd,
        min_market_cap_2b_usd=min_market_cap_2b_usd,
        seen_dev_keys=seen_dev_keys,
        buffers=buffers,
    )

    loaded_facts_cache.clear()
    gc.collect()

    n_dev = len(buffers["dec"])
    dev_dataset = EarningsDataset(
        horizon_sessions=horizon_sessions,
        episode_ids=tuple(buffers["ep_ids"]),
        decision_dates=tuple(buffers["dec"]),
        entry_dates=tuple(buffers["ent"]),
        exit_dates=tuple(buffers["ext"]),
        security_ids=tuple(buffers["sids"]),
        tickers=tuple(buffers["tks"]),
        cohorts=tuple(buffers["cohorts"]),
        sectors=tuple(buffers["sectors"]),
        binary_biotech=np.asarray(buffers["bio"], dtype=bool),
        gap_features=np.asarray(buffers["gap"], dtype=np.float64).reshape(n_dev, len(EARNINGS_BASE_FEATURE_NAMES)),
        day1_sec_features=np.asarray(buffers["d1_sec"], dtype=np.float64).reshape(n_dev, len(EARNINGS_DAY1_SEC_FEATURE_NAMES)),
        log_market_cap=np.asarray(buffers["lmc"], dtype=np.float64),
        forward_returns=np.asarray(buffers["fwd"], dtype=np.float64),
        spy_returns=np.asarray(buffers["spy"], dtype=np.float64),
        entry_unadjusted_prices=np.asarray(buffers["unadj"], dtype=np.float64),
        gap_feature_names=EARNINGS_BASE_FEATURE_NAMES,
        day1_sec_feature_names=EARNINGS_DAY1_SEC_FEATURE_NAMES,
        sessions_calendar=session_isos,
        era_labels=tuple(buffers["era"]),
    )

    ext_dataset, ext_rows_loaded = _load_post_may2024_extension_dataset(
        november_extension_path,
        include_post_may2024_extension=include_post_may2024_extension,
        horizon_sessions=horizon_sessions,
    )

    audit = {
        "development_label_interval_basis": "next_open_to_open (open[r+1] -> open[r+1+horizon])",
        "sp500_historical_episodes_total_rows": sp500_hist_total,
        "sp500_historical_episodes_eligible_pre_2024_05_28": sp500_hist_eligible,
        "sp500_historical_episodes_matched_daily_bars": sp500_hist_matched_bars,
        "midcap_8k_202_candidates_in_window": midcap_202_candidates,
        "midcap_8k_202_strict_overnight": midcap_202_overnight,
        "midcap_8k_202_eligible_2b": midcap_202_eligible,
        "development_pooled_earnings_episodes": dev_dataset.n_rows,
        "post_may_2024_extension_episodes": ext_rows_loaded,
        "development_missing_matched_returns": int(
            np.count_nonzero(~np.isfinite(dev_dataset.forward_returns - dev_dataset.spy_returns))
        ),
        "post_may_2024_extension_label_basis": "legacy excess-only diagnostic, excluded from next-open CV",
    }
    return dev_dataset, ext_dataset, audit


__all__ = [
    "_subset_earnings_dataset",
    "build_earnings_dataset_from_sources",
]
