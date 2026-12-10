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


def _concat_earnings_datasets(a: EarningsDataset, b: EarningsDataset) -> EarningsDataset:
    """Concatenate two earnings datasets using excess returns (``fwd - spy``) consistently."""
    a_excess = a.forward_returns - a.spy_returns
    b_excess = b.forward_returns - b.spy_returns
    n_tot = a.n_rows + b.n_rows
    return EarningsDataset(
        horizon_sessions=a.horizon_sessions,
        episode_ids=(*a.episode_ids, *b.episode_ids),
        decision_dates=(*a.decision_dates, *b.decision_dates),
        entry_dates=(*a.entry_dates, *b.entry_dates),
        exit_dates=(*a.exit_dates, *b.exit_dates),
        security_ids=(*a.security_ids, *b.security_ids),
        tickers=(*a.tickers, *b.tickers),
        cohorts=(*a.cohorts, *b.cohorts),
        sectors=(*a.sectors, *b.sectors),
        binary_biotech=np.concatenate([a.binary_biotech, b.binary_biotech]),
        gap_features=np.vstack([a.gap_features, b.gap_features]),
        day1_sec_features=np.vstack([a.day1_sec_features, b.day1_sec_features]),
        log_market_cap=np.concatenate([a.log_market_cap, b.log_market_cap]),
        forward_returns=np.concatenate([a_excess, b_excess]),
        spy_returns=np.zeros(n_tot, dtype=np.float64),
        entry_unadjusted_prices=np.concatenate([a.entry_unadjusted_prices, b.entry_unadjusted_prices]),
        gap_feature_names=a.gap_feature_names,
        day1_sec_feature_names=a.day1_sec_feature_names,
        sessions_calendar=tuple(sorted(set(a.sessions_calendar) | set(b.sessions_calendar))),
        era_labels=(*a.era_labels, *b.era_labels),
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
                if not (bool(rec.get("decision_eligible")) and bool(rec.get("outcome_matured_and_valued"))):
                    continue
                entry_iso = str(rec.get("entry_session_date") or "").strip()
                exit_iso = str(rec.get("exit_session_date") or "").strip()
                if not entry_iso or not exit_iso:
                    continue
                if entry_iso < decision_start.isoformat() or exit_iso > panel.development_end.isoformat():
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
                ent_row = iso_to_row.get(entry_iso, -1)
                ext_row = ent_row + horizon_sessions if ent_row >= 0 else -1
                if col_i >= 0 and ent_row >= 0 and ext_row < n_sess:
                    c0, c1 = float(close_f64[ent_row, col_i]), float(close_f64[ext_row, col_i])
                    s0, s1 = float(spy_c[ent_row]), float(spy_c[ext_row])
                    prices_ok = all(math.isfinite(v) and v > 0.0 for v in (c0, c1, s0, s1))
                    if prices_ok:
                        sp500_hist_matched_bars += 1
                        fwd_ret = c1 / c0 - 1.0
                        spy_ret = s1 / s0 - 1.0
                        exit_iso_used = session_isos[ext_row]
                        d1_vec = _extract_day1_features_at_row(panel, col_i, ent_row, session_dates)
                        raw_px = float(unadjusted_close[ent_row, col_i])
                    else:
                        fwd_ret = float(rec["stock_gross_10d_return"]) if rec.get("stock_gross_10d_return") is not None else math.nan
                        spy_ret = float(rec["spy_10d_return"]) if rec.get("spy_10d_return") is not None else math.nan
                        exit_iso_used = exit_iso
                        d1_vec = [math.nan] * len(DAY1_CONFIRMATION_FEATURE_NAMES)
                        raw_px = float(rec["entry_open_raw"]) if rec.get("entry_open_raw") is not None else math.nan
                else:
                    fwd_ret = float(rec["stock_gross_10d_return"]) if rec.get("stock_gross_10d_return") is not None else math.nan
                    spy_ret = float(rec["spy_10d_return"]) if rec.get("spy_10d_return") is not None else math.nan
                    exit_iso_used = exit_iso
                    d1_vec = [math.nan] * len(DAY1_CONFIRMATION_FEATURE_NAMES)
                    raw_px = float(rec["entry_open_raw"]) if rec.get("entry_open_raw") is not None else math.nan

                ent_day = date.fromisoformat(entry_iso)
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
                mcap = raw_px * sh if (sh is not None and math.isfinite(raw_px) and raw_px > 0.0) else math.nan
                lmc = math.log(mcap) if (math.isfinite(mcap) and mcap > 0.0) else math.nan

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
                buffers["ent"].append(entry_iso)
                buffers["ext"].append(exit_iso_used)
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
                buffers["unadj"].append(raw_px)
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
        "sp500_historical_episodes_total_rows": sp500_hist_total,
        "sp500_historical_episodes_eligible_pre_2024_05_28": sp500_hist_eligible,
        "sp500_historical_episodes_matched_daily_bars": sp500_hist_matched_bars,
        "midcap_8k_202_candidates_in_window": midcap_202_candidates,
        "midcap_8k_202_strict_overnight": midcap_202_overnight,
        "midcap_8k_202_eligible_2b": midcap_202_eligible,
        "development_pooled_earnings_episodes": dev_dataset.n_rows,
        "post_may_2024_extension_episodes": ext_rows_loaded,
        "post_may_2024_extension_label_basis": "excess_return_vs_spy (spy_return recorded as 0.0 in extension-only/combined excess slice)",
    }
    return dev_dataset, ext_dataset, audit


__all__ = [
    "_concat_earnings_datasets",
    "_subset_earnings_dataset",
    "build_earnings_dataset_from_sources",
]
