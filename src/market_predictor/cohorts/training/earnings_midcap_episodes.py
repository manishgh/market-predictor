"""Day-1 confirmation extraction, mid-cap 8-K Item 2.02 episode builder, and extension loader."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalysts.issuer_events.news_classifier import BINARY_BIOTECH_PHARMA_SICS
from market_predictor.catalysts.sec_filings.content_features import (
    SecFilingRecord,
    compute_causal_fundamental_surprise,
    compute_dilution_and_distress_features,
)
from market_predictor.cohorts.training.contracts import (
    EARNINGS_BASE_FEATURE_NAMES,
    EARNINGS_DAY1_SEC_FEATURE_NAMES,
    BoolArray,
    EarningsDataset,
    FloatArray,
    _decision_cutoff_for_session,
    _opt_float,
    _session_open_utc_for_session,
)
from market_predictor.features.intraday import SessionBar, compute_day1_confirmation_single
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import evaluate_midcap_liquid_eligibility
from market_predictor.universe.sectors import (
    UNKNOWN_SECTOR,
    classify_issuer_sector,
    normalize_cik,
    parse_sic_code,
)


def _extract_day1_features_at_row(
    panel: ResearchPanel,
    col_i: int,
    entry_row: int,
    session_dates: Sequence[date],
    *,
    implied_move: float | None = None,
) -> list[float]:
    """Compute Day-1 confirmation features at ``entry_row`` close using strictly trailing bars."""
    start_r = max(0, entry_row - 21)
    trailing: list[SessionBar] = []
    for r in range(start_r, entry_row):
        ts = _decision_cutoff_for_session(session_dates[r])
        trailing.append(
            SessionBar(
                open=float(panel.open[r, col_i]),
                high=float(panel.high[r, col_i]),
                low=float(panel.low[r, col_i]),
                close=float(panel.close[r, col_i]),
                volume=float(panel.volume[r, col_i]),
                bar_timestamp_utc=ts,
            )
        )
    cur_cutoff = _decision_cutoff_for_session(session_dates[entry_row])
    cur_bar = SessionBar(
        open=float(panel.open[entry_row, col_i]),
        high=float(panel.high[entry_row, col_i]),
        low=float(panel.low[entry_row, col_i]),
        close=float(panel.close[entry_row, col_i]),
        volume=float(panel.volume[entry_row, col_i]),
        bar_timestamp_utc=cur_cutoff,
    )
    feats = compute_day1_confirmation_single(
        current_bar=cur_bar,
        trailing_bars=trailing,
        decision_cutoff_utc=cur_cutoff,
        decision_mode="close",
        implied_move=implied_move,
    )
    return [float(v) for v in feats.to_feature_array()]


def _append_midcap_8k_202_episodes(
    panel: ResearchPanel,
    *,
    releases_202: pd.DataFrame,
    session_isos: tuple[str, ...],
    session_dates: tuple[date, ...],
    sid_to_col: dict[str, int],
    close_f64: FloatArray,
    open_f64: FloatArray,
    spy_c: FloatArray,
    spy_o: FloatArray,
    unadjusted_close: FloatArray,
    median_dv_20d: FloatArray,
    daily_ret: FloatArray,
    spy_ret_1d: FloatArray,
    sp500_member_mask: BoolArray,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    get_facts: Callable[[str | None], Mapping[str, Any] | None],
    ticker_lookup: Callable[[str, date], str] | None,
    decision_start: date,
    horizon_sessions: int,
    min_price_usd: float,
    min_adv_usd: float,
    min_market_cap_2b_usd: float,
    seen_dev_keys: set[tuple[str, str]],
    buffers: dict[str, list[Any]],
) -> tuple[int, int, int]:
    """Append eligible mid-cap strict-overnight 8-K Item 2.02 episodes into ``buffers``."""
    n_sess = len(panel.sessions)
    midcap_202_candidates = 0
    midcap_202_overnight = 0
    midcap_202_eligible = 0
    session_close_utcs = [_decision_cutoff_for_session(d) for d in session_dates]
    session_open_utcs = [_session_open_utc_for_session(d) for d in session_dates]

    if releases_202.empty:
        return midcap_202_candidates, midcap_202_overnight, midcap_202_eligible

    rel_df = releases_202.copy()
    rel_df["available_at_utc"] = pd.to_datetime(rel_df["available_at_utc"], utc=True, errors="coerce")
    rel_df = rel_df.dropna(subset=["available_at_utc"])
    for raw_rec in rel_df.itertuples(index=False):
        row_rec: Any = raw_rec
        sid = str(row_rec.security_id)
        col_i = sid_to_col.get(sid, -1)
        if col_i < 0:
            continue
        avail_dt = cast(datetime, pd.Timestamp(row_rec.available_at_utc).tz_convert("UTC").to_pydatetime())
        lo, hi = 0, n_sess
        while lo < hi:
            mid = (lo + hi) // 2
            if session_open_utcs[mid] <= avail_dt:
                lo = mid + 1
            else:
                hi = mid
        ent_row = lo
        entry_row = ent_row + 1
        exit_row = entry_row + horizon_sessions
        if ent_row < 21 or exit_row >= n_sess:
            continue
        if session_dates[ent_row] < decision_start or session_dates[exit_row] > panel.development_end:
            continue
        midcap_202_candidates += 1
        if not (session_close_utcs[ent_row - 1] < avail_dt < session_open_utcs[ent_row]):
            continue
        midcap_202_overnight += 1
        if bool(sp500_member_mask[ent_row, col_i]) or not bool(panel.eligible[ent_row, col_i]):
            continue
        dec_iso = session_isos[ent_row]
        if (dec_iso, sid) in seen_dev_keys:
            continue

        cik = normalize_cik(sid)
        meta = submissions_meta.get(cik, {}) if cik is not None else {}
        ent_day = session_dates[ent_row]
        payload = get_facts(cik)
        raw_px = float(unadjusted_close[ent_row - 1, col_i])
        px_opt = raw_px if math.isfinite(raw_px) and raw_px > 0.0 else None
        adv_val = float(median_dv_20d[ent_row - 1, col_i])
        adv_opt = adv_val if math.isfinite(adv_val) and adv_val > 0.0 else None
        filings_sid = sec_filings_by_sid.get(sid, ())
        dated_forms = [(r.sec_form, r.available_at_utc.date()) for r in filings_sid]
        dec = evaluate_midcap_liquid_eligibility(
            unadjusted_close=px_opt,
            median_dollar_volume_20d=adv_opt,
            company_facts_payload=payload,
            as_of_date=ent_day,
            entity_name=str(meta.get("name")) if isinstance(meta.get("name"), str) else None,
            sic=meta.get("sic"),
            dated_sec_forms=dated_forms,
            min_price_usd=min_price_usd,
            min_adv_usd=min_adv_usd,
            min_market_cap_usd=min_market_cap_2b_usd,
        )
        if not dec.is_eligible or dec.market_cap_usd is None:
            continue

        o0 = float(open_f64[entry_row, col_i])
        o1 = float(open_f64[exit_row, col_i])
        s0 = float(spy_o[entry_row])
        s1 = float(spy_o[exit_row])
        # A missing future quote must not remove a security from the decision universe.
        spy_ok = all(math.isfinite(v) and v > 0.0 for v in (s0, s1))
        stock_ok = all(math.isfinite(v) and v > 0.0 for v in (o0, o1))

        prev_c = float(close_f64[ent_row - 1, col_i])
        open_cur = float(open_f64[ent_row, col_i])
        spy_prev_c = float(spy_c[ent_row - 1])
        spy_open_cur = float(spy_o[ent_row])
        if not all(math.isfinite(v) and v > 0.0 for v in (prev_c, open_cur, spy_prev_c, spy_open_cur)):
            continue

        seen_dev_keys.add((dec_iso, sid))
        midcap_202_eligible += 1

        signed_gap = open_cur / prev_c - 1.0
        spy_gap = spy_open_cur / spy_prev_c - 1.0
        abs_gap = abs(signed_gap)
        spy_rel_gap = signed_gap - spy_gap
        r_win = daily_ret[ent_row - 20 : ent_row, col_i]
        rvol_20 = float(np.std(r_win, ddof=1)) if np.all(np.isfinite(r_win)) else math.nan
        s_win = spy_ret_1d[ent_row - 20 : ent_row]
        if np.all(np.isfinite(r_win)) and np.all(np.isfinite(s_win)):
            prior_20_vs_spy = float(np.prod(1.0 + r_win) - np.prod(1.0 + s_win))
        else:
            prior_20_vs_spy = math.nan
        log_dv_20 = math.log(adv_val) if (math.isfinite(adv_val) and adv_val > 0.0) else math.nan

        sector_val = classify_issuer_sector(meta.get("sic"), cik=cik, as_of_date=ent_day)
        sector_rel_gap = spy_rel_gap

        d1_vec = _extract_day1_features_at_row(panel, col_i, ent_row, session_dates)
        cutoff_utc = session_close_utcs[ent_row]
        dd = compute_dilution_and_distress_features(
            filings_sid,
            decision_cutoff_utc=cutoff_utc,
            sec_queried=True,
        )
        fund_s = compute_causal_fundamental_surprise(payload, as_of_date=ent_day)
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

        parsed_sic = parse_sic_code(meta.get("sic"))
        is_biotech = parsed_sic in BINARY_BIOTECH_PHARMA_SICS
        tk = ticker_lookup(sid, ent_day) if ticker_lookup is not None else str(meta.get("ticker") or sid)
        c_exec = float(close_f64[entry_row, col_i])
        u_exec = float(unadjusted_close[entry_row, col_i])
        unadj_entry_open = (
            o0 * (u_exec / c_exec)
            if all(math.isfinite(v) and v > 0.0 for v in (o0, c_exec, u_exec))
            else math.nan
        )

        buffers["ep_ids"].append(f"midcap8k:{sid}:{dec_iso}:{getattr(row_rec, 'accession_number', '')}")
        buffers["dec"].append(dec_iso)
        buffers["ent"].append(session_isos[entry_row])
        buffers["ext"].append(session_isos[exit_row])
        buffers["sids"].append(sid)
        buffers["tks"].append(tk)
        buffers["cohorts"].append("midcap_liquid")
        buffers["sectors"].append(sector_val)
        buffers["bio"].append(is_biotech)
        buffers["gap"].append([signed_gap, abs_gap, sector_rel_gap, spy_rel_gap, log_dv_20, rvol_20, prior_20_vs_spy])
        buffers["d1_sec"].append(d1_vec + sec_tail)
        buffers["lmc"].append(math.log(dec.market_cap_usd))
        buffers["fwd"].append(o1 / o0 - 1.0 if stock_ok and spy_ok else math.nan)
        buffers["spy"].append(s1 / s0 - 1.0 if spy_ok else math.nan)
        buffers["unadj"].append(unadj_entry_open)
        buffers["era"].append("development_pre_2024_05_28")

    return midcap_202_candidates, midcap_202_overnight, midcap_202_eligible


def _load_post_may2024_extension_dataset(
    november_extension_path: Path | None,
    *,
    include_post_may2024_extension: bool,
    horizon_sessions: int,
) -> tuple[EarningsDataset | None, int]:
    """Load the explicitly isolated post-May-2024 S&P 500 earnings extension dataset when enabled."""
    if not (
        include_post_may2024_extension
        and november_extension_path is not None
        and november_extension_path.is_file()
    ):
        return None, 0

    ext_df = cast(Any, pq).read_table(november_extension_path, use_threads=False).to_pandas()
    if ext_df.empty:
        return None, 0

    ext_rows_loaded = len(ext_df)
    ext_ep = tuple(str(x) for x in ext_df["episode_id"].astype(str))
    ext_ent_d = tuple(str(x)[:10] for x in ext_df["entry_session_date"].astype(str))
    ext_ext_d = tuple(str(x)[:10] for x in ext_df["exit_session_date"].astype(str))
    ext_sids_t = tuple(str(x) for x in ext_df["issuer_id"].astype(str))
    ext_tks_t = tuple(str(x).upper() for x in ext_df["ticker"].astype(str))
    ext_gap_mat = np.column_stack(
        [pd.to_numeric(ext_df[col], errors="coerce").to_numpy(dtype=np.float64) for col in EARNINGS_BASE_FEATURE_NAMES]
    )
    ext_excess = pd.to_numeric(ext_df["excess"], errors="coerce").to_numpy(dtype=np.float64)
    ext_cal = tuple(sorted(set(ext_ent_d) | set(ext_ext_d)))
    ext_dataset = EarningsDataset(
        horizon_sessions=horizon_sessions,
        episode_ids=ext_ep,
        decision_dates=ext_ent_d,
        entry_dates=ext_ent_d,
        exit_dates=ext_ext_d,
        security_ids=ext_sids_t,
        tickers=ext_tks_t,
        cohorts=tuple("sp500" for _ in ext_ep),
        sectors=tuple(UNKNOWN_SECTOR for _ in ext_ep),
        binary_biotech=np.zeros(len(ext_ep), dtype=bool),
        gap_features=ext_gap_mat,
        day1_sec_features=np.full((len(ext_ep), len(EARNINGS_DAY1_SEC_FEATURE_NAMES)), np.nan, dtype=np.float64),
        log_market_cap=np.full(len(ext_ep), np.nan, dtype=np.float64),
        forward_returns=ext_excess,
        spy_returns=np.zeros(len(ext_ep), dtype=np.float64),
        entry_unadjusted_prices=np.full(len(ext_ep), np.nan, dtype=np.float64),
        gap_feature_names=EARNINGS_BASE_FEATURE_NAMES,
        day1_sec_feature_names=EARNINGS_DAY1_SEC_FEATURE_NAMES,
        sessions_calendar=ext_cal,
        era_labels=tuple("post_may_2024_extension" for _ in ext_ep),
    )
    return ext_dataset, ext_rows_loaded


__all__ = [
    "_append_midcap_8k_202_episodes",
    "_extract_day1_features_at_row",
    "_load_post_may2024_extension_dataset",
]
