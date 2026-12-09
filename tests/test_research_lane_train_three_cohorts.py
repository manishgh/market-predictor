"""Fast deterministic unit tests for WP-C3 three-cohort training, CV, portfolio, and bundling."""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from market_predictor.research_lane.cohort_portfolio import CostModel, ScheduledPosition, SleeveConfig
from market_predictor.research_lane.panel import ResearchPanel
from market_predictor.research_lane.sec_content_features import SecFilingRecord
from market_predictor.research_lane.sector_classification import UNKNOWN_SECTOR
from market_predictor.research_lane.train_three_cohorts import (
    BASE_CROSS_SECTIONAL_FEATURE_NAMES,
    EARNINGS_BASE_FEATURE_NAMES,
    EARNINGS_DAY1_SEC_FEATURE_NAMES,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    CrossSectionalDataset,
    EarningsDataset,
    Stage2ResidualEstimator,
    ZeroFitBaselineEstimator,
    build_cross_sectional_dataset_from_panel,
    compute_feature_contract_sha256,
    evaluate_cohort_acceptance_gates,
    portfolio_audit_to_dict,
    render_plain_english_summary,
    run_audited_portfolio_simulation,
    run_cross_sectional_ablation,
    run_earnings_ablation,
    verify_three_cohort_bundle,
    write_three_cohort_bundle,
)
from market_predictor.research_lane.two_signal_engine import ContinuousMomentumTwoSignalEstimator


def _business_dates(start: date, count: int) -> tuple[date, ...]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return tuple(out)


def _make_company_facts(
    *,
    shares: float,
    eps_quarters: list[tuple[date, date, date, float]],
    rev_quarters: list[tuple[date, date, date, float]],
    gp_quarters: list[tuple[date, date, date, float]],
    share_filed: date,
    share_end: date,
    extra_future_share: tuple[date, date, float] | None = None,
) -> dict[str, Any]:
    share_rows: list[dict[str, Any]] = [
        {
            "filed": share_filed.isoformat(),
            "end": share_end.isoformat(),
            "val": shares,
            "form": "10-Q",
            "accn": "0000000001-19-000001",
        }
    ]
    if extra_future_share is not None:
        f_filed, f_end, f_val = extra_future_share
        share_rows.append(
            {
                "filed": f_filed.isoformat(),
                "end": f_end.isoformat(),
                "val": f_val,
                "form": "10-Q",
                "accn": "0000000001-22-000099",
            }
        )

    def _q_rows(items: list[tuple[date, date, date, float]]) -> list[dict[str, Any]]:
        return [
            {
                "start": s.isoformat(),
                "end": e.isoformat(),
                "filed": f.isoformat(),
                "val": v,
                "form": "10-Q",
            }
            for s, e, f, v in items
        ]

    return {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {"shares": share_rows},
                }
            },
            "us-gaap": {
                "EarningsPerShareDiluted": {"units": {"USD/shares": _q_rows(eps_quarters)}},
                "Revenues": {"units": {"USD": _q_rows(rev_quarters)}},
                "GrossProfit": {"units": {"USD": _q_rows(gp_quarters)}},
            },
        }
    }


def _build_synthetic_panel_inputs(
    *,
    poison_after_row: int | None = None,
) -> tuple[
    ResearchPanel,
    np.ndarray,
    np.ndarray,
    dict[str, dict[str, Any]],
    dict[str, list[SecFilingRecord]],
    dict[str, list[tuple[datetime, str]]],
    dict[str, dict[str, Any]],
    date,
]:
    rng = np.random.default_rng(12345)
    n_sess = 360
    days = _business_dates(date(2018, 6, 1), n_sess)
    sessions = np.asarray([np.datetime64(d, "D") for d in days])

    # 12 issuers:
    # 0..4: S&P 500 stocks
    # 5..8: midcap_liquid operating US common stocks (5..6 >= $5B, 7..8 ~$3B; #8 is SIC 2834 biotech)
    # 9: ETF / Grantor Trust (must be excluded by WP-A1)
    # 10: Low-cap ($500M) operating stock (must be excluded by WP-A1 $2B floor)
    # 11: Missing SIC midcap ($3B) -> sector must stay "Unknown", never "Industrials"
    ciks = [f"{100000 + i:010d}" for i in range(12)]
    sids = tuple(f"cik:{c}" for c in ciks)
    n_sec = len(sids)

    base_rets = rng.normal(0.0005, 0.015, size=(n_sess, n_sec))
    spy_rets = rng.normal(0.0004, 0.010, size=n_sess)
    close = 50.0 * np.cumprod(1.0 + base_rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(n_sess, n_sec)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = np.full((n_sess, n_sec), 1_000_000.0, dtype=np.float64)
    unadj = close.copy()

    spy_close = (300.0 * np.cumprod(1.0 + spy_rets)).astype(np.float32)
    spy_open = (spy_close * 0.999).astype(np.float32)
    qqq_close = (200.0 * np.cumprod(1.0 + spy_rets * 1.1)).astype(np.float32)
    qqq_open = (qqq_close * 0.999).astype(np.float32)

    eligible = np.ones((n_sess, n_sec), dtype=bool)
    sp500_mask = np.zeros((n_sess, n_sec), dtype=bool)
    sp500_mask[:, 0:5] = True

    submissions_meta: dict[str, dict[str, Any]] = {
        ciks[0]: {"cik": ciks[0], "name": "ALPHA TECH CORP", "sic": "7372", "ticker": "ALPH"},
        ciks[1]: {"cik": ciks[1], "name": "BETA INDUSTRIAL INC", "sic": "3531", "ticker": "BETA"},
        ciks[2]: {"cik": ciks[2], "name": "GAMMA BANK CORP", "sic": "6021", "ticker": "GAMM"},
        ciks[3]: {"cik": ciks[3], "name": "DELTA ENERGY INC", "sic": "1311", "ticker": "DELT"},
        ciks[4]: {"cik": ciks[4], "name": "EPSILON RETAIL CORP", "sic": "5311", "ticker": "EPSI"},
        ciks[5]: {"cik": ciks[5], "name": "MIDCAP FIVEB ONE INC", "sic": "7372", "ticker": "MC5A"},
        ciks[6]: {"cik": ciks[6], "name": "MIDCAP FIVEB TWO INC", "sic": "3531", "ticker": "MC5B"},
        ciks[7]: {"cik": ciks[7], "name": "MIDCAP THREEB ONE INC", "sic": "5311", "ticker": "MC3A"},
        ciks[8]: {"cik": ciks[8], "name": "MIDCAP BIOTECH INC", "sic": "2834", "ticker": "MCBI"},
        ciks[9]: {"cik": ciks[9], "name": "GOLD COMMODITY ETF TRUST", "sic": "6221", "ticker": "GLDX"},
        ciks[10]: {"cik": ciks[10], "name": "TINY CAP CORP", "sic": "7372", "ticker": "TINY"},
        ciks[11]: {"cik": ciks[11], "name": "MYSTERY SECTOR CORP", "sic": "", "ticker": "MYSU"},
    }

    # Share counts chosen so price (~$50) * shares gives exact target market caps.
    shares_by_idx = {
        0: 500_000_000.0,
        1: 400_000_000.0,
        2: 450_000_000.0,
        3: 350_000_000.0,
        4: 300_000_000.0,
        5: 150_000_000.0,  # ~$7.5B (>= $5B)
        6: 140_000_000.0,  # ~$7.0B (>= $5B)
        7: 70_000_000.0,   # ~$3.5B (>= $2B, < $5B)
        8: 70_000_000.0,   # ~$3.5B biotech
        9: 150_000_000.0,  # ETF -> excluded
        10: 10_000_000.0,  # ~$0.5B -> excluded
        11: 70_000_000.0,  # ~$3.5B Unknown sector
    }

    # Build 8 historical single quarters (2017Q1..2018Q4) filed well before 2019-07-09.
    base_eps_q: list[tuple[date, date, date, float]] = []
    base_rev_q: list[tuple[date, date, date, float]] = []
    base_gp_q: list[tuple[date, date, date, float]] = []
    q_ends = [
        (date(2017, 1, 1), date(2017, 3, 31), date(2017, 5, 1)),
        (date(2017, 4, 1), date(2017, 6, 30), date(2017, 8, 1)),
        (date(2017, 7, 1), date(2017, 9, 30), date(2017, 11, 1)),
        (date(2017, 10, 1), date(2017, 12, 31), date(2018, 2, 15)),
        (date(2018, 1, 1), date(2018, 3, 31), date(2018, 5, 1)),
        (date(2018, 4, 1), date(2018, 6, 30), date(2018, 8, 1)),
        (date(2018, 7, 1), date(2018, 9, 30), date(2018, 11, 1)),
        (date(2018, 10, 1), date(2018, 12, 31), date(2019, 2, 15)),
    ]
    for q_idx, (qs, qe, qf) in enumerate(q_ends):
        base_eps_q.append((qs, qe, qf, 1.0 + 0.12 * q_idx + (0.05 if q_idx % 2 == 0 else -0.02)))
        base_rev_q.append((qs, qe, qf, 100_000_000.0 * (1.05 ** q_idx)))
        base_gp_q.append((qs, qe, qf, 45_000_000.0 * (1.06 ** q_idx)))

    filings_by_sid: dict[str, list[SecFilingRecord]] = {sid: [] for sid in sids}
    ev_8k_by_sid: dict[str, list[tuple[datetime, str]]] = {sid: [] for sid in sids}
    facts_by_cik: dict[str, dict[str, Any]] = {}

    # Add a pre-cutoff dilutive filing & 8-K for issuer 5.
    pre_dt = datetime(2019, 7, 1, 18, 0, tzinfo=UTC)
    filings_by_sid[sids[5]].append(
        SecFilingRecord(sec_form="S-3", available_at_utc=pre_dt, accession_number="0001-19-0001")
    )
    ev_8k_by_sid[sids[5]].append((pre_dt, "2.02"))

    for i, cik in enumerate(ciks):
        extra_future: tuple[date, date, float] | None = None
        eps_list = list(base_eps_q)
        if poison_after_row is not None:
            poison_day = days[poison_after_row + 2]
            extra_future = (poison_day, poison_day - timedelta(days=5), 999_999_999_999.0)
            eps_list.append((poison_day - timedelta(days=95), poison_day - timedelta(days=5), poison_day, 9999.0))
        facts_by_cik[cik] = _make_company_facts(
            shares=shares_by_idx[i],
            eps_quarters=eps_list,
            rev_quarters=base_rev_q,
            gp_quarters=base_gp_q,
            share_filed=date(2019, 2, 15),
            share_end=date(2018, 12, 31),
            extra_future_share=extra_future,
        )

    if poison_after_row is not None:
        # Poison ALL bars, unadjusted closes, filings, and 8-K events strictly after poison_after_row.
        close[poison_after_row + 1 :, :] *= 9.75
        open_[poison_after_row + 1 :, :] *= 9.75
        high[poison_after_row + 1 :, :] *= 9.75
        low[poison_after_row + 1 :, :] *= 9.75
        volume[poison_after_row + 1 :, :] *= 50.0
        unadj[poison_after_row + 1 :, :] *= 9.75
        future_dt = datetime.combine(days[poison_after_row + 2], datetime.min.time(), tzinfo=UTC) + timedelta(hours=18)
        for sid in sids:
            filings_by_sid[sid].append(
                SecFilingRecord(sec_form="NT 10-K", available_at_utc=future_dt, accession_number=f"poison-{sid}")
            )
            ev_8k_by_sid[sid].append((future_dt, "4.02,2.02"))

    panel = ResearchPanel(
        sessions=sessions,
        security_ids=sids,
        open=open_.astype(np.float32),
        high=high.astype(np.float32),
        low=low.astype(np.float32),
        close=close.astype(np.float32),
        volume=volume.astype(np.float32),
        eligible=eligible,
        sector=np.zeros((n_sess, n_sec), dtype=np.int16),
        sector_names=("Placeholder",),
        spy_open=spy_open,
        spy_close=spy_close,
        qqq_open=qqq_open,
        qqq_close=qqq_close,
        development_end=days[-1],
    )
    decision_start = days[260]
    return panel, unadj, sp500_mask, submissions_meta, filings_by_sid, ev_8k_by_sid, facts_by_cik, decision_start


def test_future_poison_causality_features_and_purged_cv() -> None:
    """Poisoning bars, filings, 8-Ks, and company_facts after T leaves all features <= T bit-identical."""
    # Cutoff row T = 300 (decision_start = row 260, horizon = 10 -> sampled rows include 260, 270, 280, 290, 300).
    poison_row = 300
    clean_args = _build_synthetic_panel_inputs(poison_after_row=None)
    poison_args = _build_synthetic_panel_inputs(poison_after_row=poison_row)

    panel_c, unadj_c, sp_c, meta_c, fil_c, ev8k_c, facts_c, dec_start = clean_args
    panel_p, unadj_p, sp_p, meta_p, fil_p, ev8k_p, facts_p, _ = poison_args
    cutoff_iso = str(np.datetime_as_string(panel_c.sessions[poison_row], unit="D"))

    ds_clean, audit_clean = build_cross_sectional_dataset_from_panel(
        panel_c,
        unadjusted_close=unadj_c,
        sp500_member_mask=sp_c,
        submissions_meta=meta_c,
        sec_filings_by_sid=fil_c,
        sec_8k_events_by_sid=ev8k_c,
        company_facts_loader=lambda cik: facts_c.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
    )
    ds_poison, _ = build_cross_sectional_dataset_from_panel(
        panel_p,
        unadjusted_close=unadj_p,
        sp500_member_mask=sp_p,
        submissions_meta=meta_p,
        sec_filings_by_sid=fil_p,
        sec_8k_events_by_sid=ev8k_p,
        company_facts_loader=lambda cik: facts_p.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
    )

    # Verify WP-A1 / WP-A2 / WP-B3 hygiene invariants on clean dataset.
    assert "cik:0000100009" not in set(ds_clean.security_ids)  # ETF excluded
    assert "cik:0000100010" not in set(ds_clean.security_ids)  # <$2B excluded
    assert audit_clean["midcap_2b_filter_summary"]["exclusion_reason_counts"]["excluded_etf_or_commodity_trust"] > 0
    assert audit_clean["midcap_2b_filter_summary"]["exclusion_reason_counts"]["below_min_market_cap_usd"] > 0

    # Missing SIC stays "Unknown" (never silently coerced to "Industrials").
    mystery_rows = [i for i, sid in enumerate(ds_clean.security_ids) if sid == "cik:0000100011"]
    assert len(mystery_rows) > 0
    assert all(ds_clean.sectors[i] == UNKNOWN_SECTOR for i in mystery_rows)

    # SIC 2834 issuer is tagged binary_biotech=True.
    bio_rows = [i for i, sid in enumerate(ds_clean.security_ids) if sid == "cik:0000100008"]
    assert len(bio_rows) > 0
    assert all(bool(ds_clean.binary_biotech[i]) for i in bio_rows)

    # Strict bit-for-bit equality for all rows with decision_date <= cutoff_iso.
    c_mask = np.asarray([d <= cutoff_iso for d in ds_clean.decision_dates], dtype=bool)
    p_mask = np.asarray([d <= cutoff_iso for d in ds_poison.decision_dates], dtype=bool)
    assert int(c_mask.sum()) > 0
    assert [ds_clean.decision_dates[i] for i in np.flatnonzero(c_mask)] == [
        ds_poison.decision_dates[i] for i in np.flatnonzero(p_mask)
    ]
    assert [ds_clean.security_ids[i] for i in np.flatnonzero(c_mask)] == [
        ds_poison.security_ids[i] for i in np.flatnonzero(p_mask)
    ]
    assert [ds_clean.cohorts[i] for i in np.flatnonzero(c_mask)] == [
        ds_poison.cohorts[i] for i in np.flatnonzero(p_mask)
    ]
    assert [ds_clean.sectors[i] for i in np.flatnonzero(c_mask)] == [
        ds_poison.sectors[i] for i in np.flatnonzero(p_mask)
    ]
    assert np.array_equal(ds_clean.base_features[c_mask], ds_poison.base_features[p_mask], equal_nan=True)
    assert np.array_equal(ds_clean.sec_features[c_mask], ds_poison.sec_features[p_mask], equal_nan=True)
    assert np.array_equal(ds_clean.log_market_cap[c_mask], ds_poison.log_market_cap[p_mask], equal_nan=True)
    assert np.array_equal(ds_clean.equal_rank_24[c_mask], ds_poison.equal_rank_24[p_mask], equal_nan=True)
    assert np.array_equal(ds_clean.binary_biotech[c_mask], ds_poison.binary_biotech[p_mask])
    assert np.array_equal(ds_clean.midcap_5b_eligible[c_mask], ds_poison.midcap_5b_eligible[p_mask])

    # Purged CV label-poison causality: poisoning forward returns inside the final validation fold
    # must leave that fold's OOS model predictions bit-identical.
    out_clean = run_cross_sectional_ablation(
        ds_clean,
        n_splits=3,
        embargo_sessions=10,
        min_stocks_per_date=3,
        top_k=3,
        hgbr_min_samples_leaf=5,
    )
    last_fold_id = int(out_clean["ridge_sec_content"].fold_time_block.max())
    last_fold_mask = out_clean["ridge_sec_content"].fold_time_block == last_fold_id
    poisoned_fwd = ds_clean.forward_returns.copy()
    poisoned_fwd[last_fold_mask] = 123.456
    ds_label_poison = CrossSectionalDataset(
        horizon_sessions=ds_clean.horizon_sessions,
        decision_dates=ds_clean.decision_dates,
        entry_dates=ds_clean.entry_dates,
        exit_dates=ds_clean.exit_dates,
        security_ids=ds_clean.security_ids,
        tickers=ds_clean.tickers,
        cohorts=ds_clean.cohorts,
        sectors=ds_clean.sectors,
        binary_biotech=ds_clean.binary_biotech,
        midcap_5b_eligible=ds_clean.midcap_5b_eligible,
        base_features=ds_clean.base_features,
        sec_features=ds_clean.sec_features,
        log_market_cap=ds_clean.log_market_cap,
        equal_rank_24=ds_clean.equal_rank_24,
        forward_returns=poisoned_fwd,
        spy_returns=ds_clean.spy_returns,
        entry_unadjusted_prices=ds_clean.entry_unadjusted_prices,
        base_feature_names=ds_clean.base_feature_names,
        sec_feature_names=ds_clean.sec_feature_names,
        sessions_calendar=ds_clean.sessions_calendar,
    )
    out_poison = run_cross_sectional_ablation(
        ds_label_poison,
        n_splits=3,
        embargo_sessions=10,
        min_stocks_per_date=3,
        top_k=3,
        hgbr_min_samples_leaf=5,
    )
    for model_key in (
        "equal_rank_24",
        "ridge_base",
        "ridge_sec_content",
        "hgbr_pooled_sec_content",
        "sp500_continuous_momentum_two_signal",
    ):
        np.testing.assert_array_equal(
            out_clean[model_key].oos_time_block_scores[last_fold_mask],
            out_poison[model_key].oos_time_block_scores[last_fold_mask],
        )


def _make_synthetic_signal_dataset() -> tuple[CrossSectionalDataset, tuple[str, ...], np.ndarray, tuple[str, ...], np.ndarray]:
    """Synthetic 4-year dataset with clean signal across sp500 and midcap_liquid + NaN preservation."""
    rng = np.random.default_rng(7)
    n_days = 1040  # ~4 calendar years (2020-2023)
    days = _business_dates(date(2020, 1, 2), n_days)
    sessions = tuple(d.isoformat() for d in days)

    n_sp = 10
    n_mc = 10
    n_sec = n_sp + n_mc
    sids = tuple(f"cik:{200000 + i:010d}" for i in range(n_sec))
    tickers = tuple(f"T{i:02d}" for i in range(n_sec))
    cohorts_by_col = tuple("sp500" if i < n_sp else "midcap_liquid" for i in range(n_sec))
    biotech_by_col = np.asarray([i == (n_sp + n_mc - 1) for i in range(n_sec)], dtype=bool)
    m5b_by_col = np.asarray([n_sp <= i < n_sp + 6 for i in range(n_sec)], dtype=bool)

    horizon = 21
    sample_rows = list(range(0, n_days - horizon, horizon))

    # Build daily close prices so stocks with positive latent alpha drift upward over each 21d window.
    spy_close = np.empty(n_days, dtype=np.float64)
    spy_close[0] = 300.0
    for t in range(1, n_days):
        spy_close[t] = spy_close[t - 1] * (1.0 + 0.00025 + float(rng.normal(0.0, 0.004)))

    close_prices = np.empty((n_days, n_sec), dtype=np.float64)
    close_prices[0, :] = 50.0

    signal_by_window: dict[int, np.ndarray] = {}
    for w_start in sample_rows:
        sig = rng.normal(0.0, 1.0, size=n_sec)
        signal_by_window[w_start] = sig
        for step in range(1, horizon + 1):
            t = w_start + step
            if t >= n_days:
                break
            daily_alpha = 0.0020 * sig + rng.normal(0.0002, 0.004, size=n_sec)
            close_prices[t, :] = close_prices[t - 1, :] * (1.0 + daily_alpha)
    # Fill any trailing sessions after last window.
    last_filled = min(n_days - 1, sample_rows[-1] + horizon)
    for t in range(last_filled + 1, n_days):
        close_prices[t, :] = close_prices[t - 1, :] * 1.0002

    n_base = len(BASE_CROSS_SECTIONAL_FEATURE_NAMES)
    n_sec_f = len(SEC_CROSS_SECTIONAL_FEATURE_NAMES)

    dec_d: list[str] = []
    ent_d: list[str] = []
    ext_d: list[str] = []
    sid_list: list[str] = []
    tk_list: list[str] = []
    coh_list: list[str] = []
    sec_list: list[str] = []
    bio_list: list[bool] = []
    m5b_list: list[bool] = []
    base_rows: list[np.ndarray] = []
    sec_rows: list[np.ndarray] = []
    lmc_list: list[float] = []
    eq24_list: list[float] = []
    fwd_list: list[float] = []
    spy_list: list[float] = []
    unadj_list: list[float] = []

    for w_start in sample_rows:
        sig = signal_by_window[w_start]
        w_end = w_start + horizon
        spy_ret = float(spy_close[w_end] / spy_close[w_start] - 1.0)
        for col_i in range(n_sec):
            bf = rng.normal(0.0, 0.2, size=n_base)
            bf[0] = sig[col_i] * 0.5 + float(rng.normal(0.0, 0.05))
            bf[-1] = sig[col_i] * 0.4 + float(rng.normal(0.0, 0.05))
            sf = rng.normal(0.0, 0.2, size=n_sec_f)
            sf[4] = sig[col_i] * 0.6 + float(rng.normal(0.0, 0.05))
            if col_i % 4 == 0:
                sf[5] = np.nan  # Explicit NaN preservation check

            dec_d.append(sessions[w_start])
            ent_d.append(sessions[w_start])
            ext_d.append(sessions[w_end])
            sid_list.append(sids[col_i])
            tk_list.append(tickers[col_i])
            coh_list.append(cohorts_by_col[col_i])
            sec_list.append("Information Technology" if col_i % 2 == 0 else "Health Care")
            bio_list.append(bool(biotech_by_col[col_i]))
            m5b_list.append(bool(m5b_by_col[col_i]))
            base_rows.append(bf)
            sec_rows.append(sf)
            lmc_list.append(np.nan if col_i == 3 else (24.0 if col_i < n_sp else 22.0))
            eq24_list.append(float(sig[col_i] * 0.15 + rng.normal(0.0, 0.25)))
            fwd_list.append(float(close_prices[w_end, col_i] / close_prices[w_start, col_i] - 1.0))
            spy_list.append(spy_ret)
            unadj_list.append(float(close_prices[w_start, col_i]))

    ds = CrossSectionalDataset(
        horizon_sessions=horizon,
        decision_dates=tuple(dec_d),
        entry_dates=tuple(ent_d),
        exit_dates=tuple(ext_d),
        security_ids=tuple(sid_list),
        tickers=tuple(tk_list),
        cohorts=tuple(coh_list),
        sectors=tuple(sec_list),
        binary_biotech=np.asarray(bio_list, dtype=bool),
        midcap_5b_eligible=np.asarray(m5b_list, dtype=bool),
        base_features=np.vstack(base_rows),
        sec_features=np.vstack(sec_rows),
        log_market_cap=np.asarray(lmc_list, dtype=np.float64),
        equal_rank_24=np.asarray(eq24_list, dtype=np.float64),
        forward_returns=np.asarray(fwd_list, dtype=np.float64),
        spy_returns=np.asarray(spy_list, dtype=np.float64),
        entry_unadjusted_prices=np.asarray(unadj_list, dtype=np.float64),
        base_feature_names=BASE_CROSS_SECTIONAL_FEATURE_NAMES,
        sec_feature_names=SEC_CROSS_SECTIONAL_FEATURE_NAMES,
        sessions_calendar=sessions,
    )
    return ds, sessions, spy_close, sids, close_prices


def test_pooled_training_per_cohort_scoring_and_acceptance_gates() -> None:
    """Pooled sp500+midcap_liquid training scores each cohort separately and evaluates gates fail-closed."""
    ds, sessions, spy_close, sids, close_prices = _make_synthetic_signal_dataset()

    out1 = run_cross_sectional_ablation(
        ds,
        n_splits=5,
        embargo_sessions=21,
        min_stocks_per_date=4,
        top_k=3,
        newey_west_lag=2,
        hgbr_min_samples_leaf=5,
        random_state=42,
    )
    out2 = run_cross_sectional_ablation(
        ds,
        n_splits=5,
        embargo_sessions=21,
        min_stocks_per_date=4,
        top_k=3,
        newey_west_lag=2,
        hgbr_min_samples_leaf=5,
        random_state=42,
    )

    assert set(out1.keys()) == {
        "equal_rank_24",
        "ridge_base",
        "ridge_sec_content",
        "hgbr_pooled_sec_content",
        "stage1_beta_neutral",
        "stage2_bn_sec_ridge",
        "stage2_bn_sec_hgbr",
        "sp500_continuous_momentum_two_signal",
    }
    # Exact determinism across repeated runs.
    np.testing.assert_array_equal(
        out1["hgbr_pooled_sec_content"].oos_time_block_scores,
        out2["hgbr_pooled_sec_content"].oos_time_block_scores,
    )

    hgbr = out1["hgbr_pooled_sec_content"]
    assert "sp500" in hgbr.time_block_report.cohorts
    assert "midcap_liquid" in hgbr.time_block_report.cohorts
    assert hgbr.midcap_5b_time_block_slice is not None
    assert hgbr.midcap_5b_unseen_issuer_slice is not None

    mid_tb = hgbr.time_block_report.get_slice("midcap_liquid")
    mid_iss = hgbr.unseen_issuer_report.get_slice("midcap_liquid")
    assert mid_tb.rank_ic.mean is not None and mid_tb.rank_ic.mean > 0.30
    assert mid_iss.rank_ic.mean is not None and mid_iss.rank_ic.mean > 0.30

    # Funded Core 70% SPY + 30% Midcap Sleeve (max_binary_biotech_weight=0.0).
    mid_cands = [
        ScheduledPosition(
            entry_date=ds.entry_dates[i],
            exit_date=ds.exit_dates[i],
            security_id=ds.security_ids[i],
            ticker=ds.tickers[i],
            cohort="midcap_liquid",
            score=float(hgbr.oos_time_block_scores[i]),
            binary_biotech=bool(ds.binary_biotech[i]),
            entry_unadjusted_price_usd=float(ds.entry_unadjusted_prices[i]),
        )
        for i in range(ds.n_rows)
        if ds.cohorts[i] == "midcap_liquid" and np.isfinite(hgbr.oos_time_block_scores[i])
    ]
    audit = run_audited_portfolio_simulation(
        label="core_70_spy_30_midcap_liquid",
        description="Core 70% SPY plus 30% mid-cap liquid sleeve.",
        sessions=sessions,
        spy_close=spy_close,
        security_ids=sids,
        close_prices=close_prices,
        candidates=mid_cands,
        config=SleeveConfig(
            initial_capital_usd=10_000.0,
            idle_mode="spy",
            core_spy_weight=0.70,
            max_names=5,
            max_single_name_weight=0.08,
            max_binary_biotech_weight=0.0,
            overlapping_tranches=1,
        ),
        cost_model=CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, spy_cost_bps=2.0),
        run_2x_cost_stress=True,
    )
    assert audit.portfolio_complete is True
    assert audit.sensitivity is not None
    # Binary biotech issuer (last security) must never be traded when max_binary_biotech_weight=0.0.
    assert sids[-1] not in audit.sensitivity.base.issuer_pnl_usd

    gates = evaluate_cohort_acceptance_gates(
        cohort="midcap_liquid",
        time_block_slice=mid_tb,
        unseen_issuer_slice=mid_iss,
        portfolio_audit=audit,
    )
    assert gates["passed"] is True
    assert gates["actionable"] is False

    # Fail-closed unresolved exit audit: blank out an active exit price without documentary settlement.
    broken_close = close_prices.copy()
    first_winner = audit.sensitivity.top_1_excluded_ids[0]
    win_col = sids.index(first_winner)
    broken_close[21:, win_col] = np.nan
    broken_audit = run_audited_portfolio_simulation(
        label="broken_unresolved",
        description="Unresolved exit test.",
        sessions=sessions,
        spy_close=spy_close,
        security_ids=sids,
        close_prices=broken_close,
        candidates=mid_cands,
        config=SleeveConfig(
            initial_capital_usd=10_000.0,
            idle_mode="spy",
            core_spy_weight=0.70,
            max_names=5,
            max_single_name_weight=0.08,
            max_binary_biotech_weight=0.0,
            overlapping_tranches=1,
        ),
        cost_model=CostModel(),
        run_2x_cost_stress=False,
    )
    assert broken_audit.portfolio_complete is False
    assert len(broken_audit.unresolved_exits) >= 1
    assert broken_audit.sensitivity is None
    assert broken_audit.diagnostic_ex_unresolved is not None
    failed_gates = evaluate_cohort_acceptance_gates(
        cohort="midcap_liquid",
        time_block_slice=mid_tb,
        unseen_issuer_slice=mid_iss,
        portfolio_audit=broken_audit,
    )
    assert failed_gates["passed"] is False
    assert failed_gates["actionable"] is False

    # Also exercise run_earnings_ablation with pooled sp500 + midcap_liquid + post-May-2024 extension.
    rng_e = np.random.default_rng(99)
    e_days = _business_dates(date(2020, 1, 2), 260)
    e_isos = tuple(d.isoformat() for d in e_days)
    e_rows = 120
    e_sids = tuple(f"cik:{300000 + (i % 12):010d}" for i in range(e_rows))
    e_cohorts = tuple("sp500" if (i % 2 == 0) else "midcap_liquid" for i in range(e_rows))
    e_ent_idx = [10 + (i // 4) * 6 for i in range(e_rows)]
    e_ent = tuple(e_isos[r] for r in e_ent_idx)
    e_ext = tuple(e_isos[r + 10] for r in e_ent_idx)
    e_sig = rng_e.normal(0.0, 1.0, size=e_rows)
    e_gap = rng_e.normal(0.0, 0.03, size=(e_rows, len(EARNINGS_BASE_FEATURE_NAMES)))
    e_gap[:, 0] = e_sig * 0.05
    e_d1 = rng_e.normal(0.0, 0.2, size=(e_rows, len(EARNINGS_DAY1_SEC_FEATURE_NAMES)))
    e_d1[:, 2] = e_sig * 0.04
    e_ds = EarningsDataset(
        horizon_sessions=10,
        episode_ids=tuple(f"ep:{i}" for i in range(e_rows)),
        decision_dates=e_ent,
        entry_dates=e_ent,
        exit_dates=e_ext,
        security_ids=e_sids,
        tickers=tuple(f"E{i % 12:02d}" for i in range(e_rows)),
        cohorts=e_cohorts,
        sectors=tuple("Industrials" for _ in range(e_rows)),
        binary_biotech=np.zeros(e_rows, dtype=bool),
        gap_features=e_gap,
        day1_sec_features=e_d1,
        log_market_cap=np.full(e_rows, 23.0, dtype=np.float64),
        forward_returns=0.02 * e_sig + rng_e.normal(0.005, 0.01, size=e_rows),
        spy_returns=np.full(e_rows, 0.005, dtype=np.float64),
        entry_unadjusted_prices=np.full(e_rows, 50.0, dtype=np.float64),
        gap_feature_names=EARNINGS_BASE_FEATURE_NAMES,
        day1_sec_feature_names=EARNINGS_DAY1_SEC_FEATURE_NAMES,
        sessions_calendar=e_isos,
        era_labels=tuple("development_pre_2024_05_28" for _ in range(e_rows)),
    )
    earn_outs, earn_ext = run_earnings_ablation(e_ds, n_splits=5, embargo_sessions=10, min_stocks_per_date=2, top_k=2)
    assert set(earn_outs.keys()) == {
        "sp500_gap_ridge",
        "sp500_gap_plus_day1_sec",
        "pooled_sp500_midcap_earnings",
        "sp500_day1_sue_quality_gated",
    }
    assert earn_ext["included"] is False


def _make_dummy_cohort_payload(cohort: str) -> CohortBundlePayload:
    fnames = ("px_mom_12_1", "quality_slow", "log_market_cap", "cohort_is_sp500", "cohort_is_midcap_liquid", "cohort_is_catalyst_earnings")
    contract_sha = compute_feature_contract_sha256(fnames, cohort_vocabulary=THREE_COHORT_NAMES)
    oos = pd.DataFrame(
        {
            "decision_date": ["2021-01-04", "2021-02-03"],
            "entry_date": ["2021-01-04", "2021-02-03"],
            "exit_date": ["2021-02-03", "2021-03-05"],
            "security_id": ["cik:0000100001", "cik:0000100002"],
            "ticker": ["AAA", "BBB"],
            "cohort": [cohort, cohort],
            "sector": ["Information Technology", UNKNOWN_SECTOR],
            "binary_biotech": [False, False],
            "score": [0.25, -0.10],
            "forward_return": [0.04, -0.02],
            "spy_return": [0.01, 0.01],
            "fold_time_block": [0, 1],
            "fold_unseen_issuer": [0, 1],
            "model_name": ["hgbr_pooled_sec_content", "hgbr_pooled_sec_content"],
            "feature_snapshot_json": [
                json.dumps({"px_mom_12_1": 0.2, "quality_slow": None}),
                json.dumps({"px_mom_12_1": -0.1, "quality_slow": 0.3}),
            ],
        },
        columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS),
    )
    return CohortBundlePayload(
        cohort=cohort,
        model_name="hgbr_pooled_sec_content",
        horizon_sessions=21 if cohort != "catalyst_earnings" else 10,
        estimator=ZeroFitBaselineEstimator(feature_names=fnames, random_state=42),
        feature_names=fnames,
        cohort_vocabulary=THREE_COHORT_NAMES,
        feature_contract_sha256=contract_sha,
        oos_predictions=oos,
        training_window={"first_decision_date": "2019-07-09", "last_development_date": "2024-05-28"},
        source_cutoffs={"development_end": "2024-05-28", "unseal_final_test_period": False},
        acceptance_gates={"cohort": cohort, "passed": False, "actionable": False},
        cv_summary={"scored_dates": 2},
        portfolio_summary={"portfolio_complete": True},
    )


def test_bundle_write_verify_and_tamper_detection(tmp_path: Path) -> None:
    """Writing the three-cohort bundle passes verification; any 1-byte tamper or actionable=True fails closed."""
    bundle_dir = tmp_path / "three_cohort_v1"
    payloads = {name: _make_dummy_cohort_payload(name) for name in THREE_COHORT_NAMES}
    manifest = write_three_cohort_bundle(
        bundle_dir=bundle_dir,
        cohort_payloads=payloads,
        code_commit="deadbeef" * 5,
    )
    assert manifest["schema"] == THREE_COHORT_BUNDLE_SCHEMA
    assert manifest["research_only"] is True
    assert manifest["actionable"] is False

    verified = verify_three_cohort_bundle(bundle_dir)
    assert verified["verified"] is True
    assert verified["actionable"] is False
    assert set(verified["cohorts"].keys()) == set(THREE_COHORT_NAMES)

    # Tamper 1: flip 1 byte in sp500/model.joblib -> ValueError
    model_path = bundle_dir / "sp500" / "model.joblib"
    orig_model_bytes = model_path.read_bytes()
    tampered_model = bytearray(orig_model_bytes)
    tampered_model[-1] ^= 0xFF
    model_path.write_bytes(bytes(tampered_model))
    with pytest.raises(ValueError, match="model.joblib SHA-256 mismatch"):
        verify_three_cohort_bundle(bundle_dir)
    model_path.write_bytes(orig_model_bytes)
    assert verify_three_cohort_bundle(bundle_dir)["verified"] is True

    # Tamper 2: flip 1 byte in midcap_liquid/oos_predictions.parquet -> ValueError
    oos_path = bundle_dir / "midcap_liquid" / "oos_predictions.parquet"
    orig_oos_bytes = oos_path.read_bytes()
    tampered_oos = bytearray(orig_oos_bytes)
    tampered_oos[0] ^= 0x01
    oos_path.write_bytes(bytes(tampered_oos))
    with pytest.raises(ValueError, match="oos_predictions.parquet SHA-256 mismatch"):
        verify_three_cohort_bundle(bundle_dir)
    oos_path.write_bytes(orig_oos_bytes)

    # Tamper 3: set actionable=True in top-level manifest.json -> ValueError
    top_manifest_path = bundle_dir / "manifest.json"
    orig_top_text = top_manifest_path.read_text(encoding="utf-8")
    top_obj = json.loads(orig_top_text)
    top_obj["actionable"] = True
    top_manifest_path.write_text(json.dumps(top_obj, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="actionable must be False"):
        verify_three_cohort_bundle(bundle_dir)
    top_manifest_path.write_text(orig_top_text, encoding="utf-8")

    # Tamper 4: set actionable=True in catalyst_earnings/bundle_manifest.json AND update top SHA -> ValueError
    bm_path = bundle_dir / "catalyst_earnings" / "bundle_manifest.json"
    orig_bm_text = bm_path.read_text(encoding="utf-8")
    bm_obj = json.loads(orig_bm_text)
    bm_obj["actionable"] = True
    bm_path.write_text(json.dumps(bm_obj, indent=2), encoding="utf-8")
    import hashlib
    new_bm_sha = hashlib.sha256(bm_path.read_bytes()).hexdigest()
    top_obj2 = json.loads(orig_top_text)
    top_obj2["cohorts"]["catalyst_earnings"]["bundle_manifest_sha256"] = new_bm_sha
    top_manifest_path.write_text(json.dumps(top_obj2, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="actionable must be False"):
        verify_three_cohort_bundle(bundle_dir)


def test_plain_english_summary_renderer_concrete_language() -> None:
    """Summary introduces SPY, defines daily-close max drawdown, states portfolio actions, and avoids vague jargon."""
    ds, sessions, spy_close, sids, close_prices = _make_synthetic_signal_dataset()
    cands = [
        ScheduledPosition(
            entry_date=ds.entry_dates[i],
            exit_date=ds.exit_dates[i],
            security_id=ds.security_ids[i],
            ticker=ds.tickers[i],
            cohort="midcap_liquid",
            score=float(ds.equal_rank_24[i]),
            binary_biotech=bool(ds.binary_biotech[i]),
            entry_unadjusted_price_usd=float(ds.entry_unadjusted_prices[i]),
        )
        for i in range(ds.n_rows)
        if ds.cohorts[i] == "midcap_liquid" and np.isfinite(ds.equal_rank_24[i])
    ]
    p_cash = run_audited_portfolio_simulation(
        label="earnings_idle_cash",
        description="Bought up to 5 overnight earnings stocks and sold at market close 10 trading sessions later.",
        sessions=sessions,
        spy_close=spy_close,
        security_ids=sids,
        close_prices=close_prices,
        candidates=cands,
        config=SleeveConfig(idle_mode="cash", core_spy_weight=0.0, max_names=5, max_single_name_weight=0.05),
        cost_model=CostModel(),
        run_2x_cost_stress=True,
    )
    p_spy = run_audited_portfolio_simulation(
        label="core_70_spy_30_midcap",
        description="Held 70% core SPY and 30% mid-cap liquid sleeve, selling holdings 21 trading sessions later.",
        sessions=sessions,
        spy_close=spy_close,
        security_ids=sids,
        close_prices=close_prices,
        candidates=cands,
        config=SleeveConfig(idle_mode="spy", core_spy_weight=0.70, max_names=15, max_single_name_weight=0.05),
        cost_model=CostModel(),
        run_2x_cost_stress=True,
    )

    sample_report: dict[str, Any] = {
        "window": {"decision_start": "2019-07-09", "development_end": "2024-05-28"},
        "cross_sectional_audit": {
            "sampled_decision_dates_count": 58,
            "first_sampled_decision_date": "2019-07-09",
            "last_sampled_decision_date": "2024-04-29",
            "sp500_eligible_issuer_sessions": 28000,
            "total_pooled_issuer_sessions": 42000,
            "binary_biotech_flagged_issuer_sessions": 950,
            "unknown_sector_issuer_sessions": 120,
            "midcap_2b_filter_summary": {
                "total_evaluated": 30000,
                "eligible_count": 14000,
                "eligible_share": 14000 / 30000,
                "exclusion_reason_counts": {"below_min_market_cap_usd": 12000, "excluded_etf_or_commodity_trust": 4000},
            },
            "midcap_5b_filter_summary": {
                "total_evaluated": 30000,
                "eligible_count": 8500,
                "eligible_share": 8500 / 30000,
                "exclusion_reason_counts": {},
            },
        },
        "earnings_audit": {
            "sp500_historical_episodes_total_rows": 3545,
            "sp500_historical_episodes_eligible_pre_2024_05_28": 3230,
            "midcap_8k_202_candidates_in_window": 4000,
            "midcap_8k_202_strict_overnight": 3100,
            "midcap_8k_202_eligible_2b": 1200,
            "development_pooled_earnings_episodes": 4430,
            "post_may_2024_extension_episodes": 2723,
        },
        "acceptance_gates": {
            cohort: {
                "passed": False,
                "time_block_cv": {"gates": {"rank_lift_nw_t": {"observed": 1.4}, "positive_year_share": {"observed": 0.60}}},
                "unseen_issuer_cv": {"gates": {"rank_lift_nw_t": {"observed": 1.2}, "positive_year_share": {"observed": 0.55}}},
                "funded_portfolio": {"base_excess_vs_spy": 0.02, "ex_top_1_excess_vs_spy": 0.01},
            }
            for cohort in THREE_COHORT_NAMES
        },
        "portfolios": {
            "earnings_idle_cash": portfolio_audit_to_dict(p_cash),
            "core_70_spy_30_midcap": portfolio_audit_to_dict(p_spy),
        },
    }

    summary = render_plain_english_summary(sample_report)
    assert "exchange-traded fund that tracks the S&P 500 index" in summary
    assert "largest percentage drop from a previous portfolio high to a subsequent low" in summary
    assert "kept unused money in cash" in summary
    assert "invested unused money in SPY" in summary
    assert "actionable = false" in summary
    assert "out of `30000` evaluated non-S&P-500 issuer-sessions" in summary

    # Reject vague unexplained jargon per AGENTS.md §1.
    for banned in ("correctness", "readiness", "integrity", "validation", "blocked"):
        assert re.search(rf"\b{banned}\b", summary, flags=re.IGNORECASE) is None, (
            f"Summary unexpectedly contained vague jargon word {banned!r}"
        )


def test_stage2_factor_neutral_future_poison_and_bundle_verification(tmp_path: Path) -> None:
    """Factor-neutral Stage-1+2 models are future-poison invariant and round-trip cleanly through joblib/bundle verification."""
    poison_row = 300
    panel_c, unadj_c, sp_c, meta_c, fil_c, ev8k_c, facts_c, dec_start = _build_synthetic_panel_inputs(
        poison_after_row=None,
    )
    panel_p, unadj_p, sp_p, meta_p, fil_p, ev8k_p, facts_p, _ = _build_synthetic_panel_inputs(
        poison_after_row=poison_row,
    )
    cutoff_iso = str(np.datetime_as_string(panel_c.sessions[poison_row], unit="D"))

    ds_clean, _ = build_cross_sectional_dataset_from_panel(
        panel_c,
        unadjusted_close=unadj_c,
        sp500_member_mask=sp_c,
        submissions_meta=meta_c,
        sec_filings_by_sid=fil_c,
        sec_8k_events_by_sid=ev8k_c,
        company_facts_loader=lambda cik: facts_c.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
    )
    ds_poison, _ = build_cross_sectional_dataset_from_panel(
        panel_p,
        unadjusted_close=unadj_p,
        sp500_member_mask=sp_p,
        submissions_meta=meta_p,
        sec_filings_by_sid=fil_p,
        sec_8k_events_by_sid=ev8k_p,
        company_facts_loader=lambda cik: facts_p.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
    )

    assert ds_clean.stage1_beta_neutral is not None
    assert ds_clean.beta_252d is not None
    assert ds_clean.idio_vol_60d is not None
    assert ds_poison.stage1_beta_neutral is not None
    assert ds_poison.beta_252d is not None
    assert ds_poison.idio_vol_60d is not None

    c_mask = np.asarray([d <= cutoff_iso for d in ds_clean.decision_dates], dtype=bool)
    p_mask = np.asarray([d <= cutoff_iso for d in ds_poison.decision_dates], dtype=bool)
    assert np.any(np.isfinite(ds_clean.stage1_beta_neutral[c_mask]))
    assert np.array_equal(ds_clean.stage1_beta_neutral[c_mask], ds_poison.stage1_beta_neutral[p_mask], equal_nan=True)
    assert np.array_equal(ds_clean.beta_252d[c_mask], ds_poison.beta_252d[p_mask], equal_nan=True)
    assert np.array_equal(ds_clean.idio_vol_60d[c_mask], ds_poison.idio_vol_60d[p_mask], equal_nan=True)

    # Purged CV label-poison causality across all 3 new factor-neutral models.
    out_clean = run_cross_sectional_ablation(
        ds_clean,
        n_splits=3,
        embargo_sessions=10,
        min_stocks_per_date=3,
        top_k=3,
        hgbr_min_samples_leaf=5,
    )
    last_fold_id = int(out_clean["stage2_bn_sec_ridge"].fold_time_block.max())
    last_fold_mask = out_clean["stage2_bn_sec_ridge"].fold_time_block == last_fold_id
    poisoned_fwd = ds_clean.forward_returns.copy()
    poisoned_fwd[last_fold_mask] = 987.654
    ds_label_poison = CrossSectionalDataset(
        horizon_sessions=ds_clean.horizon_sessions,
        decision_dates=ds_clean.decision_dates,
        entry_dates=ds_clean.entry_dates,
        exit_dates=ds_clean.exit_dates,
        security_ids=ds_clean.security_ids,
        tickers=ds_clean.tickers,
        cohorts=ds_clean.cohorts,
        sectors=ds_clean.sectors,
        binary_biotech=ds_clean.binary_biotech,
        midcap_5b_eligible=ds_clean.midcap_5b_eligible,
        base_features=ds_clean.base_features,
        sec_features=ds_clean.sec_features,
        log_market_cap=ds_clean.log_market_cap,
        equal_rank_24=ds_clean.equal_rank_24,
        forward_returns=poisoned_fwd,
        spy_returns=ds_clean.spy_returns,
        entry_unadjusted_prices=ds_clean.entry_unadjusted_prices,
        base_feature_names=ds_clean.base_feature_names,
        sec_feature_names=ds_clean.sec_feature_names,
        sessions_calendar=ds_clean.sessions_calendar,
        stage1_beta_neutral=ds_clean.stage1_beta_neutral,
        beta_252d=ds_clean.beta_252d,
        idio_vol_60d=ds_clean.idio_vol_60d,
    )
    out_poison = run_cross_sectional_ablation(
        ds_label_poison,
        n_splits=3,
        embargo_sessions=10,
        min_stocks_per_date=3,
        top_k=3,
        hgbr_min_samples_leaf=5,
    )
    for model_key in ("stage1_beta_neutral", "stage2_bn_sec_ridge", "stage2_bn_sec_hgbr"):
        np.testing.assert_array_equal(
            out_clean[model_key].oos_time_block_scores[last_fold_mask],
            out_poison[model_key].oos_time_block_scores[last_fold_mask],
        )

    # Verify Stage2ResidualEstimator pickling + three-cohort bundle verification round-trip.
    s2_ridge = out_clean["stage2_bn_sec_ridge"]
    s2_hgbr = out_clean["stage2_bn_sec_hgbr"]
    assert isinstance(s2_ridge.fitted_estimator, Stage2ResidualEstimator)
    assert isinstance(s2_hgbr.fitted_estimator, Stage2ResidualEstimator)
    assert s2_ridge.feature_matrix is not None
    assert s2_hgbr.feature_matrix is not None

    pred_ridge_before = s2_ridge.fitted_estimator.predict(s2_ridge.feature_matrix)
    pred_hgbr_before = s2_hgbr.fitted_estimator.predict(s2_hgbr.feature_matrix)

    base_oos = pd.DataFrame(
        {
            "decision_date": list(ds_clean.decision_dates[:2]),
            "entry_date": list(ds_clean.entry_dates[:2]),
            "exit_date": list(ds_clean.exit_dates[:2]),
            "security_id": list(ds_clean.security_ids[:2]),
            "ticker": list(ds_clean.tickers[:2]),
            "cohort": ["sp500", "sp500"],
            "sector": list(ds_clean.sectors[:2]),
            "binary_biotech": [False, False],
            "score": [0.1, -0.1],
            "forward_return": [0.02, -0.01],
            "spy_return": [0.005, 0.005],
            "fold_time_block": [0, 1],
            "fold_unseen_issuer": [0, 1],
            "model_name": ["stage2_bn_sec_ridge", "stage2_bn_sec_ridge"],
            "feature_snapshot_json": ["{}", "{}"],
        },
        columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS),
    )

    payloads = {
        "sp500": CohortBundlePayload(
            cohort="sp500",
            model_name=s2_ridge.model_name,
            horizon_sessions=10,
            estimator=s2_ridge.fitted_estimator,
            feature_names=s2_ridge.feature_names,
            cohort_vocabulary=s2_ridge.cohort_vocabulary,
            feature_contract_sha256=s2_ridge.feature_contract_sha256,
            oos_predictions=base_oos,
            training_window={"first_decision_date": ds_clean.decision_dates[0], "last_development_date": ds_clean.decision_dates[-1]},
            source_cutoffs={"development_end": ds_clean.decision_dates[-1], "unseal_final_test_period": False},
            acceptance_gates={"cohort": "sp500", "passed": False, "actionable": False},
            cv_summary={"scored_dates": 2},
            portfolio_summary={"portfolio_complete": True},
        ),
        "midcap_liquid": CohortBundlePayload(
            cohort="midcap_liquid",
            model_name=s2_hgbr.model_name,
            horizon_sessions=10,
            estimator=s2_hgbr.fitted_estimator,
            feature_names=s2_hgbr.feature_names,
            cohort_vocabulary=s2_hgbr.cohort_vocabulary,
            feature_contract_sha256=s2_hgbr.feature_contract_sha256,
            oos_predictions=base_oos.assign(cohort="midcap_liquid", model_name="stage2_bn_sec_hgbr"),
            training_window={"first_decision_date": ds_clean.decision_dates[0], "last_development_date": ds_clean.decision_dates[-1]},
            source_cutoffs={"development_end": ds_clean.decision_dates[-1], "unseal_final_test_period": False},
            acceptance_gates={"cohort": "midcap_liquid", "passed": False, "actionable": False},
            cv_summary={"scored_dates": 2},
            portfolio_summary={"portfolio_complete": True},
        ),
        "catalyst_earnings": _make_dummy_cohort_payload("catalyst_earnings"),
    }
    bundle_dir = tmp_path / "stage2_bundle"
    write_three_cohort_bundle(bundle_dir=bundle_dir, cohort_payloads=payloads, code_commit="1234567890" * 4)
    verified = verify_three_cohort_bundle(bundle_dir)
    assert verified["verified"] is True

    loaded_ridge = joblib.load(bundle_dir / "sp500" / "model.joblib")
    loaded_hgbr = joblib.load(bundle_dir / "midcap_liquid" / "model.joblib")
    assert isinstance(loaded_ridge, Stage2ResidualEstimator)
    assert isinstance(loaded_hgbr, Stage2ResidualEstimator)
    np.testing.assert_array_equal(pred_ridge_before, loaded_ridge.predict(s2_ridge.feature_matrix))
    np.testing.assert_array_equal(pred_hgbr_before, loaded_hgbr.predict(s2_hgbr.feature_matrix))


def test_causal_pinned_buyout_volatility_filter() -> None:
    """Mid-cap stock pinned to a flat buyout price (< 0.006 daily vol) is excluded while normal-vol stocks remain."""
    panel, unadj, sp_mask, meta, filings, ev8k, facts, dec_start = _build_synthetic_panel_inputs()
    # Pin mid-cap issuer #5 (`cik:0000100005`, ~$7.5B) to an all-cash buyout offer price with ~0.0005 daily vol.
    pinned_sid = panel.security_ids[5]
    normal_sid = panel.security_ids[6]
    n_sess = len(panel.sessions)
    flat_close = panel.close.copy()
    flat_unadj = unadj.copy()
    rng_flat = np.random.default_rng(77)
    pinned_series = 50.0 * np.cumprod(1.0 + rng_flat.normal(0.0, 0.0004, size=n_sess))
    flat_close[:, 5] = pinned_series.astype(np.float32)
    flat_unadj[:, 5] = pinned_series

    pinned_panel = ResearchPanel(
        sessions=panel.sessions,
        security_ids=panel.security_ids,
        open=panel.open,
        high=panel.high,
        low=panel.low,
        close=flat_close,
        volume=panel.volume,
        eligible=panel.eligible,
        sector=panel.sector,
        sector_names=panel.sector_names,
        spy_open=panel.spy_open,
        spy_close=panel.spy_close,
        qqq_open=panel.qqq_open,
        qqq_close=panel.qqq_close,
        development_end=panel.development_end,
    )

    ds_filtered, audit_filtered = build_cross_sectional_dataset_from_panel(
        pinned_panel,
        unadjusted_close=flat_unadj,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid=filings,
        sec_8k_events_by_sid=ev8k,
        company_facts_loader=lambda cik: facts.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
        min_realized_vol_20d=0.006,
    )
    assert pinned_sid not in set(ds_filtered.security_ids)
    assert normal_sid in set(ds_filtered.security_ids)
    assert audit_filtered["excluded_pinned_low_vol"] > 0
    assert audit_filtered["midcap_2b_filter_summary"]["exclusion_reason_counts"]["excluded_pinned_low_vol"] == (
        audit_filtered["excluded_pinned_low_vol"]
    )

    # Disabling the vol filter (min_realized_vol_20d=0.0) retains the pinned stock.
    ds_unfiltered, audit_unfiltered = build_cross_sectional_dataset_from_panel(
        pinned_panel,
        unadjusted_close=flat_unadj,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid=filings,
        sec_8k_events_by_sid=ev8k,
        company_facts_loader=lambda cik: facts.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
        min_realized_vol_20d=0.0,
    )
    assert pinned_sid in set(ds_unfiltered.security_ids)
    assert audit_unfiltered["excluded_pinned_low_vol"] == 0


def test_precomputed_panel_cache_bit_identical() -> None:
    """Sharing precomputed_panel_cache across 21d and 10d calls produces bit-identical datasets without re-reading company_facts."""
    panel, unadj, sp_mask, meta, filings, ev8k, facts, dec_start = _build_synthetic_panel_inputs()

    ds21_uncached, aud21_uncached = build_cross_sectional_dataset_from_panel(
        panel,
        unadjusted_close=unadj,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid=filings,
        sec_8k_events_by_sid=ev8k,
        company_facts_loader=lambda cik: facts.get(cik),
        horizon_sessions=21,
        decision_start=dec_start,
    )
    ds10_uncached, aud10_uncached = build_cross_sectional_dataset_from_panel(
        panel,
        unadjusted_close=unadj,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid=filings,
        sec_8k_events_by_sid=ev8k,
        company_facts_loader=lambda cik: facts.get(cik),
        horizon_sessions=10,
        decision_start=dec_start,
    )

    load_calls = 0

    def _counting_loader(cik: str) -> dict[str, Any] | None:
        nonlocal load_calls
        load_calls += 1
        return facts.get(cik)

    cache: dict[str, Any] = {}
    ds21_cached, aud21_cached = build_cross_sectional_dataset_from_panel(
        panel,
        unadjusted_close=unadj,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid=filings,
        sec_8k_events_by_sid=ev8k,
        company_facts_loader=_counting_loader,
        horizon_sessions=21,
        decision_start=dec_start,
        precomputed_panel_cache=cache,
    )
    calls_after_21 = load_calls
    assert calls_after_21 == len(panel.security_ids)

    ds10_cached, aud10_cached = build_cross_sectional_dataset_from_panel(
        panel,
        unadjusted_close=unadj,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid=filings,
        sec_8k_events_by_sid=ev8k,
        company_facts_loader=_counting_loader,
        horizon_sessions=10,
        decision_start=dec_start,
        precomputed_panel_cache=cache,
    )
    # Second call must reuse cached slim_facts_by_cik and never invoke company_facts_loader again.
    assert load_calls == calls_after_21

    for ds_u, ds_c, aud_u, aud_c in (
        (ds21_uncached, ds21_cached, aud21_uncached, aud21_cached),
        (ds10_uncached, ds10_cached, aud10_uncached, aud10_cached),
    ):
        assert aud_u == aud_c
        assert ds_u.decision_dates == ds_c.decision_dates
        assert ds_u.security_ids == ds_c.security_ids
        assert ds_u.cohorts == ds_c.cohorts
        assert ds_u.sectors == ds_c.sectors
        assert np.array_equal(ds_u.binary_biotech, ds_c.binary_biotech)
        assert np.array_equal(ds_u.midcap_5b_eligible, ds_c.midcap_5b_eligible)
        assert np.array_equal(ds_u.base_features, ds_c.base_features, equal_nan=True)
        assert np.array_equal(ds_u.sec_features, ds_c.sec_features, equal_nan=True)
        assert np.array_equal(ds_u.log_market_cap, ds_c.log_market_cap, equal_nan=True)
        assert np.array_equal(ds_u.equal_rank_24, ds_c.equal_rank_24, equal_nan=True)
        assert ds_u.stage1_beta_neutral is not None and ds_c.stage1_beta_neutral is not None
        assert ds_u.beta_252d is not None and ds_c.beta_252d is not None
        assert ds_u.idio_vol_60d is not None and ds_c.idio_vol_60d is not None
        assert np.array_equal(ds_u.stage1_beta_neutral, ds_c.stage1_beta_neutral, equal_nan=True)
        assert np.array_equal(ds_u.beta_252d, ds_c.beta_252d, equal_nan=True)
        assert np.array_equal(ds_u.idio_vol_60d, ds_c.idio_vol_60d, equal_nan=True)
        assert np.array_equal(ds_u.forward_returns, ds_c.forward_returns, equal_nan=True)
        assert np.array_equal(ds_u.spy_returns, ds_c.spy_returns, equal_nan=True)
        assert np.array_equal(ds_u.entry_unadjusted_prices, ds_c.entry_unadjusted_prices, equal_nan=True)


def test_sp500_continuous_momentum_two_signal_ablation_and_bundle_roundtrip(tmp_path: Path) -> None:
    """sp500_continuous_momentum_two_signal runs on shared CV folds and round-trips cleanly via joblib bundle."""
    ds, _, _, _, _ = _make_synthetic_signal_dataset()
    outcomes = run_cross_sectional_ablation(
        ds,
        n_splits=5,
        embargo_sessions=21,
        min_stocks_per_date=4,
        top_k=3,
        newey_west_lag=2,
        hgbr_min_samples_leaf=5,
        random_state=42,
    )
    assert "sp500_continuous_momentum_two_signal" in outcomes
    cm = outcomes["sp500_continuous_momentum_two_signal"]
    assert isinstance(cm.fitted_estimator, ContinuousMomentumTwoSignalEstimator)
    assert cm.cohort_vocabulary is None
    assert cm.feature_matrix is not None
    assert "px_mom_12_1" in cm.feature_names
    assert "px_mom_6_1" in cm.feature_names
    assert "px_high_52w_proximity" in cm.feature_names
    assert "ind_dist_sma_50" in cm.feature_names
    assert "ind_dist_sma_200" in cm.feature_names
    assert "dilutive_offering_flag_60d" in cm.feature_names
    assert "accounting_distress_flag_60d" in cm.feature_names
    assert cm.time_block_report.get_slice("sp500").scored_dates > 0
    assert cm.unseen_issuer_report.get_slice("sp500").scored_dates > 0

    # Verify joblib persistence and bundle verification compatibility.
    model_path = tmp_path / "sp500_cm.joblib"
    joblib.dump(cm.fitted_estimator, model_path)
    loaded = joblib.load(model_path)
    np.testing.assert_array_equal(
        cm.fitted_estimator.predict(cm.feature_matrix),
        loaded.predict(cm.feature_matrix),
    )
