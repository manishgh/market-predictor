"""Regression tests for next-open (Day-2 open) execution clock on historical earnings episodes."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.training.contracts import (
    EARNINGS_BASE_FEATURE_NAMES,
    EARNINGS_DAY1_SEC_FEATURE_NAMES,
)
from market_predictor.cohorts.training.earnings_dataset import build_earnings_dataset_from_sources
from market_predictor.features.panel import ResearchPanel


def _business_dates(start: date, count: int) -> tuple[date, ...]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return tuple(out)


def _build_earnings_panel(
    *,
    day1_close_override: float | None = None,
    shares_val: float = 100_000_000.0,
) -> tuple[
    ResearchPanel,
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.bool_]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    tuple[date, ...],
]:
    days = _business_dates(date(2023, 1, 3), 50)
    sessions = np.asarray([np.datetime64(d, "D") for d in days])
    n_sess = len(days)
    ciks = ("0000100001", "0000200002")
    sids = tuple(f"cik:{c}" for c in ciks)
    n_sec = len(sids)

    open_ = np.full((n_sess, n_sec), 50.0, dtype=np.float64)
    close = np.full((n_sess, n_sec), 50.5, dtype=np.float64)
    for r in range(n_sess):
        open_[r, 0] = 100.0 + r * 0.5
        close[r, 0] = 100.2 + r * 0.5
        open_[r, 1] = 60.0 + r * 0.4
        close[r, 1] = 60.3 + r * 0.4

    # Day 1 is row 25; executable Day-2 entry is row 26; 10-session exit is row 36.
    ent_row, entry_row, exit_row = 25, 26, 36
    open_[ent_row, 0], close[ent_row, 0] = 120.0, (day1_close_override if day1_close_override is not None else 125.0)
    open_[entry_row, 0], open_[exit_row, 0] = 130.0, 143.0  # Exact +10.0% open[r+1] -> open[r+1+10]
    open_[ent_row, 1], close[ent_row, 1] = 75.0, (day1_close_override if day1_close_override is not None else 78.0)
    open_[entry_row, 1], open_[exit_row, 1] = 80.0, 92.0  # Exact +15.0% open[r+1] -> open[r+1+10]

    high = np.maximum(open_, close) * 1.02
    low = np.minimum(open_, close) * 0.98
    volume = np.full((n_sess, n_sec), 1_000_000.0, dtype=np.float64)
    unadj = close.copy()

    spy_open = np.linspace(400.0, 449.0, n_sess, dtype=np.float32)
    spy_open[entry_row] = 400.0
    spy_open[exit_row] = 408.0  # Exact +2.0% SPY open[r+1] -> open[r+1+10]
    spy_close = (spy_open * 1.002).astype(np.float32)

    eligible = np.ones((n_sess, n_sec), dtype=bool)
    sp500_mask = np.zeros((n_sess, n_sec), dtype=bool)
    sp500_mask[:, 0] = True  # col 0 = sp500, col 1 = midcap_liquid

    meta = {
        ciks[0]: {"cik": ciks[0], "name": "SP500 EARN CORP", "sic": "7372", "ticker": "SPEA"},
        ciks[1]: {"cik": ciks[1], "name": "MIDCAP EARN INC", "sic": "3571", "ticker": "MCEA"},
    }
    facts = {
        cik: {
            "facts": {
                "dei": {
                    "EntityCommonStockSharesOutstanding": {
                        "units": {
                            "shares": [
                                {"val": shares_val, "end": "2022-12-31", "filed": "2023-01-10", "form": "10-K"}
                            ]
                        }
                    }
                }
            }
        }
        for cik in ciks
    }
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
        sector_names=("Technology",),
        spy_open=spy_open,
        spy_close=spy_close,
        qqq_open=spy_open,
        qqq_close=spy_close,
        development_end=days[-1],
    )
    return panel, unadj, sp500_mask, meta, facts, days


def test_earnings_dataset_uses_day2_next_open_and_day1_close_mutation_does_not_leak_entry_price(
    tmp_path: Path,
) -> None:
    """Both S&P 500 and mid-cap 8-K 2.02 episodes enforce decision_date < entry_date < exit_date and open[r+1] labels."""
    panel_a, unadj_a, sp_a, meta_a, facts_a, days = _build_earnings_panel(day1_close_override=125.0)
    panel_b, unadj_b, sp_b, meta_b, facts_b, _ = _build_earnings_panel(day1_close_override=95.0)

    ent_row, entry_row, exit_row = 25, 26, 36
    day1_iso = days[ent_row].isoformat()
    day2_iso = days[entry_row].isoformat()
    exit_iso = days[exit_row].isoformat()

    hist_jsonl = tmp_path / "historical_episodes.jsonl"
    rec = {
        "episode_id": f"sp500:cik:0000100001:{day1_iso}",
        "issuer_id": "cik:0000100001",
        "ticker": "SPEA",
        "decision_eligible": True,
        "outcome_matured_and_valued": True,
        "entry_session_date": day1_iso,
        "exit_session_date": days[ent_row + 10].isoformat(),
        "stock_gross_10d_return": -0.50,  # Legacy Day-1 open return must NOT be used
        "spy_10d_return": -0.25,
        "entry_open_raw": 120.0,
        **{name: 0.05 for name in EARNINGS_BASE_FEATURE_NAMES},
    }
    hist_jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    # Overnight 8-K Item 2.02 for midcap col 1 strictly between Day-0 close and Day-1 open (06:00 UTC on Day 1).
    overnight_avail = datetime.combine(days[ent_row], datetime.min.time(), tzinfo=UTC) + timedelta(hours=11)
    releases_202 = pd.DataFrame([
        {
            "security_id": "cik:0000200002",
            "available_at_utc": overnight_avail.isoformat(),
            "accession_number": "0002-23-000001",
        }
    ])

    ds_a, _, audit_a = build_earnings_dataset_from_sources(
        panel_a,
        unadjusted_close=unadj_a,
        sp500_member_mask=sp_a,
        submissions_meta=meta_a,
        sec_filings_by_sid={},
        releases_202=releases_202,
        company_facts_loader=lambda cik: facts_a.get(cik),
        ticker_lookup=None,
        historical_episodes_path=hist_jsonl,
        include_post_may2024_extension=False,
        decision_start=days[20],
        horizon_sessions=10,
    )
    ds_b, _, _ = build_earnings_dataset_from_sources(
        panel_b,
        unadjusted_close=unadj_b,
        sp500_member_mask=sp_b,
        submissions_meta=meta_b,
        sec_filings_by_sid={},
        releases_202=releases_202,
        company_facts_loader=lambda cik: facts_b.get(cik),
        ticker_lookup=None,
        historical_episodes_path=hist_jsonl,
        include_post_may2024_extension=False,
        decision_start=days[20],
        horizon_sessions=10,
    )

    assert ds_a.n_rows == 2 and ds_b.n_rows == 2
    assert audit_a["sp500_historical_episodes_matched_daily_bars"] == 1
    assert audit_a["midcap_8k_202_eligible_2b"] == 1

    for idx in range(ds_a.n_rows):
        assert ds_a.decision_dates[idx] == day1_iso
        assert ds_a.entry_dates[idx] == day2_iso
        assert ds_a.exit_dates[idx] == exit_iso
        assert ds_a.decision_dates[idx] < ds_a.entry_dates[idx] < ds_a.exit_dates[idx]

    by_cohort_a = {ds_a.cohorts[i]: i for i in range(ds_a.n_rows)}
    sp_i, mc_i = by_cohort_a["sp500"], by_cohort_a["midcap_liquid"]

    # Exact Day-2 open -> Day-12 open forward returns (+10% for sp500, +15% for midcap, +2% for SPY)
    assert ds_a.forward_returns[sp_i] == pytest.approx(143.0 / 130.0 - 1.0)
    assert ds_a.forward_returns[mc_i] == pytest.approx(92.0 / 80.0 - 1.0)
    assert ds_a.spy_returns[sp_i] == pytest.approx(408.0 / 400.0 - 1.0)
    assert ds_a.spy_returns[mc_i] == pytest.approx(408.0 / 400.0 - 1.0)
    assert ds_a.entry_unadjusted_prices[sp_i] == pytest.approx(130.0)
    assert ds_a.entry_unadjusted_prices[mc_i] == pytest.approx(80.0)

    # Mutating Day-1 close changes Day-1 confirmation features, NEVER the Day-2 next-open forward return or entry price!
    ft_col = EARNINGS_DAY1_SEC_FEATURE_NAMES.index("intraday_follow_through")
    assert ds_a.day1_sec_features[sp_i, ft_col] != ds_b.day1_sec_features[sp_i, ft_col]
    assert ds_a.day1_sec_features[mc_i, ft_col] != ds_b.day1_sec_features[mc_i, ft_col]
    np.testing.assert_allclose(ds_a.forward_returns, ds_b.forward_returns, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ds_a.entry_unadjusted_prices, ds_b.entry_unadjusted_prices, rtol=0.0, atol=1e-12)


def test_earnings_dataset_rejects_implausible_market_cap_above_20t(tmp_path: Path) -> None:
    """Corrupted share counts / > $20T market cap fail closed to NaN log_market_cap on S&P 500 earnings rows."""
    panel, unadj, sp_mask, meta, _, days = _build_earnings_panel()
    day1_iso = days[25].isoformat()
    hist_jsonl = tmp_path / "historical_episodes.jsonl"
    rec = {
        "episode_id": f"sp500:cik:0000100001:{day1_iso}",
        "issuer_id": "cik:0000100001",
        "ticker": "SPEA",
        "decision_eligible": True,
        "outcome_matured_and_valued": True,
        "entry_session_date": day1_iso,
        "exit_session_date": days[35].isoformat(),
        "entry_open_raw": 500.0,
        **{name: 0.01 for name in EARNINGS_BASE_FEATURE_NAMES},
    }
    hist_jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    unadj_high = unadj.copy()
    unadj_high[25, 0] = 500.0  # 500.0 * 80B shares = $40T > $20T -> lmc must fail closed to NaN
    corrupt_facts = {
        "0000100001": {
            "facts": {
                "dei": {
                    "EntityCommonStockSharesOutstanding": {
                        "units": {
                            "shares": [{"val": 80_000_000_000.0, "end": "2022-12-31", "filed": "2023-01-10"}]
                        }
                    }
                }
            }
        }
    }
    ds, _, _ = build_earnings_dataset_from_sources(
        panel,
        unadjusted_close=unadj_high,
        sp500_member_mask=sp_mask,
        submissions_meta=meta,
        sec_filings_by_sid={},
        releases_202=pd.DataFrame(),
        company_facts_loader=lambda cik: corrupt_facts.get(cik),
        ticker_lookup=None,
        historical_episodes_path=hist_jsonl,
        include_post_may2024_extension=False,
        decision_start=days[20],
        horizon_sessions=10,
    )
    assert ds.n_rows == 1
    assert math.isnan(float(ds.log_market_cap[0]))


@pytest.mark.parametrize("missing", ["stock_entry", "stock_exit", "spy_exit", "none"])
def test_missing_future_open_and_legacy_outcome_do_not_select_issuers(tmp_path: Path, missing: str) -> None:
    panel, raw, members, meta, facts, days = _build_earnings_panel()
    if missing == "stock_entry":
        panel.open[26, :] = np.nan
    if missing == "stock_exit":
        panel.open[36, :] = np.nan
    if missing == "spy_exit":
        panel.spy_open[36] = np.nan
    history = tmp_path / "episodes.jsonl"
    history.write_text(json.dumps({
        "issuer_id": "cik:0000100001", "ticker": "SPEA", "decision_eligible": True,
        "entry_session_date": days[25].isoformat(), "outcome_matured_and_valued": False,
        "stock_gross_10d_return": 99.0, "spy_10d_return": -0.75,
        **{name: 0.05 for name in EARNINGS_BASE_FEATURE_NAMES},
    }), encoding="utf-8")
    releases = pd.DataFrame([{
        "security_id": "cik:0000200002", "available_at_utc": f"{days[25]}T11:00:00Z",
    }])
    ds, _, audit = build_earnings_dataset_from_sources(
        panel, unadjusted_close=raw, sp500_member_mask=members, submissions_meta=meta, sec_filings_by_sid={},
        releases_202=releases, company_facts_loader=facts.get, ticker_lookup=None, historical_episodes_path=history,
        include_post_may2024_extension=False, decision_start=days[20], horizon_sessions=10,
    )
    assert ds.cohorts == ("sp500", "midcap_liquid")
    assert ds.entry_dates == (days[26].isoformat(),) * 2
    assert ds.exit_dates == (days[36].isoformat(),) * 2
    assert audit["development_missing_matched_returns"] == (0 if missing == "none" else 2)
    if missing == "none":
        np.testing.assert_allclose(ds.forward_returns, [0.10, 0.15])
    else:
        assert np.isnan(ds.forward_returns).all()
    if missing == "stock_entry":
        assert np.isnan(ds.entry_unadjusted_prices).all()
    if missing == "spy_exit":
        assert np.isnan(ds.spy_returns).all()
