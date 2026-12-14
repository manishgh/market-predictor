"""Targeted tests for next-open dataset/simulator intervals, expanding walk-forward CV, MPLX CIK remap, and DTC parity."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.training import (
    PRIMARY_MIDCAP_PORTFOLIO_KEY,
    STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
    CrossSectionalDataset,
    ModelCVOutcome,
    build_cross_sectional_dataset_from_panel,
    evaluate_cross_sectional_portfolios,
    load_causal_midcap_dtc_guard_sets,
)
from market_predictor.cohorts.training.short_interest_guard_loader import FREE_FEEDS_FINRA_SHORT_DIR
from market_predictor.features.panel import ResearchPanel
from market_predictor.modeling.portfolio import (
    CostModel,
    ScheduledPosition,
    SleeveConfig,
    load_verified_settlement_ledger,
    simulate_funded_portfolio,
)
from market_predictor.modeling.purged_cv import (
    CVEvaluationReport,
    generate_expanding_walk_forward_splits,
)
from market_predictor.universe.operating_stocks import (
    REASON_MLP_OR_PARTNERSHIP,
    apply_dated_roster_cik_overrides,
    apply_dated_submissions_meta_overrides,
    classify_us_operating_common_stock,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _business_dates(start: date, count: int) -> tuple[date, ...]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return tuple(out)


def test_mplx_dated_cik_override_remaps_0001339048_to_0001552000_and_excludes_mlp() -> None:
    spans = pd.DataFrame(
        [
            {"ticker": "MPLX", "cik": "0001339048", "valid_from": "2016-01-04", "valid_to": "2021-03-20"},
            {"ticker": "WNR", "cik": "0001339048", "valid_from": "2016-01-04", "valid_to": "2017-06-01"},
        ]
    )
    remapped, updated_sel, ov_report = apply_dated_roster_cik_overrides(spans, selected_ciks=["0001339048"])
    mplx_row = remapped.loc[remapped["ticker"] == "MPLX"].iloc[0]
    wnr_row = remapped.loc[remapped["ticker"] == "WNR"].iloc[0]
    assert mplx_row["cik"] == "0001552000"
    assert wnr_row["cik"] == "0001339048"
    assert "0001552000" in updated_sel and ov_report["remapped_spans"] == 1

    meta: dict[str, dict[str, Any]] = {
        "0001339048": {"cik": "0001339048", "name": "WESTERN REFINING, INC.", "sic": "2911", "ticker": "WNR"}
    }
    meta = apply_dated_submissions_meta_overrides(meta)
    assert meta["0001552000"]["name"] == "MPLX LP"
    assert meta["0001552000"]["sic"] == "4610"

    is_common, reason = classify_us_operating_common_stock(
        entity_name=meta["0001552000"]["name"],
        sic=meta["0001552000"]["sic"],
        dated_sec_forms=[("10-K", date(2020, 2, 28))],
        company_facts_payload=None,
        as_of_date=date(2020, 6, 15),
    )
    assert is_common is False
    assert reason == REASON_MLP_OR_PARTNERSHIP


def test_sec_documentary_settlements_ledger_verifies_archived_8k_sha256() -> None:
    ledger_path = REPO_ROOT / "configs" / "runs" / "sec_documentary_settlements.json"
    records = load_verified_settlement_ledger(ledger_path)
    by_ticker = {r.ticker: r for r in records}
    assert {"CTB", "PLAN", "ONEM", "IAA", "CERN", "NLSN", "ABMD"}.issubset(by_ticker.keys())
    for rec in records:
        if rec.source_reference.startswith(("http://", "https://")):
            continue
        from market_predictor.evidence.paths import resolve_relocatable_path

        archived_doc = resolve_relocatable_path(REPO_ROOT, rec.source_reference)
        if archived_doc.is_file():
            from market_predictor.evidence.hashing import file_sha256

            assert file_sha256(archived_doc) == rec.source_sha256


def test_expanding_walk_forward_splits_enforce_prior_only_matured_exits() -> None:
    days = _business_dates(date(2020, 1, 2), 260)
    sessions = tuple(d.isoformat() for d in days)
    horizon = 21
    sample_idx = list(range(0, 220, horizon))
    dec_dates = tuple(sessions[i] for i in sample_idx for _ in range(3))
    ent_dates = tuple(sessions[i + 1] for i in sample_idx for _ in range(3))
    ext_dates = tuple(sessions[i + 1 + horizon] for i in sample_idx for _ in range(3))

    folds = generate_expanding_walk_forward_splits(
        ent_dates,
        ext_dates,
        n_splits=4,
        embargo_sessions=horizon,
        sessions_calendar=sessions,
        decision_dates=dec_dates,
    )
    assert len(folds) >= 3
    prev_train_size = 0
    for fold in folds:
        first_val_dec = min(dec_dates[int(i)] for i in fold.val_indices)
        for tr_i in fold.train_indices:
            assert dec_dates[int(tr_i)] < first_val_dec
            assert ext_dates[int(tr_i)] <= first_val_dec
        assert fold.train_indices.size >= prev_train_size
        prev_train_size = int(fold.train_indices.size)


def test_next_open_dataset_and_simulator_match_open_to_open_intervals_and_charge_costs_once() -> None:
    days = _business_dates(date(2019, 1, 2), 310)
    sessions_np = np.asarray([np.datetime64(d, "D") for d in days])
    n_sess = len(days)
    sids = ("cik:0000100001",)
    open_px = np.linspace(100.0, 160.0, n_sess, dtype=np.float32).reshape(n_sess, 1)
    close_px = (open_px * 1.02).astype(np.float32)
    high_px = (close_px * 1.01).astype(np.float32)
    low_px = (open_px * 0.99).astype(np.float32)
    vol = np.full((n_sess, 1), 2_000_000.0, dtype=np.float32)
    spy_open = np.linspace(300.0, 390.0, n_sess, dtype=np.float32)
    spy_close = (spy_open * 1.005).astype(np.float32)
    panel = ResearchPanel(
        sessions=sessions_np,
        security_ids=sids,
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        volume=vol,
        eligible=np.ones((n_sess, 1), dtype=bool),
        sector=np.zeros((n_sess, 1), dtype=np.int16),
        sector_names=("Technology",),
        spy_open=spy_open,
        spy_close=spy_close,
        qqq_open=spy_open,
        qqq_close=spy_close,
        development_end=days[-1],
    )
    sp_mask = np.ones((n_sess, 1), dtype=bool)
    unadj = (close_px.astype(np.float64) * 2.0)  # 2:1 split factor test for unadj_entry_open
    ds, audit = build_cross_sectional_dataset_from_panel(
        panel,
        unadjusted_close=unadj,
        sp500_member_mask=sp_mask,
        submissions_meta={"0000100001": {"cik": "0000100001", "name": "ALPHA INC", "sic": "7372"}},
        sec_filings_by_sid={},
        sec_8k_events_by_sid={},
        company_facts_loader=lambda _: None,
        horizon_sessions=10,
        decision_start=days[260],
    )
    assert audit["label_interval_basis"].startswith("next_open_to_open")
    r0 = 260
    assert ds.decision_dates[0] == days[r0].isoformat()
    assert ds.entry_dates[0] == days[r0 + 1].isoformat()
    assert ds.exit_dates[0] == days[r0 + 11].isoformat()
    assert ds.forward_returns[0] == pytest.approx(float(open_px[r0 + 11, 0]) / float(open_px[r0 + 1, 0]) - 1.0)
    assert ds.spy_returns[0] == pytest.approx(float(spy_open[r0 + 11]) / float(spy_open[r0 + 1]) - 1.0)
    expected_unadj_open = float(open_px[r0 + 1, 0]) * (float(unadj[r0 + 1, 0]) / float(close_px[r0 + 1, 0]))
    assert ds.entry_unadjusted_prices[0] == pytest.approx(expected_unadj_open)

    # Verify next-open simulator executes at open_prices, charges entry+exit cost once, and matches spy_open[0]->spy_close[-1]
    sim_slice = slice(r0 + 1, r0 + 12)
    sim_sessions = tuple(d.isoformat() for d in days[sim_slice])
    res = simulate_funded_portfolio(
        sessions=sim_sessions,
        spy_close=spy_close[sim_slice].astype(np.float64),
        spy_open=spy_open[sim_slice].astype(np.float64),
        security_ids=sids,
        close_prices=close_px[sim_slice, :].astype(np.float64),
        open_prices=open_px[sim_slice, :].astype(np.float64),
        candidates=[
            ScheduledPosition(
                entry_date=ds.entry_dates[0],
                exit_date=ds.exit_dates[0],
                security_id=sids[0],
                ticker="ALPH",
                cohort="midcap_liquid",
                score=1.0,
                binary_biotech=False,
                entry_unadjusted_price_usd=float(ds.entry_unadjusted_prices[0]),
            )
        ],
        config=SleeveConfig(
            initial_capital_usd=10_000.0,
            idle_mode="cash",
            core_spy_weight=0.0,
            max_names=1,
            max_single_name_weight=1.0,
            max_binary_biotech_weight=0.0,
        ),
        cost_model=CostModel(midcap_cost_bps=5.0, spy_cost_bps=0.0),
    )
    assert res.total_trades == 2  # 1 buy at entry open + 1 sell at exit open
    assert res.spy_buy_hold_gross_return == pytest.approx(
        float(spy_close[r0 + 11]) / float(spy_open[r0 + 1]) - 1.0,
        rel=0.0,
        abs=1e-12,
    )
    buy_shares = (10_000.0 / 1.0005) / float(open_px[r0 + 1, 0])
    expected_final_cash = buy_shares * float(open_px[r0 + 11, 0]) * (1.0 - 0.0005)
    assert float(res.daily_nav_usd[-1]) == pytest.approx(expected_final_cash, rel=0.0, abs=1e-9)


def test_fail_closed_missing_finra_dtc_parity_and_unavailable_policy_gate(tmp_path: Path) -> None:
    si_path = tmp_path / FREE_FEEDS_FINRA_SHORT_DIR / "short_interest_2024.parquet"
    si_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "symbol": "MC_FRESH_LOW",
                "settlement_date": date(2024, 4, 15),
                "dissemination_date": date(2024, 4, 26),
                "current_short_position_quantity": 1_000_000.0,
                "days_to_cover": 4.2,
            },
            {
                "symbol": "MC_FRESH_HIGH",
                "settlement_date": date(2024, 4, 15),
                "dissemination_date": date(2024, 4, 26),
                "current_short_position_quantity": 9_000_000.0,
                "days_to_cover": 13.5,
            },
            {
                "symbol": "MC_STALE_LOW",
                "settlement_date": date(2024, 1, 15),
                "dissemination_date": date(2024, 1, 26),
                "current_short_position_quantity": 1_000_000.0,
                "days_to_cover": 3.0,
            },
        ]
    ).to_parquet(si_path, index=False)

    allowed, vetoes, audit = load_causal_midcap_dtc_guard_sets(
        tmp_path,
        decision_dates=[date(2024, 5, 1)],
        max_days_to_cover=10.0,
        max_staleness_days=60,
    )
    assert audit["available"] is True
    assert ("2024-05-01", "MC_FRESH_LOW") in allowed
    assert ("2024-05-01", "MC_FRESH_HIGH") in vetoes and ("2024-05-01", "MC_FRESH_HIGH") not in allowed
    assert ("2024-05-01", "MC_STALE_LOW") not in allowed  # >60d stale -> withheld identically to live scoring
    assert ("2024-05-01", "MC_MISSING") not in allowed  # missing -> withheld identically to live scoring

    # Verify missing standalone midcap policy fails closed in acceptance gate (never falling back to VIX-only)
    sessions = tuple(ts.date().isoformat() for ts in pd.bdate_range(start=date(2024, 4, 30), periods=30))
    sids = ("cik:0000000001", "cik:0000000002", "cik:0000000003")
    tickers = ("SP1", "MC_FRESH_LOW", "MC_MISSING")
    spy_close = np.linspace(500.0, 515.0, len(sessions), dtype=np.float64)
    close_prices = np.column_stack(
        [
            np.linspace(100.0, 105.0, len(sessions)),
            np.linspace(50.0, 56.0, len(sessions)),
            np.linspace(50.0, 35.0, len(sessions)),
        ]
    )
    empty_rep = cast(CVEvaluationReport, object())
    ds = CrossSectionalDataset(
        horizon_sessions=21,
        decision_dates=("2024-05-01", "2024-05-01", "2024-05-01"),
        entry_dates=(sessions[2], sessions[2], sessions[2]),
        exit_dates=(sessions[23], sessions[23], sessions[23]),
        security_ids=sids,
        tickers=tickers,
        cohorts=("sp500", "midcap_liquid", "midcap_liquid"),
        sectors=("Technology", "Industrials", "Industrials"),
        binary_biotech=np.zeros(3, dtype=bool),
        midcap_5b_eligible=np.asarray([False, True, True], dtype=bool),
        base_features=np.zeros((3, 1), dtype=np.float64),
        sec_features=np.zeros((3, 1), dtype=np.float64),
        log_market_cap=np.full(3, 22.0, dtype=np.float64),
        equal_rank_24=np.zeros(3, dtype=np.float64),
        forward_returns=np.asarray([0.05, 0.12, -0.30], dtype=np.float64),
        spy_returns=np.full(3, 0.03, dtype=np.float64),
        entry_unadjusted_prices=np.asarray([100.0, 50.0, 50.0], dtype=np.float64),
        base_feature_names=("f0",),
        sec_feature_names=("s0",),
        sessions_calendar=sessions,
    )
    cv_out = ModelCVOutcome(
        model_name="stage2_bn_sec_ridge",
        feature_names=("f0",),
        cohort_vocabulary=None,
        feature_contract_sha256="0" * 64,
        oos_time_block_scores=np.asarray([0.5, 0.8, 0.99], dtype=np.float64),
        oos_unseen_issuer_scores=np.asarray([0.5, 0.8, 0.99], dtype=np.float64),
        fold_time_block=np.zeros(3, dtype=np.int64),
        fold_unseen_issuer=np.zeros(3, dtype=np.int64),
        time_block_report=empty_rep,
        unseen_issuer_report=empty_rep,
    )
    ports = evaluate_cross_sectional_portfolios(
        sim_sessions=sessions,
        sim_spy_close=spy_close,
        security_ids=sids,
        sim_close=close_prices,
        cs_21_dataset=ds,
        best_sp500=cv_out,
        best_midcap=cv_out,
        best_pooled=cv_out,
        sp500_mask=np.asarray([True, False, False], dtype=bool),
        mid2b_mask=np.asarray([False, True, True], dtype=bool),
        mid5b_mask=np.asarray([False, True, True], dtype=bool),
        settlements=(),
        vix_backwardation_dates=frozenset(),
        macro_2of3_stress_dates=frozenset(),
        midcap_dtc_allowed_keys=allowed,
    )
    assert PRIMARY_MIDCAP_PORTFOLIO_KEY in ports
    assert STRESS_25BPS_MIDCAP_PORTFOLIO_KEY in ports
    primary_res = ports[PRIMARY_MIDCAP_PORTFOLIO_KEY].sensitivity
    assert primary_res is not None
    # MC_MISSING (cik:0000000003) had highest score (0.99) but missing FINRA DTC -> must NOT be entered!
    assert "cik:0000000003" not in primary_res.base.issuer_pnl_usd
    assert "cik:0000000002" in primary_res.base.issuer_pnl_usd
