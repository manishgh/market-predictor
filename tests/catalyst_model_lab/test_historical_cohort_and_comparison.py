"""Regression tests for W2-W4 causal selection, SPY/stock dividend & spin-off accounting, report_date timing, and block bootstrap."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from market_predictor.catalyst_model_lab.hashing import json_sha256
from market_predictor.catalyst_model_lab.historical_cohort import (
    HistoricalEpisodeRow,
    NormalizedCorporateAction,
    _is_direct_issuer_actual_release_headline,
    evaluate_interval_return,
)
from market_predictor.catalyst_model_lab.historical_comparison import (
    assert_unexposed_sessions,
    build_date_grouped_walk_forward_folds,
    moving_block_bootstrap,
    run_historical_vix_comparison,
    simulate_funded_daily_nav,
)


def _make_episode(
    *,
    episode_id: str,
    issuer_id: str,
    ticker: str,
    prior_d: str,
    entry_d: str,
    exit_d: str | None,
    signed_gap: float,
    vix_ratio: float = 0.90,
    entry_open: float = 100.0,
    exit_close: float | None = 105.0,
    spy_10d: float | None = 0.01,
    decision_eligible: bool = True,
    outcome_matured_and_valued: bool = True,
    holding_ca_status: str = "valid_no_holding_actions",
) -> HistoricalEpisodeRow:
    gross_10d = (exit_close / entry_open - 1.0) if (exit_close is not None and outcome_matured_and_valued) else None
    net_20 = ((1.0 + gross_10d) / 1.0020 - 1.0) if gross_10d is not None else None
    net_40 = ((1.0 + gross_10d) / 1.0040 - 1.0) if gross_10d is not None else None
    exc_20 = (net_20 - spy_10d) if (net_20 is not None and spy_10d is not None) else None
    exc_40 = (net_40 - spy_10d) if (net_40 is not None and spy_10d is not None) else None
    survives = bool(decision_eligible and outcome_matured_and_valued)
    return HistoricalEpisodeRow(
        episode_id=episode_id,
        issuer_id=issuer_id,
        sec_cik=issuer_id.split(":")[-1].zfill(10),
        ticker=ticker,
        sector="Information Technology",
        sector_etf="XLK",
        liquidity_bucket="sp500_constituent",
        market_cap_bucket="large_cap",
        prior_session_date=prior_d,
        entry_session_date=entry_d,
        exit_session_date=exit_d,
        prior_session_close_utc=f"{prior_d}T20:00:00+00:00",
        entry_session_open_utc=f"{entry_d}T13:30:00+00:00",
        decision_cutoff_utc=f"{entry_d}T13:35:00+00:00",
        accession_number=f"acc-{episode_id}",
        item_codes="2.02",
        report_date=prior_d,
        wider_8k_accepted_at_utc=f"{prior_d}T20:10:00+00:00",
        sec_accepted_at_utc=f"{prior_d}T20:10:00+00:00",
        sec_available_at_utc=f"{prior_d}T20:15:00+00:00",
        sec_acceptance_clock="utc",
        sec_acceptance_session_position="after_close",
        sec_report_timing="report_session_may_precede_sec",
        earliest_pre_close_wire_utc=None,
        earliest_pre_close_wire_headline=None,
        earliest_overnight_wire_utc=None,
        earlier_pre_close_8k_utc=None,
        first_public_release_utc=f"{prior_d}T20:10:00+00:00",
        public_release_preceded_prior_close=False,
        pre_close_release_flag=None,
        timing_status="valid_overnight_8k_only",
        identity_status="valid_pit_sp500_and_cik",
        corporate_action_status=holding_ca_status
        if holding_ca_status.startswith("excluded_")
        else "valid_no_intervening_corporate_actions",
        overnight_corporate_actions=(),
        holding_corporate_actions=("cash_merger",) if holding_ca_status.startswith("excluded_") else (),
        price_status="valid_complete_raw_bars_and_matured_10d" if outcome_matured_and_valued else "excluded_missing_10d_exit_bar",
        survives_all_checks=survives,
        primary_exclusion_reason=None if survives else holding_ca_status,
        prior_close_raw=entry_open / (1.0 + signed_gap),
        entry_open_raw=entry_open,
        exit_10d_close_raw=exit_close,
        overnight_split_ratio=1.0,
        overnight_cash_dividend=0.0,
        holding_split_ratio=1.0,
        holding_cash_dividend=0.0,
        signed_gap=signed_gap,
        abs_signed_gap=abs(signed_gap),
        spy_overnight_gap=0.0,
        sector_overnight_gap=0.0,
        spy_relative_gap=signed_gap,
        sector_relative_gap=signed_gap,
        log_trailing_dollar_volume_20d=19.0,
        realized_vol_20d=0.015,
        prior_return_20d_vs_spy=0.01,
        vix_close=18.0 * vix_ratio,
        vix3m_close=18.0,
        vix_term_ratio=vix_ratio,
        signed_gap_x_vix_term_ratio=signed_gap * vix_ratio,
        stock_gross_10d_return=gross_10d,
        stock_net_10d_return_20bps=net_20,
        stock_net_10d_return_40bps=net_40,
        spy_10d_return=spy_10d,
        qqq_10d_return=spy_10d,
        sector_10d_return=spy_10d,
        future_excess_return_10d_vs_spy_20bps=exc_20,
        future_excess_return_10d_vs_spy_40bps=exc_40,
        unseen_issuer_holdout=False,
        earlier_report_date_flag=None,
        overnight_corporate_action_status="valid_no_overnight_actions",
        holding_corporate_action_status=holding_ca_status,
        decision_price_status="valid_decision_time_inputs",
        outcome_price_status="valid_matured_10d_outcomes" if outcome_matured_and_valued else "excluded_missing_10d_exit_bar",
        decision_eligible=decision_eligible,
        decision_exclusion_reason=None,
        outcome_matured_and_valued=outcome_matured_and_valued,
        holding_spinoff_value_per_share=0.0,
    )


def test_pre_close_headline_classifier_distinguishes_actual_releases_from_previews_and_peers() -> None:
    """Ensure genuine pre-close issuer earnings headlines are flagged while previews and peer mentions are ignored."""
    aapl_tokens = frozenset({"APPLE"})
    schw_tokens = frozenset({"CHARLES", "SCHWAB"})
    hal_tokens = frozenset({"HALLIBURTON"})
    nflx_tokens = frozenset({"NETFLIX"})
    ea_tokens = frozenset({"ELECTRONIC", "ARTS"})

    assert _is_direct_issuer_actual_release_headline(
        "Charles Schwab Ticks Higher On Q2 Earnings Beat",
        ticker="SCHW",
        issuer_tokens=schw_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        "From Halliburton Q3 Earnings Conference Call: Will Keep Cutting Costs",
        ticker="HAL",
        issuer_tokens=hal_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        "Recap: Charles Schwab Q1 Earnings",
        ticker="SCHW",
        issuer_tokens=schw_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        "Halliburton: Q1 Earnings Insights",
        ticker="HAL",
        issuer_tokens=hal_tokens,
    )

    assert not _is_direct_issuer_actual_release_headline(
        "PayPal Likely To Post Rise In Q2 Earnings; Here's A Look At Recent Price Target Changes",
        ticker="PYPL",
        issuer_tokens=frozenset({"PAYPAL"}),
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Microsoft Reports Q1 Earnings Tuesday: What This Analyst Says Is The Linchpin",
        ticker="MSFT",
        issuer_tokens=frozenset({"MICROSOFT"}),
    )
    assert not _is_direct_issuer_actual_release_headline(
        "3 Things To Look For In Apple's Q3 Earnings Report",
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Why Wedbush Sees Tesla Reporting 'Beat Across The Board' With Q3 Earnings",
        ticker="TSLA",
        issuer_tokens=frozenset({"TESLA"}),
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Cathie Wood Mops Up $8.1M Worth Of Zoom Stock After Q2 Earnings Beat, Sells Nvidia Shares In Excess Of $1M",
        ticker="NVDA",
        issuer_tokens=frozenset({"NVIDIA"}),
    )

    assert not _is_direct_issuer_actual_release_headline(
        "Electronic Arts Reports To Report Q1 Earnings After The Closing Bell",
        ticker="EA",
        issuer_tokens=ea_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "KeyBanc Previews Netflix Q2 Earnings, Sees Modest Upside",
        ticker="NFLX",
        issuer_tokens=nflx_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Netflix Faces Content Shakeup As It Reports Q2 Earnings",
        ticker="NFLX",
        issuer_tokens=nflx_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "At Your Service(s): Apple Q3 Results Loom Amid Services, China Concerns",
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "How Apple Shares Typically Trade Following Q4 Earnings",
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )

    peer_headline = "Spotify Reports Q3 Earnings Beat, Throws Some Shade at Apple And Amazon"
    assert not _is_direct_issuer_actual_release_headline(
        peer_headline,
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        peer_headline,
        ticker="SPOT",
        issuer_tokens=frozenset({"SPOTIFY"}),
    )


def test_walk_forward_folds_enforce_10_session_embargo_and_exposed_window_guard() -> None:
    """Verify whole-session chronological grouping, >=10-session embargo, and exposed 2025-2026 guard."""
    base = date(2020, 1, 2)
    sessions = [base + timedelta(days=i) for i in range(700)]
    folds = build_date_grouped_walk_forward_folds(sessions, n_splits=4, min_train_sessions=503, embargo_sessions=10)
    assert len(folds) == 4

    idx_map = {d.isoformat(): idx for idx, d in enumerate(sessions)}
    covered_test: list[str] = []
    for f in folds:
        assert len(f.embargo_sessions) == 10
        assert set(f.train_sessions).isdisjoint(f.embargo_sessions)
        assert set(f.train_sessions).isdisjoint(f.test_sessions)
        assert set(f.embargo_sessions).isdisjoint(f.test_sessions)
        assert idx_map[f.test_sessions[0]] - idx_map[f.train_sessions[-1]] == 11
        covered_test.extend(f.test_sessions)

    assert len(covered_test) == len(set(covered_test)) == 700 - 513

    with pytest.raises(ValueError, match="embargo_sessions must be >= 10"):
        build_date_grouped_walk_forward_folds(sessions, embargo_sessions=9)

    with pytest.raises(ValueError, match="exposed historical test window"):
        assert_unexposed_sessions(["2024-05-10", "2025-07-01"])


def test_moving_block_bootstrap_matches_naive_concatenation_exactly() -> None:
    """Verify O(1) cumulative-sum moving-block bootstrap equals explicit block slicing for even and remainder lengths."""
    rng_data = np.random.default_rng(123)
    for n_obs in (120, 137):
        series = rng_data.normal(0.0002, 0.004, size=n_obs)
        for block_len in (20, 40):
            res_fast = moving_block_bootstrap(series, block_length=block_len, n_samples=500, seed=42)
            res_repeat = moving_block_bootstrap(series, block_length=block_len, n_samples=500, seed=42)
            assert res_fast == res_repeat

            rng_ref = np.random.default_rng(42)
            n_starts = n_obs - block_len + 1
            n_full = n_obs // block_len
            rem = n_obs - n_full * block_len
            draws = rng_ref.integers(0, n_starts, size=(500, n_full + (1 if rem > 0 else 0)))
            naive_means = []
            for row_draws in draws:
                chunks = [series[s : s + block_len] for s in row_draws[:n_full]]
                if rem > 0:
                    chunks.append(series[row_draws[-1] : row_draws[-1] + rem])
                concat = np.concatenate(chunks)
                assert concat.size == n_obs
                naive_means.append(float(np.mean(concat)))
            assert math.isclose(
                res_fast["one_sided_95_lower_bps_per_day"],
                float(np.percentile(naive_means, 5.0)) * 10_000.0,
                abs_tol=1e-11,
            )
            assert math.isclose(
                res_fast["bootstrap_se_daily_bps"],
                float(np.std(naive_means, ddof=1)) * 10_000.0,
                abs_tol=1e-11,
            )


def test_funded_daily_nav_reconciles_split_dividend_prepaid_cost_and_next_day_proceeds() -> None:
    """Verify exact mark-to-market accounting across a 2:1 split + cash dividend + 20 bps prepaid cost."""
    dates = [f"2023-06-{d:02d}" for d in range(1, 16)]
    entry_d = dates[1]
    split_d = dates[4]
    div_d = dates[6]
    exit_d = dates[11]

    ep = _make_episode(
        episode_id="ep1",
        issuer_id="cik:0000000001",
        ticker="ACME",
        prior_d=dates[0],
        entry_d=entry_d,
        exit_d=exit_d,
        signed_gap=100.0 / 95.0 - 1.0,
        entry_open=100.0,
        exit_close=60.0,
        spy_10d=0.0,
    )

    stock_bars: dict[tuple[str, str], dict[str, tuple[float, float, float]]] = {("cik:0000000001", "ACME"): {}}
    spy_bars: dict[str, tuple[float, float]] = {}
    for idx, ds in enumerate(dates):
        px = 100.0 if idx < 4 else (55.0 if idx < 11 else 60.0)
        stock_bars[("cik:0000000001", "ACME")][ds] = (px, px, 1_000_000.0)
        spy_bars[ds] = (400.0, 400.0)

    cas = {
        "ACME": [
            NormalizedCorporateAction(
                provider_action_id="sp1",
                symbol="ACME",
                action_code=2,
                action_name="forward_split",
                effective_date=split_d,
                ex_date=split_d,
                process_date=split_d,
                payable_date=split_d,
                split_ratio=2.0,
                cash_amount=None,
                is_special_dividend=False,
                raw_fields_sha256="a" * 64,
            ),
            NormalizedCorporateAction(
                provider_action_id="dv1",
                symbol="ACME",
                action_code=4,
                action_name="cash_dividend",
                effective_date=div_d,
                ex_date=div_d,
                process_date=div_d,
                payable_date=div_d,
                split_ratio=None,
                cash_amount=1.0,
                is_special_dividend=False,
                raw_fields_sha256="b" * 64,
            ),
        ]
    }

    sim = simulate_funded_daily_nav(
        eval_sessions=dates[1:],
        last_entry_session=dates[12],
        scored_by_session={entry_d: [(ep, 0.05)]},
        stock_bars_by_sid_tkr=stock_bars,
        stock_bars_by_sid_any={},
        spy_bars=spy_bars,
        ca_by_symbol=cas,
        cost_bps=20.0,
    )
    expected_nav = 0.98 + 0.02 * ((60.0 * 2.0 + 2.0) / (100.0 * 1.0020))
    assert sim["summary"]["portfolio_valuation_complete"] is True
    assert math.isclose(sim["summary"]["terminal_nav"], expected_nav, abs_tol=1e-12)
    assert math.isclose(sim["summary"]["terminal_nav_excluding_largest_winner"], 1.0, abs_tol=1e-12)


def test_spy_dividends_and_spinoffs_reconcile_identically_across_labels_and_funded_nav() -> None:
    """Regression test for P1 (SPY dividends + special dividends + spin-offs consistent across cohort and NAV)."""
    dates = [f"2023-09-{d:02d}" for d in range(1, 14)]  # 13 sessions: index 1 entry -> index 11 exit
    entry_d = dates[1]
    spy_div_d = dates[5]
    stock_div_d = dates[6]
    spin_ex_d = dates[8]
    exit_d = dates[11]

    spy_actions = [
        NormalizedCorporateAction(
            provider_action_id="spy_div_q3",
            symbol="SPY",
            action_code=4,
            action_name="cash_dividend",
            effective_date=spy_div_d,
            ex_date=spy_div_d,
            process_date=spy_div_d,
            payable_date=dates[12],
            split_ratio=None,
            cash_amount=2.0,
            is_special_dividend=False,
            raw_fields_sha256="c" * 64,
        )
    ]
    stock_actions = [
        NormalizedCorporateAction(
            provider_action_id="acme_spec_div",
            symbol="ACME",
            action_code=4,
            action_name="cash_dividend",
            effective_date=stock_div_d,
            ex_date=stock_div_d,
            process_date=stock_div_d,
            payable_date=dates[12],
            split_ratio=None,
            cash_amount=3.05,
            is_special_dividend=True,
            raw_fields_sha256="d" * 64,
        ),
        NormalizedCorporateAction(
            provider_action_id="acme_spin",
            symbol="ACME",
            action_code=6,
            action_name="spin_off",
            effective_date=spin_ex_d,
            ex_date=spin_ex_d,
            process_date=spin_ex_d,
            payable_date=spin_ex_d,
            split_ratio=None,
            cash_amount=None,
            is_special_dividend=False,
            raw_fields_sha256="e" * 64,
            spinoff_new_symbol="NEWCO",
            spinoff_new_per_source=0.10,
        ),
    ]
    daughter_bars = {"NEWCO": {ds: (20.0, 22.0) for ds in dates[8:]}}

    spy_val = evaluate_interval_return(
        start_price=400.0,
        end_price=408.0,
        start_date_exclusive=entry_d,
        end_date_inclusive=exit_d,
        actions=spy_actions,
    )
    stock_val = evaluate_interval_return(
        start_price=100.0,
        end_price=105.0,
        start_date_exclusive=entry_d,
        end_date_inclusive=exit_d,
        actions=stock_actions,
        daughter_bars_by_sym=daughter_bars,
    )
    # SPY total return MUST include the $2.00 dividend: (408 + 2) / 400 - 1 = 0.025 (not 0.020!)
    assert math.isclose(spy_val.gross_return or 0.0, (408.0 + 2.0) / 400.0 - 1.0, abs_tol=1e-12)
    # Stock total return MUST include the $3.05 special cash dividend + 0.10 * $22.00 spin-off = $110.25 -> +10.25%
    assert math.isclose(stock_val.gross_return or 0.0, (105.0 + 3.05 + 0.10 * 22.0) / 100.0 - 1.0, abs_tol=1e-12)

    net_20 = (1.0 + (stock_val.gross_return or 0.0)) / 1.0020 - 1.0
    exc_20 = net_20 - (spy_val.gross_return or 0.0)

    ep = _make_episode(
        episode_id="ep_spy_div",
        issuer_id="cik:0000000099",
        ticker="ACME",
        prior_d=dates[0],
        entry_d=entry_d,
        exit_d=exit_d,
        signed_gap=0.04,
        entry_open=100.0,
        exit_close=105.0,
        spy_10d=spy_val.gross_return,
    )

    stock_bars: dict[tuple[str, str], dict[str, tuple[float, float, float]]] = {("cik:0000000099", "ACME"): {}}
    spy_bars: dict[str, tuple[float, float]] = {}
    for idx, ds in enumerate(dates[1:12], start=1):
        stock_px = 100.0 if idx < 11 else 105.0
        spy_px = 400.0 if idx < 11 else 408.0
        stock_bars[("cik:0000000099", "ACME")][ds] = (stock_px, stock_px, 1_000_000.0)
        spy_bars[ds] = (400.0 if idx == 1 else spy_px, spy_px)

    sim = simulate_funded_daily_nav(
        eval_sessions=dates[1:12],
        last_entry_session=dates[10],
        scored_by_session={entry_d: [(ep, 0.05)]},
        stock_bars_by_sid_tkr=stock_bars,
        stock_bars_by_sid_any={},
        spy_bars=spy_bars,
        ca_by_symbol={"SPY": spy_actions, "ACME": stock_actions},
        daughter_bars_by_sym=daughter_bars,
        cost_bps=20.0,
    )
    assert sim["summary"]["portfolio_valuation_complete"] is True
    # Buy-and-hold SPY terminal NAV must equal exact SPY total return (1.025)
    assert math.isclose(sim["summary"]["spy_buy_and_hold_terminal_nav"], 1.025, abs_tol=1e-12)
    # Active portfolio NAV minus exposure-matched SPY NAV must equal 2% slot weight * exc_20 to 1e-12!
    nav_diff_vs_exp_spy = sim["summary"]["terminal_nav"] - sim["summary"]["spy_exposure_matched_terminal_nav"]
    assert math.isclose(nav_diff_vs_exp_spy, 0.02 * exc_20, abs_tol=1e-12)


def test_portfolio_selection_never_uses_future_outcomes_and_flags_unvalued_selected_lots() -> None:
    """Regression test for P1 (historical_comparison.py:736): post-entry outcomes NEVER filter test_rows or top-5 picks."""
    base_d = date(2020, 1, 2)
    fit_sessions = [base_d + timedelta(days=i) for i in range(600)]
    last_matured = fit_sessions[-11]
    session_strs = [d.isoformat() for d in fit_sessions]

    stock_bars: dict[tuple[str, str], dict[str, tuple[float, float, float]]] = {}
    spy_bars: dict[str, tuple[float, float]] = {s: (400.0, 400.0) for s in session_strs}

    episodes: list[HistoricalEpisodeRow] = []
    # Populate clean matured training episodes across early sessions with positive relation between signed_gap and return
    for idx in range(2, 480, 12):
        for k, gap_v in enumerate((0.01, 0.03, 0.05, -0.02, -0.04), start=1):
            iid = f"cik:{k:010d}"
            tkr = f"TRN{k}"
            out_close = 100.0 * (1.0 + 1.5 * gap_v)
            ep = _make_episode(
                episode_id=f"tr_{idx}_{k}",
                issuer_id=iid,
                ticker=tkr,
                prior_d=session_strs[idx - 1],
                entry_d=session_strs[idx],
                exit_d=session_strs[idx + 10],
                signed_gap=gap_v,
                entry_open=100.0,
                exit_close=out_close,
                spy_10d=0.0,
            )
            episodes.append(ep)
            for j in range(idx, idx + 11):
                stock_bars.setdefault((iid, tkr), {})[session_strs[j]] = (100.0, out_close if j == idx + 10 else 100.0, 1e6)

    # On out-of-fold test session index 520, place 6 decision_eligible candidates:
    # Candidate #1 (TOP1) has the largest positive signed_gap (+8%) -> highest predicted return,
    # BUT has an unvalued post-entry cash_merger on day t+5 and missing 10d exit bar (outcome_matured_and_valued=False)!
    target_idx = 520
    target_entry = session_strs[target_idx]
    target_exit = session_strs[target_idx + 10]
    unvalued_top = _make_episode(
        episode_id="oof_top1_unvalued",
        issuer_id="cik:0000000901",
        ticker="TOP1",
        prior_d=session_strs[target_idx - 1],
        entry_d=target_entry,
        exit_d=target_exit,
        signed_gap=0.08,
        entry_open=100.0,
        exit_close=None,
        spy_10d=0.0,
        decision_eligible=True,
        outcome_matured_and_valued=False,
        holding_ca_status="excluded_unvalued_holding_corporate_action",
    )
    episodes.append(unvalued_top)
    for j in range(target_idx, target_idx + 5):
        stock_bars.setdefault(("cik:0000000901", "TOP1"), {})[session_strs[j]] = (100.0, 102.0, 1e6)

    for rank_k, gap_v in enumerate((0.06, 0.05, 0.04, 0.03, 0.02), start=2):
        iid = f"cik:{900 + rank_k:010d}"
        tkr = f"RNK{rank_k}"
        ep_k = _make_episode(
            episode_id=f"oof_rnk_{rank_k}",
            issuer_id=iid,
            ticker=tkr,
            prior_d=session_strs[target_idx - 1],
            entry_d=target_entry,
            exit_d=target_exit,
            signed_gap=gap_v,
            entry_open=100.0,
            exit_close=104.0,
            spy_10d=0.0,
            decision_eligible=True,
            outcome_matured_and_valued=True,
        )
        episodes.append(ep_k)
        for j in range(target_idx, target_idx + 11):
            stock_bars.setdefault((iid, tkr), {})[session_strs[j]] = (100.0, 104.0 if j == target_idx + 10 else 101.0, 1e6)

    ca_by_sym = {
        "TOP1": [
            NormalizedCorporateAction(
                provider_action_id="merger_top1",
                symbol="TOP1",
                action_code=7,
                action_name="cash_merger",
                effective_date=session_strs[target_idx + 5],
                ex_date=session_strs[target_idx + 5],
                process_date=session_strs[target_idx + 5],
                payable_date=session_strs[target_idx + 5],
                split_ratio=None,
                cash_amount=None,
                is_special_dividend=False,
                raw_fields_sha256="f" * 64,
            )
        ]
    }

    decision_eps = [e for e in episodes if e.decision_eligible]
    surviving_eps = [e for e in episodes if e.survives_all_checks]
    assert len(decision_eps) == len(surviving_eps) + 1

    fake_cohort_report = {"report_sha256": "0" * 64, "episodes_jsonl_sha256": "1" * 64}
    bundle = {
        "report": fake_cohort_report,
        "episodes": episodes,
        "decision_eligible_episodes": decision_eps,
        "surviving_episodes": surviving_eps,
        "bench_bars": {"SPY": spy_bars},
        "daughter_bars": {},
        "ca_by_symbol": ca_by_sym,
        "stock_bars_by_sid_tkr": stock_bars,
        "stock_bars_by_sid_any": {},
        "fit_sessions": fit_sessions,
        "last_matured_entry_date": last_matured,
    }

    comp = run_historical_vix_comparison(cohort_bundle=bundle)
    assert comp["common_cohort_episodes"] == len(decision_eps)
    assert comp["post_entry_unvalued_in_common_cohort"] == 1

    lin = comp["learners"]["regularized_linear_return"]
    tp = lin["temporal_out_of_fold_prediction_diagnostics"]
    assert tp["scored_episode_count"] == 6
    assert tp["known_outcome_episode_count"] == 5
    assert tp["unknown_outcome_episode_count"] == 1

    # TOP1 must be selected into top-5 (blocking RNK6 -> total trades = 5 including 1 unresolved lot, NOT 5 clean lots!)
    pa_summary = lin["cost_regimes"]["cost_20bps"]["arm_a_portfolio"]
    assert pa_summary["total_trades_selected"] == 5
    assert pa_summary["portfolio_valuation_complete"] is False
    assert pa_summary["unresolved_selected_lot_count"] == 1


def test_persisted_historical_reconciliation_and_vix_reports_invariants() -> None:
    """Verify causal selection, SPY dividend consistency, P2 report_date split, W4 open governance, and SHA-256 digests."""
    dev_dir = Path(__file__).resolve().parents[2] / "docs" / "catalyst_model_lab" / "baselines" / "historical_dev"
    cohort_path = dev_dir / "cohort_reconciliation_report.json"
    comp_path = dev_dir / "vix_comparison_report.json"
    eps_path = dev_dir / "historical_episodes.jsonl"
    if not cohort_path.exists() or not comp_path.exists():
        pytest.skip("Historical dev output reports not materialized in current checkout")

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    comp = json.loads(comp_path.read_text(encoding="utf-8"))

    # Verify self-hashes
    cohort_copy = {k: v for k, v in cohort.items() if k != "report_sha256"}
    assert cohort["report_sha256"] == json_sha256(cohort_copy)
    comp_copy = {k: v for k, v in comp.items() if k != "report_sha256"}
    assert comp["report_sha256"] == json_sha256(comp_copy)
    assert comp["cohort_report_sha256"] == cohort["report_sha256"]

    # Verify W4 remains OPEN and prospective sample size is NOT locked from C - A
    assert comp["w4_status"] == "OPEN_PENDING_REVIEW"
    assert comp["sample_size_governance"]["prospective_sample_size_locked"] is False

    # Verify exact 3,545 across 696 reproduction & disjoint partition sum
    uf = cohort["upstream_funnel_to_3545"]
    assert uf["reproduced_candidate_episodes"] == 3545
    assert uf["reproduced_candidate_entry_sessions"] == 696
    combos = cohort["disjoint_failure_reconciliation"]["combinations"]
    assert sum(combos.values()) == 3545

    # Verify P2 separation: verified pre-close public releases vs unverified earlier report_date
    pre_flags = {k: v for k, v in cohort["independent_check_counts"]["pre_close_release_flags"].items() if k != "none"}
    assert sum(pre_flags.values()) == cohort["independent_check_counts"]["timing_status"]["excluded_pre_close_public_release"]
    assert "prior_session_8k_report_date_without_overnight_wire" not in pre_flags
    assert cohort["independent_check_counts"]["timing_status"]["excluded_unverified_earlier_report_date"] > 0

    # Verify common cohort equals causal decision_eligible_episodes & discloses 111 missing-20d warmup rows + train-fold imputation
    assert comp["common_cohort_episodes"] == cohort["clean_survivor_summary"]["decision_eligible_episodes"] == 3230
    assert cohort["clean_survivor_summary"]["decision_eligible_missing_any_20d_history_feature"] == 111
    assert cohort["clean_survivor_summary"]["decision_eligible_complete_20d_history_features"] == 3119
    fmi = comp["feature_missingness_and_imputation"]
    assert fmi["decision_eligible_missing_any_20d_history_feature"] == 111
    assert fmi["decision_eligible_complete_20d_history_features"] == 3119
    assert fmi["imputation_method"] == "train_fold_only_median_plus_binary_missingness_indicator"
    cohort_md = (dev_dir / "cohort_reconciliation_report.md").read_text(encoding="utf-8")
    comp_md = (dev_dir / "vix_comparison_report.md").read_text(encoding="utf-8")
    assert "`111` of `3230`" in cohort_md
    assert "train-fold feature medians" in cohort_md
    assert "`111` of `3230`" in comp_md
    assert "train_fold_only_median_plus_binary_missingness_indicator" in comp_md

    if eps_path.exists():
        for line in eps_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["public_release_preceded_prior_close"]:
                # Every row flagged as pre-close public release MUST have a verified timestamp strictly before prior close
                assert row["first_public_release_utc"] < row["prior_session_close_utc"]
            if row["timing_status"] == "excluded_unverified_earlier_report_date":
                assert row["public_release_preceded_prior_close"] is False
                assert row["pre_close_release_flag"] is None
                assert row["earlier_report_date_flag"] == "post_report_sessions_precede_sec_without_overnight_wire"

    # Verify strict causal maturation purge across every fold for both learners
    for fam, lres in comp["learners"].items():
        assert len(lres["folds"]) == 4, fam
        for fold in lres["folds"]:
            assert fold["embargo_session_count"] >= 10
            assert fold["max_train_exit_session"] < fold["test_start"]
