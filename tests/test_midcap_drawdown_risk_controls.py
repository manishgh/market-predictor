"""Causality, future-poison, and parity tests for NCR spin-off, ATR stop, mid-hold SEC exits, and live monitor."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.cohorts.shadow import LIVE_SCORES_FILENAME
from market_predictor.cohorts.shadow.live_data_loader import LiveMacroState
from market_predictor.cohorts.shadow.live_scorer import run_live_three_cohort_shadow
from market_predictor.cohorts.training.midcap_risk_overlays import build_causal_adverse_filing_exit_keys
from market_predictor.core.run_config import MidcapLiquidRunConfig, load_run_config
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.live_cohorts import LiveSecCorpus
from market_predictor.modeling.portfolio import (
    CostModel,
    ScheduledPosition,
    SleeveConfig,
    compute_causal_atr14_pct_matrix,
    simulate_funded_portfolio,
)
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService
from market_predictor.universe.operating_stocks import (
    VERIFIED_SPINOFF_ADJUSTMENTS,
    apply_verified_spinoff_bar_adjustments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ncr_spinoff_adjustment_strict_causality_idempotency_and_dv_invariance() -> None:
    rec = VERIFIED_SPINOFF_ADJUSTMENTS[0]
    assert rec.cik == "0000070866"
    archived_path = resolve_relocatable_path(REPO_ROOT, rec.source_reference)
    if archived_path.is_file():
        assert file_sha256(archived_path) == rec.source_sha256

    sessions = np.asarray(
        [
            np.datetime64("2023-10-13", "D"),
            np.datetime64("2023-10-16", "D"),
            np.datetime64("2023-10-17", "D"),
            np.datetime64("2023-10-18", "D"),
        ]
    )
    ciks = ("0000070866", "0000100001")
    close = np.array([[26.23, 50.0], [27.08, 50.5], [16.18, 51.0], [15.59, 51.2]], dtype=np.float32)
    open_ = np.array([[26.03, 49.8], [26.55, 50.2], [16.50, 50.6], [15.73, 50.9]], dtype=np.float32)
    high = np.maximum(open_, close) * np.float32(1.01)
    low = np.minimum(open_, close) * np.float32(0.99)
    vol = np.array([[1_000_000.0, 500_000.0]] * 4, dtype=np.float32)

    # 1. Pre-spin cutoff (2023-10-16 < 2023-10-17): MUST NOT leak future spin-off adjustment!
    pre_mats = {
        "open": open_[:2].copy(), "high": high[:2].copy(),
        "low": low[:2].copy(), "close": close[:2].copy(), "volume": vol[:2].copy(),
    }
    audit_pre = apply_verified_spinoff_bar_adjustments(pre_mats, sessions=sessions[:2], selected_ciks=ciks)
    assert audit_pre == []
    np.testing.assert_array_equal(pre_mats["close"], close[:2])

    # 2. Post-spin cutoff (>= 2023-10-17): scales pre-ex prices, preserves dollar volume, and is idempotent
    orig_dv_pre = (close[:2, 0].astype(np.float64)) * (vol[:2, 0].astype(np.float64))
    post_mats = {
        "open": open_.copy(), "high": high.copy(),
        "low": low.copy(), "close": close.copy(), "volume": vol.copy(),
    }
    audit_post = apply_verified_spinoff_bar_adjustments(post_mats, sessions=sessions, selected_ciks=ciks)
    assert len(audit_post) == 1 and audit_post[0]["cik"] == "0000070866"
    new_dv_pre = (post_mats["close"][:2, 0].astype(np.float64)) * (post_mats["volume"][:2, 0].astype(np.float64))
    np.testing.assert_allclose(new_dv_pre, orig_dv_pre, rtol=1e-6)
    assert float(post_mats["close"][1, 0]) == pytest.approx(27.08 * (16.50 / 26.75), rel=1e-6)
    assert float(post_mats["close"][2, 0]) == pytest.approx(16.18, rel=1e-6)
    np.testing.assert_array_equal(post_mats["close"][:, 1], close[:, 1])

    # Second invocation must be a no-op (idempotent)
    saved_after_once = post_mats["close"].copy()
    assert apply_verified_spinoff_bar_adjustments(post_mats, sessions=sessions, selected_ciks=ciks) == []
    np.testing.assert_array_equal(post_mats["close"], saved_after_once)


def test_midcap_run_config_validates_cash_sgov_and_atr_stop() -> None:
    cfg = load_run_config(REPO_ROOT / "configs/runs/midcap_liquid.toml", MidcapLiquidRunConfig)
    assert cfg.defensive_asset == "SPY"
    assert cfg.stop_loss_atr_multiple == pytest.approx(3.0)
    assert cfg.enable_mid_hold_dilutive_exit is True
    assert cfg.enable_mid_tranche_macro_exit is False

    cash_cfg = MidcapLiquidRunConfig(defensive_asset="CASH", enable_mid_tranche_macro_exit=True, stop_loss_atr_multiple=3.0)
    assert cash_cfg.defensive_asset == "CASH" and cash_cfg.enable_mid_tranche_macro_exit is True


def test_simulator_atr_stop_adverse_filing_and_mid_tranche_cash_causality() -> None:
    sessions = ("2023-05-01", "2023-05-02", "2023-05-03", "2023-05-04", "2023-05-05", "2023-05-08")
    sessions_np = np.asarray([np.datetime64(s, "D") for s in sessions])
    spy_open = np.array([400.0, 401.0, 402.0, 403.0, 404.0, 405.0], dtype=np.float64)
    spy_close = np.array([400.5, 401.5, 402.5, 403.5, 404.5, 405.5], dtype=np.float64)
    sids = ("cik:0000000001", "cik:0000000002")

    # Stock 1: enters at 100.0 on May 1 (ATR = 4% -> 3.0x ATR stop = -12% -> <= 88.0 close).
    # Drops to 87.0 close on May 2 -> MUST exit at May 3 open (85.0), ignoring May 4..8 prices!
    # Stock 2: files 424B5 after market close on May 2 (21:30 UTC -> known May 3 close) -> MUST exit May 4 open (96.0)!
    open_px = np.array([
        [100.0, 100.0],  # May 1 entry open
        [95.0,  100.0],  # May 2 open
        [85.0,   99.0],  # May 3 open (Stock 1 ATR stop executes here!)
        [60.0,   96.0],  # May 4 open (Stock 2 post-close May 2 filing -> May 3 close -> May 4 open!)
        [40.0,   70.0],  # May 5 open
        [30.0,   65.0],  # May 8 scheduled exit open
    ], dtype=np.float64)
    close_px = np.array([
        [98.0, 100.0],   # May 1 close (-2%, above 88.0 stop)
        [87.0,  99.5],   # May 2 close (-13% <= -12% stop breached for Stock 1!)
        [65.0,  98.0],   # May 3 close (Stock 2 424B5 filed 2023-05-02 21:30 UTC becomes actionable here!)
        [45.0,  75.0],   # May 4 close
        [35.0,  68.0],   # May 5 close
        [25.0,  60.0],   # May 8 close
    ], dtype=np.float64)

    # Verify causal ATR helper shape & non-lookahead
    atr_m = compute_causal_atr14_pct_matrix(close_px * 1.02, close_px * 0.98, close_px, window=3)
    assert np.all(np.isnan(atr_m[:2])) and np.all(np.isfinite(atr_m[2:]))

    # Post-close filing at 2023-05-02 21:30 UTC (17:30 NY, AFTER 16:00 NY close on May 2!)
    after_close_may2 = datetime(2023, 5, 2, 21, 30, tzinfo=UTC)
    filing_keys = build_causal_adverse_filing_exit_keys(
        sessions_np,
        sec_filings_by_sid={"cik:0000000002": [SecFilingRecord("424B5", after_close_may2, "acc-1")]},
        sec_8k_events_by_sid={},
    )
    assert ("cik:0000000002", "2023-05-02") not in filing_keys
    assert ("cik:0000000002", "2023-05-03") in filing_keys

    cands = [
        ScheduledPosition("2023-05-01", "2023-05-08", "cik:0000000001", "STK1", "midcap_liquid", 0.9, False, 100.0, 0.04),
        ScheduledPosition("2023-05-01", "2023-05-08", "cik:0000000002", "STK2", "midcap_liquid", 0.8, False, 100.0, 0.04),
    ]
    cfg = SleeveConfig(
        initial_capital_usd=10_000.0, idle_mode="cash", core_spy_weight=0.0, max_names=2,
        max_single_name_weight=0.50, max_binary_biotech_weight=0.0, overlapping_tranches=1,
        hold_rank_buffer=10, stop_loss_atr_multiple=3.0, enable_mid_hold_adverse_filing_exit=True,
    )
    zero_cost = CostModel(sp500_cost_bps=0.0, midcap_cost_bps=0.0, spy_cost_bps=0.0)
    res = simulate_funded_portfolio(
        sessions=sessions, spy_close=spy_close, security_ids=sids, close_prices=close_px,
        candidates=cands, config=cfg, cost_model=zero_cost, open_prices=open_px, spy_open=spy_open,
        unadjusted_prices=open_px, adverse_filing_exit_keys=filing_keys,
    )
    # 5000 in STK1 sold at 85.0 (-15% = -750) + 5000 in STK2 sold at 96.0 (-4% = -200) -> final NAV = 9050.0, 0% SPY!
    assert float(res.daily_nav_usd[-1]) == pytest.approx(9_050.0, abs=1e-6)
    assert float(res.average_spy_weight) == 0.0
    assert float(res.daily_cash_weight[-1]) == pytest.approx(1.0, abs=1e-9)

    # Future-poisoning prices AFTER each stock's exit morning must produce bit-for-bit identical NAV!
    open_poison, close_poison = open_px.copy(), close_px.copy()
    open_poison[3:, 0] = 1.0
    close_poison[3:, 0] = 1.0
    open_poison[4:, 1] = 1.0
    close_poison[4:, 1] = 1.0
    res_poison = simulate_funded_portfolio(
        sessions=sessions, spy_close=spy_close, security_ids=sids, close_prices=close_poison,
        candidates=cands, config=cfg, cost_model=zero_cost, open_prices=open_poison, spy_open=spy_open,
        unadjusted_prices=open_poison, adverse_filing_exit_keys=filing_keys,
    )
    np.testing.assert_allclose(res.daily_nav_usd, res_poison.daily_nav_usd, rtol=0.0, atol=1e-12)

    # Mid-tranche macro exit on May 1 close -> liquidates BOTH stocks at May 2 open (95.0 and 100.0 -> 9750.0 in pure Cash!)
    cfg_macro_cash = SleeveConfig(
        initial_capital_usd=10_000.0, idle_mode="cash", core_spy_weight=0.0, max_names=2,
        max_single_name_weight=0.50, max_binary_biotech_weight=0.0, overlapping_tranches=1,
        hold_rank_buffer=10, enable_mid_tranche_regime_exit=True,
    )
    res_macro = simulate_funded_portfolio(
        sessions=sessions, spy_close=spy_close, security_ids=sids, close_prices=close_px,
        candidates=cands, config=cfg_macro_cash, cost_model=zero_cost, open_prices=open_px, spy_open=spy_open,
        unadjusted_prices=open_px, causal_daily_stress_dates=frozenset({"2023-05-01"}),
    )
    assert float(res_macro.daily_nav_usd[-1]) == pytest.approx(9_750.0, abs=1e-6)
    assert float(res_macro.average_spy_weight) == 0.0


def test_live_midcap_accounting_distress_exit_and_hysteresis_monitor_parity(tmp_path: Path) -> None:
    from tests.test_cohorts_live_shadow_scorer import _create_synthetic_bundle, _make_fixture_universe

    bundle_dir = tmp_path / "data" / "research" / "research_lane" / "models" / "three_cohort_v1"
    shadow_dir = tmp_path / "data" / "research" / "research_lane" / "three_cohort_shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()

    # Force MC02's last bar below SMA50 (-4% dip, still ranked inside hold_rank_buffer=50 when top_k=2),
    # and attach an 8-K Item 4.02 accounting restatement to MC08!
    mc02_mask = (bars["symbol"] == "MC02") & (bars["date"] == date(2026, 12, 9))
    bars.loc[mc02_mask, ["open", "high", "low", "close"]] *= 0.90

    ciks = {f"MC{i:02d}": f"{500000 + i:010d}" for i in range(1, 9)}
    sids = {tk: f"cik:{c}" for tk, c in ciks.items()}
    meta = {c: {"cik": c, "name": f"{tk} OPERATING CORP", "sic": "3531", "ticker": tk} for tk, c in ciks.items()}
    ev8k: dict[str, list[tuple[datetime, str]]] = {sid: [] for sid in sids.values()}
    ev8k[sids["MC08"]] = [(datetime(2026, 12, 8, 19, 0, tzinfo=UTC), "4.02")]
    corpus = LiveSecCorpus(
        submissions_meta=meta, sec_filings_by_sid={sid: [] for sid in sids.values()},
        sec_8k_events_by_sid=ev8k, company_facts_loader=lambda _c: None,
        ticker_to_cik=ciks, sec_queried_sids=frozenset(sids.values()),
    )

    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC), top_k=2,
        midcap_config=MidcapLiquidRunConfig(top_k=2, hold_rank_buffer=10, max_finra_days_to_cover=10.0),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df, macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}),
        news_articles=news, sec_corpus=corpus,
    )
    ls_df = pd.read_parquet(shadow_dir / "2026-12-09" / LIVE_SCORES_FILENAME)
    mc = ls_df.loc[ls_df["cohort"] == "midcap_liquid"].set_index("ticker")

    # 1. MC08 has 8-K Item 4.02 accounting distress -> SELL_NEGATIVE_NEWS and 0.0 target_weight!
    assert mc.loc["MC08", "combined_signal_action"] == "SELL_NEGATIVE_NEWS"
    assert float(mc.loc["MC08", "target_weight"]) == 0.0

    # 2. MC02 is outside top_k=2 but inside hold_rank_buffer=10 and below SMA50:
    #    POST /v1/research/cohorts/monitor MUST preserve Stage-2 HOLD (not overwrite with S&P 500 SELL_TECHNICAL)!
    assert mc.loc["MC02", "combined_signal_action"] == "HOLD"
    svc = ThreeCohortResearchService(tmp_path, bundle_dir=bundle_dir, shadow_dir=shadow_dir)
    mon = svc.monitor(
        cohort="midcap_liquid",
        positions=[{"ticker": "MC02", "entry_date": "2026-12-01"}, {"ticker": "MC08", "entry_date": "2026-12-01"}],
        watchlist=[],
        session_date=None,
    )
    by_tk = {r["ticker"]: r for r in mon["monitored_positions"]}
    assert by_tk["MC02"]["combined_signal_action"] == "HOLD"
    assert by_tk["MC08"]["combined_signal_action"] == "SELL_NEGATIVE_NEWS"
