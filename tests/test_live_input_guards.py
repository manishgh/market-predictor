"""Regression tests for Wave A review fixes: staleness, heuristic safety, monitor HOLD, corrupt parquet, bars fetcher."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.cohorts.shadow.live_data_loader import (
    load_live_finra_dtc,
    load_live_macro_state,
)
from market_predictor.cohorts.shadow.live_market_metrics import (
    classify_overnight_earnings_binary,
    compute_ticker_technical_metrics,
)
from market_predictor.collection.free_feeds.alpaca_bars_fetcher import fetch_alpaca_trailing_daily_bars
from market_predictor.sources.alpaca import AlpacaBarsPage


def test_stale_macro_etfs_return_none_not_false(tmp_path: Path) -> None:
    etfs_dir = tmp_path / "data" / "raw" / "free_feeds" / "macro_regime" / "etfs"
    etfs_dir.mkdir(parents=True, exist_ok=True)
    # 60 sessions ending 2026-10-15 -> > 50 days stale on 2026-12-09!
    stale_dates = pd.bdate_range(end="2026-10-15", periods=60).date
    etf_files = (
        ("HYG", "hyg_daily.parquet"),
        ("IEF", "ief_daily.parquet"),
        ("RSP", "rsp_daily.parquet"),
        ("SPY", "spy_daily.parquet"),
    )
    for sym, fname in etf_files:
        pd.DataFrame({
            "symbol": [sym] * len(stale_dates),
            "session_date": [d.isoformat() for d in stale_dates],
            "available_date": [d.isoformat() for d in stale_dates],
            "close": [100.0 + i * 0.1 for i in range(len(stale_dates))],
        }).to_parquet(etfs_dir / fname, index=False)

    state = load_live_macro_state(tmp_path, date(2026, 12, 9))
    assert state.macro_2of3_stress is None
    assert state.available is False
    assert state.reason is not None and state.reason.startswith("out of date: HYG, IEF, RSP, SPY")


def test_finra_si_staleness_cap_drops_old_records(tmp_path: Path) -> None:
    si_df = pd.DataFrame([
        {
            "symbol": "STALE1", "settlement_date": "2024-05-31", "dissemination_date": "2024-06-13",
            "current_short_position_quantity": 15_000_000.0, "days_to_cover_quantity": 18.0,
        },
        {
            "symbol": "FRESH1", "settlement_date": "2026-11-30", "dissemination_date": "2026-12-09",
            "current_short_position_quantity": 15_000_000.0, "days_to_cover_quantity": 15.0,
        },
    ])
    dtc, vetoes, audit = load_live_finra_dtc(tmp_path, date(2026, 12, 9), max_days_to_cover=10.0, short_interest_df=si_df)
    assert "STALE1" not in dtc and "STALE1" not in vetoes
    assert "FRESH1" in dtc and "FRESH1" in vetoes
    assert audit["stale_dropped"] == 1


def test_day1_metrics_require_exact_decision_date_and_unknown_session_fail_closed() -> None:
    dates = pd.bdate_range(end="2026-12-07", periods=30).date  # Ends 2 days before 2026-12-09
    bars = pd.DataFrame([
        {"symbol": "LAG1", "date": d, "open": 50.0, "high": 52.0, "low": 49.0, "close": 51.0, "volume": 1_000_000.0}
        for d in dates
    ])
    metrics = compute_ticker_technical_metrics(bars, decision_date=date(2026, 12, 9))
    m = metrics["LAG1"]
    assert m.ref_close_usd == pytest.approx(51.0)
    assert m.day1_gap_pct is None
    assert m.day1_intraday_follow_through is None
    assert m.day1_close_location is None
    assert m.volume_ratio_20d is None

    is_bin, up_ed = classify_overnight_earnings_binary(
        "2026-12-09", "UNKNOWN",
        decision_date=date(2026, 12, 9), intended_entry_date=date(2026, 12, 10), session_after_entry_date=date(2026, 12, 11),
    )
    assert is_bin is True and up_ed == "2026-12-09"


def test_alpaca_bars_fetcher_honest_statuses_and_powershell_exit_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "market_predictor.collection.free_feeds.alpaca_bars_fetcher.build_alpaca_source_if_configured",
        lambda: None,
    )
    missing_res = fetch_alpaca_trailing_daily_bars(["AAPL"], decision_date=date(2026, 12, 9))
    assert missing_res.bars_source == "alpaca_credentials_missing"
    assert missing_res.batches_attempted == 0 and missing_res.batches_failed == 0

    class _FailingSource:
        def fetch_bars_page(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated network error")

    failed_res = fetch_alpaca_trailing_daily_bars(["AAPL"], decision_date=date(2026, 12, 9), alpaca_source=_FailingSource())  # type: ignore[arg-type]
    assert failed_res.bars_source == "alpaca_sip_failed"
    assert failed_res.batches_attempted == 1 and failed_res.batches_failed == 1

    ps_text = (Path(__file__).resolve().parents[1] / "scripts" / "run_nightly_live_shadow.ps1").read_text(encoding="utf-8")
    assert "if ($exitCode -eq 0)" in ps_text
    assert "market_predictor.commands.live_shadow" in ps_text
    assert ps_text.rstrip().endswith("exit $exitCode")


def test_alpaca_bars_fetcher_bisects_failed_batch_to_isolate_bad_symbol() -> None:
    class _FakeBarsSource:
        def fetch_bars_page(
            self, symbols: tuple[str, ...], start: datetime, end: datetime, **kwargs: Any,
        ) -> AlpacaBarsPage:
            if "BAD_SYM" in symbols:
                raise RuntimeError("Invalid symbol BAD_SYM")
            return AlpacaBarsPage(
                request_page_token=None,
                next_page_token=None,
                bars={
                    s: ({"t": "2026-12-09T20:00:00Z", "o": 100.0, "h": 102.0, "l": 99.0, "c": 101.0, "v": 1e6},)
                    for s in symbols
                },
                response_headers={},
                raw_payload={},
            )

    fake: Any = _FakeBarsSource()
    res = fetch_alpaca_trailing_daily_bars(["MSFT", "BAD_SYM", "NVDA"], decision_date=date(2026, 12, 9), alpaca_source=fake)
    assert res.bars_source == "alpaca_sip"
    assert res.batches_failed == 1
    assert set(res.bars_df["symbol"].unique()) == {"MSFT", "NVDA", "SPY"}
