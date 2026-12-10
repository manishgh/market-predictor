"""Regression tests for Wave A review fixes: staleness, heuristic safety, monitor HOLD, corrupt parquet, bars fetcher."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.cohorts.shadow import (
    LIVE_SCORES_FILENAME,
    ShadowCandidateRow,
    record_three_cohort_shadow_snapshot,
)
from market_predictor.cohorts.shadow.live_data_loader import (
    load_live_finra_dtc,
    load_live_macro_state,
    load_live_snapshot_inputs,
)
from market_predictor.cohorts.shadow.live_market_metrics import (
    classify_overnight_earnings_binary,
    compute_ticker_technical_metrics,
)
from market_predictor.cohorts.shadow.live_scorer import LIVE_SCORES_COLUMNS
from market_predictor.collection.free_feeds.alpaca_bars_fetcher import (
    AlpacaBarsFetchResult,
    fetch_alpaca_trailing_daily_bars,
)
from market_predictor.modeling.bundles import (
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    compute_feature_contract_sha256,
    write_three_cohort_bundle,
)
from market_predictor.modeling.estimators import ZeroFitBaselineEstimator
from market_predictor.research_api.service import ResearchModelUnavailableError
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService


def _create_mini_bundle(bundle_dir: Path) -> None:
    feat = ("px_mom_20d",)
    c_sha = compute_feature_contract_sha256(feat, cohort_vocabulary=THREE_COHORT_NAMES)
    payloads: dict[str, CohortBundlePayload] = {}
    for cohort in THREE_COHORT_NAMES:
        rows = [{
            "decision_date": "2024-02-08", "entry_date": "2024-02-08", "exit_date": "2024-03-11",
            "security_id": f"cik:{cohort[:2]}00000001", "ticker": "HIST1", "cohort": cohort,
            "sector": "Technology", "binary_biotech": False, "score": 0.5,
            "forward_return": 0.02, "spy_return": 0.01, "fold_time_block": 0, "fold_unseen_issuer": 0,
            "model_name": f"test_{cohort}", "feature_snapshot_json": json.dumps({"px_mom_20d": 0.1}),
        }]
        payloads[cohort] = CohortBundlePayload(
            cohort=cohort, model_name=f"test_{cohort}",
            horizon_sessions=10 if cohort == "catalyst_earnings" else 21,
            estimator=ZeroFitBaselineEstimator(feature_names=feat), feature_names=feat,
            cohort_vocabulary=THREE_COHORT_NAMES, feature_contract_sha256=c_sha,
            oos_predictions=pd.DataFrame(rows, columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS)),
            training_window={"first_decision_date": "2019-07-09", "last_development_date": "2024-05-28"},
            source_cutoffs={"development_end": "2024-05-28", "unseal_final_test_period": False},
            acceptance_gates={"cohort": cohort, "passed": False, "actionable": False},
            cv_summary={}, portfolio_summary={},
        )
    write_three_cohort_bundle(
        bundle_dir=bundle_dir, cohort_payloads=payloads,
        code_commit="0" * 40, created_at_utc="2026-12-08T12:00:00+00:00",
    )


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
    assert state.reason == "macro_inputs_stale"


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


def test_monitor_preserves_catalyst_earnings_hold_and_catches_corrupt_parquet(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "data" / "research" / "research_lane" / "models" / "three_cohort_v1"
    shadow_dir = tmp_path / "data" / "research" / "research_lane" / "three_cohort_shadow"
    _create_mini_bundle(bundle_dir)

    row_df = pd.DataFrame([{
        "decision_date": "2026-12-09", "intended_entry_date": "2026-12-10", "cohort": "catalyst_earnings",
        "security_id": "ticker:EHLD", "ticker": "EHLD", "sector": "Technology", "score": 0.25,
        "momentum_rank_pct": None, "binary_biotech": False, "ref_close_usd": 80.0,
        "median_dollar_volume_20d": 50_000_000.0, "atr_14_pct": 0.025, "realized_vol_20d": 0.02,
        "max_unfavorable_gap_pct": -0.05, "max_chase_gap_pct": 0.04, "macro_2of3_stress": False,
        "vix_backwardation": None, "finra_days_to_cover": 2.0, "finra_dtc_veto": False,
        "overnight_earnings_binary": False, "upcoming_earnings_date": None, "target_weight": 0.0,
        "technical_signal_json": json.dumps({"action": "HOLD", "score": 0.25, "momentum_rank_pct": None}),
        "catalyst_news_signal_json": json.dumps({"state": "NEUTRAL", "binary_biotech": False, "reasons": ["Neutral"]}),
        "combined_signal_action": "HOLD", "explanation": "Fresh earnings event without Day-1 confirmation.",
        "unavailable_features_json": json.dumps([]), "actionable": False,
    }], columns=list(LIVE_SCORES_COLUMNS))
    import io
    buf = io.BytesIO()
    row_df.to_parquet(buf, index=False)

    candidates = {
        c: (ShadowCandidateRow(1, f"ticker:{c[:2]}", "EHLD", c, "Technology", 0.25, False, 50_000_000.0, 0.0, False),)
        for c in THREE_COHORT_NAMES
    }
    record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        intended_entry_date="2026-12-10", cohort_candidates=candidates,
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC), live_scores_parquet_bytes=buf.getvalue(),
    )

    svc = ThreeCohortResearchService(tmp_path, bundle_dir=bundle_dir, shadow_dir=shadow_dir)
    mon = svc.monitor(cohort="catalyst_earnings", positions=[], watchlist=["EHLD"], session_date=date(2026, 12, 9))
    assert mon["monitored_watchlist"][0]["combined_signal_action"] == "HOLD"
    assert mon["monitored_watchlist"][0]["technical_signal"]["action"] == "HOLD"

    # Corrupt parquet bytes with matching SHA-256 in _manifest.json must fail closed with ResearchModelUnavailableError (HTTP 409)
    snap_dir = shadow_dir / "2026-12-09"
    corrupt_bytes = b"NOT_A_VALID_PARQUET_FILE"
    (snap_dir / LIVE_SCORES_FILENAME).write_bytes(corrupt_bytes)
    manifest_path = snap_dir / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][LIVE_SCORES_FILENAME] = hashlib.sha256(corrupt_bytes).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ResearchModelUnavailableError):
        svc.monitor(cohort="catalyst_earnings", positions=[], watchlist=["EHLD"], session_date=date(2026, 12, 9))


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

    inputs = load_live_snapshot_inputs(
        tmp_path, decision_date=date(2026, 12, 9), fetch_live_bars=True,
        bars_fetcher=lambda _syms, _d: AlpacaBarsFetchResult(pd.DataFrame(), "alpaca_sip_failed", 2, 2, 10, 0),
        finviz_df=pd.DataFrame(columns=["ticker"]), sp500_tickers=[],
    )
    assert inputs.bars_source == "alpaca_sip_failed"
    assert inputs.bars_audit["batches_failed"] == 2

    ps_text = (Path(__file__).resolve().parents[1] / "scripts" / "run_nightly_live_shadow.ps1").read_text(encoding="utf-8")
    assert "if ($exitCode -eq 0)" in ps_text
    assert "market_predictor.commands.live_shadow" in ps_text
    assert ps_text.rstrip().endswith("exit $exitCode")
