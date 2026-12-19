"""Unit, causality, future-poison, tamper, and service tests for Wave A live three-cohort shadow scorer."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow import (
    DEFAULT_MAX_CHASE_GAP_PCT,
    DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
    EXECUTION_GUARDRAIL_FIELDS,
    LIVE_SCORES_FILENAME,
    main,
    verify_shadow_snapshot,
)
from market_predictor.cohorts.shadow.live_data_loader import LiveMacroState, load_finviz_screener
from market_predictor.cohorts.shadow.live_scorer import run_live_three_cohort_shadow
from market_predictor.core.run_config import MidcapLiquidRunConfig, Sp500TwoSignalRunConfig
from market_predictor.features.live_cohorts import LIVE_STAGE2_FEATURE_NAMES
from market_predictor.features.signals import (
    CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
    ContinuousMomentumTwoSignalEstimator,
)
from market_predictor.modeling.bundles import (
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    compute_feature_contract_sha256,
    write_three_cohort_bundle,
)
from market_predictor.modeling.estimators import Stage2ResidualEstimator, ZeroFitBaselineEstimator
from market_predictor.research_api.errors import ResearchModelUnavailableError
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService


def _create_synthetic_bundle(bundle_dir: Path) -> None:
    sp_feat = (*CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS, "activist_13d_flag_60d", "sec_8k_202_reaction_21d")
    sp_est = ContinuousMomentumTwoSignalEstimator(feature_names=sp_feat)
    sp_sha = compute_feature_contract_sha256(sp_feat, cohort_vocabulary=None)

    mc_feat = LIVE_STAGE2_FEATURE_NAMES
    rng = np.random.default_rng(42)
    x_fit = rng.normal(0.0, 0.25, size=(60, len(mc_feat)))
    x_fit[::3, 5] = np.nan
    y_fit = x_fit[:, 0] + 0.05 * np.nan_to_num(x_fit[:, 4], nan=0.0)
    mc_est = Stage2ResidualEstimator(
        residual_estimator=Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=200.0)),
            ]
        ),
        stage1_feature_index=0,
        feature_names=mc_feat,
    ).fit(x_fit, y_fit)
    mc_sha = compute_feature_contract_sha256(mc_feat, cohort_vocabulary=None)

    ce_feat = ("px_mom_12_1", "ind_dollar_volume_log_20")
    ce_sha = compute_feature_contract_sha256(ce_feat, cohort_vocabulary=THREE_COHORT_NAMES)

    specs: dict[str, tuple[str, Any, tuple[str, ...], tuple[str, ...] | None, str]] = {
        "sp500": ("sp500_continuous_momentum_two_signal", sp_est, sp_feat, None, sp_sha),
        "midcap_liquid": ("stage2_bn_sec_ridge", mc_est, mc_feat, None, mc_sha),
        "catalyst_earnings": (
            "pooled_sp500_midcap_earnings",
            ZeroFitBaselineEstimator(feature_names=ce_feat),
            ce_feat,
            THREE_COHORT_NAMES,
            ce_sha,
        ),
    }
    payloads: dict[str, CohortBundlePayload] = {}
    for cohort, (m_name, est, f_names, vocab, c_sha) in specs.items():
        rows = [{
            "decision_date": "2024-02-08", "entry_date": "2024-02-09", "exit_date": "2024-03-12",
            "security_id": f"cik:{cohort[:2]}00000001", "ticker": "HIST1", "cohort": cohort,
            "sector": "Technology", "binary_biotech": False, "score": 0.75,
            "forward_return": 0.03, "spy_return": 0.01, "fold_time_block": 0, "fold_unseen_issuer": 0,
            "model_name": m_name, "feature_snapshot_json": json.dumps({f_names[0]: 0.2}),
        }]
        payloads[cohort] = CohortBundlePayload(
            cohort=cohort, model_name=m_name,
            horizon_sessions=10 if cohort == "catalyst_earnings" else 21,
            estimator=est, feature_names=f_names,
            cohort_vocabulary=vocab, feature_contract_sha256=c_sha,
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


def _make_bars_frame(
    tickers_drifts: dict[str, tuple[float, float]],
    *,
    end_date: date = date(2026, 12, 9),
    n_sessions: int = 260,
    special_last_bar: dict[str, tuple[float, float, float, float, float]] | None = None,
) -> pd.DataFrame:
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=n_sessions).date
    rows: list[dict[str, Any]] = []
    for tk, (start_px, drift) in tickers_drifts.items():
        px = start_px
        for idx, d in enumerate(dates):
            step = drift + (0.015 if idx % 2 == 0 else -0.011)
            px = max(10.0, px * (1.0 + step))
            o, h, l_px, c, v = px * 0.995, px * 1.015, px * 0.985, px, 1_500_000.0
            if idx == len(dates) - 1 and special_last_bar and tk in special_last_bar:
                o, h, l_px, c, v = special_last_bar[tk]
            rows.append({"symbol": tk, "date": d, "open": o, "high": h, "low": l_px, "close": c, "volume": v})
        # Future-poison bar strictly after decision_date -> MUST NEVER leak!
        rows.append({
            "symbol": tk, "date": end_date + timedelta(days=1),
            "open": 9999.0, "high": 9999.0, "low": 9999.0, "close": 9999.0, "volume": 9e9,
        })
    return pd.DataFrame(rows)


def _make_fixture_universe() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[NewsArticleRecord]]:
    dec = date(2026, 12, 9)
    screener = pd.DataFrame([
        *[{
            "ticker": f"SP{i:02d}", "sector": "Technology" if i % 2 == 0 else "Industrials",
            "industry": "Software", "market_cap_usd": 100e9, "price": 100.0 + i * 5.0,
            "volume": 2_000_000, "forward_pe": 20.0, "earnings_date": "2026-11-01", "earnings_session": "AMC",
        } for i in range(1, 10)],
        {
            "ticker": "SP10", "sector": "Technology", "industry": "Software",
            "market_cap_usd": 120e9, "price": 200.0, "volume": 2_000_000, "forward_pe": 22.0,
            "earnings_date": "2026-12-10", "earnings_session": "BMO",
        },
        *[{
            "ticker": f"MC{i:02d}", "sector": "Industrials" if i % 2 == 0 else "Financials",
            "industry": "Machinery", "market_cap_usd": 8e9, "price": 60.0 + i * 2.0,
            "volume": 1_500_000, "forward_pe": 20.0 - i, "earnings_date": "2026-11-05", "earnings_session": "AMC",
        } for i in range(1, 9)],
        {
            "ticker": "HDTC", "sector": "Industrials", "industry": "Machinery",
            "market_cap_usd": 9e9, "price": 80.0, "volume": 1_500_000, "forward_pe": 12.0,
            "earnings_date": "2026-11-05", "earnings_session": "AMC",
        },
        {
            "ticker": "FUTD", "sector": "Financials", "industry": "Banks",
            "market_cap_usd": 9e9, "price": 75.0, "volume": 1_500_000, "forward_pe": 11.0,
            "earnings_date": "2026-11-05", "earnings_session": "AMC",
        },
        {
            "ticker": "BIOT", "sector": "Healthcare", "industry": "Biotechnology",
            "market_cap_usd": 5e9, "price": 45.0, "volume": 1_500_000, "forward_pe": 25.0,
            "earnings_date": "2026-11-05", "earnings_session": "AMC",
        },
        {
            "ticker": "EBET", "sector": "Consumer Cyclical", "industry": "Retail",
            "market_cap_usd": 6e9, "price": 90.0, "volume": 1_500_000, "forward_pe": 18.0,
            "eps_surprise_pct": 12.5, "earnings_date": "2026-12-09", "earnings_session": "BMO",
        },
        {
            "ticker": "ECUT", "sector": "Technology", "industry": "Hardware",
            "market_cap_usd": 7e9, "price": 55.0, "volume": 1_500_000, "forward_pe": 19.0,
            "eps_surprise_pct": -8.0, "earnings_date": "2026-12-09", "earnings_session": "BMO",
        },
        {
            "ticker": "EUPM", "sector": "Industrials", "industry": "Aerospace",
            "market_cap_usd": 8e9, "price": 70.0, "volume": 1_500_000, "forward_pe": 20.0,
            "earnings_date": "2026-12-10", "earnings_session": "BMO",
        },
    ])
    drifts: dict[str, tuple[float, float]] = {"SPY": (500.0, 0.0005), "SP10": (80.0, 0.0030)}
    for i in range(1, 10):
        drifts[f"SP{i:02d}"] = (80.0, 0.0002 * i)
    for i in range(1, 9):
        drifts[f"MC{i:02d}"] = (40.0, 0.0003 * i)
    drifts["MC08"] = (40.0, 0.0035)
    drifts.update({
        "HDTC": (40.0, 0.0032), "FUTD": (40.0, 0.0029), "BIOT": (40.0, 0.0035),
        "EBET": (70.0, 0.0006), "ECUT": (60.0, 0.0004), "EUPM": (65.0, 0.0005),
    })
    bars = _make_bars_frame(
        drifts, end_date=dec,
        special_last_bar={
            "EBET": (150.0, 152.0, 146.0, 149.0, 2_500_000.0),
            "ECUT": (52.0, 53.0, 48.0, 49.0, 3_000_000.0),
        },
    )
    si_df = pd.DataFrame([
        {
            "symbol": "HDTC", "settlement_date": "2026-11-30", "dissemination_date": "2026-12-09",
            "current_short_position_quantity": 14_200_000.0, "days_to_cover_quantity": 14.2,
        },
        *[{
            "symbol": f"MC{i:02d}", "settlement_date": "2026-11-30", "dissemination_date": "2026-12-09",
            "current_short_position_quantity": 2_000_000.0, "days_to_cover_quantity": 2.1 + 0.2 * i,
        } for i in range(1, 9)],
        {
            "symbol": "FUTD", "settlement_date": "2026-11-30", "dissemination_date": "2026-12-11",
            "current_short_position_quantity": 20_000_000.0, "days_to_cover_quantity": 18.5,
        },
    ])
    news = [
        NewsArticleRecord(
            event_id="ev_ecut_1", ticker="ECUT",
            headline="ECUT cuts full-year guidance after Q3 revenue miss",
            summary="Management lowered FY outlook below consensus.",
            available_at_utc=datetime(2026, 12, 9, 13, 0, tzinfo=UTC),
            source="wire", relation_channel="direct_issuer",
        ),
        NewsArticleRecord(
            event_id="ev_ebet_1", ticker="EBET",
            headline="EBET beats EPS estimates and raises full-year guidance",
            summary="Strong revenue growth topped analyst expectations.",
            available_at_utc=datetime(2026, 12, 9, 13, 0, tzinfo=UTC),
            source="wire", relation_channel="direct_issuer",
        ),
    ]
    return screener, bars, si_df, news


def test_live_shadow_scores_all_three_cohorts_and_finra_dtc_causality(tmp_path: Path) -> None:
    bundle_dir, shadow_dir = tmp_path / "bundle", tmp_path / "shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()

    result = run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        midcap_config=MidcapLiquidRunConfig(max_finra_days_to_cover=10.0),
        sp500_config=Sp500TwoSignalRunConfig(enable_vix_panic_shield=True),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
    )
    assert result["research_only"] is True and result["actionable"] is False
    assert result["fillability_guard"]["admitted"] is False
    assert result["verification"]["verified"] is True and result["verification"]["has_live_scores"] is True

    snap_dir = shadow_dir / "2026-12-09"
    ls_df = pd.read_parquet(snap_dir / LIVE_SCORES_FILENAME)
    for data in ls_df["catalyst_news_signal_json"]:
        context = json.loads(data)["market_context"]
        if context:
            assert context["research_only"] and not context["actionable"]
            assert context["as_of_utc"].startswith("2026-12-09")
    assert set(ls_df["cohort"].unique()) == set(THREE_COHORT_NAMES)
    assert all(ls_df["actionable"] == False)  # noqa: E712
    assert float(ls_df["ref_close_usd"].max()) < 1000.0
    assert (ls_df["max_unfavorable_gap_pct"] == DEFAULT_MAX_UNFAVORABLE_GAP_PCT).all()
    assert (ls_df["max_chase_gap_pct"] == DEFAULT_MAX_CHASE_GAP_PCT).all()
    assert "entry_limit_price" not in ls_df.columns

    sp_rows = ls_df.loc[ls_df["cohort"] == "sp500"].set_index("ticker")
    assert bool(sp_rows.loc["SP10", "overnight_earnings_binary"]) is True
    assert sp_rows.loc["SP10", "upcoming_earnings_date"] == "2026-12-10"
    assert sp_rows.loc["SP10", "combined_signal_action"] == "AVOID_OVERNIGHT_BINARY"
    assert sp_rows.loc["SP09", "combined_signal_action"] == "BUY"

    mc_rows = ls_df.loc[ls_df["cohort"] == "midcap_liquid"].set_index("ticker")
    assert "BIOT" not in mc_rows.index
    assert mc_rows.loc["HDTC", "combined_signal_action"] == "VETO_HIGH_DTC"
    assert bool(mc_rows.loc["HDTC", "finra_dtc_veto"]) is True
    assert float(mc_rows.loc["HDTC", "finra_days_to_cover"]) == pytest.approx(14.2)
    assert pd.isna(mc_rows.loc["FUTD", "finra_days_to_cover"])
    assert mc_rows.loc["FUTD", "finra_dtc_veto"] is None
    assert mc_rows.loc["FUTD", "combined_signal_action"] != "VETO_HIGH_DTC"
    mid_json = json.loads((snap_dir / "midcap_liquid.json").read_text(encoding="utf-8"))
    assert "HDTC" not in [c["ticker"] for c in mid_json["candidates"]]

    ce_rows = ls_df.loc[ls_df["cohort"] == "catalyst_earnings"].set_index("ticker")
    assert ce_rows.loc["EBET", "combined_signal_action"] == "BUY_PULLBACK_EARNINGS_CONFIRMATION"
    assert ce_rows.loc["ECUT", "combined_signal_action"] == "VETO_NEGATIVE_CATALYST"
    assert ce_rows.loc["EUPM", "combined_signal_action"] == "AVOID_OVERNIGHT_BINARY"


def test_forward_exclusions_strict_causality(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    _create_synthetic_bundle(bundle_dir)
    excl_path = tmp_path / "exclusions.toml"
    excl_path.write_text(
        'schema_version = "market_predictor.run_config.v1"\nrun_type = "exclusions"\n'
        '[[exclusions]]\ncik = "0001013462"\nticker = "SP09"\nexcluded_from_date = 2026-12-09\nreason_code = "delisted_acquired"\n'
        '[[exclusions]]\ncik = "0001013463"\nticker = "SP08"\nexcluded_from_date = 2026-12-15\nreason_code = "delisted_acquired"\n',
        encoding="utf-8",
    )
    screener, bars, si_df, news = _make_fixture_universe()
    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=tmp_path / "shadow",
        decision_date="2026-12-09", recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        exclusions_config=excl_path, finviz_df=screener, bars_df=bars,
        sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)], short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
    )
    ls_df = pd.read_parquet(tmp_path / "shadow" / "2026-12-09" / LIVE_SCORES_FILENAME)
    sp_tickers = set(ls_df.loc[ls_df["cohort"] == "sp500", "ticker"])
    assert "SP09" not in sp_tickers
    assert "SP08" in sp_tickers


def test_macro_2of3_stress_and_vix_panic_overrides(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()
    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=tmp_path / "shadow",
        decision_date="2026-12-09", recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        midcap_config=MidcapLiquidRunConfig(macro_stress_shield_mode="macro_2of3", defensive_asset="SPY"),
        sp500_config=Sp500TwoSignalRunConfig(enable_vix_panic_shield=True, defensive_asset="SPY"),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), True, True, True, None, {}), news_articles=news,
    )
    ls_df = pd.read_parquet(tmp_path / "shadow" / "2026-12-09" / LIVE_SCORES_FILENAME)
    sp_df, mc_df = ls_df.loc[ls_df["cohort"] == "sp500"], ls_df.loc[ls_df["cohort"] == "midcap_liquid"]
    assert (sp_df["combined_signal_action"] == "SELL_MACRO_PANIC").all() and (sp_df["target_weight"] == 0.0).all()
    assert (mc_df["combined_signal_action"] == "PARK_SPY_STRESS").all() and (mc_df["target_weight"] == 0.0).all()

    # When 1d VIX backwardation is True but Macro 2-of-3 is False: sp500 panics, midcap_liquid stays invested!
    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=tmp_path / "shadow_vix_only",
        decision_date="2026-12-09", recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        midcap_config=MidcapLiquidRunConfig(macro_stress_shield_mode="macro_2of3", defensive_asset="SPY"),
        sp500_config=Sp500TwoSignalRunConfig(enable_vix_panic_shield=True, defensive_asset="SPY"),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, True, True, None, {}), news_articles=news,
    )
    ls2 = pd.read_parquet(tmp_path / "shadow_vix_only" / "2026-12-09" / LIVE_SCORES_FILENAME)
    sp2, mc2 = ls2.loc[ls2["cohort"] == "sp500"], ls2.loc[ls2["cohort"] == "midcap_liquid"]
    assert (sp2["combined_signal_action"] == "SELL_MACRO_PANIC").all()
    assert not (mc2["combined_signal_action"] == "SELL_MACRO_PANIC").any()
    assert (mc2["combined_signal_action"] == "BUY").any()


def test_pre_entry_clock_fail_closed_and_retrospective_opt_in(tmp_path: Path) -> None:
    bundle_dir, shadow_dir = tmp_path / "bundle", tmp_path / "shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()
    post_open_utc = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="Pre-entry clock violation"):
        run_live_three_cohort_shadow(
            root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir,
            decision_date="2026-12-09", recorded_at_utc=post_open_utc, allow_retrospective_replay=False,
            finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
            short_interest_df=si_df,
            macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
        )
    assert not (shadow_dir / "2026-12-09").exists()

    replay = run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir,
        decision_date="2026-12-09", recorded_at_utc=post_open_utc, allow_retrospective_replay=True,
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
    )
    assert replay["verification"]["verified"] is True and replay["macro_regime_summary"]["retrospective_replay"] is True


def test_live_scores_tamper_and_service_monitor_live_vs_historical(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "data" / "research" / "research_lane" / "models" / "three_cohort_v1"
    shadow_dir = tmp_path / "data" / "research" / "research_lane" / "three_cohort_shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()
    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir,
        decision_date="2026-12-09", recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
    )
    svc = ThreeCohortResearchService(tmp_path, bundle_dir=bundle_dir, shadow_dir=shadow_dir)

    latest = svc.latest_shadow(cohort="midcap_liquid", top_k=5)
    assert latest["research_only"] is True and latest["actionable"] is False
    cand0 = latest["ranked_candidates"][0]
    for field in EXECUTION_GUARDRAIL_FIELDS:
        assert field in cand0
    assert cand0["max_unfavorable_gap_pct"] == DEFAULT_MAX_UNFAVORABLE_GAP_PCT
    assert cand0["max_chase_gap_pct"] == DEFAULT_MAX_CHASE_GAP_PCT
    assert cand0["ref_close_usd"] is not None and cand0["ref_close_usd"] > 0.0

    live_mon = svc.monitor(
        cohort="midcap_liquid",
        positions=[{"ticker": "MC08", "entry_date": "2026-12-01"}],
        watchlist=["HDTC", "FUTD", "ZZZZ"],
        session_date=None,
    )
    assert live_mon["source_mode"] == "live_shadow_snapshot" and live_mon["session_date"] == "2026-12-09"
    assert live_mon["research_only"] is True and live_mon["actionable"] is False
    wl = {r["ticker"]: r for r in live_mon["monitored_watchlist"]}
    assert wl["HDTC"]["combined_signal_action"] == "VETO_HIGH_DTC" and wl["HDTC"]["finra_dtc_veto"] is True
    assert wl["FUTD"]["finra_dtc_veto"] is None
    assert wl["ZZZZ"]["status"] == "out_of_universe"

    hist_mon = svc.monitor(cohort="sp500", positions=[], watchlist=["HIST1"], session_date=date(2024, 2, 8))
    assert hist_mon["session_date"] == "2024-02-08" and "source_mode" not in hist_mon
    assert hist_mon["monitored_watchlist"][0]["status"] == "monitored"

    ls_path = shadow_dir / "2026-12-09" / LIVE_SCORES_FILENAME
    orig = ls_path.read_bytes()
    ls_path.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 tamper"):
        verify_shadow_snapshot(shadow_dir / "2026-12-09")
    with pytest.raises(ResearchModelUnavailableError):
        svc.monitor(cohort="midcap_liquid", positions=[], watchlist=["HDTC"], session_date=None)
    ls_path.write_bytes(orig)
    assert verify_shadow_snapshot(shadow_dir / "2026-12-09")["verified"] is True


def test_finviz_millions_scaling_and_cli_live_mode_dispatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df_mil = pd.DataFrame([
        {"ticker": "AAPL", "market_cap_usd": 5_119_251.46},
        {"ticker": "A", "market_cap_usd": 51_505.16},
        {"ticker": "MID1", "market_cap_usd": 4_500.0},
    ])
    norm_mil, audit_mil = load_finviz_screener(tmp_path, date(2026, 12, 9), finviz_df=df_mil)
    assert audit_mil["market_cap_unit_scaled_from_millions"] is True
    assert float(norm_mil.loc[norm_mil["ticker"] == "MID1", "market_cap_usd"].iloc[0]) == pytest.approx(4.5e9)

    df_micro = pd.DataFrame([{"ticker": "MIC1", "market_cap_usd": 10_000_000.0}, {"ticker": "MIC2", "market_cap_usd": 5_000_000.0}])
    norm_micro, audit_micro = load_finviz_screener(tmp_path, date(2026, 12, 9), finviz_df=df_micro)
    assert audit_micro["market_cap_unit_scaled_from_millions"] is False
    assert float(norm_micro.loc[0, "market_cap_usd"]) == pytest.approx(10_000_000.0)

    df_usd = pd.DataFrame([{"ticker": "MID1", "market_cap_usd": 4_500_000_000.0}])
    norm_usd, audit_usd = load_finviz_screener(tmp_path, date(2026, 12, 9), finviz_df=df_usd)
    assert audit_usd["market_cap_unit_scaled_from_millions"] is False
    assert float(norm_usd.loc[0, "market_cap_usd"]) == pytest.approx(4.5e9)

    captured: dict[str, Any] = {}

    def _stub_live(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "decision_date": "2026-12-09", "intended_entry_date": "2026-12-10",
            "bundle_manifest_sha256": "a" * 64, "snapshot_dir": str(tmp_path / "2026-12-09"),
            "fillability_guard": {"admitted": False},
        }

    def _stub_verify(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "verified": True, "snapshot_manifest_sha256": "b" * 64,
            "candidate_counts": {c: 1 for c in THREE_COHORT_NAMES}, "has_live_scores": True,
        }

    cli_args = ["--mode", "live", "--decision-date", "2026-12-09", "--no-fetch-live-bars"]
    rc = main(cli_args, run_live_scorer=_stub_live, verify_snapshot=_stub_verify)
    assert rc == 0 and captured["decision_date"] == "2026-12-09" and captured["fetch_live_bars"] is False
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "live" and out["research_only"] is True and out["actionable"] is False


def test_live_shadow_fails_closed_on_missing_bars_and_missing_finra_dtc(tmp_path: Path) -> None:
    bundle_dir, shadow_dir = tmp_path / "bundle", tmp_path / "shadow"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()
    # Drop SIP bars for MC08 (partial outage) and add a huge Finviz target_price trap
    bars_partial = bars.loc[bars["symbol"] != "MC08"].copy()
    screener.loc[screener["ticker"] == "MC08", "target_price"] = 9999.0

    result = run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=shadow_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        midcap_config=MidcapLiquidRunConfig(max_finra_days_to_cover=10.0),
        sp500_config=Sp500TwoSignalRunConfig(enable_vix_panic_shield=True),
        finviz_df=screener, bars_df=bars_partial, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
    )
    assert result["macro_regime_summary"]["bundle_scorer_parity"] is True
    assert result["macro_regime_summary"]["scorer_identity"] == {
        "sp500": "three_cohort_v1:sp500_continuous_momentum_two_signal",
        "midcap_liquid": "three_cohort_v1:stage2_bn_sec_ridge",
        "catalyst_earnings": "live_structured_big_double_beat_advisory_v1",
    }
    ls_df = pd.read_parquet(shadow_dir / "2026-12-09" / LIVE_SCORES_FILENAME)
    mc = ls_df.loc[ls_df["cohort"] == "midcap_liquid"].set_index("ticker")
    assert "MC08" not in mc.index
    assert mc.loc["FUTD", "combined_signal_action"] != "BUY"
    assert float(mc.loc["FUTD", "target_weight"]) == 0.0
    weighted = mc.loc[mc["target_weight"] > 0.0]
    assert weighted["median_dollar_volume_20d"].notna().all()
    assert weighted["atr_14_pct"].notna().all()
    assert weighted["finra_days_to_cover"].notna().all()

    # Stale bars (missing decision-day bar) must not receive positive weights either
    bars_stale = bars.loc[bars["date"] < date(2026, 12, 9)].copy()
    stale_dir = tmp_path / "shadow_stale"
    run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=stale_dir, decision_date="2026-12-09",
        recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
        finviz_df=screener, bars_df=bars_stale, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
        short_interest_df=si_df,
        macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}), news_articles=news,
    )
    stale_ls = pd.read_parquet(stale_dir / "2026-12-09" / LIVE_SCORES_FILENAME)
    assert (stale_ls["target_weight"] == 0.0).all()

    # Invalid observed_at_utc in Finviz screener must fail closed
    bad_ts_df = pd.DataFrame([{"ticker": "AAPL", "market_cap_usd": 3e12, "observed_at_utc": "not-a-timestamp"}])
    with pytest.raises(Exception, match="missing or invalid observed_at_utc"):
        load_finviz_screener(
            tmp_path, date(2026, 12, 9), finviz_df=bad_ts_df, next_entry_open_utc=datetime(2026, 12, 10, 14, 30, tzinfo=UTC)
        )


def test_alpaca_bars_fetcher_bisects_failed_batch_to_isolate_bad_symbol() -> None:
    from market_predictor.collection.free_feeds.alpaca_bars_fetcher import fetch_alpaca_trailing_daily_bars
    from market_predictor.sources.alpaca import AlpacaBarsPage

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


def test_unseen_issuer_cv_targets_are_invariant_to_heldout_outcome_poison() -> None:
    import numpy as np

    from market_predictor.cohorts.training.contracts import (
        BASE_CROSS_SECTIONAL_FEATURE_NAMES,
        SEC_CROSS_SECTIONAL_FEATURE_NAMES,
        CrossSectionalDataset,
    )
    from market_predictor.cohorts.training.cross_sectional_fitters import run_cross_sectional_ablation
    from market_predictor.modeling.purged_cv import generate_issuer_group_splits

    rng = np.random.default_rng(7)
    dates = [f"2022-0{(i % 9) + 1}-15" for i in range(10)]
    issuers = [f"cik:{j:010d}" for j in range(15)]
    dec_d, ent_d, ext_d, sids, tks, cohs, secs = [], [], [], [], [], [], []
    for d_idx, d_iso in enumerate(dates):
        for j, sid in enumerate(issuers):
            dec_d.append(d_iso)
            ent_d.append(d_iso)
            ext_d.append(f"2023-0{(d_idx % 9) + 1}-15")
            sids.append(sid)
            tks.append(f"T{j:02d}")
            cohs.append("midcap_liquid")
            secs.append("Technology" if j % 2 == 0 else "Industrials")
    n = len(dec_d)
    base_f = rng.normal(size=(n, len(BASE_CROSS_SECTIONAL_FEATURE_NAMES)))
    sec_f = rng.normal(size=(n, len(SEC_CROSS_SECTIONAL_FEATURE_NAMES)))
    fwd = rng.normal(0.01, 0.05, size=n)
    spy = np.full(n, 0.005, dtype=np.float64)
    eq24 = rng.normal(size=n)
    beta = rng.uniform(0.6, 1.5, size=n)
    ivol = rng.uniform(0.01, 0.04, size=n)

    def _mk(fwd_arr: np.ndarray) -> CrossSectionalDataset:
        return CrossSectionalDataset(
            horizon_sessions=21, decision_dates=tuple(dec_d), entry_dates=tuple(ent_d), exit_dates=tuple(ext_d),
            security_ids=tuple(sids), tickers=tuple(tks), cohorts=tuple(cohs), sectors=tuple(secs),
            binary_biotech=np.zeros(n, dtype=bool), midcap_5b_eligible=np.ones(n, dtype=bool),
            base_features=base_f, sec_features=sec_f, log_market_cap=np.full(n, 22.0),
            equal_rank_24=eq24, forward_returns=fwd_arr, spy_returns=spy, entry_unadjusted_prices=np.full(n, 50.0),
            base_feature_names=BASE_CROSS_SECTIONAL_FEATURE_NAMES, sec_feature_names=SEC_CROSS_SECTIONAL_FEATURE_NAMES,
            sessions_calendar=tuple(sorted(set(dec_d + ext_d))), stage1_beta_neutral=eq24, beta_252d=beta, idio_vol_60d=ivol,
        )

    folds = generate_issuer_group_splits(tuple(sids), n_splits=3)
    heldout_idx = folds[0].val_indices
    fwd_poisoned = fwd.copy()
    fwd_poisoned[heldout_idx] = 999.0

    clean = run_cross_sectional_ablation(_mk(fwd), n_splits=3, min_stocks_per_date=3)
    poisoned = run_cross_sectional_ablation(_mk(fwd_poisoned), n_splits=3, min_stocks_per_date=3)
    for model_key in ("ridge_base", "stage2_bn_sec_ridge"):
        np.testing.assert_allclose(
            clean[model_key].oos_unseen_issuer_scores[heldout_idx],
            poisoned[model_key].oos_unseen_issuer_scores[heldout_idx],
            rtol=0.0,
            atol=1e-12,
        )
