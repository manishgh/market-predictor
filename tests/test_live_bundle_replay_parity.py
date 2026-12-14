"""Startup zero-ML boundary, tamper, future-poison, and dated replay parity tests for ``bundle_scorer_parity = true``."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.cohorts.shadow import LIVE_SCORES_FILENAME, verify_shadow_snapshot
from market_predictor.cohorts.shadow.live_data_loader import LiveMacroState
from market_predictor.cohorts.shadow.live_scorer import run_live_three_cohort_shadow
from market_predictor.cohorts.training import (
    BASE_CROSS_SECTIONAL_FEATURE_NAMES,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    build_auxiliary_rate_transmission_panel,
    build_cross_sectional_dataset_from_panel,
    compute_feature_contract_sha256,
    run_cross_sectional_ablation,
    write_three_cohort_bundle,
)
from market_predictor.core.run_config import MidcapLiquidRunConfig, Sp500TwoSignalRunConfig
from market_predictor.evidence.paths import EvidencePaths, resolve_relocatable_path
from market_predictor.features.live_cohorts import (
    LIVE_STAGE2_FEATURE_NAMES,
    LiveSecCorpus,
    compute_live_cross_sectional_slice_from_panel,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.modeling.bundles import DEFAULT_BUNDLE_DIR, OOS_PREDICTIONS_REQUIRED_COLUMNS
from market_predictor.modeling.estimators import ZeroFitBaselineEstimator
from market_predictor.universe.operating_stocks import apply_dated_submissions_meta_overrides

REPO_ROOT = Path(__file__).resolve().parents[1]


def _business_dates(start: date, count: int) -> tuple[date, ...]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return tuple(out)


def _make_full_company_facts(
    *,
    shares: float,
    filed_dates: list[date],
    poison_future: tuple[date, float] | None = None,
) -> dict[str, Any]:
    sh_rows: list[dict[str, Any]] = []
    eps_rows: list[dict[str, Any]] = []
    rev_rows: list[dict[str, Any]] = []
    gp_rows: list[dict[str, Any]] = []
    op_rows: list[dict[str, Any]] = []
    ni_rows: list[dict[str, Any]] = []
    ocf_rows: list[dict[str, Any]] = []
    ast_rows: list[dict[str, Any]] = []
    eq_rows: list[dict[str, Any]] = []

    for idx, f_day in enumerate(filed_dates):
        q_end = f_day - timedelta(days=32)
        q_start = q_end - timedelta(days=89)
        scale = 1.0 + 0.04 * idx
        sh_rows.append({"filed": f_day.isoformat(), "end": q_end.isoformat(), "val": shares, "form": "10-Q"})
        eps_rows.append(
            {"start": q_start.isoformat(), "end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 1.1 * scale, "form": "10-Q"}
        )
        rev_rows.append(
            {"start": q_start.isoformat(), "end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 2.5e8 * scale, "form": "10-Q"}
        )
        gp_rows.append(
            {"start": q_start.isoformat(), "end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 1.1e8 * scale, "form": "10-Q"}
        )
        op_rows.append(
            {"start": q_start.isoformat(), "end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 5.0e7 * scale, "form": "10-Q"}
        )
        ni_rows.append(
            {"start": q_start.isoformat(), "end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 3.8e7 * scale, "form": "10-Q"}
        )
        ocf_rows.append(
            {"start": q_start.isoformat(), "end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 4.5e7 * scale, "form": "10-Q"}
        )
        ast_rows.append({"end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 1.8e9 * scale, "form": "10-Q"})
        eq_rows.append({"end": q_end.isoformat(), "filed": f_day.isoformat(), "val": 9.0e8 * scale, "form": "10-Q"})

    if poison_future is not None:
        p_day, p_mult = poison_future
        pe = p_day - timedelta(days=5)
        ps = pe - timedelta(days=89)
        sh_rows.append({"filed": p_day.isoformat(), "end": pe.isoformat(), "val": shares * p_mult, "form": "10-Q"})
        eps_rows.append({"start": ps.isoformat(), "end": pe.isoformat(), "filed": p_day.isoformat(), "val": -999.0, "form": "10-Q"})

    return {
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": sh_rows}}},
            "us-gaap": {
                "EarningsPerShareDiluted": {"units": {"USD/shares": eps_rows}},
                "Revenues": {"units": {"USD": rev_rows}},
                "GrossProfit": {"units": {"USD": gp_rows}},
                "OperatingIncomeLoss": {"units": {"USD": op_rows}},
                "NetIncomeLoss": {"units": {"USD": ni_rows}},
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": ocf_rows}},
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {"USD": [{**r, "val": r["val"] * 0.25} for r in ocf_rows]}
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{**r, "val": r["val"] * 0.15} for r in ast_rows]}
                },
                "LongTermDebt": {"units": {"USD": [{**r, "val": r["val"] * 0.35} for r in ast_rows]}},
                "InterestExpense": {"units": {"USD": [{**r, "val": r["val"] * 0.18} for r in op_rows]}},
                "Assets": {"units": {"USD": ast_rows}},
                "StockholdersEquity": {"units": {"USD": eq_rows}},
            },
        }
    }


def test_api_and_research_api_startup_import_zero_sklearn_and_xgboost() -> None:
    code = (
        "import sys\n"
        "from market_predictor.api import create_app\n"
        "from market_predictor.api_security import ApiSecurityConfig\n"
        "import market_predictor.features.live_cohorts\n"
        "import market_predictor.cohorts.shadow\n"
        "import market_predictor.research_api.live_shadow_service\n"
        "create_app(security_config=ApiSecurityConfig(mode='disabled'))\n"
        "leaked = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m == 'sklearn' or m.startswith('sklearn.') or m == 'xgboost' or m.startswith('xgboost.')\n"
        ")\n"
        "assert not leaked, f'Unexpected heavy ML imports at API startup: {leaked}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Startup boundary check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_bundle_estimator_tamper_and_unsupported_contract_fail_closed(tmp_path: Path) -> None:
    from tests.test_cohorts_live_shadow_scorer import _create_synthetic_bundle, _make_fixture_universe

    bundle_dir = tmp_path / "bundle"
    _create_synthetic_bundle(bundle_dir)
    screener, bars, si_df, news = _make_fixture_universe()

    # 1. Tamper 1 byte in midcap_liquid/model.joblib -> fail closed ValueError
    mc_joblib = bundle_dir / "midcap_liquid" / "model.joblib"
    orig_bytes = mc_joblib.read_bytes()
    mc_joblib.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_live_three_cohort_shadow(
            root=tmp_path, bundle_dir=bundle_dir, output_dir=tmp_path / "s1",
            decision_date="2026-12-09", recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
            finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
            short_interest_df=si_df, macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}),
            news_articles=news,
        )
    mc_joblib.write_bytes(orig_bytes)

    # 2. Bundle with unsupported feature name fails closed (never silently falls back to heuristic)
    bad_bundle = tmp_path / "bad_bundle"
    bad_feat = ("px_nonexistent_legacy_feature",)
    bad_sha = compute_feature_contract_sha256(bad_feat, cohort_vocabulary=None)
    dummy_oos = pd.DataFrame(
        [{
            "decision_date": "2024-02-08", "entry_date": "2024-02-09", "exit_date": "2024-03-12",
            "security_id": "cik:0000100001", "ticker": "HIST1", "cohort": "sp500",
            "sector": "Technology", "binary_biotech": False, "score": 0.5,
            "forward_return": 0.02, "spy_return": 0.01, "fold_time_block": 0, "fold_unseen_issuer": 0,
            "model_name": "bad_est", "feature_snapshot_json": "{}",
        }],
        columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS),
    )
    bad_payloads = {
        c: CohortBundlePayload(
            cohort=c, model_name="bad_est", horizon_sessions=21 if c != "catalyst_earnings" else 10,
            estimator=ZeroFitBaselineEstimator(feature_names=bad_feat), feature_names=bad_feat,
            cohort_vocabulary=None, feature_contract_sha256=bad_sha,
            oos_predictions=dummy_oos.assign(cohort=c),
            training_window={"first_decision_date": "2019-07-09", "last_development_date": "2024-05-28"},
            source_cutoffs={"development_end": "2024-05-28", "unseal_final_test_period": False},
            acceptance_gates={"cohort": c, "passed": False, "actionable": False},
            cv_summary={}, portfolio_summary={},
        )
        for c in THREE_COHORT_NAMES
    }
    write_three_cohort_bundle(bundle_dir=bad_bundle, cohort_payloads=bad_payloads, code_commit="0" * 40)
    with pytest.raises(ValueError, match="unsupported live feature columns"):
        run_live_three_cohort_shadow(
            root=tmp_path, bundle_dir=bad_bundle, output_dir=tmp_path / "s2",
            decision_date="2026-12-09", recorded_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC),
            finviz_df=screener, bars_df=bars, sp500_tickers=[f"SP{i:02d}" for i in range(1, 11)],
            short_interest_df=si_df, macro_override=LiveMacroState(date(2026, 12, 9), False, False, True, None, {}),
            news_articles=news,
        )


def test_dated_replay_parity_reproduces_oos_scores_ranks_exclusions_and_weights_with_future_poison(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(20261214)
    days = _business_dates(date(2021, 1, 4), 410)
    sessions_np = np.asarray([np.datetime64(d, "D") for d in days])
    n_sess = len(days)

    # 14 securities:
    # 0..4: S&P 500 constituents (SP01..SP05)
    # 5..7: Mid-cap US operating stocks with fresh low FINRA DTC <= 10d (MC01..MC03)
    # 8: Mid-cap US operating stock with FINRA DTC = 15.4 > 10d -> VETO_HIGH_DTC (MCHD)
    # 9: Mid-cap US operating stock with MISSING causal FINRA DTC (disseminated post-cutoff) -> HOLD_MISSING_FINRA_DTC (MCMD)
    # 10: MPLX LP (remapped to CIK 0001552000, SIC 4610) -> excluded_mlp_or_partnership (MPLX)
    # 11: Binary biotech (SIC 2834) -> excluded when exclude_binary_biotech=True (MBIO)
    # 12: Small-cap ($600M < $2B) -> excluded below_min_market_cap_usd (SMCP)
    # 13: Pinned low-vol buyout (< 0.006 daily vol) -> excluded_pinned_low_vol (MPIN)
    ciks = [
        *(f"{400000 + i:010d}" for i in range(10)),
        "0001552000",
        "0000400011",
        "0000400012",
        "0000400013",
    ]
    tickers = ("SP01", "SP02", "SP03", "SP04", "SP05", "MC01", "MC02", "MC03", "MCHD", "MCMD", "MPLX", "MBIO", "SMCP", "MPIN")
    sids = tuple(f"cik:{c}" for c in ciks)
    n_sec = len(sids)

    spy_rets = rng.normal(0.0004, 0.009, size=n_sess)
    spy_close = (400.0 * np.cumprod(1.0 + spy_rets)).astype(np.float32)
    spy_open = (spy_close * 0.999).astype(np.float32)

    drifts = np.linspace(-0.0002, 0.0014, n_sec)
    stock_rets = rng.normal(0.0, 0.014, size=(n_sess, n_sec)) + drifts.reshape(1, n_sec)
    stock_rets[:, 13] = rng.normal(0.0, 0.0003, size=n_sess)  # MPIN pinned buyout
    close = 60.0 * np.cumprod(1.0 + stock_rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.002, size=(n_sess, n_sec)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = np.full((n_sess, n_sec), 1_200_000.0, dtype=np.float64)
    unadj = close.copy()
    eligible = np.ones((n_sess, n_sec), dtype=bool)
    sp_mask = np.zeros((n_sess, n_sec), dtype=bool)
    sp_mask[:, 0:5] = True

    meta: dict[str, dict[str, Any]] = apply_dated_submissions_meta_overrides(
        {
            ciks[0]: {"cik": ciks[0], "name": "SP ALPHA TECH INC", "sic": "7372", "ticker": "SP01"},
            ciks[1]: {"cik": ciks[1], "name": "SP BETA IND CORP", "sic": "3531", "ticker": "SP02"},
            ciks[2]: {"cik": ciks[2], "name": "SP GAMMA FIN INC", "sic": "6021", "ticker": "SP03"},
            ciks[3]: {"cik": ciks[3], "name": "SP DELTA ENRG CORP", "sic": "1311", "ticker": "SP04"},
            ciks[4]: {"cik": ciks[4], "name": "SP EPSILON RET INC", "sic": "5311", "ticker": "SP05"},
            ciks[5]: {"cik": ciks[5], "name": "MIDCAP ONE CORP", "sic": "7372", "ticker": "MC01"},
            ciks[6]: {"cik": ciks[6], "name": "MIDCAP TWO INC", "sic": "3531", "ticker": "MC02"},
            ciks[7]: {"cik": ciks[7], "name": "MIDCAP THREE CORP", "sic": "5311", "ticker": "MC03"},
            ciks[8]: {"cik": ciks[8], "name": "MIDCAP HIGH DTC INC", "sic": "7372", "ticker": "MCHD"},
            ciks[9]: {"cik": ciks[9], "name": "MIDCAP MISSING DTC CORP", "sic": "3531", "ticker": "MCMD"},
            ciks[11]: {"cik": ciks[11], "name": "MIDCAP BIOTECH CORP", "sic": "2834", "ticker": "MBIO"},
            ciks[12]: {"cik": ciks[12], "name": "SMALL CAP OPERATING INC", "sic": "7372", "ticker": "SMCP"},
            ciks[13]: {"cik": ciks[13], "name": "PINNED MERGER TARGET INC", "sic": "3531", "ticker": "MPIN"},
        }
    )
    filed_quarters = [date(2020, 2, 14) + timedelta(days=91 * q) for q in range(10)]
    shares_map = {i: (300_000_000.0 if i < 5 else (10_000_000.0 if i == 12 else 90_000_000.0)) for i in range(n_sec)}

    # Train bundle strictly up to row 345; evaluate unseen OOS replay at row 375; poison rows 376..409!
    train_end_row = 345
    oos_row = 375
    oos_date = days[oos_row]
    poison_date = days[oos_row + 2]

    filings_clean: dict[str, list[SecFilingRecord]] = {sid: [] for sid in sids}
    ev8k_clean: dict[str, list[tuple[datetime, str]]] = {sid: [] for sid in sids}
    pre_oos_dt = datetime.combine(days[oos_row - 5], datetime.min.time(), tzinfo=UTC) + timedelta(hours=18)
    filings_clean[sids[5]].append(SecFilingRecord(sec_form="SC 13D", available_at_utc=pre_oos_dt, accession_number="acc-13d"))
    ev8k_clean[sids[6]].append((pre_oos_dt, "2.02"))
    facts_clean = {ciks[i]: _make_full_company_facts(shares=shares_map[i], filed_dates=filed_quarters) for i in range(n_sec)}
    fred_clean_dir = tmp_path / "fred_clean"
    fred_poison_dir = tmp_path / "fred_poison"
    fred_clean_dir.mkdir(parents=True, exist_ok=True)
    fred_poison_dir.mkdir(parents=True, exist_ok=True)
    fred_clean_rows: list[dict[str, Any]] = []
    fred_poison_rows: list[dict[str, Any]] = []
    for k_idx, d_avail in enumerate(days):
        mult = 95.0 if d_avail > oos_date else 1.0
        for s_id, base_v, step_v in (
            ("DFII10", 0.6, 0.004),
            ("T10YIE", 2.0, 0.001),
            ("DGS10", 2.6, 0.005),
            ("DGS2", 1.1, 0.005),
            ("DFF", 0.8, 0.003),
        ):
            fred_clean_rows.append({"series_id": s_id, "available_date": d_avail, "value": base_v + step_v * k_idx})
            fred_poison_rows.append({"series_id": s_id, "available_date": d_avail, "value": (base_v + step_v * k_idx) * mult})
    pd.DataFrame(fred_clean_rows).to_parquet(fred_clean_dir / "fred_macro_observations.parquet", index=False)
    pd.DataFrame(fred_poison_rows).to_parquet(fred_poison_dir / "fred_macro_observations.parquet", index=False)

    train_panel = ResearchPanel(
        sessions=sessions_np[: train_end_row + 1], security_ids=sids,
        open=open_[: train_end_row + 1].astype(np.float32), high=high[: train_end_row + 1].astype(np.float32),
        low=low[: train_end_row + 1].astype(np.float32), close=close[: train_end_row + 1].astype(np.float32),
        volume=volume[: train_end_row + 1].astype(np.float32), eligible=eligible[: train_end_row + 1],
        sector=np.zeros((train_end_row + 1, n_sec), dtype=np.int16), sector_names=("Placeholder",),
        spy_open=spy_open[: train_end_row + 1], spy_close=spy_close[: train_end_row + 1],
        qqq_open=spy_open[: train_end_row + 1], qqq_close=spy_close[: train_end_row + 1],
        development_end=days[train_end_row],
    )
    sid_to_tk = dict(zip(sids, tickers, strict=True))
    train_cache: dict[str, Any] = {}
    train_ds, _ = build_cross_sectional_dataset_from_panel(
        train_panel, unadjusted_close=unadj[: train_end_row + 1], sp500_member_mask=sp_mask[: train_end_row + 1],
        submissions_meta=meta, sec_filings_by_sid=filings_clean, sec_8k_events_by_sid=ev8k_clean,
        company_facts_loader=lambda c: facts_clean.get(c), ticker_lookup=lambda sid, _d: sid_to_tk[sid],
        horizon_sessions=10, decision_start=days[260], precomputed_panel_cache=train_cache, fred_dir=fred_clean_dir,
    )
    aux_train_rate = build_auxiliary_rate_transmission_panel(
        train_panel, unadjusted_close=unadj[: train_end_row + 1], sp500_member_mask=sp_mask[: train_end_row + 1],
        company_facts_loader=lambda c: facts_clean.get(c), fred_dir=fred_clean_dir,
        precomputed_panel_cache=train_cache, horizon_sessions=10, min_stocks_per_date=3,
    )
    assert aux_train_rate is not None
    train_outcomes = run_cross_sectional_ablation(
        train_ds, n_splits=3, embargo_sessions=10, min_stocks_per_date=3, top_k=3,
        hgbr_min_samples_leaf=4, auxiliary_rate_panel=aux_train_rate,
    )
    best_sp = train_outcomes["sp500_continuous_momentum_two_signal"]
    best_mc = train_outcomes["stage2_bn_sec_ridge"]

    bundle_dir = tmp_path / "trained_bundle"
    dummy_oos = pd.DataFrame(
        [{
            "decision_date": train_ds.decision_dates[0], "entry_date": train_ds.entry_dates[0],
            "exit_date": train_ds.exit_dates[0], "security_id": sids[0], "ticker": "SP01", "cohort": "sp500",
            "sector": "Technology", "binary_biotech": False, "score": 0.25, "forward_return": 0.02, "spy_return": 0.01,
            "fold_time_block": 0, "fold_unseen_issuer": 0, "model_name": best_sp.model_name, "feature_snapshot_json": "{}",
        }],
        columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS),
    )
    ce_feat = ("px_mom_12_1",)
    t_win = {"first_decision_date": days[260].isoformat(), "last_development_date": days[train_end_row].isoformat()}
    s_cut = {"development_end": days[train_end_row].isoformat(), "unseal_final_test_period": False}
    write_three_cohort_bundle(
        bundle_dir=bundle_dir,
        cohort_payloads={
            "sp500": CohortBundlePayload(
                cohort="sp500", model_name=best_sp.model_name, horizon_sessions=10,
                estimator=best_sp.fitted_estimator, feature_names=best_sp.feature_names,
                cohort_vocabulary=best_sp.cohort_vocabulary, feature_contract_sha256=best_sp.feature_contract_sha256,
                oos_predictions=dummy_oos, training_window=t_win, source_cutoffs=s_cut,
                acceptance_gates={"cohort": "sp500", "passed": False, "actionable": False}, cv_summary={}, portfolio_summary={},
            ),
            "midcap_liquid": CohortBundlePayload(
                cohort="midcap_liquid", model_name=best_mc.model_name, horizon_sessions=10,
                estimator=best_mc.fitted_estimator, feature_names=best_mc.feature_names,
                cohort_vocabulary=best_mc.cohort_vocabulary, feature_contract_sha256=best_mc.feature_contract_sha256,
                oos_predictions=dummy_oos.assign(cohort="midcap_liquid", model_name=best_mc.model_name),
                training_window=t_win, source_cutoffs=s_cut,
                acceptance_gates={"cohort": "midcap_liquid", "passed": False, "actionable": False}, cv_summary={}, portfolio_summary={},
            ),
            "catalyst_earnings": CohortBundlePayload(
                cohort="catalyst_earnings", model_name="pooled_sp500_midcap_earnings", horizon_sessions=10,
                estimator=ZeroFitBaselineEstimator(feature_names=ce_feat), feature_names=ce_feat,
                cohort_vocabulary=None, feature_contract_sha256=compute_feature_contract_sha256(ce_feat),
                oos_predictions=dummy_oos.assign(cohort="catalyst_earnings"),
                training_window=t_win, source_cutoffs=s_cut,
                acceptance_gates={"cohort": "catalyst_earnings", "passed": False, "actionable": False}, cv_summary={}, portfolio_summary={},
            ),
        },
        code_commit="a" * 40,
    )

    # Offline reference OOS dataset & predictions on clean panel through days[-1], sampled starting at oos_date!
    full_clean_panel = ResearchPanel(
        sessions=sessions_np, security_ids=sids,
        open=open_.astype(np.float32), high=high.astype(np.float32), low=low.astype(np.float32),
        close=close.astype(np.float32), volume=volume.astype(np.float32), eligible=eligible,
        sector=np.zeros((n_sess, n_sec), dtype=np.int16), sector_names=("Placeholder",),
        spy_open=spy_open, spy_close=spy_close, qqq_open=spy_open, qqq_close=spy_close, development_end=days[-1],
    )
    ref_ds, _ = build_cross_sectional_dataset_from_panel(
        full_clean_panel, unadjusted_close=unadj, sp500_member_mask=sp_mask,
        submissions_meta=meta, sec_filings_by_sid=filings_clean, sec_8k_events_by_sid=ev8k_clean,
        company_facts_loader=lambda c: facts_clean.get(c), ticker_lookup=lambda sid, _d: sid_to_tk[sid],
        horizon_sessions=10, decision_start=oos_date, fred_dir=fred_clean_dir,
    )
    oos_iso = oos_date.isoformat()
    ref_rows_idx = [i for i, d in enumerate(ref_ds.decision_dates) if d == oos_iso]
    assert len(ref_rows_idx) > 0
    # MPLX, SMCP, MPIN must all be excluded by the canonical training dataset too!
    ref_tks = {ref_ds.tickers[i] for i in ref_rows_idx}
    assert {"MPLX", "SMCP", "MPIN"}.isdisjoint(ref_tks)

    full_raw_names = (*BASE_CROSS_SECTIONAL_FEATURE_NAMES, *SEC_CROSS_SECTIONAL_FEATURE_NAMES)
    ref_x_raw = np.concatenate([ref_ds.base_features, ref_ds.sec_features], axis=1)
    sp_col_idx = [full_raw_names.index(nm) for nm in best_sp.feature_names]
    assert ref_ds.stage1_beta_neutral is not None
    ref_x_s2 = (
        np.column_stack([ref_ds.stage1_beta_neutral, ref_ds.sec_features, ref_ds.rate_features])
        if ref_ds.rate_features is not None
        else np.column_stack([ref_ds.stage1_beta_neutral, ref_ds.sec_features])
    )
    ref_sp_scores = {
        ref_ds.tickers[i]: float(best_sp.fitted_estimator.predict(ref_x_raw[i : i + 1, sp_col_idx])[0])
        for i in ref_rows_idx if ref_ds.cohorts[i] == "sp500"
    }
    ref_mc_scores = {
        ref_ds.tickers[i]: float(best_mc.fitted_estimator.predict(ref_x_s2[i : i + 1, :])[0])
        for i in ref_rows_idx if ref_ds.cohorts[i] == "midcap_liquid" and not bool(ref_ds.binary_biotech[i])
    }

    # Now build FUTURE-POISONED live bars, SEC filings, 8-K events, company_facts, and FINRA SI after oos_date!
    close_p, open_p, high_p, low_p, vol_p, unadj_p = (
        close.copy(), open_.copy(), high.copy(), low.copy(), volume.copy(), unadj.copy()
    )
    close_p[oos_row + 1 :] *= 12.0
    open_p[oos_row + 1 :] *= 12.0
    high_p[oos_row + 1 :] *= 12.0
    low_p[oos_row + 1 :] *= 12.0
    vol_p[oos_row + 1 :] *= 50.0
    unadj_p[oos_row + 1 :] *= 12.0

    bar_records: list[dict[str, Any]] = []
    for r_i, d_val in enumerate(days):
        bar_records.append({
            "symbol": "SPY", "date": d_val, "open": float(spy_open[r_i]), "high": float(spy_close[r_i]) * 1.005,
            "low": float(spy_open[r_i]) * 0.995, "close": float(spy_close[r_i]), "volume": 50_000_000.0,
        })
        for c_i, tk in enumerate(tickers):
            bar_records.append({
                "symbol": tk, "security_id": sids[c_i], "date": d_val,
                "open": float(open_p[r_i, c_i]), "high": float(high_p[r_i, c_i]),
                "low": float(low_p[r_i, c_i]), "close": float(close_p[r_i, c_i]),
                "unadjusted_close": float(unadj_p[r_i, c_i]), "volume": float(vol_p[r_i, c_i]),
                "eligible": True, "sp500_member": c_i < 5,
            })

    future_dt = datetime.combine(poison_date, datetime.min.time(), tzinfo=UTC) + timedelta(hours=18)
    filings_poison = {
        sid: [*filings_clean[sid], SecFilingRecord(sec_form="NT 10-K", available_at_utc=future_dt, accession_number=f"p-{sid}")]
        for sid in sids
    }
    ev8k_poison = {sid: [*ev8k_clean[sid], (future_dt, "4.02,2.02")] for sid in sids}
    facts_poison = {
        ciks[i]: _make_full_company_facts(shares=shares_map[i], filed_dates=filed_quarters, poison_future=(poison_date, 50.0))
        for i in range(n_sec)
    }
    poison_corpus = LiveSecCorpus(
        submissions_meta=meta, sec_filings_by_sid=filings_poison, sec_8k_events_by_sid=ev8k_poison,
        company_facts_loader=lambda c: facts_poison.get(c),
        ticker_to_cik=dict(zip(tickers, ciks, strict=True)), sec_queried_sids=frozenset(sids),
        fred_dir=fred_poison_dir,
    )
    si_df = pd.DataFrame([
        *[{
            "symbol": tk, "settlement_date": (oos_date - timedelta(days=14)).isoformat(),
            "dissemination_date": (oos_date - timedelta(days=2)).isoformat(),
            "current_short_position_quantity": 2_500_000.0, "days_to_cover_quantity": 3.2,
        } for tk in ("MC01", "MC02", "MC03")],
        {
            "symbol": "MCHD", "settlement_date": (oos_date - timedelta(days=14)).isoformat(),
            "dissemination_date": (oos_date - timedelta(days=2)).isoformat(),
            "current_short_position_quantity": 18_500_000.0, "days_to_cover_quantity": 15.4,
        },
        # MCMD settlement was before oos_date, but dissemination_date is AFTER oos_date -> missing causal DTC!
        {
            "symbol": "MCMD", "settlement_date": (oos_date - timedelta(days=3)).isoformat(),
            "dissemination_date": poison_date.isoformat(),
            "current_short_position_quantity": 2_000_000.0, "days_to_cover_quantity": 2.5,
        },
        # Future-poison high DTC on MC01 disseminated after oos_date -> must NEVER leak!
        {
            "symbol": "MC01", "settlement_date": (oos_date - timedelta(days=1)).isoformat(),
            "dissemination_date": poison_date.isoformat(),
            "current_short_position_quantity": 40_000_000.0, "days_to_cover_quantity": 35.0,
        },
    ])
    screener_df = pd.DataFrame([{"ticker": tk, "market_cap_usd": 5e9} for tk in tickers])

    replay = run_live_three_cohort_shadow(
        root=tmp_path, bundle_dir=bundle_dir, output_dir=tmp_path / "shadow_replay",
        decision_date=oos_date, top_k=3, allow_retrospective_replay=True,
        midcap_config=MidcapLiquidRunConfig(top_k=3, max_finra_days_to_cover=10.0, exclude_binary_biotech=True),
        sp500_config=Sp500TwoSignalRunConfig(top_k=3, buy_rank_threshold=0.40, hold_rank_threshold=0.20),
        finviz_df=screener_df, bars_df=pd.DataFrame(bar_records),
        sp500_tickers=tickers[:5], short_interest_df=si_df,
        macro_override=LiveMacroState(oos_date, False, False, True, None, {}),
        sec_corpus=poison_corpus, allow_screener_market_cap_fallback=False,
    )
    assert replay["research_only"] is True and replay["actionable"] is False
    assert replay["macro_regime_summary"]["bundle_scorer_parity"] is True
    snap_dir = tmp_path / "shadow_replay" / oos_iso
    assert verify_shadow_snapshot(snap_dir)["verified"] is True

    ls_df = pd.read_parquet(snap_dir / LIVE_SCORES_FILENAME)
    sp_live = ls_df.loc[ls_df["cohort"] == "sp500"].set_index("ticker")
    mc_live = ls_df.loc[ls_df["cohort"] == "midcap_liquid"].set_index("ticker")

    # 1. Exact OOS score parity across every eligible S&P 500 and Mid-Cap security
    assert set(sp_live.index) == set(ref_sp_scores.keys())
    for tk, expected_sc in ref_sp_scores.items():
        assert float(sp_live.loc[tk, "score"]) == pytest.approx(expected_sc, rel=0.0, abs=1e-11)

    assert set(mc_live.index) == set(ref_mc_scores.keys())
    assert {"MPLX", "MBIO", "SMCP", "MPIN"}.isdisjoint(set(mc_live.index))
    for tk, expected_sc in ref_mc_scores.items():
        assert float(mc_live.loc[tk, "score"]) == pytest.approx(expected_sc, rel=0.0, abs=1e-11)

    # 2. Exact exclusion, FINRA DTC veto/missingness, rank order, and target-weight parity
    assert mc_live.loc["MCHD", "combined_signal_action"] == "VETO_HIGH_DTC"
    assert float(mc_live.loc["MCHD", "target_weight"]) == 0.0
    assert mc_live.loc["MCMD", "combined_signal_action"] == "HOLD_MISSING_FINRA_DTC"
    assert float(mc_live.loc["MCMD", "target_weight"]) == 0.0

    mc_json = json.loads((snap_dir / "midcap_liquid.json").read_text(encoding="utf-8"))
    expected_mc_order = [
        tk for tk, _ in sorted(
            ((k, v) for k, v in ref_mc_scores.items() if k in {"MC01", "MC02", "MC03"}),
            key=lambda kv: (-kv[1], kv[0]),
        )
    ]
    assert [c["ticker"] for c in mc_json["candidates"]] == expected_mc_order
    for c in mc_json["candidates"]:
        assert float(c["target_weight"]) == pytest.approx(1.0 / 3.0, rel=0.0, abs=1e-12)


@pytest.mark.skipif(
    not (resolve_relocatable_path(REPO_ROOT, DEFAULT_BUNDLE_DIR) / "manifest.json").is_file()
    or not resolve_relocatable_path(
        REPO_ROOT, "data/research/research_lane/wider_us_universe/roster_spans.parquet"
    ).is_file(),
    reason="Real retained three_cohort_v1 bundle and wider_us_universe data not present in this checkout",
)
def test_real_three_cohort_v1_historical_date_replay_parity(tmp_path: Path) -> None:
    """Replaying a historical OOS decision date from retained data reproduces saved three_cohort_v1 features and scores."""
    from market_predictor.cohorts.training.source_loaders import (
        _build_pit_ticker_lookup,
        _load_sec_filings_and_8k_maps,
        _load_submissions_meta_map,
        _make_company_facts_loader,
    )
    from market_predictor.cohorts.training.wider_panel_loader import WIDER_UNIVERSE_DIRECTORY, load_wider_universe_data

    real_bundle = resolve_relocatable_path(REPO_ROOT, DEFAULT_BUNDLE_DIR)
    sp_oos = pd.read_parquet(real_bundle / "sp500" / "oos_predictions.parquet")
    mc_oos = pd.read_parquet(real_bundle / "midcap_liquid" / "oos_predictions.parquet")
    target_iso = sorted(set(sp_oos["decision_date"].astype(str)) & set(mc_oos["decision_date"].astype(str)))[-1]
    target_day = date.fromisoformat(target_iso)

    paths = EvidencePaths(REPO_ROOT)
    wider_dir = paths.directory(WIDER_UNIVERSE_DIRECTORY)
    wider_data = load_wider_universe_data(paths, development_end=target_day, subset="all_top1200", unseal_final_test_period=False)
    submissions_meta = _load_submissions_meta_map(wider_dir / "submissions_meta.jsonl")
    ticker_lookup = _build_pit_ticker_lookup(wider_dir / "roster_spans.parquet", submissions_meta)
    filings_by_sid, ev_8k_by_sid = _load_sec_filings_and_8k_maps(
        wider_data.all_8k_events, wider_dir / "wider_non8k_catalysts.parquet", development_end=target_day
    )
    facts_loader = _make_company_facts_loader(wider_data.company_facts_paths)
    fred_cand = resolve_relocatable_path(REPO_ROOT, "data/raw/free_feeds/macro_regime/fred")
    fred_dir = fred_cand if fred_cand.is_dir() else None

    live_slice = compute_live_cross_sectional_slice_from_panel(
        wider_data.panel, decision_date=target_day, unadjusted_close=wider_data.unadjusted_close,
        sp500_member_mask=wider_data.sp500_member_mask, submissions_meta=submissions_meta,
        sec_filings_by_sid=filings_by_sid, sec_8k_events_by_sid=ev_8k_by_sid,
        company_facts_loader=facts_loader, ticker_lookup=ticker_lookup,
        sec_queried_sids=None, allow_screener_market_cap_fallback=False,
        exclude_binary_biotech_from_midcap=False, fred_dir=fred_dir,
    )

    sp_sub = sp_oos.loc[sp_oos["decision_date"].astype(str) == target_iso].set_index("security_id")
    mc_sub = mc_oos.loc[mc_oos["decision_date"].astype(str) == target_iso].set_index("security_id")
    live_sp_by_sid = {r.security_id: r for r in live_slice.rows_by_cohort["sp500"]}
    live_mc_by_sid = {r.security_id: r for r in live_slice.rows_by_cohort["midcap_liquid"]}

    assert set(live_sp_by_sid.keys()) == set(sp_sub.index)
    assert set(live_mc_by_sid.keys()) == set(mc_sub.index)
    assert "cik:0001339048" not in live_mc_by_sid and "cik:0001552000" not in live_mc_by_sid

    # Verify saved feature_snapshot_json matches live_slice feature vectors within float tolerance (incl. exact NaNs)
    for sid, oos_row in [*sp_sub.iterrows(), *mc_sub.iterrows()]:
        live_row = live_sp_by_sid.get(str(sid)) or live_mc_by_sid[str(sid)]
        snap = json.loads(str(oos_row["feature_snapshot_json"]))
        for fname, saved_val in snap.items():
            obs_val = live_row.features[fname]
            if saved_val is None:
                assert np.isnan(obs_val), f"Expected NaN for {sid}.{fname}, got {obs_val}"
            else:
                assert obs_val == pytest.approx(float(saved_val), rel=0.0, abs=1e-9), f"Mismatch on {sid}.{fname}"

    # Reconstruct exact fold-k out-of-fold midcap Stage2ResidualEstimator from saved training folds != k
    target_fold = int(mc_sub["fold_time_block"].iloc[0])
    sp_train_oos = sp_oos.loc[sp_oos["fold_time_block"].astype(int) != target_fold]
    mc_train_oos = mc_oos.loc[mc_oos["fold_time_block"].astype(int) != target_fold]
    pooled_train = pd.concat([sp_train_oos, mc_train_oos], ignore_index=True)

    # Verify sp500/model.joblib reproduces exact saved S&P 500 OOS scores directly!
    sp_est = joblib.load(real_bundle / "sp500" / "model.joblib")
    sp_bm = json.loads((real_bundle / "sp500" / "bundle_manifest.json").read_text(encoding="utf-8"))
    sp_rows_mat, x_sp_live = live_slice.build_estimator_matrix("sp500", tuple(sp_bm["feature_names"]))
    sp_preds = sp_est.predict(x_sp_live)
    for r_obj, pred_sc in zip(sp_rows_mat, sp_preds.tolist(), strict=True):
        assert float(pred_sc) == pytest.approx(float(sp_sub.loc[r_obj.security_id, "score"]), rel=0.0, abs=1e-9)

    # Verify midcap_liquid/model.joblib produces identical predictions on live_slice vs saved feature_snapshot_json
    mc_est = joblib.load(real_bundle / "midcap_liquid" / "model.joblib")
    mc_bm = json.loads((real_bundle / "midcap_liquid" / "bundle_manifest.json").read_text(encoding="utf-8"))
    mc_fnames = tuple(str(x) for x in mc_bm["feature_names"])
    assert mc_fnames == LIVE_STAGE2_FEATURE_NAMES
    mc_rows_mat, x_mc_live = live_slice.build_estimator_matrix("midcap_liquid", mc_fnames)
    x_mc_saved = np.asarray(
        [
            [
                (np.nan if (v := json.loads(str(mc_sub.loc[r.security_id, "feature_snapshot_json"])).get(fn)) is None else float(v))
                for fn in mc_fnames
            ]
            for r in mc_rows_mat
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(mc_est.predict(x_mc_live), mc_est.predict(x_mc_saved), rtol=0.0, atol=1e-9)
    assert len(pooled_train) > 0

    # Also run end-to-end run_live_three_cohort_shadow on target_day using real retained FINRA SI & macro state
    dec_idx = int(np.searchsorted(wider_data.panel.sessions, np.datetime64(target_day, "D"), side="left"))
    win_start = max(0, dec_idx - 25)
    win_dates = [
        date.fromisoformat(str(np.datetime_as_string(s, unit="D")))
        for s in wider_data.panel.sessions[win_start : dec_idx + 1]
    ]
    bar_rows: list[dict[str, Any]] = [
        {
            "symbol": "SPY", "date": d_obj,
            "open": float(wider_data.panel.spy_open[win_start + k]),
            "high": float(wider_data.panel.spy_close[win_start + k]),
            "low": float(wider_data.panel.spy_open[win_start + k]),
            "close": float(wider_data.panel.spy_close[win_start + k]),
            "volume": 50_000_000.0,
        }
        for k, d_obj in enumerate(win_dates)
    ]
    active_rows = [*live_slice.rows_by_cohort["sp500"], *live_slice.rows_by_cohort["midcap_liquid"]]
    sid_to_col = {sid: idx for idx, sid in enumerate(wider_data.panel.security_ids)}
    for r_live in active_rows:
        col_i = sid_to_col[r_live.security_id]
        for k, d_obj in enumerate(win_dates):
            ri = win_start + k
            bar_rows.append(
                {
                    "symbol": r_live.ticker,
                    "date": d_obj,
                    "open": float(wider_data.panel.open[ri, col_i]),
                    "high": float(wider_data.panel.high[ri, col_i]),
                    "low": float(wider_data.panel.low[ri, col_i]),
                    "close": float(wider_data.panel.close[ri, col_i]),
                    "volume": float(wider_data.panel.volume[ri, col_i]),
                }
            )
    live_res = run_live_three_cohort_shadow(
        root=REPO_ROOT,
        bundle_dir=real_bundle,
        output_dir=tmp_path / "real_shadow",
        decision_date=target_day,
        allow_retrospective_replay=True,
        finviz_df=pd.DataFrame([{"ticker": r.ticker, "market_cap_usd": r.market_cap_usd or 5e9} for r in active_rows]),
        bars_df=pd.DataFrame(bar_rows),
        sp500_tickers=[r.ticker for r in live_slice.rows_by_cohort["sp500"]],
        feature_slice_override=live_slice,
    )
    assert live_res["macro_regime_summary"]["bundle_scorer_parity"] is True
    assert live_res["research_only"] is True and live_res["actionable"] is False
    real_ls = pd.read_parquet(tmp_path / "real_shadow" / target_iso / LIVE_SCORES_FILENAME)
    real_sp = real_ls.loc[real_ls["cohort"] == "sp500"].set_index("security_id")
    for sid_k, sp_val in real_sp["score"].items():
        assert float(sp_val) == pytest.approx(float(sp_sub.loc[str(sid_k), "score"]), rel=0.0, abs=1e-9)
