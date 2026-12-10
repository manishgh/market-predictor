"""Causality, future-poison, paired portfolio, and shadow provenance tests for macro 2-of-3 shield."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.shadow import main as shadow_cli_main
from market_predictor.cohorts.shadow import (
    run_shadow_smoke_check_from_bundle,
    verify_shadow_snapshot,
)
from market_predictor.cohorts.training.cohort_portfolios import evaluate_cross_sectional_portfolios
from market_predictor.cohorts.training.contracts import CrossSectionalDataset, ModelCVOutcome
from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_ETFS_DIR,
    FREE_FEEDS_MACRO_FRED_DIR,
    load_macro_2of3_stress_dates,
)
from market_predictor.core.run_config import MidcapLiquidRunConfig, Sp500TwoSignalRunConfig
from market_predictor.modeling.bundles import (
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    compute_feature_contract_sha256,
    write_three_cohort_bundle,
)
from market_predictor.modeling.estimators import ZeroFitBaselineEstimator
from market_predictor.modeling.purged_cv import CVEvaluationReport

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_macro_feeds(root: Path, days: list[date], *, poison_after: date | None = None) -> Path:
    etfs_dir = root / FREE_FEEDS_MACRO_ETFS_DIR
    fred_dir = root / FREE_FEEDS_MACRO_FRED_DIR
    vix_path = root / "data/research/research_lane/cboe_vol_indices/cboe_daily.parquet"
    etfs_dir.mkdir(parents=True, exist_ok=True)
    fred_dir.mkdir(parents=True, exist_ok=True)
    vix_path.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[float]] = {k: [] for k in ("HYG", "IEF", "RSP", "SPY", "oas", "yc", "vix", "vix3m")}
    for i, d in enumerate(days):
        stress = 58 <= i <= 63
        poison = poison_after is not None and d > poison_after
        rows["HYG"].append(55.0 if poison else (70.0 if stress else 80.0 + 0.02 * i))
        rows["IEF"].append(110.0 if poison else (98.0 if stress else 95.0))
        rows["RSP"].append(110.0 if poison else (150.0 if stress else 165.0 + 0.05 * i))
        rows["SPY"].append(500.0 + 0.1 * i)
        rows["oas"].append(14.0 if poison else (4.2 if stress else 3.2))
        rows["yc"].append(-3.0 if poison else 0.4)
        rows["vix"].append(75.0 if poison else (26.0 if stress else 15.0))
        rows["vix3m"].append(19.0 if (stress or poison) else 17.5)
    iso = [d.isoformat() for d in days]
    for sym in ("HYG", "IEF", "RSP", "SPY"):
        pd.DataFrame({"symbol": sym, "session_date": iso, "available_date": iso, "close": rows[sym]}).to_parquet(
            etfs_dir / f"{sym.lower()}_daily.parquet", index=False
        )
    for sid, fname, key in (("BAMLH0A0HYM2", "bamlh0a0hym2.parquet", "oas"), ("T10Y2Y", "t10y2y.parquet", "yc")):
        pd.DataFrame({"series_id": sid, "observation_date": iso, "available_date": iso, "value": rows[key]}).to_parquet(
            fred_dir / fname, index=False
        )
    pd.DataFrame({"session_date": iso, "vix": rows["vix"], "vix3m": rows["vix3m"]}).to_parquet(vix_path, index=False)
    return vix_path


def _write_minimal_bundle(bundle_dir: Path) -> None:
    feat_names = ("px_mom_20d",)
    contract_sha = compute_feature_contract_sha256(feat_names, cohort_vocabulary=THREE_COHORT_NAMES)
    payloads: dict[str, CohortBundlePayload] = {}
    for cohort in THREE_COHORT_NAMES:
        row = {
            "decision_date": "2024-02-08", "entry_date": "2024-02-09", "exit_date": "2024-03-11",
            "security_id": f"cik:{cohort[:2]}00000001", "ticker": f"{cohort[:2].upper()}1",
            "cohort": cohort, "sector": "Information Technology", "binary_biotech": False,
            "score": 0.9, "forward_return": 0.02, "spy_return": 0.01,
            "fold_time_block": 0, "fold_unseen_issuer": 0, "model_name": f"test_{cohort}",
            "feature_snapshot_json": json.dumps({"px_mom_20d": 0.2}),
        }
        payloads[cohort] = CohortBundlePayload(
            cohort=cohort, model_name=f"test_{cohort}",
            horizon_sessions=10 if cohort == "catalyst_earnings" else 21,
            estimator=ZeroFitBaselineEstimator(feature_names=feat_names),
            feature_names=feat_names, cohort_vocabulary=THREE_COHORT_NAMES,
            feature_contract_sha256=contract_sha,
            oos_predictions=pd.DataFrame([row], columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS)),
            training_window={"first_decision_date": "2019-07-09", "last_development_date": "2024-05-28"},
            source_cutoffs={"development_end": "2024-05-28", "unseal_final_test_period": False},
            acceptance_gates={"cohort": cohort, "passed": False, "actionable": False},
            cv_summary={}, portfolio_summary={},
        )
    write_three_cohort_bundle(
        bundle_dir=bundle_dir, cohort_payloads=payloads,
        code_commit="0" * 40, created_at_utc="2026-12-08T12:00:00+00:00",
    )


def test_load_macro_2of3_stress_dates_missing_partial_and_corrupt_etfs(tmp_path: Path) -> None:
    d_list = [date(2024, 5, 1), date(2024, 5, 2)]
    dates, meta = load_macro_2of3_stress_dates(tmp_path / "absent", d_list)
    assert dates == frozenset() and meta["available"] is False and meta["reason"] == "free_feeds_etfs_missing"

    # Partial ETF directory (SPY valid, HYG missing date column) -> fail closed as incomplete
    partial_root = tmp_path / "partial"
    etfs_dir = partial_root / FREE_FEEDS_MACRO_ETFS_DIR
    etfs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["SPY"], "available_date": ["2024-05-01"], "close": [500.0]}).to_parquet(
        etfs_dir / "spy_daily.parquet", index=False
    )
    pd.DataFrame({"symbol": ["HYG"], "close": [77.0]}).to_parquet(etfs_dir / "hyg_daily.parquet", index=False)

    p_dates, p_meta = load_macro_2of3_stress_dates(partial_root, d_list)
    assert p_dates == frozenset()
    assert p_meta["available"] is False
    assert p_meta["reason"] == "free_feeds_etfs_incomplete"
    assert p_meta["etf_symbols_loaded"] == ["SPY"]
    assert p_meta["missing_etf_symbols"] == ["HYG", "IEF", "RSP"]


def test_load_macro_2of3_stress_dates_future_poison_invariance(tmp_path: Path) -> None:
    days = [ts.date() for ts in pd.bdate_range(start=date(2024, 1, 2), periods=80)]
    cutoff = days[64]
    clean_vix = _write_synthetic_macro_feeds(tmp_path / "clean", days, poison_after=None)
    poison_vix = _write_synthetic_macro_feeds(tmp_path / "poison", days, poison_after=cutoff)

    clean_dates, clean_meta = load_macro_2of3_stress_dates(tmp_path / "clean", days, vix_parquet=clean_vix)
    poison_dates, poison_meta = load_macro_2of3_stress_dates(tmp_path / "poison", days, vix_parquet=poison_vix)

    assert clean_meta["available"] is True and poison_meta["available"] is True
    cutoff_iso = cutoff.isoformat()
    clean_pre = {d for d in clean_dates if d <= cutoff_iso}
    poison_pre = {d for d in poison_dates if d <= cutoff_iso}
    assert clean_pre == poison_pre and len(clean_pre) > 0
    assert {d for d in poison_dates if d > cutoff_iso} != {d for d in clean_dates if d > cutoff_iso}


def test_paired_portfolio_evaluation_runs_vix_1d_and_macro_2of3_on_identical_scores() -> None:
    sessions = tuple(ts.date().isoformat() for ts in pd.bdate_range(start=date(2024, 1, 2), periods=70))
    sids = ("cik:0000000001", "cik:0000000002", "cik:0000000003", "cik:0000000004")
    tickers = ("SP1", "SP2", "MC1", "MC2")

    rng = np.random.default_rng(7)
    spy_close = 400.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.008, size=len(sessions)))
    close_prices = 50.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=(len(sessions), 4)), axis=0)
    close_prices[22:44, 2:] *= 0.992

    triples = [(idx, j, sid) for idx in (0, 21, 42) for j, sid in enumerate(sids)]
    r_coh = tuple("sp500" if j < 2 else "midcap_liquid" for _, j, _ in triples)
    n = len(triples)
    empty_rep = cast(CVEvaluationReport, object())
    dataset = CrossSectionalDataset(
        horizon_sessions=21,
        decision_dates=tuple(sessions[i] for i, _, _ in triples),
        entry_dates=tuple(sessions[i] for i, _, _ in triples),
        exit_dates=tuple(sessions[i + 21] for i, _, _ in triples),
        security_ids=tuple(sid for _, _, sid in triples),
        tickers=tuple(tickers[j] for _, j, _ in triples),
        cohorts=r_coh, sectors=tuple("Information Technology" for _ in triples),
        binary_biotech=np.zeros(n, dtype=bool),
        midcap_5b_eligible=np.asarray([c == "midcap_liquid" for c in r_coh], dtype=bool),
        base_features=np.zeros((n, 1), dtype=np.float64),
        sec_features=np.zeros((n, 1), dtype=np.float64),
        log_market_cap=np.full(n, 22.0, dtype=np.float64),
        equal_rank_24=np.zeros(n, dtype=np.float64),
        forward_returns=np.asarray([close_prices[i + 21, j] / close_prices[i, j] - 1.0 for i, j, _ in triples]),
        spy_returns=np.asarray([spy_close[i + 21] / spy_close[i] - 1.0 for i, _, _ in triples]),
        entry_unadjusted_prices=np.asarray([close_prices[i, j] for i, j, _ in triples]),
        base_feature_names=("f0",), sec_feature_names=("s0",), sessions_calendar=sessions,
    )
    score_arr = np.asarray([1.0 - 0.1 * j for _, j, _ in triples], dtype=np.float64)
    cv_out = ModelCVOutcome(
        model_name="stage2_bn_sec_ridge", feature_names=("f0",), cohort_vocabulary=None,
        feature_contract_sha256="0" * 64, oos_time_block_scores=score_arr, oos_unseen_issuer_scores=score_arr,
        fold_time_block=np.zeros(n, dtype=np.int64), fold_unseen_issuer=np.zeros(n, dtype=np.int64),
        time_block_report=empty_rep, unseen_issuer_report=empty_rep,
    )

    sp500_mask = np.asarray([c == "sp500" for c in dataset.cohorts], dtype=bool)
    mid_mask = np.asarray([c == "midcap_liquid" for c in dataset.cohorts], dtype=bool)
    portfolios = evaluate_cross_sectional_portfolios(
        sim_sessions=sessions, sim_spy_close=spy_close, security_ids=sids, sim_close=close_prices,
        cs_21_dataset=dataset, best_sp500=cv_out, best_midcap=cv_out, best_pooled=cv_out,
        sp500_mask=sp500_mask, mid2b_mask=mid_mask, mid5b_mask=mid_mask, settlements=(),
        vix_backwardation_dates=frozenset({sessions[0]}), macro_2of3_stress_dates=frozenset({sessions[21]}),
    )

    vix_out = portfolios["core_70_spy_30_midcap_buffered_vix_shield"]
    macro_out = portfolios["core_70_spy_30_midcap_buffered_macro_2of3_shield"]
    assert vix_out.portfolio_complete is True and macro_out.portfolio_complete is True
    assert vix_out.config == macro_out.config and vix_out.cost_model == macro_out.cost_model
    assert vix_out.config.hold_rank_buffer == 50 and vix_out.config.max_binary_biotech_weight == 0.0
    assert vix_out.sensitivity is not None and macro_out.sensitivity is not None
    assert vix_out.sensitivity.base.total_return != macro_out.sensitivity.base.total_return


def test_shadow_snapshot_policy_provenance_tamper_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir = tmp_path / "bundle"
    _write_minimal_bundle(bundle_dir)

    result = run_shadow_smoke_check_from_bundle(
        bundle_dir, tmp_path / "shadow", top_k=1,
        midcap_config=MidcapLiquidRunConfig(macro_stress_shield_mode="macro_2of3"),
        sp500_config=Sp500TwoSignalRunConfig(defensive_asset="SGOV"),
    )
    expected_prov = {
        "midcap_macro_shield_mode": "macro_2of3",
        "midcap_max_finra_days_to_cover": 10.0,
        "sp500_defensive_asset": "SGOV",
    }
    assert result["policy_provenance"] == expected_prov
    assert result["verification"]["research_only"] is True and result["verification"]["actionable"] is False
    assert result["verification"]["policy_provenance"] == expected_prov

    manifest_path = Path(result["snapshot_dir"]) / "_manifest.json"
    orig_manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    for bad_prov in (None, {}, {"sp500_defensive_asset": None}, {"sp500_defensive_asset": "QQQ"}):
        tampered = dict(orig_manifest)
        tampered["policy_provenance"] = bad_prov
        manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="policy_provenance|Invalid sp500_defensive_asset"):
            verify_shadow_snapshot(Path(result["snapshot_dir"]))

    # CLI forwarding of --midcap-config and --sp500-config
    rc = shadow_cli_main(
        [
            "--bundle-dir", str(bundle_dir),
            "--output-dir", str(tmp_path / "cli_shadow"),
            "--top-k", "1",
            "--midcap-config", str(REPO_ROOT / "configs/runs/midcap_liquid.toml"),
            "--sp500-config", str(REPO_ROOT / "configs/runs/sp500_two_signal.toml"),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["research_only"] is True and summary["actionable"] is False
    assert summary["policy_provenance"] == {
        "midcap_macro_shield_mode": "macro_2of3",
        "midcap_max_finra_days_to_cover": 10.0,
        "sp500_defensive_asset": "SPY",
    }
