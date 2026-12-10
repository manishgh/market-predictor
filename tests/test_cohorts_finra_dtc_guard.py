"""Causality, future-poison, fail-closed, paired portfolio, and shadow provenance tests for FINRA DTC guard."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.shadow import (
    run_shadow_smoke_check_from_bundle,
    verify_shadow_snapshot,
)
from market_predictor.cohorts.training import (
    evaluate_cross_sectional_portfolios,
    load_causal_midcap_dtc_veto_keys,
)
from market_predictor.cohorts.training.contracts import CrossSectionalDataset, ModelCVOutcome
from market_predictor.cohorts.training.short_interest_guard_loader import (
    CONSOLIDATED_SI_DIR,
    DEFAULT_CONSOLIDATED_SI_REL_PATH,
    FREE_FEEDS_FINRA_SHORT_DIR,
    UNAVAILABLE_REASON_CORRUPT,
    UNAVAILABLE_REASON_MISSING,
    UNAVAILABLE_REASON_NO_COVERAGE,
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


def test_load_causal_midcap_dtc_veto_keys_fail_closed_missing_corrupt_and_no_coverage(tmp_path: Path) -> None:
    d_list = [date(2024, 5, 1), date(2024, 5, 15)]

    # 1. Missing directory/file -> free_feeds_finra_si_missing
    veto_keys, audit = load_causal_midcap_dtc_veto_keys(tmp_path / "absent", decision_dates=d_list)
    assert veto_keys == frozenset() and audit["available"] is False and audit["reason"] == UNAVAILABLE_REASON_MISSING

    # 2. Single corrupt parquet bytes -> free_feeds_finra_si_corrupt_or_invalid
    corrupt_root = tmp_path / "corrupt"
    corrupt_path = corrupt_root / DEFAULT_CONSOLIDATED_SI_REL_PATH
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"not-a-valid-parquet-file")
    v_corrupt, a_corrupt = load_causal_midcap_dtc_veto_keys(corrupt_root, decision_dates=d_list)
    assert v_corrupt == frozenset() and a_corrupt["available"] is False and a_corrupt["reason"] == UNAVAILABLE_REASON_CORRUPT

    # 3. Multi-file with 1 valid + 1 corrupt parquet -> fail closed (NEVER silently drop corrupt file)
    mixed_corrupt_root = tmp_path / "mixed_corrupt"
    mc_dir = mixed_corrupt_root / CONSOLIDATED_SI_DIR
    mc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{
            "symbol": "MC1", "settlement_date": date(2024, 4, 15), "dissemination_date": date(2024, 4, 24),
            "current_short_position_quantity": 5_000_000.0, "days_to_cover_quantity": 15.0,
        }]
    ).to_parquet(mc_dir / "midcap_consolidated_si_2019_2024.parquet", index=False)
    (mc_dir / "midcap_consolidated_si_2024_2026.parquet").write_bytes(b"corrupt-bytes")
    v_mc, a_mc = load_causal_midcap_dtc_veto_keys(mixed_corrupt_root, decision_dates=d_list)
    assert v_mc == frozenset() and a_mc["available"] is False and a_mc["reason"] == UNAVAILABLE_REASON_CORRUPT

    # 4. Missing required columns (dissemination_date or days_to_cover) -> free_feeds_finra_si_corrupt_or_invalid
    missing_dissem = tmp_path / "missing_dissem.parquet"
    pd.DataFrame(
        [{"symbol": "MC1", "settlement_date": date(2024, 4, 15), "current_short_position_quantity": 5e6, "days_to_cover_quantity": 15.0}]
    ).to_parquet(missing_dissem, index=False)
    v_md, a_md = load_causal_midcap_dtc_veto_keys(tmp_path, decision_dates=d_list, short_interest_parquet=missing_dissem)
    assert v_md == frozenset() and a_md["available"] is False and a_md["reason"] == UNAVAILABLE_REASON_CORRUPT

    missing_dtc = tmp_path / "missing_dtc.parquet"
    pd.DataFrame(
        [{
            "symbol": "MC1", "settlement_date": date(2024, 4, 15),
            "dissemination_date": date(2024, 4, 24), "current_short_position_quantity": 5e6,
        }]
    ).to_parquet(missing_dtc, index=False)
    v_mdtc, a_mdtc = load_causal_midcap_dtc_veto_keys(tmp_path, decision_dates=d_list, short_interest_parquet=missing_dtc)
    assert v_mdtc == frozenset() and a_mdtc["available"] is False and a_mdtc["reason"] == UNAVAILABLE_REASON_CORRUPT

    # 5. Zero coverage: (a) all dissemination_date > max(decision_dates) and (b) all-NaN DTC -> free_feeds_finra_si_no_coverage
    future_only = tmp_path / "future_only.parquet"
    pd.DataFrame(
        [{
            "symbol": "MC1", "settlement_date": date(2024, 5, 31), "dissemination_date": date(2024, 6, 11),
            "current_short_position_quantity": 5_000_000.0, "days_to_cover_quantity": 18.0,
        }]
    ).to_parquet(future_only, index=False)
    v_fut, a_fut = load_causal_midcap_dtc_veto_keys(tmp_path, decision_dates=d_list, short_interest_parquet=future_only)
    assert v_fut == frozenset() and a_fut["available"] is False and a_fut["reason"] == UNAVAILABLE_REASON_NO_COVERAGE

    all_nan_dtc = tmp_path / "all_nan_dtc.parquet"
    pd.DataFrame(
        [{
            "symbol": "MC1", "settlement_date": date(2024, 4, 15), "dissemination_date": date(2024, 4, 24),
            "current_short_position_quantity": 5_000_000.0, "days_to_cover_quantity": float("nan"),
        }]
    ).to_parquet(all_nan_dtc, index=False)
    v_nan, a_nan = load_causal_midcap_dtc_veto_keys(tmp_path, decision_dates=d_list, short_interest_parquet=all_nan_dtc)
    assert v_nan == frozenset() and a_nan["available"] is False and a_nan["reason"] == UNAVAILABLE_REASON_NO_COVERAGE

    # 6. Invalid threshold rejected fail-closed
    for bad_thr in (0.0, -2.0, True, float("nan")):
        with pytest.raises(ValueError, match="max_days_to_cover"):
            load_causal_midcap_dtc_veto_keys(tmp_path, decision_dates=d_list, max_days_to_cover=bad_thr)


def test_load_causal_midcap_dtc_veto_keys_mixed_schema_multifile_and_collector_fallback(tmp_path: Path) -> None:
    # Multi-file consolidated directory with mixed schemas:
    # File 1 uses current_short_position_quantity + days_to_cover_quantity;
    # File 2 uses short_interest_shares + days_to_cover -> BOTH must be preserved!
    multi_root = tmp_path / "multi"
    c_dir = multi_root / CONSOLIDATED_SI_DIR
    c_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{
            "symbol": "MC1", "settlement_date": date(2024, 4, 15), "dissemination_date": date(2024, 4, 26),
            "current_short_position_quantity": 8_000_000.0, "days_to_cover_quantity": 12.0,
        }]
    ).to_parquet(c_dir / "midcap_consolidated_si_2019_2024.parquet", index=False)
    pd.DataFrame(
        [{
            "symbol": "MC2", "settlement_date": date(2024, 6, 14), "dissemination_date": date(2024, 6, 26),
            "short_interest_shares": 9_000_000.0, "days_to_cover": 15.5,
        }]
    ).to_parquet(c_dir / "midcap_consolidated_si_2024_2026.parquet", index=False)

    vetos, audit = load_causal_midcap_dtc_veto_keys(
        multi_root, decision_dates=[date(2024, 5, 1), date(2024, 7, 1)], max_days_to_cover=10.0
    )
    assert audit["available"] is True and audit["row_count"] == 2 and len(audit["source_paths"]) == 2
    assert ("2024-05-01", "MC1") in vetos and ("2024-05-01", "MC2") not in vetos
    assert ("2024-07-01", "MC1") in vetos and ("2024-07-01", "MC2") in vetos

    # Canonical collector fallback: data/raw/free_feeds/finra_short/short_interest/<date>/equity_short_interest.parquet
    coll_root = tmp_path / "collector"
    coll_path = coll_root / FREE_FEEDS_FINRA_SHORT_DIR / "short_interest" / "2026-12-09" / "equity_short_interest.parquet"
    coll_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{
            "symbol": "MC9", "settlement_date": date(2026, 11, 30), "dissemination_date": date(2026, 12, 11),
            "current_short_position_quantity": 4_000_000.0, "days_to_cover_quantity": 13.0,
        }]
    ).to_parquet(coll_path, index=False)
    c_vetos, c_audit = load_causal_midcap_dtc_veto_keys(coll_root, decision_dates=[date(2026, 12, 11)], max_days_to_cover=10.0)
    assert c_audit["available"] is True and ("2026-12-11", "MC9") in c_vetos


def test_load_causal_midcap_dtc_veto_keys_causality_future_poison_and_fallback(tmp_path: Path) -> None:
    clean_root = tmp_path / "clean"
    fallback_path = clean_root / FREE_FEEDS_FINRA_SHORT_DIR / "short_interest_2024.parquet"
    fallback_path.parent.mkdir(parents=True, exist_ok=True)

    base_rows = [
        {"symbol": "mc1", "settlement_date": date(2024, 4, 15), "dissemination_date": date(2024, 4, 26),
         "current_short_position_quantity": 3_000_000.0, "days_to_cover": 6.0},
        {"symbol": "mc1", "settlement_date": date(2024, 4, 30), "dissemination_date": date(2024, 5, 13),
         "current_short_position_quantity": 7_250_000.0, "days_to_cover": 14.5},
        {"symbol": "MC2", "settlement_date": date(2024, 4, 15), "dissemination_date": date(2024, 4, 26),
         "current_short_position_quantity": 5_000_000.0, "days_to_cover": 10.0},
        {"symbol": "MC3", "settlement_date": date(2024, 4, 15), "dissemination_date": date(2024, 4, 26),
         "current_short_position_quantity": 1_000_000.0, "days_to_cover": float("nan")},
    ]
    pd.DataFrame(base_rows).to_parquet(fallback_path, index=False)

    # On 2024-05-06 (AFTER 2024-04-30 settlement, BEFORE 2024-05-13 dissemination), MC1 must NOT be vetoed!
    dec_dates = [date(2024, 4, 26), date(2024, 5, 6), date(2024, 5, 13), date(2024, 5, 24)]
    veto_clean, audit_clean = load_causal_midcap_dtc_veto_keys(clean_root, decision_dates=dec_dates, max_days_to_cover=10.0)

    assert audit_clean["available"] is True and audit_clean["reason"] is None
    assert audit_clean["row_count"] == 4 and audit_clean["covered_decision_date_count"] == 4
    assert audit_clean["veto_pair_count"] == 2 and len(audit_clean["input_sha256"]) == 1
    assert ("2024-04-26", "MC1") not in veto_clean
    assert ("2024-05-06", "MC1") not in veto_clean  # strict dissemination_date causality!
    assert ("2024-05-13", "MC1") in veto_clean and ("2024-05-24", "MC1") in veto_clean
    assert ("2024-05-13", "MC2") not in veto_clean and ("2024-05-13", "MC3") not in veto_clean

    # Future-poison invariance: mutate/add rows with dissemination_date > cutoff (2024-05-13)
    poison_root = tmp_path / "poison"
    poison_path = poison_root / FREE_FEEDS_FINRA_SHORT_DIR / "short_interest_2024.parquet"
    poison_path.parent.mkdir(parents=True, exist_ok=True)
    poison_rows = list(base_rows) + [
        {"symbol": "MC2", "settlement_date": date(2024, 5, 15), "dissemination_date": date(2024, 5, 24),
         "current_short_position_quantity": 25_000_000.0, "days_to_cover": 45.0},
        {"symbol": "MC3", "settlement_date": date(2024, 5, 15), "dissemination_date": date(2024, 5, 24),
         "current_short_position_quantity": 18_000_000.0, "days_to_cover": 30.0},
    ]
    pd.DataFrame(poison_rows).to_parquet(poison_path, index=False)

    veto_poison, audit_poison = load_causal_midcap_dtc_veto_keys(poison_root, decision_dates=dec_dates, max_days_to_cover=10.0)
    assert audit_poison["available"] is True
    cutoff_iso = "2024-05-13"
    assert {k for k in veto_clean if k[0] <= cutoff_iso} == {k for k in veto_poison if k[0] <= cutoff_iso}
    assert {k for k in veto_poison if k[0] > cutoff_iso} != {k for k in veto_clean if k[0] > cutoff_iso}


def test_paired_portfolio_dtc_veto_excludes_crowded_candidates_and_preserves_baselines() -> None:
    sessions = tuple(ts.date().isoformat() for ts in pd.bdate_range(start=date(2024, 1, 2), periods=75))
    sids = ("cik:0000000001", "cik:0000000002", "cik:0000000003", "cik:0000000004")
    tickers = ("SP1", "SP2", "MC1", "MC2")

    rng = np.random.default_rng(19)
    spy_close = 400.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.007, size=len(sessions)))
    close_prices = 50.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.010, size=(len(sessions), 4)), axis=0)
    close_prices[2:45, 2] *= np.linspace(1.0, 0.60, 43)
    close_prices[2:45, 3] *= np.linspace(1.0, 1.25, 43)

    # Deliberately set entry_date = sessions[i + 1] != decision_date = sessions[i] to verify exact decision_date match!
    triples = [(idx, j, sid) for idx in (0, 21, 42) for j, sid in enumerate(sids)]
    r_coh = tuple("sp500" if j < 2 else "midcap_liquid" for _, j, _ in triples)
    n = len(triples)
    empty_rep = cast(CVEvaluationReport, object())
    dataset = CrossSectionalDataset(
        horizon_sessions=21,
        decision_dates=tuple(sessions[i] for i, _, _ in triples),
        entry_dates=tuple(sessions[i + 1] for i, _, _ in triples),
        exit_dates=tuple(sessions[i + 22] for i, _, _ in triples),
        security_ids=tuple(sid for _, _, sid in triples),
        tickers=tuple(tickers[j] for _, j, _ in triples),
        cohorts=r_coh, sectors=tuple("Information Technology" for _ in triples),
        binary_biotech=np.zeros(n, dtype=bool),
        midcap_5b_eligible=np.asarray([c == "midcap_liquid" for c in r_coh], dtype=bool),
        base_features=np.zeros((n, 1), dtype=np.float64), sec_features=np.zeros((n, 1), dtype=np.float64),
        log_market_cap=np.full(n, 22.0, dtype=np.float64), equal_rank_24=np.zeros(n, dtype=np.float64),
        forward_returns=np.asarray([close_prices[i + 22, j] / close_prices[i + 1, j] - 1.0 for i, j, _ in triples]),
        spy_returns=np.asarray([spy_close[i + 22] / spy_close[i + 1] - 1.0 for i, _, _ in triples]),
        entry_unadjusted_prices=np.asarray([close_prices[i + 1, j] for i, j, _ in triples]),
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

    common_kwargs: dict[str, Any] = {
        "sim_sessions": sessions, "sim_spy_close": spy_close, "security_ids": sids, "sim_close": close_prices,
        "cs_21_dataset": dataset, "best_sp500": cv_out, "best_midcap": cv_out, "best_pooled": cv_out,
        "sp500_mask": sp500_mask, "mid2b_mask": mid_mask, "mid5b_mask": mid_mask, "settlements": (),
        "vix_backwardation_dates": frozenset(), "macro_2of3_stress_dates": frozenset({sessions[43]}),
    }

    without_dtc = evaluate_cross_sectional_portfolios(**common_kwargs, midcap_dtc_veto_keys=None)
    assert "core_70_spy_30_midcap_buffered_macro_2of3_dtc_veto" not in without_dtc

    veto_keys = frozenset({(sessions[0], "MC1"), (sessions[21], "MC1")})
    with_dtc = evaluate_cross_sectional_portfolios(**common_kwargs, midcap_dtc_veto_keys=veto_keys)

    base_macro_no_dtc = without_dtc["core_70_spy_30_midcap_buffered_macro_2of3_shield"]
    base_macro_with_dtc = with_dtc["core_70_spy_30_midcap_buffered_macro_2of3_shield"]
    dtc_out = with_dtc["core_70_spy_30_midcap_buffered_macro_2of3_dtc_veto"]

    assert base_macro_no_dtc.sensitivity is not None and base_macro_with_dtc.sensitivity is not None
    assert dtc_out.portfolio_complete is True and dtc_out.sensitivity is not None
    assert base_macro_no_dtc.sensitivity.base.total_return == base_macro_with_dtc.sensitivity.base.total_return
    assert dtc_out.config == base_macro_with_dtc.config and dtc_out.cost_model == base_macro_with_dtc.cost_model
    assert "cik:0000000003" in base_macro_with_dtc.sensitivity.base.issuer_pnl_usd
    assert "cik:0000000003" not in dtc_out.sensitivity.base.issuer_pnl_usd
    assert dtc_out.sensitivity.base.total_return > base_macro_with_dtc.sensitivity.base.total_return


def test_shadow_policy_provenance_dtc_roundtrip_legacy_compat_and_tamper(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    _write_minimal_bundle(bundle_dir)

    res = run_shadow_smoke_check_from_bundle(
        bundle_dir, tmp_path / "shadow_with_dtc", top_k=1,
        midcap_config=MidcapLiquidRunConfig(max_finra_days_to_cover=12.5),
        sp500_config=Sp500TwoSignalRunConfig(),
    )
    expected = {
        "midcap_macro_shield_mode": "macro_2of3",
        "midcap_max_finra_days_to_cover": 12.5,
        "sp500_defensive_asset": "SPY",
    }
    assert res["policy_provenance"] == expected and res["verification"]["policy_provenance"] == expected

    res_none = run_shadow_smoke_check_from_bundle(
        bundle_dir, tmp_path / "shadow_no_dtc", top_k=1,
        midcap_config=MidcapLiquidRunConfig(max_finra_days_to_cover=None),
    )
    assert res_none["policy_provenance"] == {"midcap_macro_shield_mode": "macro_2of3"}

    snap_dir = Path(res["snapshot_dir"])
    manifest_path = snap_dir / "_manifest.json"
    orig_manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    legacy_no_prov = dict(orig_manifest)
    legacy_no_prov.pop("policy_provenance", None)
    manifest_path.write_text(json.dumps(legacy_no_prov), encoding="utf-8")
    v_legacy_none = verify_shadow_snapshot(snap_dir)
    assert v_legacy_none["verified"] is True and "policy_provenance" not in v_legacy_none

    legacy_partial = dict(orig_manifest)
    legacy_partial["policy_provenance"] = {"midcap_macro_shield_mode": "macro_2of3"}
    manifest_path.write_text(json.dumps(legacy_partial), encoding="utf-8")
    v_legacy_part = verify_shadow_snapshot(snap_dir)
    assert v_legacy_part["verified"] is True and v_legacy_part["policy_provenance"] == {"midcap_macro_shield_mode": "macro_2of3"}

    # Fail-closed tamper rejection for invalid midcap_max_finra_days_to_cover values (incl. False, NaN, Infinity)
    for bad_val in (None, 0.0, -1.0, True, False, float("nan"), float("inf"), "10"):
        tampered = dict(orig_manifest)
        tampered["policy_provenance"] = {
            "midcap_macro_shield_mode": "macro_2of3",
            "midcap_max_finra_days_to_cover": bad_val,
        }
        manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="policy_provenance|Invalid midcap_max_finra_days_to_cover"):
            verify_shadow_snapshot(snap_dir)
