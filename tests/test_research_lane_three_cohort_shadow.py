"""Unit and real-bundle smoke tests for WP-D2 three-cohort shadow recorder & fillability guard."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.cohorts.shadow import (
    DEFAULT_BUNDLE_DIR,
    FILLABILITY_GUARD_SCHEMA,
    SHADOW_LOG_NAME,
    SHADOW_OBSERVATION_MODE,
    SHADOW_SNAPSHOT_SCHEMA,
    FillabilityGuardConfig,
    ProposedOrder,
    ShadowCandidateRow,
    evaluate_fillability_guard,
    main,
    record_three_cohort_shadow_snapshot,
    run_shadow_smoke_check_from_bundle,
    verify_shadow_snapshot,
)
from market_predictor.evidence.hashing import file_sha256
from market_predictor.modeling.bundles import (
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    compute_feature_contract_sha256,
    write_three_cohort_bundle,
)
from market_predictor.modeling.estimators import ZeroFitBaselineEstimator
from market_predictor.research_lane.paper_entry_audit import execution_parity_summary

# ---------------------------------------------------------------------------
# Helpers for synthetic valid 3-cohort bundles
# ---------------------------------------------------------------------------


def _make_oos_df(
    cohort: str,
    decision_date: str = "2024-02-08",
    entry_date: str = "2024-02-08",
    exit_date: str = "2024-03-11",
    *,
    include_log_dv: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx in range(1, 7):
        snap: dict[str, Any] = {"px_mom_20d": 0.1 * idx, "ind_dollar_volume_log_20": 0.05 * idx}
        if include_log_dv:
            snap["log_trailing_dollar_volume_20d"] = math.log(50_000_000.0 * idx)
        rows.append(
            {
                "decision_date": decision_date,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "security_id": f"cik:{cohort[:2]}{idx:08d}",
                "ticker": f"{cohort[:2].upper()}{idx}",
                "cohort": cohort,
                "sector": "Information Technology" if idx % 2 == 0 else "Unknown",
                "binary_biotech": idx == 6,
                "score": 1.0 - 0.1 * idx,
                "forward_return": 0.02 * idx,
                "spy_return": 0.01,
                "fold_time_block": 0,
                "fold_unseen_issuer": 0,
                "model_name": f"test_{cohort}_model",
                "feature_snapshot_json": json.dumps(snap, sort_keys=True),
            }
        )
    return pd.DataFrame(rows, columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS))


def _create_synthetic_bundle(bundle_dir: Path) -> str:
    feature_names = ("px_mom_20d", "ind_dollar_volume_log_20")
    cohort_vocab = THREE_COHORT_NAMES
    contract_sha = compute_feature_contract_sha256(feature_names, cohort_vocabulary=cohort_vocab)
    payloads: dict[str, CohortBundlePayload] = {}
    for cohort in THREE_COHORT_NAMES:
        horizon = 10 if cohort == "catalyst_earnings" else 21
        payloads[cohort] = CohortBundlePayload(
            cohort=cohort,
            model_name=f"test_{cohort}_model",
            horizon_sessions=horizon,
            estimator=ZeroFitBaselineEstimator(feature_names=feature_names),
            feature_names=feature_names,
            cohort_vocabulary=cohort_vocab,
            feature_contract_sha256=contract_sha,
            oos_predictions=_make_oos_df(cohort, include_log_dv=(cohort == "catalyst_earnings")),
            training_window={"first_decision_date": "2019-07-09", "last_development_date": "2024-05-28"},
            source_cutoffs={"development_end": "2024-05-28", "unseal_final_test_period": False},
            acceptance_gates={"cohort": cohort, "passed": False, "actionable": False},
            cv_summary={},
            portfolio_summary={},
        )
    write_three_cohort_bundle(
        bundle_dir=bundle_dir,
        cohort_payloads=payloads,
        code_commit="0" * 40,
        created_at_utc="2026-12-08T12:00:00+00:00",
    )
    return file_sha256(bundle_dir / "manifest.json")


def _make_sample_cohort_candidates() -> dict[str, tuple[ShadowCandidateRow, ...]]:
    out: dict[str, tuple[ShadowCandidateRow, ...]] = {}
    for cohort in THREE_COHORT_NAMES:
        out[cohort] = (
            ShadowCandidateRow(
                rank=1,
                security_id=f"cik:{cohort[:2]}00000001",
                ticker=f"{cohort[:2].upper()}1",
                cohort=cohort,
                sector="Information Technology",
                score=0.42,
                binary_biotech=False,
                median_dollar_volume_20d=80_000_000.0 if cohort == "catalyst_earnings" else None,
                target_weight=0.5,
                actionable=False,
            ),
            ShadowCandidateRow(
                rank=2,
                security_id=f"cik:{cohort[:2]}00000002",
                ticker=f"{cohort[:2].upper()}2",
                cohort=cohort,
                sector="Unknown",
                score=0.25,
                binary_biotech=False,
                median_dollar_volume_20d=45_000_000.0,
                target_weight=0.5,
                actionable=False,
            ),
        )
    return out


# ---------------------------------------------------------------------------
# ShadowCandidateRow & Shadow Snapshot Recorder / Verifier Tests
# ---------------------------------------------------------------------------


def test_shadow_candidate_row_enforces_actionable_false_and_explicit_missing_adv() -> None:
    with pytest.raises(ValueError, match="actionable=False"):
        ShadowCandidateRow(
            rank=1,
            security_id="cik:0000320193",
            ticker="AAPL",
            cohort="sp500",
            sector="Information Technology",
            score=0.5,
            binary_biotech=False,
            median_dollar_volume_20d=1_000_000_000.0,
            target_weight=0.2,
            actionable=True,
        )

    with pytest.raises(ValueError, match="median_dollar_volume_20d"):
        ShadowCandidateRow(
            rank=1,
            security_id="cik:0000320193",
            ticker="AAPL",
            cohort="sp500",
            sector="Information Technology",
            score=0.5,
            binary_biotech=False,
            median_dollar_volume_20d=0.0,
            target_weight=0.2,
            actionable=False,
        )


def test_shadow_snapshot_record_verify_immutability_and_log(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    shadow_dir = tmp_path / "shadow"
    bundle_sha = _create_synthetic_bundle(bundle_dir)
    candidates = _make_sample_cohort_candidates()

    # 2024-02-09 XNYS open is 14:30:00 UTC; record strictly before open.
    recorded = record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir,
        output_dir=shadow_dir,
        decision_date="2024-02-08",
        intended_entry_date="2024-02-09",
        cohort_candidates=candidates,
        recorded_at_utc=datetime(2024, 2, 8, 21, 20, 0, tzinfo=UTC),
        expected_bundle_manifest_sha256=bundle_sha,
    )

    snapshot_dir = shadow_dir / "2024-02-08"
    assert (snapshot_dir / "_manifest.json").is_file()
    for cohort in THREE_COHORT_NAMES:
        assert (snapshot_dir / f"{cohort}.json").is_file()

    assert recorded["schema"] == SHADOW_SNAPSHOT_SCHEMA
    assert recorded["research_only"] is True
    assert recorded["actionable"] is False
    assert recorded["observation_mode"] == SHADOW_OBSERVATION_MODE
    assert recorded["bundle_manifest_sha256"] == bundle_sha

    verified = verify_shadow_snapshot(snapshot_dir, expected_bundle_manifest_sha256=bundle_sha)
    assert verified["verified"] is True
    assert verified["research_only"] is True
    assert verified["actionable"] is False
    assert verified["candidate_counts"] == {c: 2 for c in THREE_COHORT_NAMES}

    # Verify JSONL audit log received exactly one valid line.
    log_lines = (shadow_dir / SHADOW_LOG_NAME).read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1
    log_obj = json.loads(log_lines[0])
    assert log_obj["decision_date"] == "2024-02-08"
    assert log_obj["actionable"] is False
    assert log_obj["bundle_manifest_sha256"] == bundle_sha

    # Immutability: second recording for the same decision_date must refuse to overwrite.
    original_manifest_bytes = (snapshot_dir / "_manifest.json").read_bytes()
    with pytest.raises(FileExistsError, match="immutable"):
        record_three_cohort_shadow_snapshot(
            bundle_dir=bundle_dir,
            output_dir=shadow_dir,
            decision_date="2024-02-08",
            intended_entry_date="2024-02-09",
            cohort_candidates=candidates,
            recorded_at_utc=datetime(2024, 2, 8, 21, 25, 0, tzinfo=UTC),
            expected_bundle_manifest_sha256=bundle_sha,
        )
    assert (snapshot_dir / "_manifest.json").read_bytes() == original_manifest_bytes


def test_shadow_snapshot_rejects_one_byte_tamper_and_governance_tamper(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    shadow_dir = tmp_path / "shadow"
    bundle_sha = _create_synthetic_bundle(bundle_dir)

    record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir,
        output_dir=shadow_dir,
        decision_date="2024-02-08",
        intended_entry_date="2024-02-09",
        cohort_candidates=_make_sample_cohort_candidates(),
        recorded_at_utc=datetime(2024, 2, 8, 21, 20, 0, tzinfo=UTC),
    )
    snapshot_dir = shadow_dir / "2024-02-08"

    # 1-byte tamper in sp500.json must fail closed.
    sp500_path = snapshot_dir / "sp500.json"
    orig_bytes = sp500_path.read_bytes()
    tampered_bytes = orig_bytes[:-1] + (b" " if orig_bytes[-1:] == b"\n" else b"\n")
    sp500_path.write_bytes(tampered_bytes)
    with pytest.raises(ValueError, match="SHA-256 tamper"):
        verify_shadow_snapshot(snapshot_dir, expected_bundle_manifest_sha256=bundle_sha)
    sp500_path.write_bytes(orig_bytes)

    # Confirm restoration passes again.
    assert verify_shadow_snapshot(snapshot_dir, expected_bundle_manifest_sha256=bundle_sha)["verified"] is True

    # Tampering actionable=True in _manifest.json must fail closed.
    manifest_path = snapshot_dir / "_manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest = dict(orig_manifest, actionable=True)
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="actionable must be False"):
        verify_shadow_snapshot(snapshot_dir)

    # Tampering recorded_at_utc >= intended_entry_open_utc in _manifest.json must fail closed.
    late_manifest = dict(orig_manifest, recorded_at_utc=orig_manifest["intended_entry_open_utc"])
    manifest_path.write_text(json.dumps(late_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Pre-entry clock violation"):
        verify_shadow_snapshot(snapshot_dir)


def test_shadow_snapshot_rejects_post_entry_clock_and_bundle_hash_mismatch(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    shadow_dir = tmp_path / "shadow"
    bundle_sha = _create_synthetic_bundle(bundle_dir)
    candidates = _make_sample_cohort_candidates()

    # Exact XNYS open for 2024-02-09 is 14:30:00 UTC -> equal or after must be rejected.
    with pytest.raises(ValueError, match="Pre-entry clock violation"):
        record_three_cohort_shadow_snapshot(
            bundle_dir=bundle_dir,
            output_dir=shadow_dir,
            decision_date="2024-02-08",
            intended_entry_date="2024-02-09",
            cohort_candidates=candidates,
            recorded_at_utc=datetime(2024, 2, 9, 14, 30, 0, tzinfo=UTC),
        )

    with pytest.raises(ValueError, match="Pre-entry clock violation"):
        record_three_cohort_shadow_snapshot(
            bundle_dir=bundle_dir,
            output_dir=shadow_dir,
            decision_date="2024-02-08",
            intended_entry_date="2024-02-09",
            cohort_candidates=candidates,
            recorded_at_utc=datetime(2024, 2, 9, 15, 0, 0, tzinfo=UTC),
        )

    # Naive datetime rejected.
    with pytest.raises(ValueError, match="timezone-aware"):
        record_three_cohort_shadow_snapshot(
            bundle_dir=bundle_dir,
            output_dir=shadow_dir,
            decision_date="2024-02-08",
            intended_entry_date="2024-02-09",
            cohort_candidates=candidates,
            recorded_at_utc=datetime(2024, 2, 8, 21, 20, 0),
        )

    # Wrong expected bundle SHA-256 rejected on record.
    wrong_sha = ("f" if bundle_sha[0] != "f" else "0") + bundle_sha[1:]
    with pytest.raises(ValueError, match="Bundle manifest SHA-256 mismatch"):
        record_three_cohort_shadow_snapshot(
            bundle_dir=bundle_dir,
            output_dir=shadow_dir,
            decision_date="2024-02-08",
            intended_entry_date="2024-02-09",
            cohort_candidates=candidates,
            recorded_at_utc=datetime(2024, 2, 8, 21, 20, 0, tzinfo=UTC),
            expected_bundle_manifest_sha256=wrong_sha,
        )
    assert not (shadow_dir / "2024-02-08").exists()

    # Record cleanly, then verify with wrong expected_bundle_manifest_sha256 -> rejected.
    record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir,
        output_dir=shadow_dir,
        decision_date="2024-02-08",
        intended_entry_date="2024-02-09",
        cohort_candidates=candidates,
        recorded_at_utc=datetime(2024, 2, 8, 21, 20, 0, tzinfo=UTC),
    )
    with pytest.raises(ValueError, match="bundle_manifest_sha256 mismatch"):
        verify_shadow_snapshot(shadow_dir / "2024-02-08", expected_bundle_manifest_sha256=wrong_sha)

    # Tampered model bundle fails verify_three_cohort_bundle before recording.
    model_path = bundle_dir / "sp500" / "model.joblib"
    model_path.write_bytes(model_path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="model.joblib SHA-256 mismatch"):
        record_three_cohort_shadow_snapshot(
            bundle_dir=bundle_dir,
            output_dir=shadow_dir,
            decision_date="2024-02-12",
            intended_entry_date="2024-02-13",
            cohort_candidates=candidates,
            recorded_at_utc=datetime(2024, 2, 12, 21, 20, 0, tzinfo=UTC),
        )


# ---------------------------------------------------------------------------
# Pre-Paper Liquidity & Fillability Guard Tests
# ---------------------------------------------------------------------------


def _liquid_five_stock_basket() -> tuple[ProposedOrder, ...]:
    return tuple(
        ProposedOrder(
            security_id=f"cik:000000000{i}",
            ticker=f"LIQ{i}",
            cohort="midcap_liquid",
            target_usd=2_000.0,
            median_dollar_volume_20d=50_000_000.0,
            binary_biotech=False,
        )
        for i in range(1, 6)
    )


def test_fillability_guard_passes_only_when_all_gates_pass() -> None:
    report = evaluate_fillability_guard(
        orders=_liquid_five_stock_basket(),
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    assert report.schema == FILLABILITY_GUARD_SCHEMA
    assert report.admitted is True
    assert report.blocking_reasons == ()
    assert report.total_target_usd == pytest.approx(10_000.0)
    assert report.total_fillable_usd == pytest.approx(10_000.0)
    assert report.expected_deployment_ratio == pytest.approx(1.0)
    assert report.max_weight_distortion_pp == pytest.approx(0.0)
    assert all(o.order_admitted for o in report.orders)
    as_dict = report.to_dict()
    assert as_dict["admitted"] is True
    assert len(as_dict["orders"]) == 5


def test_fillability_guard_blocks_shadow_mode_stale_roster_and_incomplete_sec() -> None:
    orders = _liquid_five_stock_basket()

    shadow_report = evaluate_fillability_guard(
        orders=orders,
        actionable_flag=False,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    assert shadow_report.admitted is False
    assert any("actionable_flag=False" in r for r in shadow_report.blocking_reasons)

    stale_report = evaluate_fillability_guard(
        orders=orders,
        actionable_flag=True,
        roster_fresh=False,
        sec_coverage_complete=True,
    )
    assert stale_report.admitted is False
    assert any("roster_fresh=False" in r for r in stale_report.blocking_reasons)

    sec_report = evaluate_fillability_guard(
        orders=orders,
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=False,
    )
    assert sec_report.admitted is False
    assert any("sec_coverage_complete=False" in r for r in sec_report.blocking_reasons)


def test_fillability_guard_blocks_nov30_like_partial_fill_and_matches_parity_definition() -> None:
    # Reproduce the exact Nov 30 failure geometry: 5 equal-weight $2,000 orders ($10,000 total)
    # where 3 stocks fill 100% ($2,000 each) and 2 thin names are opening-bar constrained to
    # $146.50 each (opening bar = $2,930 -> 5% cap = $146.50), yielding $6,293.00 deployed
    # (62.93% deployment) and 31.7813% realized weight on full stocks (+11.78 pp vs 20% target)
    # and 2.3280% on constrained stocks (-17.67 pp vs 20% target).
    orders = (
        ProposedOrder("cik:0000000001", "FULL1", "midcap_liquid", 2_000.0, 40_000_000.0, estimated_opening_bar_usd=500_000.0),
        ProposedOrder("cik:0000000002", "FULL2", "midcap_liquid", 2_000.0, 40_000_000.0, estimated_opening_bar_usd=500_000.0),
        ProposedOrder("cik:0000000003", "FULL3", "midcap_liquid", 2_000.0, 40_000_000.0, estimated_opening_bar_usd=500_000.0),
        ProposedOrder("cik:0000000004", "THIN1", "midcap_liquid", 2_000.0, 20_000_000.0, estimated_opening_bar_usd=2_930.0),
        ProposedOrder("cik:0000000005", "THIN2", "midcap_liquid", 2_000.0, 20_000_000.0, estimated_opening_bar_usd=2_930.0),
    )
    report = evaluate_fillability_guard(
        orders=orders,
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    assert report.admitted is False
    assert report.total_fillable_usd == pytest.approx(6_293.0)
    assert report.expected_deployment_ratio == pytest.approx(0.6293, abs=1e-6)

    # Verify exact parity alignment with paper_entry_audit.execution_parity_summary.
    parity = execution_parity_summary(
        [{"symbol": o.ticker, "filled_usd": o.safe_fillable_usd} for o in report.orders],
        total_budget=report.total_target_usd,
        min_deployed_share=0.90,
        max_weight_distortion_pp=2.0,
    )
    assert report.expected_deployment_ratio == pytest.approx(parity["deployed_share"])
    assert report.max_weight_distortion_pp == pytest.approx(parity["max_weight_distortion_pp"])
    assert report.orders[0].weight_distortion_pp == pytest.approx(11.781344, abs=1e-3)
    assert any("below the required 90.00%" in r for r in report.blocking_reasons)
    assert any("weight distortion" in r for r in report.blocking_reasons)
    assert any("opening-bar liquidity" in r for r in report.blocking_reasons)


def test_fillability_guard_blocks_binary_biotech_and_missing_adv() -> None:
    orders_biotech = (
        *_liquid_five_stock_basket()[:4],
        ProposedOrder(
            security_id="cik:0000000099",
            ticker="BIOT",
            cohort="midcap_liquid",
            target_usd=2_000.0,
            median_dollar_volume_20d=60_000_000.0,
            binary_biotech=True,
        ),
    )
    veto_report = evaluate_fillability_guard(
        orders=orders_biotech,
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    assert veto_report.admitted is False
    assert veto_report.orders[-1].binary_biotech_vetoed is True
    assert veto_report.orders[-1].safe_fillable_usd == 0.0
    assert veto_report.expected_deployment_ratio == pytest.approx(0.80)
    assert any("binary biotech" in r for r in veto_report.blocking_reasons)

    # Disabling binary biotech veto allows the liquid biotech order when all else is clean.
    relaxed_report = evaluate_fillability_guard(
        orders=orders_biotech,
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=True,
        config=FillabilityGuardConfig(veto_binary_biotech=False),
    )
    assert relaxed_report.admitted is True

    # Missing ADV must fail closed with safe_fillable_usd == 0.0.
    orders_missing_adv = (
        *_liquid_five_stock_basket()[:4],
        ProposedOrder(
            security_id="cik:0000000088",
            ticker="NOADV",
            cohort="sp500",
            target_usd=2_000.0,
            median_dollar_volume_20d=None,
            binary_biotech=False,
        ),
    )
    adv_report = evaluate_fillability_guard(
        orders=orders_missing_adv,
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    assert adv_report.admitted is False
    assert adv_report.orders[-1].safe_fillable_usd == 0.0
    assert any("lacks a valid positive 20-day median dollar volume" in r for r in adv_report.blocking_reasons)

    # Empty basket fails closed.
    empty_report = evaluate_fillability_guard(
        orders=(),
        actionable_flag=True,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    assert empty_report.admitted is False
    assert empty_report.expected_deployment_ratio is None
    assert empty_report.max_weight_distortion_pp is None


# ---------------------------------------------------------------------------
# Bundle Smoke Helper Tests (Synthetic + Real Phase C Bundle)
# ---------------------------------------------------------------------------


def test_run_shadow_smoke_check_from_synthetic_bundle(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    shadow_out = tmp_path / "shadow_out"
    bundle_sha = _create_synthetic_bundle(bundle_dir)

    result = run_shadow_smoke_check_from_bundle(bundle_dir, shadow_out, top_k=3)
    assert result["decision_date"] == "2024-02-08"
    assert result["intended_entry_date"] == "2024-02-09"
    assert result["bundle_manifest_sha256"] == bundle_sha
    assert result["verification"]["verified"] is True
    assert result["verification"]["actionable"] is False
    assert result["verification"]["candidate_counts"] == {c: 3 for c in THREE_COHORT_NAMES}
    assert result["fillability_guard"]["admitted"] is False
    assert any("actionable_flag=False" in r for r in result["fillability_guard"]["blocking_reasons"])

    # Verify missing raw ADV stays None in sp500 while catalyst_earnings recovers raw ADV from log_trailing_dollar_volume_20d.
    sp500_doc = json.loads((shadow_out / "2024-02-08" / "sp500.json").read_text(encoding="utf-8"))
    earn_doc = json.loads((shadow_out / "2024-02-08" / "catalyst_earnings.json").read_text(encoding="utf-8"))
    assert sp500_doc["candidates"][0]["median_dollar_volume_20d"] is None
    assert earn_doc["candidates"][0]["median_dollar_volume_20d"] == pytest.approx(50_000_000.0)

    # Verify two-signal fields are populated on every recorded shadow candidate.
    for doc in (sp500_doc, earn_doc):
        cand0 = doc["candidates"][0]
        assert isinstance(cand0["technical_signal"], dict)
        assert cand0["technical_signal"]["action"] in {"BUY", "HOLD", "SELL", "UNAVAILABLE"}
        assert isinstance(cand0["catalyst_news_signal"], dict)
        assert cand0["catalyst_news_signal"]["state"] in {
            "POSITIVE",
            "NEUTRAL",
            "NEGATIVE_VETO",
            "NEGATIVE_SELL",
            "UNAVAILABLE",
        }
        assert isinstance(cand0["combined_signal_action"], str) and cand0["combined_signal_action"]


def test_shadow_candidate_row_backward_compatible_and_two_signal_roundtrip() -> None:
    legacy_raw: dict[str, Any] = {
        "rank": 1,
        "security_id": "cik:0000320193",
        "ticker": "AAPL",
        "cohort": "sp500",
        "sector": "Information Technology",
        "score": 0.42,
        "binary_biotech": False,
        "median_dollar_volume_20d": 1_000_000_000.0,
        "target_weight": 0.2,
        "actionable": False,
    }
    legacy_row = ShadowCandidateRow.from_mapping(legacy_raw)
    assert legacy_row.technical_signal is None
    assert legacy_row.catalyst_news_signal is None
    assert legacy_row.combined_signal_action is None

    enriched_row = ShadowCandidateRow(
        rank=1,
        security_id="cik:0000320193",
        ticker="AAPL",
        cohort="sp500",
        sector="Information Technology",
        score=0.42,
        binary_biotech=False,
        median_dollar_volume_20d=1_000_000_000.0,
        target_weight=0.2,
        actionable=False,
        technical_signal={"action": "BUY", "score": 0.42, "momentum_rank_pct": 0.95},
        catalyst_news_signal={"state": "NEUTRAL", "binary_biotech": False, "reasons": ["Clean"]},
        combined_signal_action="BUY",
    )
    roundtripped = ShadowCandidateRow.from_mapping(enriched_row.to_dict())
    assert roundtripped == enriched_row


def test_three_cohort_shadow_cli_main_records_verifies_and_prints_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir = tmp_path / "bundle"
    shadow_out = tmp_path / "cli_shadow_out"
    bundle_sha = _create_synthetic_bundle(bundle_dir)

    rc = main(
        [
            "--bundle-dir",
            str(bundle_dir),
            "--output-dir",
            str(shadow_out),
            "--top-k",
            "4",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    summary = json.loads(stdout)
    assert summary["schema"] == SHADOW_SNAPSHOT_SCHEMA
    assert summary["research_only"] is True
    assert summary["actionable"] is False
    assert summary["observation_mode"] == SHADOW_OBSERVATION_MODE
    assert summary["verified"] is True
    assert summary["bundle_manifest_sha256"] == bundle_sha
    assert summary["candidate_counts"] == {c: 4 for c in THREE_COHORT_NAMES}
    assert summary["fillability_guard_admitted"] is False
    assert verify_shadow_snapshot(Path(summary["snapshot_dir"]), expected_bundle_manifest_sha256=bundle_sha)["verified"] is True


@pytest.mark.skipif(
    not (DEFAULT_BUNDLE_DIR / "manifest.json").is_file(),
    reason="Real Phase C three-cohort bundle not present on disk.",
)
def test_run_shadow_smoke_check_from_real_phase_c_bundle(tmp_path: Path) -> None:
    shadow_out = tmp_path / "real_shadow_smoke"
    expected_sha = file_sha256(DEFAULT_BUNDLE_DIR / "manifest.json")

    result = run_shadow_smoke_check_from_bundle(DEFAULT_BUNDLE_DIR, shadow_out, top_k=5)

    assert result["bundle_manifest_sha256"] == expected_sha
    assert result["verification"]["verified"] is True
    assert result["verification"]["research_only"] is True
    assert result["verification"]["actionable"] is False
    assert result["verification"]["observation_mode"] == SHADOW_OBSERVATION_MODE
    for cohort in THREE_COHORT_NAMES:
        assert 1 <= result["verification"]["candidate_counts"][cohort] <= 5
    assert result["fillability_guard"]["admitted"] is False
    assert any("actionable_flag=False" in r for r in result["fillability_guard"]["blocking_reasons"])
    assert (shadow_out / SHADOW_LOG_NAME).is_file()
