"""Three-cohort bundle payload assembly, evaluation report writer, and trial-log recorder."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from market_predictor.cohorts.training.contracts import (
    COMMAND_NAME,
    EARNINGS_HORIZON_SESSIONS,
    PRIMARY_HORIZON_SESSIONS,
    PRIMARY_MIDCAP_PORTFOLIO_KEY,
    SECONDARY_HORIZON_SESSIONS,
    STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
    TRIAL_LOG_REL_PATH,
    BoolArray,
    CrossSectionalDataset,
    EarningsDataset,
    ModelCVOutcome,
    PortfolioAuditOutcome,
)
from market_predictor.cohorts.training.portfolio_evaluation import portfolio_audit_to_dict
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.evidence.trial_log import append_trial
from market_predictor.modeling.bundles import (
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    _build_oos_predictions_frame,
    _write_json_atomic,
    _write_text_atomic,
    render_plain_english_summary,
)
from market_predictor.modeling.estimators import MODEL_RANDOM_STATE


def _serialize_midcap_bundle_portfolio(
    portfolios: Mapping[str, PortfolioAuditOutcome],
    *,
    primary_key: str,
    stress_key: str | None,
) -> dict[str, Any]:
    if primary_key not in portfolios:
        return {
            "policy_key": primary_key,
            "available": False,
            "portfolio_complete": False,
            "reason": "required_policy_evidence_unavailable",
        }
    summary = dict(portfolio_audit_to_dict(portfolios[primary_key]))
    summary["policy_key"] = primary_key
    if stress_key is not None:
        summary["stress_25bps_cost_tier"] = (
            portfolio_audit_to_dict(portfolios[stress_key])
            if stress_key in portfolios
            else {
                "policy_key": stress_key,
                "available": False,
                "portfolio_complete": False,
                "reason": "required_stress_policy_evidence_unavailable",
            }
        )
    return summary


def build_three_cohort_bundle_payloads(
    *,
    cs_21_dataset: CrossSectionalDataset,
    earn_dev_dataset: EarningsDataset,
    best_sp500: ModelCVOutcome,
    best_midcap: ModelCVOutcome,
    best_earnings: ModelCVOutcome,
    sp500_mask: BoolArray,
    mid2b_mask: BoolArray,
    portfolios: Mapping[str, PortfolioAuditOutcome],
    acceptance_gates: Mapping[str, dict[str, Any]],
    decision_start: date,
    development_end: date,
    midcap_portfolio_key: str = PRIMARY_MIDCAP_PORTFOLIO_KEY,
    midcap_stress_portfolio_key: str | None = STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
) -> dict[str, CohortBundlePayload]:
    """Assemble verified ``CohortBundlePayload`` objects for all three research cohorts."""
    sp500_rows = np.flatnonzero(sp500_mask)
    midcap_rows = np.flatnonzero(mid2b_mask)
    earn_rows = np.arange(earn_dev_dataset.n_rows, dtype=np.int64)

    assert best_sp500.feature_matrix is not None
    assert best_midcap.feature_matrix is not None
    assert best_earnings.feature_matrix is not None

    source_cutoffs = {
        "development_end": development_end.isoformat(),
        "decision_start": decision_start.isoformat(),
        "unseal_final_test_period": False,
    }
    training_window = {
        "first_decision_date": decision_start.isoformat(),
        "last_development_date": development_end.isoformat(),
    }

    return {
        "sp500": CohortBundlePayload(
            cohort="sp500",
            model_name=best_sp500.model_name,
            horizon_sessions=PRIMARY_HORIZON_SESSIONS,
            estimator=best_sp500.fitted_estimator,
            feature_names=best_sp500.feature_names,
            cohort_vocabulary=best_sp500.cohort_vocabulary,
            feature_contract_sha256=best_sp500.feature_contract_sha256,
            oos_predictions=_build_oos_predictions_frame(
                decision_dates=cs_21_dataset.decision_dates,
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                sectors=cs_21_dataset.sectors,
                binary_biotech=cs_21_dataset.binary_biotech,
                scores=best_sp500.oos_time_block_scores,
                forward_returns=cs_21_dataset.forward_returns,
                spy_returns=cs_21_dataset.spy_returns,
                fold_time_block=best_sp500.fold_time_block,
                fold_unseen_issuer=best_sp500.fold_unseen_issuer,
                model_name=best_sp500.model_name,
                feature_matrix=best_sp500.feature_matrix,
                feature_names=best_sp500.feature_names,
                row_indices=sp500_rows,
            ),
            training_window=training_window,
            source_cutoffs=source_cutoffs,
            acceptance_gates=acceptance_gates["sp500"],
            cv_summary={
                "time_block_cv": best_sp500.time_block_report.get_slice("sp500").to_dict(),
                "unseen_issuer_cv": best_sp500.unseen_issuer_report.get_slice("sp500").to_dict(),
                "expanding_walk_forward_cv": (
                    None
                    if best_sp500.walk_forward_report is None
                    else best_sp500.walk_forward_report.get_slice("sp500").to_dict()
                ),
            },
            portfolio_summary=portfolio_audit_to_dict(portfolios["core_70_spy_30_sp500_buffered_vix_shield"]),
        ),
        "midcap_liquid": CohortBundlePayload(
            cohort="midcap_liquid",
            model_name=best_midcap.model_name,
            horizon_sessions=PRIMARY_HORIZON_SESSIONS,
            estimator=best_midcap.fitted_estimator,
            feature_names=best_midcap.feature_names,
            cohort_vocabulary=best_midcap.cohort_vocabulary,
            feature_contract_sha256=best_midcap.feature_contract_sha256,
            oos_predictions=_build_oos_predictions_frame(
                decision_dates=cs_21_dataset.decision_dates,
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                sectors=cs_21_dataset.sectors,
                binary_biotech=cs_21_dataset.binary_biotech,
                scores=best_midcap.oos_time_block_scores,
                forward_returns=cs_21_dataset.forward_returns,
                spy_returns=cs_21_dataset.spy_returns,
                fold_time_block=best_midcap.fold_time_block,
                fold_unseen_issuer=best_midcap.fold_unseen_issuer,
                model_name=best_midcap.model_name,
                feature_matrix=best_midcap.feature_matrix,
                feature_names=best_midcap.feature_names,
                row_indices=midcap_rows,
            ),
            training_window=training_window,
            source_cutoffs=source_cutoffs,
            acceptance_gates=acceptance_gates["midcap_liquid"],
            cv_summary={
                "time_block_cv": best_midcap.time_block_report.get_slice("midcap_liquid").to_dict(),
                "unseen_issuer_cv": best_midcap.unseen_issuer_report.get_slice("midcap_liquid").to_dict(),
                "expanding_walk_forward_cv": (
                    None
                    if best_midcap.walk_forward_report is None
                    else best_midcap.walk_forward_report.get_slice("midcap_liquid").to_dict()
                ),
                "midcap_5b_time_block_cv": (
                    None
                    if best_midcap.midcap_5b_time_block_slice is None
                    else best_midcap.midcap_5b_time_block_slice.to_dict()
                ),
                "midcap_5b_expanding_walk_forward_cv": (
                    None
                    if best_midcap.midcap_5b_walk_forward_slice is None
                    else best_midcap.midcap_5b_walk_forward_slice.to_dict()
                ),
            },
            portfolio_summary=_serialize_midcap_bundle_portfolio(
                portfolios,
                primary_key=midcap_portfolio_key,
                stress_key=midcap_stress_portfolio_key,
            ),
        ),
        "catalyst_earnings": CohortBundlePayload(
            cohort="catalyst_earnings",
            model_name=best_earnings.model_name,
            horizon_sessions=EARNINGS_HORIZON_SESSIONS,
            estimator=best_earnings.fitted_estimator,
            feature_names=best_earnings.feature_names,
            cohort_vocabulary=best_earnings.cohort_vocabulary,
            feature_contract_sha256=best_earnings.feature_contract_sha256,
            oos_predictions=_build_oos_predictions_frame(
                decision_dates=earn_dev_dataset.decision_dates,
                entry_dates=earn_dev_dataset.entry_dates,
                exit_dates=earn_dev_dataset.exit_dates,
                security_ids=earn_dev_dataset.security_ids,
                tickers=earn_dev_dataset.tickers,
                cohorts=tuple("catalyst_earnings" for _ in earn_dev_dataset.cohorts),
                sectors=earn_dev_dataset.sectors,
                binary_biotech=earn_dev_dataset.binary_biotech,
                scores=best_earnings.oos_time_block_scores,
                forward_returns=earn_dev_dataset.forward_returns,
                spy_returns=earn_dev_dataset.spy_returns,
                fold_time_block=best_earnings.fold_time_block,
                fold_unseen_issuer=best_earnings.fold_unseen_issuer,
                model_name=best_earnings.model_name,
                feature_matrix=best_earnings.feature_matrix,
                feature_names=best_earnings.feature_names,
                row_indices=earn_rows,
            ),
            training_window=training_window,
            source_cutoffs=source_cutoffs,
            acceptance_gates=acceptance_gates["catalyst_earnings"],
            cv_summary={
                "time_block_cv": best_earnings.time_block_report.to_dict(),
                "unseen_issuer_cv": best_earnings.unseen_issuer_report.to_dict(),
                "expanding_walk_forward_cv": (
                    None
                    if best_earnings.walk_forward_report is None
                    else best_earnings.walk_forward_report.to_dict()
                ),
            },
            portfolio_summary=portfolio_audit_to_dict(portfolios["core_70_spy_30_earnings_sleeve"]),
        ),
    }


def write_training_report_and_trial_log(
    *,
    project_root: Path,
    resolved_bundle_dir: Path,
    resolved_report_dir: Path,
    git_info: dict[str, Any],
    decision_start: date,
    development_end: date,
    cs_21_audit: dict[str, Any],
    cs_10_audit: dict[str, Any],
    earn_audit: dict[str, Any],
    vix_regime_audit: dict[str, Any],
    macro_2of3_regime_audit: dict[str, Any] | None = None,
    midcap_finra_dtc_guard_audit: dict[str, Any] | None = None,
    cs_21_outcomes: Mapping[str, ModelCVOutcome],
    cs_10_outcomes: Mapping[str, ModelCVOutcome],
    earn_outcomes: Mapping[str, ModelCVOutcome],
    earn_ext_summary: dict[str, Any],
    portfolios: Mapping[str, PortfolioAuditOutcome],
    acceptance_gates: Mapping[str, dict[str, Any]],
    bundle_manifest: dict[str, Any],
    verification: dict[str, Any],
    input_hashes: dict[str, str],
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Write ``report.json``, plain-English ``summary.md``, and append one immutable trial-log line."""
    report: dict[str, Any] = {
        "schema": THREE_COHORT_BUNDLE_SCHEMA,
        "command": COMMAND_NAME,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "code": git_info,
        "research_only": True,
        "actionable": False,
        "label_kind": (
            "executable next-open (open[r+1] -> open[r+1+h]) research labels for cross-sectional cohorts "
            "and 10-session overnight earnings labels (provider split- and dividend-adjusted daily prices)"
        ),
        "window": {
            "decision_start": decision_start.isoformat(),
            "development_end": development_end.isoformat(),
            "primary_horizon_sessions": PRIMARY_HORIZON_SESSIONS,
            "secondary_horizon_sessions": SECONDARY_HORIZON_SESSIONS,
            "earnings_horizon_sessions": EARNINGS_HORIZON_SESSIONS,
        },
        "cross_sectional_audit": cs_21_audit,
        "cross_sectional_10d_audit": cs_10_audit,
        "earnings_audit": earn_audit,
        "vix_regime_audit": vix_regime_audit,
        "macro_2of3_regime_audit": macro_2of3_regime_audit,
        "midcap_finra_dtc_guard_audit": midcap_finra_dtc_guard_audit,
        "cross_sectional_ablation_21d": {
            name: {
                "feature_contract_sha256": out.feature_contract_sha256,
                "time_block_cv": out.time_block_report.to_dict(),
                "unseen_issuer_cv": out.unseen_issuer_report.to_dict(),
                "expanding_walk_forward_cv": None if out.walk_forward_report is None else out.walk_forward_report.to_dict(),
                "midcap_5b_time_block_cv": (
                    None if out.midcap_5b_time_block_slice is None else out.midcap_5b_time_block_slice.to_dict()
                ),
                "midcap_5b_unseen_issuer_cv": (
                    None if out.midcap_5b_unseen_issuer_slice is None else out.midcap_5b_unseen_issuer_slice.to_dict()
                ),
                "midcap_5b_expanding_walk_forward_cv": (
                    None if out.midcap_5b_walk_forward_slice is None else out.midcap_5b_walk_forward_slice.to_dict()
                ),
            }
            for name, out in cs_21_outcomes.items()
        },
        "cross_sectional_ablation_10d": {
            name: {
                "feature_contract_sha256": out.feature_contract_sha256,
                "time_block_cv": out.time_block_report.to_dict(),
                "unseen_issuer_cv": out.unseen_issuer_report.to_dict(),
                "expanding_walk_forward_cv": None if out.walk_forward_report is None else out.walk_forward_report.to_dict(),
            }
            for name, out in cs_10_outcomes.items()
        },
        "earnings_ablation_10d": {
            name: {
                "feature_contract_sha256": out.feature_contract_sha256,
                "time_block_cv": out.time_block_report.to_dict(),
                "unseen_issuer_cv": out.unseen_issuer_report.to_dict(),
                "expanding_walk_forward_cv": None if out.walk_forward_report is None else out.walk_forward_report.to_dict(),
            }
            for name, out in earn_outcomes.items()
        },
        "earnings_post_may_2024_extension": earn_ext_summary,
        "portfolios": {k: portfolio_audit_to_dict(v) for k, v in portfolios.items()},
        "acceptance_gates": dict(acceptance_gates),
        "bundle_manifest": bundle_manifest,
        "bundle_verification": verification,
        "input_sha256": input_hashes,
    }

    resolved_report_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = resolved_report_dir / "report.json"
    summary_md_path = resolved_report_dir / "summary.md"
    _write_json_atomic(report_json_path, report)
    _write_text_atomic(summary_md_path, render_plain_english_summary(report))

    append_trial(
        resolve_relocatable_path(project_root, TRIAL_LOG_REL_PATH, data_root=data_root),
        root=project_root,
        command=COMMAND_NAME,
        output=report_json_path,
        input_sha256=input_hashes,
        settings={
            "decision_start": decision_start.isoformat(),
            "development_end": development_end.isoformat(),
            "primary_horizon_sessions": PRIMARY_HORIZON_SESSIONS,
            "secondary_horizon_sessions": SECONDARY_HORIZON_SESSIONS,
            "earnings_horizon_sessions": EARNINGS_HORIZON_SESSIONS,
            "random_state": MODEL_RANDOM_STATE,
            "bundle_dir": resolved_bundle_dir.as_posix(),
        },
        scoreboard={
            "two_stage": {
                "acceptance_summary": {
                    cohort: {
                        "passed": bool(acceptance_gates[cohort]["passed"]),
                        "actionable": False,
                    }
                    for cohort in THREE_COHORT_NAMES
                }
            }
        },
    )
    return report


__all__ = [
    "build_three_cohort_bundle_payloads",
    "write_training_report_and_trial_log",
]
