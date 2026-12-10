"""Compatibility facade re-exporting canonical three-cohort trainer from ``cohorts.training``."""

from __future__ import annotations

from collections.abc import Sequence

from market_predictor.cohorts.training import (
    BASE_CROSS_SECTIONAL_FEATURE_NAMES,
    COMMAND_NAME,
    DEFAULT_BUNDLE_DIR,
    DEFAULT_REPORT_DIR,
    EARNINGS_BASE_FEATURE_NAMES,
    EARNINGS_DAY1_SEC_FEATURE_NAMES,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    CrossSectionalDataset,
    EarningsDataset,
    ModelCVOutcome,
    NanSafeHistGradientBoostingRegressor,
    PortfolioAuditOutcome,
    Stage2ResidualEstimator,
    ZeroFitBaselineEstimator,
    build_cross_sectional_dataset_from_panel,
    build_earnings_dataset_from_sources,
    compute_cross_sectional_rank_target,
    compute_factor_neutral_rank_target,
    compute_feature_contract_sha256,
    evaluate_cohort_acceptance_gates,
    portfolio_audit_to_dict,
    render_plain_english_summary,
    run_audited_portfolio_simulation,
    run_cross_sectional_ablation,
    run_earnings_ablation,
    run_three_cohort_training,
    verify_three_cohort_bundle,
    write_three_cohort_bundle,
)
from market_predictor.cohorts.training.cli import main as _training_cli_main


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate CLI invocation while honoring monkeypatches on this facade module."""
    return _training_cli_main(argv, run_training=run_three_cohort_training)


__all__ = [
    "BASE_CROSS_SECTIONAL_FEATURE_NAMES",
    "COMMAND_NAME",
    "DEFAULT_BUNDLE_DIR",
    "DEFAULT_REPORT_DIR",
    "EARNINGS_BASE_FEATURE_NAMES",
    "EARNINGS_DAY1_SEC_FEATURE_NAMES",
    "OOS_PREDICTIONS_REQUIRED_COLUMNS",
    "SEC_CROSS_SECTIONAL_FEATURE_NAMES",
    "THREE_COHORT_BUNDLE_SCHEMA",
    "THREE_COHORT_NAMES",
    "CohortBundlePayload",
    "CrossSectionalDataset",
    "EarningsDataset",
    "ModelCVOutcome",
    "NanSafeHistGradientBoostingRegressor",
    "PortfolioAuditOutcome",
    "Stage2ResidualEstimator",
    "ZeroFitBaselineEstimator",
    "build_cross_sectional_dataset_from_panel",
    "build_earnings_dataset_from_sources",
    "compute_cross_sectional_rank_target",
    "compute_factor_neutral_rank_target",
    "compute_feature_contract_sha256",
    "evaluate_cohort_acceptance_gates",
    "main",
    "portfolio_audit_to_dict",
    "render_plain_english_summary",
    "run_audited_portfolio_simulation",
    "run_cross_sectional_ablation",
    "run_earnings_ablation",
    "run_three_cohort_training",
    "verify_three_cohort_bundle",
    "write_three_cohort_bundle",
]


if __name__ == "__main__":
    raise SystemExit(main())
