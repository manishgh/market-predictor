"""Three-cohort training, purged/unseen-issuer CV, funded portfolio evaluation, and bundle export."""

from __future__ import annotations

from market_predictor.cohorts.training.cli import main
from market_predictor.cohorts.training.cohort_portfolios import evaluate_cross_sectional_portfolios
from market_predictor.cohorts.training.contracts import (
    BASE_CROSS_SECTIONAL_FEATURE_NAMES,
    COMMAND_NAME,
    DEFAULT_REPORT_DIR,
    EARNINGS_BASE_FEATURE_NAMES,
    EARNINGS_DAY1_SEC_FEATURE_NAMES,
    PRIMARY_MIDCAP_PORTFOLIO_KEY,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
    AuxiliaryRatePanel,
    CrossSectionalDataset,
    EarningsDataset,
    ModelCVOutcome,
    PortfolioAuditOutcome,
    WiderUniverseData,
)
from market_predictor.cohorts.training.cross_sectional_dataset import (
    build_cross_sectional_dataset_from_panel,
)
from market_predictor.cohorts.training.cross_sectional_fitters import run_cross_sectional_ablation
from market_predictor.cohorts.training.earnings_dataset import build_earnings_dataset_from_sources
from market_predictor.cohorts.training.earnings_fitters import run_earnings_ablation
from market_predictor.cohorts.training.macro_shield_loader import load_macro_2of3_stress_dates
from market_predictor.cohorts.training.portfolio_evaluation import (
    evaluate_cohort_acceptance_gates,
    portfolio_audit_to_dict,
    run_audited_portfolio_simulation,
)
from market_predictor.cohorts.training.rate_panel_builder import build_auxiliary_rate_transmission_panel
from market_predictor.cohorts.training.runner import run_three_cohort_training
from market_predictor.cohorts.training.short_interest_guard_loader import (
    load_causal_midcap_dtc_guard_sets,
    load_causal_midcap_dtc_veto_keys,
)
from market_predictor.cohorts.training.wider_panel_loader import (
    WIDER_UNIVERSE_DIRECTORY,
    load_wider_universe_data,
)
from market_predictor.modeling.bundles import (
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    compute_feature_contract_sha256,
    render_plain_english_summary,
    verify_three_cohort_bundle,
    write_three_cohort_bundle,
)
from market_predictor.modeling.estimators import (
    NanSafeHistGradientBoostingRegressor,
    Stage2ResidualEstimator,
    ZeroFitBaselineEstimator,
    compute_cross_sectional_rank_target,
    compute_factor_neutral_rank_target,
)

__all__ = [
    "BASE_CROSS_SECTIONAL_FEATURE_NAMES",
    "COMMAND_NAME",
    "DEFAULT_BUNDLE_DIR",
    "DEFAULT_REPORT_DIR",
    "EARNINGS_BASE_FEATURE_NAMES",
    "EARNINGS_DAY1_SEC_FEATURE_NAMES",
    "OOS_PREDICTIONS_REQUIRED_COLUMNS",
    "PRIMARY_MIDCAP_PORTFOLIO_KEY",
    "SEC_CROSS_SECTIONAL_FEATURE_NAMES",
    "STRESS_25BPS_MIDCAP_PORTFOLIO_KEY",
    "THREE_COHORT_BUNDLE_SCHEMA",
    "THREE_COHORT_NAMES",
    "WIDER_UNIVERSE_DIRECTORY",
    "AuxiliaryRatePanel",
    "CohortBundlePayload",
    "CrossSectionalDataset",
    "EarningsDataset",
    "ModelCVOutcome",
    "NanSafeHistGradientBoostingRegressor",
    "PortfolioAuditOutcome",
    "Stage2ResidualEstimator",
    "WiderUniverseData",
    "ZeroFitBaselineEstimator",
    "build_auxiliary_rate_transmission_panel",
    "build_cross_sectional_dataset_from_panel",
    "build_earnings_dataset_from_sources",
    "compute_cross_sectional_rank_target",
    "compute_factor_neutral_rank_target",
    "compute_feature_contract_sha256",
    "evaluate_cohort_acceptance_gates",
    "evaluate_cross_sectional_portfolios",
    "load_causal_midcap_dtc_guard_sets",
    "load_causal_midcap_dtc_veto_keys",
    "load_macro_2of3_stress_dates",
    "load_wider_universe_data",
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
