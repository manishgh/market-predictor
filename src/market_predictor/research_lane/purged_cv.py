"""Compatibility facade re-exporting canonical purged CV utilities from ``modeling.purged_cv``."""

from __future__ import annotations

from market_predictor.modeling.purged_cv import (
    DEFAULT_COHORT_VOCABULARY,
    CohortEvaluationSlice,
    CVEvaluationReport,
    IssuerGroupFold,
    NeweyWestSummary,
    TimeBlockFold,
    build_pooled_cohort_features,
    check_cv_acceptance_gates,
    evaluate_cv_predictions,
    generate_issuer_group_splits,
    generate_purged_time_block_splits,
    newey_west,
)

__all__ = [
    "DEFAULT_COHORT_VOCABULARY",
    "CVEvaluationReport",
    "CohortEvaluationSlice",
    "IssuerGroupFold",
    "NeweyWestSummary",
    "TimeBlockFold",
    "build_pooled_cohort_features",
    "check_cv_acceptance_gates",
    "evaluate_cv_predictions",
    "generate_issuer_group_splits",
    "generate_purged_time_block_splits",
    "newey_west",
]
