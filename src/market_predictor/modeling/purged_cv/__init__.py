"""Purged, embargoed time-block CV, unseen-issuer GroupKFold CV, and cross-sectional evaluation."""

from __future__ import annotations

from market_predictor.modeling.purged_cv.acceptance_gates import check_cv_acceptance_gates
from market_predictor.modeling.purged_cv.contracts import (
    DEFAULT_COHORT_VOCABULARY,
    CohortEvaluationSlice,
    CVEvaluationReport,
    IssuerGroupFold,
    NeweyWestSummary,
    TimeBlockFold,
)
from market_predictor.modeling.purged_cv.cv_runner import evaluate_cv_predictions
from market_predictor.modeling.purged_cv.rank_metrics import newey_west
from market_predictor.modeling.purged_cv.splitters import (
    build_pooled_cohort_features,
    generate_issuer_group_splits,
    generate_purged_time_block_splits,
)
from market_predictor.modeling.purged_cv.walk_forward import (
    generate_expanding_walk_forward_splits,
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
    "generate_expanding_walk_forward_splits",
    "generate_issuer_group_splits",
    "generate_purged_time_block_splits",
    "newey_west",
]
