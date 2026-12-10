"""Three-cohort prospective shadow snapshot recording, verification, and fillability guard."""

from __future__ import annotations

from market_predictor.cohorts.shadow.cli import main
from market_predictor.cohorts.shadow.contracts import (
    DEFAULT_SHADOW_DIR,
    DEFAULT_SHADOW_OUTPUT_DIR,
    FILLABILITY_GUARD_SCHEMA,
    SHADOW_LOG_NAME,
    SHADOW_OBSERVATION_MODE,
    SHADOW_SNAPSHOT_SCHEMA,
    CohortShadowPayload,
    ShadowCandidateRow,
)
from market_predictor.cohorts.shadow.fillability_contracts import (
    FillabilityGuardConfig,
    FillabilityGuardReport,
    OrderFillabilityCheck,
    ProposedOrder,
)
from market_predictor.cohorts.shadow.fillability_guard import evaluate_fillability_guard
from market_predictor.cohorts.shadow.snapshot_builder import run_shadow_smoke_check_from_bundle
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.cohorts.shadow.snapshot_writer import record_three_cohort_shadow_snapshot
from market_predictor.modeling.bundles.contracts import DEFAULT_BUNDLE_DIR

__all__ = [
    "DEFAULT_BUNDLE_DIR",
    "DEFAULT_SHADOW_DIR",
    "DEFAULT_SHADOW_OUTPUT_DIR",
    "FILLABILITY_GUARD_SCHEMA",
    "SHADOW_LOG_NAME",
    "SHADOW_OBSERVATION_MODE",
    "SHADOW_SNAPSHOT_SCHEMA",
    "CohortShadowPayload",
    "FillabilityGuardConfig",
    "FillabilityGuardReport",
    "OrderFillabilityCheck",
    "ProposedOrder",
    "ShadowCandidateRow",
    "evaluate_fillability_guard",
    "main",
    "record_three_cohort_shadow_snapshot",
    "run_shadow_smoke_check_from_bundle",
    "verify_shadow_snapshot",
]
