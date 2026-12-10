"""Three-cohort prospective shadow snapshot recording, verification, live scoring, and fillability guard."""

from __future__ import annotations

from typing import Any

from market_predictor.cohorts.shadow.cli import main
from market_predictor.cohorts.shadow.contracts import (
    DEFAULT_MAX_CHASE_GAP_PCT,
    DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
    DEFAULT_SHADOW_DIR,
    DEFAULT_SHADOW_OUTPUT_DIR,
    EXECUTION_GUARDRAIL_FIELDS,
    FILLABILITY_GUARD_SCHEMA,
    LIVE_SCORES_FILENAME,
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

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LIVE_SCORES_COLUMNS": ("market_predictor.cohorts.shadow.live_scorer", "LIVE_SCORES_COLUMNS"),
    "LiveMacroState": ("market_predictor.cohorts.shadow.live_data_loader", "LiveMacroState"),
    "LiveNewsSummary": ("market_predictor.cohorts.shadow.live_data_loader", "LiveNewsSummary"),
    "LiveSnapshotInputs": ("market_predictor.cohorts.shadow.live_data_loader", "LiveSnapshotInputs"),
    "LiveTickerMetrics": ("market_predictor.cohorts.shadow.live_data_loader", "LiveTickerMetrics"),
    "load_live_snapshot_inputs": ("market_predictor.cohorts.shadow.live_data_loader", "load_live_snapshot_inputs"),
    "run_live_three_cohort_shadow": ("market_predictor.cohorts.shadow.live_scorer", "run_live_three_cohort_shadow"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_BUNDLE_DIR",
    "DEFAULT_MAX_CHASE_GAP_PCT",
    "DEFAULT_MAX_UNFAVORABLE_GAP_PCT",
    "DEFAULT_SHADOW_DIR",
    "DEFAULT_SHADOW_OUTPUT_DIR",
    "EXECUTION_GUARDRAIL_FIELDS",
    "FILLABILITY_GUARD_SCHEMA",
    "LIVE_SCORES_COLUMNS",
    "LIVE_SCORES_FILENAME",
    "SHADOW_LOG_NAME",
    "SHADOW_OBSERVATION_MODE",
    "SHADOW_SNAPSHOT_SCHEMA",
    "CohortShadowPayload",
    "FillabilityGuardConfig",
    "FillabilityGuardReport",
    "LiveMacroState",
    "LiveNewsSummary",
    "LiveSnapshotInputs",
    "LiveTickerMetrics",
    "OrderFillabilityCheck",
    "ProposedOrder",
    "ShadowCandidateRow",
    "evaluate_fillability_guard",
    "load_live_snapshot_inputs",
    "main",
    "record_three_cohort_shadow_snapshot",
    "run_live_three_cohort_shadow",
    "run_shadow_smoke_check_from_bundle",
    "verify_shadow_snapshot",
]
