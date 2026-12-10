"""Compatibility facade re-exporting canonical shadow snapshot modules from ``cohorts.shadow``."""

from __future__ import annotations

from collections.abc import Sequence

from market_predictor.cohorts.shadow import (
    DEFAULT_BUNDLE_DIR,
    DEFAULT_SHADOW_DIR,
    DEFAULT_SHADOW_OUTPUT_DIR,
    FILLABILITY_GUARD_SCHEMA,
    SHADOW_LOG_NAME,
    SHADOW_OBSERVATION_MODE,
    SHADOW_SNAPSHOT_SCHEMA,
    CohortShadowPayload,
    FillabilityGuardConfig,
    FillabilityGuardReport,
    OrderFillabilityCheck,
    ProposedOrder,
    ShadowCandidateRow,
    evaluate_fillability_guard,
    record_three_cohort_shadow_snapshot,
    run_shadow_smoke_check_from_bundle,
    verify_shadow_snapshot,
)
from market_predictor.cohorts.shadow.cli import main as _shadow_cli_main


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate CLI invocation while honoring monkeypatches on this facade module."""
    return _shadow_cli_main(
        argv,
        run_smoke_check=run_shadow_smoke_check_from_bundle,
        verify_snapshot=verify_shadow_snapshot,
    )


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


if __name__ == "__main__":
    raise SystemExit(main())
