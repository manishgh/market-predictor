"""Typed contracts, constants, and JSON serialization helpers for three-cohort model bundles."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from market_predictor.evidence.hashing import feature_contract_sha256

DEFAULT_BUNDLE_DIR: Final[Path] = Path("data/research/research_lane/models/three_cohort_v1")
THREE_COHORT_BUNDLE_SCHEMA: Final[str] = "market_predictor.research_lane.three_cohort_bundle.v1"
# The saved bundle and older snapshots also hold "sp500" and "catalyst_earnings". Both were retired on 2026-12-22:
# their files stay on disk but are no longer read, scored or served.
COHORT_NAMES: Final[tuple[str, ...]] = ("midcap_liquid",)

OOS_PREDICTIONS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "decision_date",
    "entry_date",
    "exit_date",
    "security_id",
    "ticker",
    "cohort",
    "sector",
    "binary_biotech",
    "score",
    "forward_return",
    "spy_return",
    "fold_time_block",
    "fold_unseen_issuer",
    "model_name",
    "feature_snapshot_json",
)


def compute_feature_contract_sha256(
    feature_names: Sequence[str],
    cohort_vocabulary: tuple[str, ...] | None = None,
) -> str:
    """Deterministic SHA-256 matching ``purged_cv.build_pooled_cohort_features`` when pooled."""
    return feature_contract_sha256(feature_names, cohort_vocabulary=cohort_vocabulary)


__all__ = [
    "COHORT_NAMES", "DEFAULT_BUNDLE_DIR", "OOS_PREDICTIONS_REQUIRED_COLUMNS", "THREE_COHORT_BUNDLE_SCHEMA",
    "compute_feature_contract_sha256",
]
