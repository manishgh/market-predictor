"""Typed contracts, constants, and JSON serialization helpers for three-cohort model bundles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.evidence.hashing import feature_contract_sha256
from market_predictor.evidence.io import write_json_atomic, write_text_atomic

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

DEFAULT_BUNDLE_DIR: Final[Path] = Path("data/research/research_lane/models/three_cohort_v1")
THREE_COHORT_BUNDLE_SCHEMA: Final[str] = "market_predictor.research_lane.three_cohort_bundle.v1"
THREE_COHORT_NAMES: Final[tuple[str, str, str]] = (
    "sp500",
    "midcap_liquid",
    "catalyst_earnings",
)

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


@dataclass(frozen=True)
class CohortBundlePayload:
    """Complete per-cohort payload ready for deterministic bundle persistence."""

    cohort: str
    model_name: str
    horizon_sessions: int
    estimator: Any
    feature_names: tuple[str, ...]
    cohort_vocabulary: tuple[str, ...] | None
    feature_contract_sha256: str
    oos_predictions: pd.DataFrame
    training_window: dict[str, Any]
    source_cutoffs: dict[str, Any]
    acceptance_gates: dict[str, Any]
    cv_summary: dict[str, Any]
    portfolio_summary: dict[str, Any]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    write_json_atomic(path, _json_safe(dict(payload)))


def _write_text_atomic(path: Path, text: str) -> None:
    write_text_atomic(path, text)


def compute_feature_contract_sha256(
    feature_names: Sequence[str],
    cohort_vocabulary: tuple[str, ...] | None = None,
) -> str:
    """Deterministic SHA-256 matching ``purged_cv.build_pooled_cohort_features`` when pooled."""
    return feature_contract_sha256(feature_names, cohort_vocabulary=cohort_vocabulary)


__all__ = [
    "DEFAULT_BUNDLE_DIR",
    "OOS_PREDICTIONS_REQUIRED_COLUMNS",
    "THREE_COHORT_BUNDLE_SCHEMA",
    "THREE_COHORT_NAMES",
    "BoolArray",
    "CohortBundlePayload",
    "FloatArray",
    "IntArray",
    "_json_safe",
    "_write_json_atomic",
    "_write_text_atomic",
    "compute_feature_contract_sha256",
]
