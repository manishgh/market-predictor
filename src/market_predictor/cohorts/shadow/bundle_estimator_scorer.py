"""Fail-closed SHA-256 bundle verifier and lazy ``.joblib`` cross-sectional estimator loader for live shadow scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from market_predictor.cohorts.shadow.contracts import _resolve_contained_file
from market_predictor.evidence.hashing import file_sha256
from market_predictor.features.live_cohorts import LIVE_SUPPORTED_FEATURE_NAMES
from market_predictor.modeling.bundles import (
    compute_feature_contract_sha256,
    verify_three_cohort_bundle,
)

FloatArray = npt.NDArray[np.float64]


class _PredictEstimator(Protocol):
    def predict(self, x: npt.ArrayLike) -> Any: ...


@dataclass(frozen=True, slots=True)
class VerifiedCohortEstimator:
    """One verified cohort ``.joblib`` estimator and its exact feature contract from ``three_cohort_v1``."""

    cohort: str
    model_name: str
    feature_names: tuple[str, ...]
    cohort_vocabulary: tuple[str, ...] | None
    feature_contract_sha256: str
    model_sha256: str
    estimator: _PredictEstimator

    def predict_scores(self, feature_matrix: FloatArray) -> FloatArray:
        if feature_matrix.ndim != 2 or feature_matrix.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Feature matrix shape {feature_matrix.shape} does not match "
                f"{self.cohort} contract ({len(self.feature_names)} columns)"
            )
        if feature_matrix.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        raw_preds = self.estimator.predict(feature_matrix)
        return np.asarray(raw_preds, dtype=np.float64).reshape(-1)


@dataclass(frozen=True, slots=True)
class VerifiedBundleCrossSectionalScorers:
    """Verified ``sp500`` and ``midcap_liquid`` bundle estimators for live and dated-replay scoring."""

    bundle_manifest_sha256: str
    sp500: VerifiedCohortEstimator
    midcap_liquid: VerifiedCohortEstimator


def _load_one_cohort_estimator(
    bundle_dir: Path,
    cohort_entry: dict[str, Any],
    *,
    cohort: str,
) -> VerifiedCohortEstimator:
    # Lazy-import joblib inside execution path so api.py and research_api startup import zero sklearn/xgboost.
    import joblib

    bm_path = _resolve_contained_file(
        bundle_dir,
        str(cohort_entry["bundle_manifest_path"]),
        label=f"{cohort}.bundle_manifest_path",
    )
    model_path = _resolve_contained_file(
        bundle_dir,
        str(cohort_entry["model_path"]),
        label=f"{cohort}.model_path",
    )
    bm_obj = json.loads(bm_path.read_text(encoding="utf-8"))
    model_name = str(bm_obj["model_name"])
    raw_fnames = bm_obj.get("feature_names")
    if not isinstance(raw_fnames, list) or not raw_fnames or not all(isinstance(x, str) for x in raw_fnames):
        raise ValueError(f"{cohort} bundle_manifest.json has invalid feature_names")
    feature_names = tuple(str(x) for x in raw_fnames)

    raw_vocab = bm_obj.get("cohort_vocabulary")
    cohort_vocab: tuple[str, ...] | None
    if raw_vocab is None:
        cohort_vocab = None
    elif isinstance(raw_vocab, list) and all(isinstance(x, str) for x in raw_vocab):
        cohort_vocab = tuple(str(x) for x in raw_vocab)
    else:
        raise ValueError(f"{cohort} bundle_manifest.json has invalid cohort_vocabulary")

    expected_contract_sha = str(bm_obj["feature_contract_sha256"])
    actual_contract_sha = compute_feature_contract_sha256(feature_names, cohort_vocabulary=cohort_vocab)
    if actual_contract_sha != expected_contract_sha:
        raise ValueError(
            f"{cohort} feature_contract_sha256 mismatch: expected {expected_contract_sha}, computed {actual_contract_sha}"
        )

    vocab_cols = frozenset(f"cohort_is_{c}" for c in cohort_vocab) if cohort_vocab is not None else frozenset()
    allowed_cols = LIVE_SUPPORTED_FEATURE_NAMES | vocab_cols
    unsupported = [name for name in feature_names if name not in allowed_cols]
    if unsupported:
        raise ValueError(
            f"{cohort} model {model_name!r} requires unsupported live feature columns: {unsupported!r}"
        )

    loaded_est = joblib.load(model_path)
    if not hasattr(loaded_est, "predict"):
        raise ValueError(f"{cohort} model.joblib object lacks required predict() method")

    return VerifiedCohortEstimator(
        cohort=cohort,
        model_name=model_name,
        feature_names=feature_names,
        cohort_vocabulary=cohort_vocab,
        feature_contract_sha256=expected_contract_sha,
        model_sha256=file_sha256(model_path),
        estimator=cast(_PredictEstimator, loaded_est),
    )


def load_verified_bundle_cross_sectional_estimators(
    bundle_dir: Path,
) -> VerifiedBundleCrossSectionalScorers:
    """Verify ``bundle_dir`` SHA-256 integrity and load ``sp500`` + ``midcap_liquid`` ``.joblib`` estimators."""
    verify_three_cohort_bundle(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    bundle_manifest_sha = file_sha256(manifest_path)
    top_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cohorts_map = top_manifest["cohorts"]
    return VerifiedBundleCrossSectionalScorers(
        bundle_manifest_sha256=bundle_manifest_sha,
        sp500=_load_one_cohort_estimator(bundle_dir, dict(cohorts_map["sp500"]), cohort="sp500"),
        midcap_liquid=_load_one_cohort_estimator(bundle_dir, dict(cohorts_map["midcap_liquid"]), cohort="midcap_liquid"),
    )


__all__ = [
    "VerifiedBundleCrossSectionalScorers",
    "VerifiedCohortEstimator",
    "load_verified_bundle_cross_sectional_estimators",
]
