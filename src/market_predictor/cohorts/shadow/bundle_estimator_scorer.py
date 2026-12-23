"""Verify the saved bundle's hashes, then load its mid-cap model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from market_predictor.cohorts.shadow.contracts import _resolve_contained_file
from market_predictor.cohorts.shadow.live_midcap_features import LIVE_FEATURE_NAMES
from market_predictor.cohorts.training.contracts import FloatArray
from market_predictor.evidence.hashing import file_sha256
from market_predictor.modeling.bundles.manifest_verifier import verify_three_cohort_bundle


@dataclass(frozen=True, slots=True)
class VerifiedCohortEstimator:
    bundle_manifest_sha256: str
    model_name: str
    feature_names: tuple[str, ...]
    estimator: Any

    def predict_scores(self, features: FloatArray) -> FloatArray:
        if features.shape[1] != len(self.feature_names):
            raise ValueError(f"model expects {len(self.feature_names)} inputs, got {features.shape[1]}")
        if not features.shape[0]:
            return np.empty(0, dtype=np.float64)
        return np.asarray(self.estimator.predict(features), dtype=np.float64).reshape(-1)


def load_verified_midcap_estimator(bundle_dir: Path) -> VerifiedCohortEstimator:
    import joblib  # imported here so that the HTTP API never loads it

    verify_three_cohort_bundle(bundle_dir)
    manifest = bundle_dir / "manifest.json"
    entry = json.loads(manifest.read_text(encoding="utf-8"))["cohorts"]["midcap_liquid"]
    details = json.loads(
        _resolve_contained_file(bundle_dir, entry["bundle_manifest_path"], label="bundle_manifest_path").read_text(encoding="utf-8")
    )
    names = tuple(details["feature_names"])
    if names != LIVE_FEATURE_NAMES:
        raise ValueError(f"the saved model needs inputs the live run does not build: {sorted(set(names) ^ set(LIVE_FEATURE_NAMES))}")
    model = joblib.load(_resolve_contained_file(bundle_dir, entry["model_path"], label="model_path"))
    return VerifiedCohortEstimator(file_sha256(manifest), str(details["model_name"]), names, model)


__all__ = ["VerifiedCohortEstimator", "load_verified_midcap_estimator"]
