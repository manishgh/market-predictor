"""Atomic three-cohort bundle serialization, SHA-256 verification, and plain-English reporting."""

from __future__ import annotations

from market_predictor.modeling.bundles.bundle_writer import (
    _build_oos_predictions_frame,
    write_three_cohort_bundle,
)
from market_predictor.modeling.bundles.contracts import (
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    _json_safe,
    _write_json_atomic,
    _write_text_atomic,
    compute_feature_contract_sha256,
)
from market_predictor.modeling.bundles.manifest_verifier import verify_three_cohort_bundle
from market_predictor.modeling.bundles.summary_renderer import render_plain_english_summary

__all__ = [
    "DEFAULT_BUNDLE_DIR",
    "OOS_PREDICTIONS_REQUIRED_COLUMNS",
    "THREE_COHORT_BUNDLE_SCHEMA",
    "THREE_COHORT_NAMES",
    "CohortBundlePayload",
    "_build_oos_predictions_frame",
    "_json_safe",
    "_write_json_atomic",
    "_write_text_atomic",
    "compute_feature_contract_sha256",
    "render_plain_english_summary",
    "verify_three_cohort_bundle",
    "write_three_cohort_bundle",
]
