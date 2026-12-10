"""Compatibility facade re-exporting canonical bundle I/O from ``modeling.bundles``."""

from __future__ import annotations

from market_predictor.modeling.bundles import (
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    CohortBundlePayload,
    _build_oos_predictions_frame,
    _json_safe,
    _write_json_atomic,
    _write_text_atomic,
    compute_feature_contract_sha256,
    render_plain_english_summary,
    verify_three_cohort_bundle,
    write_three_cohort_bundle,
)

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
