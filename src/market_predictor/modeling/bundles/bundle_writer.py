"""Atomic writer for three-cohort model bundles and out-of-sample prediction frames."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from market_predictor.evidence.hashing import file_sha256
from market_predictor.modeling.bundles.contracts import (
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    BoolArray,
    CohortBundlePayload,
    FloatArray,
    IntArray,
    _write_json_atomic,
    compute_feature_contract_sha256,
)


def _build_oos_predictions_frame(
    *,
    decision_dates: Sequence[str],
    entry_dates: Sequence[str],
    exit_dates: Sequence[str],
    security_ids: Sequence[str],
    tickers: Sequence[str],
    cohorts: Sequence[str],
    sectors: Sequence[str],
    binary_biotech: BoolArray,
    scores: FloatArray,
    forward_returns: FloatArray,
    spy_returns: FloatArray,
    fold_time_block: IntArray,
    fold_unseen_issuer: IntArray,
    model_name: str,
    feature_matrix: FloatArray,
    feature_names: Sequence[str],
    row_indices: IntArray,
) -> pd.DataFrame:
    """Assemble the canonical out-of-sample predictions parquet frame for one cohort."""
    snapshots: list[str] = []
    for raw_idx in row_indices:
        idx = int(raw_idx)
        row_dict: dict[str, float | None] = {}
        for col_j, fname in enumerate(feature_names):
            val = float(feature_matrix[idx, col_j])
            row_dict[fname] = val if math.isfinite(val) else None
        snapshots.append(json.dumps(row_dict, separators=(",", ":"), sort_keys=True, allow_nan=False))

    idx_list = [int(i) for i in row_indices]
    return pd.DataFrame(
        {
            "decision_date": [decision_dates[i] for i in idx_list],
            "entry_date": [entry_dates[i] for i in idx_list],
            "exit_date": [exit_dates[i] for i in idx_list],
            "security_id": [security_ids[i] for i in idx_list],
            "ticker": [tickers[i] for i in idx_list],
            "cohort": [cohorts[i] for i in idx_list],
            "sector": [sectors[i] for i in idx_list],
            "binary_biotech": [bool(binary_biotech[i]) for i in idx_list],
            "score": scores[row_indices].astype(np.float64),
            "forward_return": forward_returns[row_indices].astype(np.float64),
            "spy_return": spy_returns[row_indices].astype(np.float64),
            "fold_time_block": fold_time_block[row_indices].astype(np.int64),
            "fold_unseen_issuer": fold_unseen_issuer[row_indices].astype(np.int64),
            "model_name": [model_name] * len(idx_list),
            "feature_snapshot_json": snapshots,
        },
        columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS),
    )


def write_three_cohort_bundle(
    *,
    bundle_dir: Path,
    cohort_payloads: Mapping[str, CohortBundlePayload],
    code_commit: str | None,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Persist all three cohort bundles and the top-level SHA-256 manifest atomically."""
    missing = [name for name in THREE_COHORT_NAMES if name not in cohort_payloads]
    if missing:
        raise ValueError(f"cohort_payloads missing required cohorts: {missing!r}")

    bundle_dir.mkdir(parents=True, exist_ok=True)
    created_iso = created_at_utc or datetime.now(UTC).isoformat()
    top_cohorts: dict[str, Any] = {}

    for cohort_name in THREE_COHORT_NAMES:
        payload = cohort_payloads[cohort_name]
        if payload.cohort != cohort_name:
            raise ValueError(f"payload.cohort={payload.cohort!r} does not match key {cohort_name!r}")
        expected_contract = compute_feature_contract_sha256(
            payload.feature_names,
            cohort_vocabulary=payload.cohort_vocabulary,
        )
        if payload.feature_contract_sha256 != expected_contract:
            raise ValueError(
                f"feature_contract_sha256 mismatch for {cohort_name!r}: "
                f"{payload.feature_contract_sha256} != {expected_contract}"
            )
        missing_cols = [c for c in OOS_PREDICTIONS_REQUIRED_COLUMNS if c not in payload.oos_predictions.columns]
        if missing_cols:
            raise ValueError(f"oos_predictions for {cohort_name!r} missing required columns: {missing_cols}")

        c_dir = bundle_dir / cohort_name
        c_dir.mkdir(parents=True, exist_ok=True)

        model_path = c_dir / "model.joblib"
        tmp_model = model_path.with_name(f".model.{uuid4().hex}.tmp")
        try:
            import joblib

            joblib.dump(payload.estimator, tmp_model, compress=3)
            os.replace(tmp_model, model_path)
        finally:
            tmp_model.unlink(missing_ok=True)
        model_sha = file_sha256(model_path)

        oos_path = c_dir / "oos_predictions.parquet"
        tmp_oos = oos_path.with_name(f".oos.{uuid4().hex}.tmp")
        try:
            payload.oos_predictions.to_parquet(tmp_oos, index=False)
            os.replace(tmp_oos, oos_path)
        finally:
            tmp_oos.unlink(missing_ok=True)
        oos_sha = file_sha256(oos_path)

        cohort_manifest_path = c_dir / "bundle_manifest.json"
        cohort_manifest: dict[str, Any] = {
            "schema": THREE_COHORT_BUNDLE_SCHEMA,
            "cohort": cohort_name,
            "model_name": payload.model_name,
            "horizon_sessions": int(payload.horizon_sessions),
            "research_only": True,
            "actionable": False,
            "feature_names": list(payload.feature_names),
            "cohort_vocabulary": None if payload.cohort_vocabulary is None else list(payload.cohort_vocabulary),
            "feature_contract_sha256": payload.feature_contract_sha256,
            "model_sha256": model_sha,
            "oos_predictions_sha256": oos_sha,
            "training_window": payload.training_window,
            "source_cutoffs": payload.source_cutoffs,
            "acceptance_gates": payload.acceptance_gates,
            "cv_summary": payload.cv_summary,
            "portfolio_summary": payload.portfolio_summary,
        }
        _write_json_atomic(cohort_manifest_path, cohort_manifest)
        cohort_manifest_sha = file_sha256(cohort_manifest_path)

        top_cohorts[cohort_name] = {
            "bundle_manifest_path": f"{cohort_name}/bundle_manifest.json",
            "bundle_manifest_sha256": cohort_manifest_sha,
            "model_path": f"{cohort_name}/model.joblib",
            "model_sha256": model_sha,
            "feature_contract_sha256": payload.feature_contract_sha256,
            "oos_predictions_path": f"{cohort_name}/oos_predictions.parquet",
            "oos_predictions_sha256": oos_sha,
            "horizon_sessions": int(payload.horizon_sessions),
            "acceptance_passed": bool(payload.acceptance_gates.get("passed", False)),
            "actionable": False,
        }

    top_manifest: dict[str, Any] = {
        "schema": THREE_COHORT_BUNDLE_SCHEMA,
        "created_at_utc": created_iso,
        "code_commit": code_commit,
        "research_only": True,
        "actionable": False,
        "cohorts": top_cohorts,
    }
    _write_json_atomic(bundle_dir / "manifest.json", top_manifest)
    return top_manifest


__all__ = ["_build_oos_predictions_frame", "write_three_cohort_bundle"]
