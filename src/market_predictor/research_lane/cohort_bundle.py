"""Atomic three-cohort bundle serialization, SHA-256 verification, and plain-English reporting."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast
from uuid import uuid4

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.research_lane.panel import file_sha256

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    encoded = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True, allow_nan=False)
    try:
        tmp.write_text(encoded + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def compute_feature_contract_sha256(
    feature_names: Sequence[str],
    cohort_vocabulary: tuple[str, ...] | None = None,
) -> str:
    """Deterministic SHA-256 matching ``purged_cv.build_pooled_cohort_features`` when pooled."""
    if cohort_vocabulary is not None:
        body: dict[str, Any] = {
            "ordered_feature_names": list(feature_names),
            "cohort_vocabulary": list(cohort_vocabulary),
        }
    else:
        body = {"ordered_feature_names": list(feature_names)}
    payload = json.dumps(body, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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


def _resolve_contained_path(bundle_dir: Path, rel_path: str, *, label: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    candidate = (bundle_dir / rel_path).resolve()
    root_resolved = bundle_dir.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} escapes bundle_dir: {rel_path!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"{label} missing on disk: {candidate}")
    return candidate


def verify_three_cohort_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Fail-closed SHA-256 and governance verification of a three-cohort model bundle."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"three-cohort bundle manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read manifest.json: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be a JSON object")
    if manifest.get("schema") != THREE_COHORT_BUNDLE_SCHEMA:
        raise ValueError(f"unexpected bundle schema: {manifest.get('schema')!r}")
    if manifest.get("research_only") is not True:
        raise ValueError(f"research_only must be True, got {manifest.get('research_only')!r}")
    if manifest.get("actionable") is not False:
        raise ValueError(
            "top-level manifest actionable must be False without an explicit verified governance signature"
        )

    cohorts_obj = manifest.get("cohorts")
    if not isinstance(cohorts_obj, dict):
        raise ValueError("manifest.json missing cohorts mapping")

    verified_cohorts: dict[str, Any] = {}
    for cohort_name in THREE_COHORT_NAMES:
        entry = cohorts_obj.get(cohort_name)
        if not isinstance(entry, dict):
            raise ValueError(f"manifest.json missing cohort entry {cohort_name!r}")
        if entry.get("actionable") is not False:
            raise ValueError(
                f"cohort {cohort_name!r} top-level actionable must be False without governance signature"
            )

        bm_path = _resolve_contained_path(
            bundle_dir, str(entry.get("bundle_manifest_path") or ""), label=f"{cohort_name}.bundle_manifest_path"
        )
        m_path = _resolve_contained_path(
            bundle_dir, str(entry.get("model_path") or ""), label=f"{cohort_name}.model_path"
        )
        oos_path = _resolve_contained_path(
            bundle_dir, str(entry.get("oos_predictions_path") or ""), label=f"{cohort_name}.oos_predictions_path"
        )

        bm_sha = file_sha256(bm_path)
        if bm_sha != entry.get("bundle_manifest_sha256"):
            raise ValueError(
                f"bundle_manifest.json SHA-256 mismatch for {cohort_name!r}: "
                f"expected {entry.get('bundle_manifest_sha256')!r}, observed {bm_sha!r}"
            )
        m_sha = file_sha256(m_path)
        if m_sha != entry.get("model_sha256"):
            raise ValueError(
                f"model.joblib SHA-256 mismatch for {cohort_name!r}: "
                f"expected {entry.get('model_sha256')!r}, observed {m_sha!r}"
            )
        oos_sha = file_sha256(oos_path)
        if oos_sha != entry.get("oos_predictions_sha256"):
            raise ValueError(
                f"oos_predictions.parquet SHA-256 mismatch for {cohort_name!r}: "
                f"expected {entry.get('oos_predictions_sha256')!r}, observed {oos_sha!r}"
            )

        try:
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt bundle_manifest.json for {cohort_name!r}: {exc}") from exc

        if not isinstance(bm, dict):
            raise ValueError(f"bundle_manifest.json for {cohort_name!r} must be a JSON object")
        if bm.get("schema") != THREE_COHORT_BUNDLE_SCHEMA:
            raise ValueError(f"unexpected cohort manifest schema for {cohort_name!r}: {bm.get('schema')!r}")
        if bm.get("cohort") != cohort_name:
            raise ValueError(f"cohort manifest name mismatch: expected {cohort_name!r}, got {bm.get('cohort')!r}")
        if bm.get("research_only") is not True:
            raise ValueError(f"cohort {cohort_name!r} research_only must be True")
        if bm.get("actionable") is not False:
            raise ValueError(
                f"cohort {cohort_name!r} bundle_manifest actionable must be False without governance signature"
            )
        if bm.get("model_sha256") != m_sha:
            raise ValueError(f"cohort {cohort_name!r} inner model_sha256 mismatch")
        if bm.get("oos_predictions_sha256") != oos_sha:
            raise ValueError(f"cohort {cohort_name!r} inner oos_predictions_sha256 mismatch")

        raw_fnames = bm.get("feature_names")
        if not isinstance(raw_fnames, list) or not all(isinstance(x, str) and x.strip() for x in raw_fnames):
            raise ValueError(f"cohort {cohort_name!r} feature_names must be a non-empty list of strings")
        raw_vocab = bm.get("cohort_vocabulary")
        vocab_tuple: tuple[str, ...] | None
        if raw_vocab is None:
            vocab_tuple = None
        elif isinstance(raw_vocab, list) and all(isinstance(x, str) and x.strip() for x in raw_vocab):
            vocab_tuple = tuple(raw_vocab)
        else:
            raise ValueError(f"cohort {cohort_name!r} cohort_vocabulary must be a list of strings or null")

        recomputed_contract = compute_feature_contract_sha256(raw_fnames, cohort_vocabulary=vocab_tuple)
        if bm.get("feature_contract_sha256") != recomputed_contract or entry.get("feature_contract_sha256") != recomputed_contract:
            raise ValueError(
                f"cohort {cohort_name!r} feature_contract_sha256 mismatch: expected {recomputed_contract!r}"
            )

        oos_schema = cast(Any, pq).read_schema(oos_path)
        missing_cols = [c for c in OOS_PREDICTIONS_REQUIRED_COLUMNS if c not in oos_schema.names]
        if missing_cols:
            raise ValueError(f"cohort {cohort_name!r} oos_predictions.parquet missing columns: {missing_cols}")

        verified_cohorts[cohort_name] = {
            "model_name": bm.get("model_name"),
            "horizon_sessions": bm.get("horizon_sessions"),
            "bundle_manifest_sha256": bm_sha,
            "model_sha256": m_sha,
            "oos_predictions_sha256": oos_sha,
            "feature_contract_sha256": recomputed_contract,
            "oos_rows": int(cast(Any, pq).read_metadata(oos_path).num_rows),
            "acceptance_passed": bool(entry.get("acceptance_passed", False)),
            "actionable": False,
        }

    return {
        "schema": THREE_COHORT_BUNDLE_SCHEMA,
        "bundle_dir": bundle_dir.as_posix(),
        "verified": True,
        "research_only": True,
        "actionable": False,
        "cohorts": verified_cohorts,
    }


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{100.0 * value:.2f}%"


def _fmt_num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def render_plain_english_summary(report: Mapping[str, Any]) -> str:
    """Render a concrete, plain-English Markdown summary following AGENTS.md §1 rules."""
    lines: list[str] = [
        "# Three-Cohort Research Training and Funded Portfolio Evaluation Summary",
        "",
        "## Scope, Definitions, and Research-Label Notice",
        "",
        "- **Benchmark (SPY):** All comparisons use **SPY**, the exchange-traded fund that tracks the S&P 500 index.",
        (
            "- **Daily-close maximum drawdown:** Defined throughout this report as the largest percentage drop "
            "from a previous portfolio high to a subsequent low, measured at every trading day's market close."
        ),
        (
            "- **Return labels:** Cross-sectional and earnings out-of-sample split scores use **research labels** "
            "built from provider split- and dividend-adjusted daily prices."
        ),
        (
            "- **Governance status:** Every saved model bundle is marked `research_only = true` and "
            "`actionable = false`. Historical backtests alone do not authorize live trading; prospective "
            "out-of-sample shadow tracking is required first."
        ),
        "",
    ]

    window = report.get("window", {})
    lines.extend(
        [
            "## Evaluation Window and Universe Denominators",
            "",
            (
                f"- **Development scoring window:** `{window.get('decision_start', 'n/a')}` through "
                f"`{window.get('development_end', 'n/a')}` (no bars, filings, or outcomes dated after "
                f"`{window.get('development_end', 'n/a')}` were used to select models or build primary bundles)."
            ),
        ]
    )

    cs_audit = report.get("cross_sectional_audit", {})
    if cs_audit:
        m2b = cs_audit.get("midcap_2b_filter_summary", {})
        m5b = cs_audit.get("midcap_5b_filter_summary", {})
        lines.extend(
            [
                (
                    "- **Primary cross-sectional sample (21-session non-overlapping close-to-close windows):** "
                    f"`{cs_audit.get('sampled_decision_dates_count', 0)}` decision dates from "
                    f"`{cs_audit.get('first_sampled_decision_date', 'n/a')}` to "
                    f"`{cs_audit.get('last_sampled_decision_date', 'n/a')}`."
                ),
                f"- **S&P 500 cohort rows:** `{cs_audit.get('sp500_eligible_issuer_sessions', 0)}` eligible S&P 500 issuer-sessions.",
                (
                    f"- **Mid-cap liquid ($2B floor) cohort rows:** `{m2b.get('eligible_count', 0)}` eligible issuer-sessions "
                    f"out of `{m2b.get('total_evaluated', 0)}` evaluated non-S&P-500 issuer-sessions "
                    f"({_fmt_pct(m2b.get('eligible_share'))}), after excluding non-US/non-operating securities and enforcing "
                    "unadjusted close >= $5.00, trailing 20-session median dollar volume >= $15M, and causal market cap >= $2B."
                ),
                (
                    f"- **Mid-cap liquid ($5B sensitivity) cohort rows:** `{m5b.get('eligible_count', 0)}` eligible issuer-sessions "
                    f"out of `{m5b.get('total_evaluated', 0)}` evaluated non-S&P-500 issuer-sessions "
                    f"({_fmt_pct(m5b.get('eligible_share'))})."
                ),
                (
                    f"- **Binary clinical-biotech tagging:** `{cs_audit.get('binary_biotech_flagged_issuer_sessions', 0)}` "
                    f"issuer-sessions out of `{cs_audit.get('total_pooled_issuer_sessions', 0)}` pooled issuer-sessions "
                    "were tagged as pharma/biotech (SEC SIC 2834/2836 or pre-cutoff clinical/FDA catalyst) "
                    "and capped at 0% in Core+Sleeve portfolios."
                ),
                (
                    f"- **Unknown sector preservation:** `{cs_audit.get('unknown_sector_issuer_sessions', 0)}` pooled "
                    "issuer-sessions remained explicitly labeled `Unknown` rather than being silently assigned to `Industrials`."
                ),
            ]
        )
        reasons = m2b.get("exclusion_reason_counts", {})
        if reasons:
            reason_parts = [f"`{k}`: {v}" for k, v in reasons.items()]
            lines.append(
                "- **Mid-cap ($2B) exclusion counts by reason (unit = non-S&P-500 issuer-sessions):** "
                + ", ".join(reason_parts)
                + "."
            )

    earn_audit = report.get("earnings_audit", {})
    if earn_audit:
        sp_elig = earn_audit.get("sp500_historical_episodes_eligible_pre_2024_05_28", 0)
        sp_tot = earn_audit.get("sp500_historical_episodes_total_rows", 0)
        mc_elig = earn_audit.get("midcap_8k_202_eligible_2b", 0)
        mc_ov = earn_audit.get("midcap_8k_202_strict_overnight", 0)
        mc_cand = earn_audit.get("midcap_8k_202_candidates_in_window", 0)
        dev_tot = earn_audit.get("development_pooled_earnings_episodes", 0)
        ext_tot = earn_audit.get("post_may_2024_extension_episodes", 0)
        lines.extend(
            [
                (
                    f"- **Overnight earnings cohort (development window):** `{sp_elig}` eligible matured "
                    f"S&P 500 episodes out of `{sp_tot}` retained rows, plus `{mc_elig}` eligible mid-cap "
                    f"($2B) strict-overnight 8-K Item 2.02 episodes (from `{mc_ov}` strict-overnight "
                    f"releases out of `{mc_cand}` in-window Item 2.02 releases), totaling `{dev_tot}` "
                    "pooled development earnings episodes."
                ),
                (
                    f"- **Post-May-2024 earnings extension (tracked separately):** `{ext_tot}` "
                    "S&P 500 earnings episodes dated after 2024-05-28."
                ),
            ]
        )

    lines.extend(["", "## Pre-Registered Acceptance Gates by Cohort", ""])
    gates_map = report.get("acceptance_gates", {})
    for cohort_name in THREE_COHORT_NAMES:
        g = gates_map.get(cohort_name)
        if not isinstance(g, Mapping):
            continue
        status_txt = (
            "PASSED (still research_only / actionable=false pending prospective shadow tracking)"
            if g.get("passed")
            else "DID NOT PASS"
        )
        tb_g = g.get("time_block_cv", {}).get("gates", {})
        iss_g = g.get("unseen_issuer_cv", {}).get("gates", {})
        fp_g = g.get("funded_portfolio", {})
        lines.append(
            f"- **{cohort_name}:** {status_txt}. "
            f"Purged Time-Block CV rank-lift Newey-West t = {_fmt_num(tb_g.get('rank_lift_nw_t', {}).get('observed'))} "
            f"(positive years = {_fmt_pct(tb_g.get('positive_year_share', {}).get('observed'))}); "
            f"Unseen-Issuer CV rank-lift Newey-West t = {_fmt_num(iss_g.get('rank_lift_nw_t', {}).get('observed'))} "
            f"(positive years = {_fmt_pct(iss_g.get('positive_year_share', {}).get('observed'))}); "
            f"Funded portfolio net excess vs SPY = {_fmt_pct(fp_g.get('base_excess_vs_spy'))}, "
            f"ex-top-1-winner excess vs SPY = {_fmt_pct(fp_g.get('ex_top_1_excess_vs_spy'))}."
        )

    lines.extend(["", "## Funded Portfolio Behavior and Outcomes", ""])
    portfolios = report.get("portfolios", {})
    for p_key, p_obj in portfolios.items():
        if not isinstance(p_obj, Mapping):
            continue
        cfg = p_obj.get("config", {})
        desc = str(p_obj.get("description") or p_key)
        complete = bool(p_obj.get("portfolio_complete"))
        unresolved_n = int(p_obj.get("unresolved_exits_count", 0))
        res_block = p_obj.get("results") if complete else p_obj.get("diagnostic_excluding_unresolved_exits")

        idle_phrase = (
            "kept unused money in cash earning 0%"
            if cfg.get("idle_mode") == "cash"
            else "invested unused money in SPY"
        )
        core_w = float(cfg.get("core_spy_weight", 0.0) or 0.0)
        core_phrase = f"held a {100.0 * core_w:.0f}% core SPY allocation and " if core_w > 0.0 else ""
        max_w_pct = 100.0 * float(cfg.get("max_single_name_weight", 0.0))
        bio_w_pct = 100.0 * float(cfg.get("max_binary_biotech_weight", 0.0))
        lines.append(f"### {p_key}")
        lines.append(
            f"- **What the strategy did:** {desc} Specifically, it {core_phrase}bought up to "
            f"{cfg.get('max_names')} highest-ranked eligible stocks (capped at {max_w_pct:.1f}% per stock "
            f"and {bio_w_pct:.1f}% in binary biotech) and {idle_phrase}."
        )
        if not complete:
            lines.append(
                f"- **Unresolved delisted exits notice:** This simulation encountered `{unresolved_n}` active "
                "holding exit(s) with no exchange price and no verified documentary cash settlement. No exit "
                "prices were invented. The numbers below come from the diagnostic re-run excluding those "
                f"`{unresolved_n}` unresolved issuer(s) and cannot pass the funded acceptance gate."
            )
        if isinstance(res_block, Mapping) and isinstance(res_block.get("base"), Mapping):
            base = res_block["base"]
            ex1 = res_block.get("ex_top_1", {})
            ex3 = res_block.get("ex_top_3", {})
            s2x = res_block.get("cost_stress_2x") or {}
            first_s = base.get("first_session")
            last_s = base.get("last_session")
            sess_n = base.get("sessions_count")
            lines.append(
                f"- **Base funded outcome ({first_s} to {last_s}, {sess_n} trading sessions):** "
                f"Total return {_fmt_pct(base.get('total_return'))} vs SPY {_fmt_pct(base.get('spy_buy_hold_gross_return'))} "
                f"(excess {_fmt_pct(base.get('excess_return_vs_spy'))}); "
                f"annualized return {_fmt_pct(base.get('annualized_return'))}; "
                f"daily-close maximum drawdown {_fmt_pct(base.get('daily_close_max_drawdown'))} "
                f"(SPY daily-close maximum drawdown {_fmt_pct(base.get('spy_buy_hold_max_drawdown'))}); "
                f"average weights = {_fmt_pct(base.get('average_stock_weight'))} stocks / "
                f"{_fmt_pct(base.get('average_spy_weight'))} SPY / {_fmt_pct(base.get('average_cash_weight'))} cash; "
                f"positive excess calendar years = {_fmt_pct(base.get('positive_excess_year_share'))}."
            )
            lines.append(
                f"- **Concentration and cost stress:** Excluding top-1 winner excess vs SPY = {_fmt_pct(ex1.get('excess_return_vs_spy'))}; "
                f"excluding top-3 winners excess vs SPY = {_fmt_pct(ex3.get('excess_return_vs_spy'))}; "
                f"at 2x transaction costs excess vs SPY = {_fmt_pct(s2x.get('excess_return_vs_spy'))}."
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


__all__ = [
    "CohortBundlePayload",
    "OOS_PREDICTIONS_REQUIRED_COLUMNS",
    "THREE_COHORT_BUNDLE_SCHEMA",
    "THREE_COHORT_NAMES",
    "_build_oos_predictions_frame",
    "_json_safe",
    "_write_json_atomic",
    "_write_text_atomic",
    "compute_feature_contract_sha256",
    "render_plain_english_summary",
    "verify_three_cohort_bundle",
    "write_three_cohort_bundle",
]
