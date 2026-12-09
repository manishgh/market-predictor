"""Real-data three-cohort training, purged/unseen-issuer CV, and funded portfolio pipeline (WP-C3).

Trains, cross-validates, evaluates, and bundles three research-lane equity cohorts strictly on
retained historical data (``<= development_end``, default ``2024-05-28``) with zero lookahead:

1. ``sp500``: Point-in-time S&P 500 constituents (21-session primary / 10-session secondary).
2. ``midcap_liquid``: Point-in-time non-S&P-500 US operating common stocks passing Phase A
   ``WP-A1`` hygiene and liquidity floors (``>= $2B`` market cap, ``>= $15M`` 20-day median ADV,
   ``>= $5`` unadjusted close; plus ``>= $5B`` sensitivity slice) with Phase A ``WP-A2`` GICS
   sector classification (missing/unmapped stays ``"Unknown"``) and Phase B ``WP-B3`` binary
   biotech risk tagging.
3. ``catalyst_earnings``: Overnight earnings swing cohort combining retained S&P 500 earnings
   episodes (``2019-07-09..2024-05-28`` development window, plus post-May-2024 extension tracked
   separately) and mid-cap ``8-K Item 2.02`` overnight releases with Phase B ``WP-B1`` Day-1
   intraday confirmation and Phase B ``WP-B2`` SEC content/SUE features.

Every bundle artifact written by this module carries ``research_only = True`` and
``actionable = False`` regardless of backtest outcome; prospective shadow verification is
required prior to any promotion.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, Protocol, cast
from uuid import uuid4

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from market_predictor.core.runtime_memory import guard
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.heavy_jobs import heavy_job_lease, heavy_job_runtime_dir
from market_predictor.process_memory import release_unused_process_memory
from market_predictor.research_lane import (
    benchmark_tilt,
    beta_neutral,
    indicators,
    predictors,
    wider_universe,
)
from market_predictor.research_lane.cohort_portfolio import (
    ConcentrationSensitivityResult,
    CostModel,
    PortfolioSimulationResult,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    simulate_with_concentration_sensitivity,
)
from market_predictor.research_lane.company_facts import IssuerFacts, keep_filed_by
from market_predictor.research_lane.intraday_confirmation import (
    DAY1_CONFIRMATION_FEATURE_NAMES,
    SessionBar,
    compute_day1_confirmation_single,
    resolve_decision_cutoff_utc,
)
from market_predictor.research_lane.midcap_universe_filter import (
    ADV_WINDOW_SESSIONS,
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
    FALLBACK_SHARE_TAGS,
    PRIMARY_SHARE_TAGS,
    SENSITIVITY_MIN_MARKET_CAP_USD,
    classify_us_operating_common_stock,
    evaluate_midcap_liquid_eligibility,
    latest_causal_common_shares,
    summarize_midcap_filter_counts,
)
from market_predictor.research_lane.news_catalyst_classifier import (
    BINARY_BIOTECH_PHARMA_SICS,
    NewsArticleRecord,
    SecFilingMention,
    assess_binary_event_risk,
)
from market_predictor.research_lane.panel import (
    DEFAULT_DEVELOPMENT_END,
    MARKET_TIMEZONE,
    ResearchPanel,
    SealedPeriodError,
    check_development_end,
    file_sha256,
)
from market_predictor.research_lane.prospective_contracts import resolve_xnys_session_clock
from market_predictor.research_lane.purged_cv import (
    CohortEvaluationSlice,
    CVEvaluationReport,
    build_pooled_cohort_features,
    check_cv_acceptance_gates,
    evaluate_cv_predictions,
    generate_issuer_group_splits,
    generate_purged_time_block_splits,
)
from market_predictor.research_lane.sec_content_features import (
    COST_OF_REVENUE_TAGS,
    EPS_TAGS,
    GROSS_PROFIT_TAGS,
    REVENUE_TAGS,
    SecFilingRecord,
    compute_causal_fundamental_surprise,
    compute_dilution_and_distress_features,
)
from market_predictor.research_lane.sector_classification import (
    UNKNOWN_SECTOR,
    classify_issuer_sector,
    normalize_cik,
    parse_sic_code,
)
from market_predictor.research_lane.settlement_ledger import (
    DocumentarySettlement,
    build_alpaca_cash_merger_settlements,
    load_verified_settlement_ledger,
)
from market_predictor.research_lane.trial_log import (
    TRIAL_LOG_NAME,
    append_trial,
    git_identity,
)
from market_predictor.research_lane.two_signal_engine import (
    CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
    ContinuousMomentumTwoSignalEstimator,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

THREE_COHORT_BUNDLE_SCHEMA: Final[str] = "market_predictor.research_lane.three_cohort_bundle.v1"
THREE_COHORT_NAMES: Final[tuple[str, ...]] = ("sp500", "midcap_liquid", "catalyst_earnings")
DEFAULT_BUNDLE_DIR: Final[Path] = Path("data/research/research_lane/models/three_cohort_v1")
DEFAULT_REPORT_DIR: Final[Path] = Path("data/reports/phase_c_three_cohort_evaluation")
COMMAND_NAME: Final[str] = "train-three-cohorts-v1"

HISTORICAL_EARNINGS_PATH: Final[Path] = Path(
    "data/reports/review_archive/review-mp-integration-1796221809454/cohort/historical_episodes.jsonl"
)
NOVEMBER_EXTENSION_EARNINGS_PATH: Final[Path] = Path(
    "data/reports/earnings_2022_and_refit_20261207/november_extension.parquet"
)
TRIAL_LOG_REL_PATH: Final[Path] = Path("data/research/research_lane") / TRIAL_LOG_NAME
CBOE_VOL_INDICES_PATH: Final[Path] = Path("data/research/research_lane/cboe_vol_indices/cboe_daily.parquet")

PRIMARY_DECISION_START: Final[date] = date(2019, 7, 9)
PRIMARY_HORIZON_SESSIONS: Final[int] = 21
SECONDARY_HORIZON_SESSIONS: Final[int] = 10
EARNINGS_HORIZON_SESSIONS: Final[int] = 10
MODEL_RANDOM_STATE: Final[int] = 42
RIDGE_ALPHA: Final[float] = 100.0
STAGE2_RIDGE_ALPHA: Final[float] = 200.0
DEFAULT_HGBR_MIN_SAMPLES_LEAF: Final[int] = 80
DEFAULT_MIN_REALIZED_VOL_20D: Final[float] = 0.006
DEFAULT_MIN_RANK_LIFT_NW_T: Final[float] = 2.0
DEFAULT_MIN_POSITIVE_YEAR_SHARE: Final[float] = 0.65

EARNINGS_DAY1_SUE_COMPOSITE_FEATURES: Final[tuple[str, ...]] = (
    "gap_held_flag",
    "intraday_follow_through",
    "close_location_in_range",
    "signed_gap",
    "sue_eps_surprise",
)

SELECTED_TECHNICAL_INDICATORS: Final[tuple[str, ...]] = (
    "rsi_14",
    "dist_sma_50",
    "dist_sma_200",
    "atr_pct_14",
    "vol_ratio_10_60",
    "sector_relative_return_21",
    "residual_return_21",
    "range_position_252",
    "dollar_volume_log_20",
    "cmf_20",
    "efficiency_ratio_20",
    "momentum_change_21",
)

BASE_CROSS_SECTIONAL_FEATURE_NAMES: Final[tuple[str, ...]] = (
    *(f"px_{name}" for name in predictors.PREDICTOR_NAMES),
    *(f"ind_{name}" for name in SELECTED_TECHNICAL_INDICATORS),
    "quality_slow",
)

SEC_CROSS_SECTIONAL_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "dilutive_offering_flag_60d",
    "dilutive_offering_count_60d",
    "accounting_distress_flag_60d",
    "activist_13d_flag_60d",
    "sue_eps_surprise",
    "revenue_acceleration_yoy",
    "gross_margin_delta_yoy",
    "sec_8k_count_21d",
    "sec_8k_recency_21d",
    "sec_8k_202_reaction_21d",
)

EARNINGS_BASE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "signed_gap",
    "abs_signed_gap",
    "sector_relative_gap",
    "spy_relative_gap",
    "log_trailing_dollar_volume_20d",
    "realized_vol_20d",
    "prior_return_20d_vs_spy",
)

EARNINGS_DAY1_SEC_FEATURE_NAMES: Final[tuple[str, ...]] = (
    *DAY1_CONFIRMATION_FEATURE_NAMES,
    "dilutive_offering_flag_60d",
    "dilutive_offering_count_60d",
    "accounting_distress_flag_60d",
    "activist_13d_flag_60d",
    "sue_eps_surprise",
    "revenue_acceleration_yoy",
    "gross_margin_delta_yoy",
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


# ---------------------------------------------------------------------------
# Helpers: JSON safety, atomic IO, deterministic hashing
# ---------------------------------------------------------------------------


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


def _session_iso_strings(sessions: npt.NDArray[np.datetime64]) -> tuple[str, ...]:
    return tuple(str(np.datetime_as_string(s, unit="D")) for s in sessions)


def _session_date_objects(sessions: npt.NDArray[np.datetime64]) -> tuple[date, ...]:
    return tuple(date.fromisoformat(iso) for iso in _session_iso_strings(sessions))


def _decision_cutoff_for_session(session_day: date) -> datetime:
    """Exact XNYS market-close UTC cutoff for ``session_day`` (fallback 20:00/21:00 UTC if outside cal)."""
    try:
        return resolve_decision_cutoff_utc(session_day, decision_mode="close")
    except Exception:
        ts = pd.Timestamp(session_day).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=16)
        return cast(datetime, ts.tz_convert("UTC").to_pydatetime())


def _session_open_utc_for_session(session_day: date) -> datetime:
    try:
        return resolve_xnys_session_clock(session_day).session_open_utc.astimezone(UTC)
    except Exception:
        ts = pd.Timestamp(session_day).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=9, minutes=30)
        return cast(datetime, ts.tz_convert("UTC").to_pydatetime())


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossSectionalDataset:
    """Sampled non-overlapping cross-sectional rows for ``sp500`` and ``midcap_liquid``."""

    horizon_sessions: int
    decision_dates: tuple[str, ...]
    entry_dates: tuple[str, ...]
    exit_dates: tuple[str, ...]
    security_ids: tuple[str, ...]
    tickers: tuple[str, ...]
    cohorts: tuple[str, ...]
    sectors: tuple[str, ...]
    binary_biotech: BoolArray
    midcap_5b_eligible: BoolArray
    base_features: FloatArray
    sec_features: FloatArray
    log_market_cap: FloatArray
    equal_rank_24: FloatArray
    forward_returns: FloatArray
    spy_returns: FloatArray
    entry_unadjusted_prices: FloatArray
    base_feature_names: tuple[str, ...]
    sec_feature_names: tuple[str, ...]
    sessions_calendar: tuple[str, ...]
    stage1_beta_neutral: FloatArray | None = None
    beta_252d: FloatArray | None = None
    idio_vol_60d: FloatArray | None = None

    @property
    def n_rows(self) -> int:
        return len(self.decision_dates)


@dataclass(frozen=True)
class EarningsDataset:
    """Overnight earnings swing episodes for S&P 500 and mid-cap ``8-K Item 2.02`` issuers."""

    horizon_sessions: int
    episode_ids: tuple[str, ...]
    decision_dates: tuple[str, ...]
    entry_dates: tuple[str, ...]
    exit_dates: tuple[str, ...]
    security_ids: tuple[str, ...]
    tickers: tuple[str, ...]
    cohorts: tuple[str, ...]
    sectors: tuple[str, ...]
    binary_biotech: BoolArray
    gap_features: FloatArray
    day1_sec_features: FloatArray
    log_market_cap: FloatArray
    forward_returns: FloatArray
    spy_returns: FloatArray
    entry_unadjusted_prices: FloatArray
    gap_feature_names: tuple[str, ...]
    day1_sec_feature_names: tuple[str, ...]
    sessions_calendar: tuple[str, ...]
    era_labels: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        return len(self.decision_dates)


@dataclass(frozen=True)
class ModelCVOutcome:
    """Out-of-sample CV predictions, metrics across both CV schemes, and final fitted estimator."""

    model_name: str
    feature_names: tuple[str, ...]
    cohort_vocabulary: tuple[str, ...] | None
    feature_contract_sha256: str
    oos_time_block_scores: FloatArray
    oos_unseen_issuer_scores: FloatArray
    fold_time_block: IntArray
    fold_unseen_issuer: IntArray
    time_block_report: CVEvaluationReport
    unseen_issuer_report: CVEvaluationReport
    midcap_5b_time_block_slice: CohortEvaluationSlice | None = None
    midcap_5b_unseen_issuer_slice: CohortEvaluationSlice | None = None
    fitted_estimator: Any = None
    feature_matrix: FloatArray | None = None


@dataclass(frozen=True)
class PortfolioAuditOutcome:
    """Funded portfolio simulation output with fail-closed unresolved-exit auditing."""

    label: str
    description: str
    config: SleeveConfig
    cost_model: CostModel
    sensitivity: ConcentrationSensitivityResult | None
    portfolio_complete: bool
    unresolved_exits: tuple[dict[str, str], ...] = ()
    diagnostic_ex_unresolved: ConcentrationSensitivityResult | None = None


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


def _opt_float(value: float | None) -> float:
    return float(value) if (value is not None and math.isfinite(value)) else math.nan


@dataclass(frozen=True)
class ZeroFitBaselineEstimator:
    """Serializable deterministic zero-fit estimator for ``equal_rank_24`` fallback bundles."""

    feature_names: tuple[str, ...]
    random_state: int = MODEL_RANDOM_STATE
    weights: tuple[float, ...] = field(default=())

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {arr.shape}")
        if arr.shape[1] == 0:
            return np.full(arr.shape[0], np.nan, dtype=np.float64)
        finite = np.isfinite(arr)
        counts = finite.sum(axis=1)
        totals = np.where(finite, arr, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan).astype(np.float64)


class _FitPredictEstimator(Protocol):
    def fit(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Any: ...
    def predict(self, x: npt.ArrayLike) -> Any: ...


class NanSafeHistGradientBoostingRegressor:
    """Deterministic HistGradientBoostingRegressor preserving native NaN handling while dropping all-NaN train columns."""

    def __init__(
        self,
        *,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        max_iter: int = 120,
        min_samples_leaf: int = DEFAULT_HGBR_MIN_SAMPLES_LEAF,
        l2_regularization: float = 5.0,
        random_state: int = MODEL_RANDOM_STATE,
    ) -> None:
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state
        self.active_cols_: IntArray = np.empty(0, dtype=np.int64)
        self.fallback_mean_: float = 0.0
        self.estimator_: HistGradientBoostingRegressor | None = None

    def fit(self, x: npt.ArrayLike, y: npt.ArrayLike) -> NanSafeHistGradientBoostingRegressor:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        self.fallback_mean_ = float(np.mean(y_arr)) if y_arr.size > 0 else 0.0
        active = np.flatnonzero(np.any(np.isfinite(x_arr), axis=0)).astype(np.int64)
        self.active_cols_ = active
        if active.size == 0 or y_arr.size < 2:
            self.estimator_ = None
            return self
        est = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
        )
        est.fit(x_arr[:, active], y_arr)
        self.estimator_ = est
        return self

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self.estimator_ is None or self.active_cols_.size == 0:
            return np.full(x_arr.shape[0], self.fallback_mean_, dtype=np.float64)
        return np.asarray(self.estimator_.predict(x_arr[:, self.active_cols_]), dtype=np.float64)


class Stage2ResidualEstimator:
    """Picklable Two-Stage residual estimator: ``X[:, stage1_col] + residual_estimator.predict(X[:, residual_cols])``.

    Fits ``residual_estimator`` strictly on ``y - X[:, stage1_col]`` using only the causal residual
    feature columns (e.g. ``SEC_CROSS_SECTIONAL_FEATURE_NAMES``), preserving Stage-1 factor neutrality
    while learning idiosyncratic catalyst adjustments.
    """

    def __init__(
        self,
        *,
        residual_estimator: Any,
        stage1_feature_index: int = 0,
        residual_feature_indices: tuple[int, ...] | None = None,
        feature_names: tuple[str, ...] = (),
    ) -> None:
        self.residual_estimator = residual_estimator
        self.stage1_feature_index = int(stage1_feature_index)
        self.residual_feature_indices = residual_feature_indices
        self.feature_names = tuple(feature_names)
        self.is_fitted_: bool = False

    def _residual_slice(self, x_arr: FloatArray) -> FloatArray:
        if self.residual_feature_indices is not None:
            return x_arr[:, list(self.residual_feature_indices)]
        cols = [i for i in range(x_arr.shape[1]) if i != self.stage1_feature_index]
        return x_arr[:, cols]

    def fit(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Stage2ResidualEstimator:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {x_arr.shape}")
        base = x_arr[:, self.stage1_feature_index]
        valid = np.isfinite(base) & np.isfinite(y_arr)
        if int(valid.sum()) >= 2:
            resid_y = y_arr[valid] - base[valid]
            self.residual_estimator.fit(self._residual_slice(x_arr[valid]), resid_y)
            self.is_fitted_ = True
        else:
            self.is_fitted_ = False
        return self

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {x_arr.shape}")
        base = x_arr[:, self.stage1_feature_index].astype(np.float64)
        if not self.is_fitted_:
            return base.copy()
        resid_pred = np.asarray(
            self.residual_estimator.predict(self._residual_slice(x_arr)),
            dtype=np.float64,
        )
        return np.where(np.isfinite(base), base + resid_pred, np.nan).astype(np.float64)


# ---------------------------------------------------------------------------
# Cross-sectional rank target & causal helper calculations
# ---------------------------------------------------------------------------


def _centered_rank_1d_finite(vals: FloatArray) -> FloatArray:
    """Tie-averaged centered percentile rank in ``[-0.5, +0.5]`` for a 1D finite array."""
    k = vals.size
    if k < 2:
        return np.zeros(k, dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    ranks = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i + 1
        while j < k and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return (ranks - 1.0) / float(k - 1) - 0.5


def compute_cross_sectional_rank_target(
    forward_returns: FloatArray,
    decision_dates: Sequence[str],
    cohort_ids: Sequence[str],
) -> FloatArray:
    """Map forward returns to centered percentile ranks ``[-0.5, +0.5]`` within each ``(decision_date, cohort)``.

    Removes macro market timing so learners fit pure within-cohort cross-sectional stock selection.
    """
    n_rows = len(decision_dates)
    fwd = np.asarray(forward_returns, dtype=np.float64)
    if fwd.shape != (n_rows,) or len(cohort_ids) != n_rows:
        raise ValueError("forward_returns, decision_dates, and cohort_ids must share identical length")

    target = np.full(n_rows, np.nan, dtype=np.float64)
    groups: dict[tuple[str, str], list[int]] = {}
    for idx in range(n_rows):
        if np.isfinite(fwd[idx]):
            groups.setdefault((decision_dates[idx], cohort_ids[idx]), []).append(idx)

    for indices in groups.values():
        k = len(indices)
        if k < 2:
            continue
        idx_arr = np.asarray(indices, dtype=np.int64)
        target[idx_arr] = _centered_rank_1d_finite(fwd[idx_arr])
    return target


def compute_factor_neutral_rank_target(
    forward_returns: FloatArray,
    decision_dates: Sequence[str],
    cohort_ids: Sequence[str],
    sectors: Sequence[str],
    beta_252d: FloatArray,
    idio_vol_60d: FloatArray,
) -> FloatArray:
    """Orthogonalize cross-sectional rank targets within each ``(decision_date, cohort)`` against ``[sector, beta_252d, idio_vol_60d]``.

    Uses strictly within-``(decision_date, cohort)`` OLS projection (zero cross-date leakage) so
    Stage-2 learners fit pure idiosyncratic stock selection rather than macro beta/sector timing.
    """
    n_rows = len(decision_dates)
    raw_rank = compute_cross_sectional_rank_target(forward_returns, decision_dates, cohort_ids)
    beta_arr = np.asarray(beta_252d, dtype=np.float64)
    ivol_arr = np.asarray(idio_vol_60d, dtype=np.float64)
    if len(sectors) != n_rows or beta_arr.shape != (n_rows,) or ivol_arr.shape != (n_rows,):
        raise ValueError("sectors, beta_252d, and idio_vol_60d must share length with decision_dates")

    out = np.full(n_rows, np.nan, dtype=np.float64)
    groups: dict[tuple[str, str], list[int]] = {}
    for idx in range(n_rows):
        if np.isfinite(raw_rank[idx]):
            groups.setdefault((decision_dates[idx], cohort_ids[idx]), []).append(idx)

    for indices in groups.values():
        k = len(indices)
        idx_arr = np.asarray(indices, dtype=np.int64)
        y = raw_rank[idx_arr]
        if k < 4:
            out[idx_arr] = y
            continue

        cols: list[FloatArray] = [np.ones(k, dtype=np.float64)]
        sec_vals = [sectors[int(i)] for i in idx_arr]
        uniq_sec = sorted({s for s in sec_vals if s and s != UNKNOWN_SECTOR})
        for sec_name in uniq_sec:
            cols.append(np.asarray([1.0 if s == sec_name else 0.0 for s in sec_vals], dtype=np.float64))

        b_sub = beta_arr[idx_arr]
        b_fin = np.isfinite(b_sub)
        b_rk = np.zeros(k, dtype=np.float64)
        if int(b_fin.sum()) >= 2:
            b_rk[b_fin] = _centered_rank_1d_finite(b_sub[b_fin])
        cols.append(b_rk)

        v_sub = ivol_arr[idx_arr]
        v_fin = np.isfinite(v_sub)
        v_rk = np.zeros(k, dtype=np.float64)
        if int(v_fin.sum()) >= 2:
            v_rk[v_fin] = _centered_rank_1d_finite(v_sub[v_fin])
        cols.append(v_rk)

        x_mat = np.column_stack(cols)
        xtx = x_mat.T @ x_mat
        xtx.flat[:: xtx.shape[0] + 1] += 1e-9
        coef = np.linalg.solve(xtx, x_mat.T @ y)
        resid = y - x_mat @ coef
        out[idx_arr] = _centered_rank_1d_finite(resid)

    return out


def _compute_trailing_realized_vol_20d_matrix(
    close: FloatArray,
    *,
    window: int = 20,
) -> FloatArray:
    """Strictly causal trailing ``window``-session daily return std on ``close[r-window..r]``."""
    n_sess, n_sec = close.shape
    if n_sess == 0 or n_sec == 0:
        return np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    rets = predictors.daily_returns(close)
    out: FloatArray = pd.DataFrame(rets).rolling(window, min_periods=window).std(ddof=1).to_numpy(dtype=np.float64)
    return out


def _compute_causal_beta_and_idio_vol(
    close: FloatArray,
    spy_close: FloatArray,
    raw_beta_252d: FloatArray,
    raw_idio_vol_60d: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return strictly causal ``(beta_252d, idio_vol_60d)`` with graceful 60d beta fallback when `< 252` warm-up rows exist."""
    beta_mat = np.asarray(raw_beta_252d, dtype=np.float64).copy()
    ivol_mat = np.asarray(raw_idio_vol_60d, dtype=np.float64).copy()

    if not np.all(np.isfinite(beta_mat)):
        # Compute strictly causal trailing 60-session OLS beta vs SPY for early warm-up rows (< 252 sessions).
        stock_ret = predictors.daily_returns(close)
        mkt_ret = predictors.daily_returns(spy_close)
        mkt_mat = np.broadcast_to(mkt_ret.reshape(-1, 1), stock_ret.shape)
        valid = np.isfinite(stock_ret) & np.isfinite(mkt_mat)
        r_clean = np.where(valid, stock_ret, np.nan)
        m_clean = np.where(valid, mkt_mat, np.nan)
        mean_r = pd.DataFrame(r_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)
        mean_m = pd.DataFrame(m_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)
        cov = pd.DataFrame(r_clean * m_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64) - mean_r * mean_m
        var_m = pd.DataFrame(m_clean * m_clean).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64) - mean_m * mean_m
        with np.errstate(invalid="ignore", divide="ignore"):
            beta_60 = np.where(var_m > 0.0, cov / var_m, np.nan)
        beta_mat = np.where(np.isfinite(beta_mat), beta_mat, beta_60)

    return beta_mat, ivol_mat


def _compute_trailing_median_dv_20d_matrix(
    close: FloatArray,
    volume: FloatArray,
    *,
    window: int = ADV_WINDOW_SESSIONS,
) -> FloatArray:
    """Strictly causal trailing ``window``-session median dollar volume ``[t-window+1..t]``."""
    n_sess, n_sec = close.shape
    out = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    if n_sess < window or n_sec == 0:
        return out
    dv = close * volume
    valid = np.isfinite(close) & (close > 0.0) & np.isfinite(volume) & (volume > 0.0) & np.isfinite(dv) & (dv > 0.0)
    dv_clean = np.where(valid, dv, np.nan)
    views = np.lib.stride_tricks.sliding_window_view(dv_clean, window, axis=0)
    # Process in row chunks to bound temporary memory.
    chunk = 64
    for start in range(0, views.shape[0], chunk):
        block = views[start : start + chunk]
        complete = np.all(np.isfinite(block), axis=-1)
        if np.any(complete):
            med = np.median(block, axis=-1)
            out[start + window - 1 : start + window - 1 + block.shape[0]] = np.where(
                complete & np.isfinite(med) & (med > 0.0), med, np.nan
            )
    return out


def _compute_8k_causal_features_for_issuer(
    event_sessions: npt.NDArray[np.int64],
    is_202: BoolArray,
    close_col: FloatArray,
    spy_close: FloatArray,
    sample_rows: npt.NDArray[np.int64],
    *,
    queried: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Strictly causal trailing 21-session 8-K count, recency, and Item 2.02 decayed reaction."""
    n_samp = sample_rows.size
    if not queried:
        nan_vec = np.full(n_samp, np.nan, dtype=np.float64)
        return nan_vec.copy(), nan_vec.copy(), nan_vec.copy()

    count_21d = np.zeros(n_samp, dtype=np.float64)
    recency_21d = np.zeros(n_samp, dtype=np.float64)
    rx_202_21d = np.full(n_samp, np.nan, dtype=np.float64)
    if event_sessions.size == 0:
        return count_21d, recency_21d, rx_202_21d

    order = np.argsort(event_sessions, kind="mergesort")
    ev_sorted = event_sessions[order]
    is_202_sorted = is_202[order]

    # Precompute causal 1-day excess reaction on each 2.02 event session (uses <= ev_row only).
    ev_202_rows = ev_sorted[is_202_sorted]
    rx_202_vals = np.full(ev_202_rows.size, np.nan, dtype=np.float64)
    for idx_e, r_ev in enumerate(ev_202_rows):
        ri = int(r_ev)
        if ri >= 1 and ri < close_col.size:
            c0, c1 = float(close_col[ri - 1]), float(close_col[ri])
            s0, s1 = float(spy_close[ri - 1]), float(spy_close[ri])
            if c0 > 0.0 and c1 > 0.0 and s0 > 0.0 and s1 > 0.0 and all(math.isfinite(v) for v in (c0, c1, s0, s1)):
                rx_202_vals[idx_e] = (c1 / c0 - 1.0) - (s1 / s0 - 1.0)

    for out_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        right = int(np.searchsorted(ev_sorted, r, side="right"))
        left = int(np.searchsorted(ev_sorted, r - 21, side="left"))
        cnt = right - left
        count_21d[out_i] = float(cnt)
        if cnt > 0:
            age = r - int(ev_sorted[right - 1])
            recency_21d[out_i] = float((22 - age) / 22.0)

        if ev_202_rows.size > 0:
            p202 = int(np.searchsorted(ev_202_rows, r, side="right")) - 1
            if p202 >= 0:
                age_202 = r - int(ev_202_rows[p202])
                if 0 <= age_202 <= 21 and np.isfinite(rx_202_vals[p202]):
                    rx_202_21d[out_i] = float(rx_202_vals[p202] * (0.5 ** (age_202 / 5.0)))

    return count_21d, recency_21d, rx_202_21d


def _sample_non_overlapping_rows(
    sessions: npt.NDArray[np.datetime64],
    *,
    decision_start: date,
    horizon_sessions: int,
) -> IntArray:
    """Return strictly non-overlapping session indices ``r`` with ``r + horizon < len(sessions)``."""
    n_sess = len(sessions)
    first = int(np.searchsorted(sessions, np.datetime64(decision_start, "D"), side="left"))
    rows: list[int] = []
    cursor = first
    while cursor + horizon_sessions < n_sess:
        rows.append(cursor)
        cursor += horizon_sessions
    return np.asarray(rows, dtype=np.int64)


# ---------------------------------------------------------------------------
# Cross-sectional feature & dataset builder (pure / testable + real-data safe)
# ---------------------------------------------------------------------------


_SLIM_FACT_TAGS: Final[frozenset[tuple[str, str]]] = frozenset(
    PRIMARY_SHARE_TAGS
    + FALLBACK_SHARE_TAGS
    + EPS_TAGS
    + REVENUE_TAGS
    + GROSS_PROFIT_TAGS
    + COST_OF_REVENUE_TAGS
)


def _slim_company_facts_for_date_queries(
    payload: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compress a raw SEC ``company_facts.json`` once per CIK into:

    1. ``slim_classify``: distinct ``(form, filed)`` pairs + ``ifrs-full`` ``filed`` dates (~20 rows)
       so ``classify_us_operating_common_stock`` returns bit-identical results without rescanning
       20,000+ XBRL observations per date.
    2. ``slim_numeric``: only the share-count, EPS, revenue, gross-profit, and cost-of-revenue
       concepts required by ``latest_causal_common_shares`` and ``compute_causal_fundamental_surprise``.
    """
    if payload is None:
        return None, None
    facts = payload.get("facts")
    if not isinstance(facts, Mapping):
        return None, None

    seen_forms: set[tuple[str, str]] = set()
    seen_ifrs_dates: set[str] = set()
    numeric_facts: dict[str, dict[str, Any]] = {}

    for taxonomy, concepts in facts.items():
        if not isinstance(concepts, Mapping):
            continue
        tax_str = str(taxonomy)
        is_ifrs = tax_str.strip().lower() == "ifrs-full"
        for concept_name, concept_obj in concepts.items():
            if not isinstance(concept_obj, Mapping):
                continue
            cname_str = str(concept_name)
            if (tax_str, cname_str) in _SLIM_FACT_TAGS:
                numeric_facts.setdefault(tax_str, {})[cname_str] = concept_obj
            units = concept_obj.get("units")
            if not isinstance(units, Mapping):
                continue
            for rows in units.values():
                if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                    continue
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    filed = row.get("filed")
                    if not isinstance(filed, str) or len(filed) < 10:
                        continue
                    filed_str = filed[:10]
                    if is_ifrs:
                        seen_ifrs_dates.add(filed_str)
                    raw_form = row.get("form")
                    if isinstance(raw_form, str) and raw_form.strip():
                        seen_forms.add((raw_form.strip().upper(), filed_str))

    classify_facts: dict[str, Any] = {}
    if seen_forms:
        classify_facts["us-gaap"] = {
            "_CondensedForms": {
                "units": {
                    "pure": [{"form": frm, "filed": fl} for frm, fl in sorted(seen_forms)]
                }
            }
        }
    if seen_ifrs_dates:
        classify_facts["ifrs-full"] = {
            "_CondensedIfrs": {
                "units": {
                    "pure": [{"filed": fl} for fl in sorted(seen_ifrs_dates)]
                }
            }
        }
    slim_classify = {"facts": classify_facts}
    slim_numeric = {"facts": numeric_facts}
    return slim_classify, slim_numeric


def build_cross_sectional_dataset_from_panel(
    panel: ResearchPanel,
    *,
    unadjusted_close: FloatArray,
    sp500_member_mask: BoolArray,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]],
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    ticker_lookup: Callable[[str, date], str] | None = None,
    articles_by_sid: Mapping[str, Sequence[NewsArticleRecord]] | None = None,
    sec_8k_mentions_by_sid: Mapping[str, Sequence[SecFilingMention]] | None = None,
    horizon_sessions: int = PRIMARY_HORIZON_SESSIONS,
    decision_start: date = PRIMARY_DECISION_START,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_2b_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
    min_market_cap_5b_usd: float = SENSITIVITY_MIN_MARKET_CAP_USD,
    min_realized_vol_20d: float = DEFAULT_MIN_REALIZED_VOL_20D,
    sec_queried_sids: frozenset[str] | None = None,
    unadjusted_volume: FloatArray | None = None,
    precomputed_panel_cache: dict[str, Any] | None = None,
) -> tuple[CrossSectionalDataset, dict[str, Any]]:
    """Build strictly causal ``sp500`` and ``midcap_liquid`` rows, masks, and audit counts.

    Every feature at decision session ``r`` reads strictly data dated ``<= sessions[r]`` close.
    Missing values remain ``NaN`` (never coerced to ``0.0``), and missing sectors remain
    ``"Unknown"`` (never silently coerced to ``"Industrials"``).
    """
    n_sess, n_sec = len(panel.sessions), len(panel.security_ids)
    if unadjusted_close.shape != (n_sess, n_sec) or sp500_member_mask.shape != (n_sess, n_sec):
        raise ValueError("unadjusted_close and sp500_member_mask must match panel shape")

    session_isos = _session_iso_strings(panel.sessions)
    session_dates = _session_date_objects(panel.sessions)
    sample_rows = _sample_non_overlapping_rows(
        panel.sessions,
        decision_start=decision_start,
        horizon_sessions=horizon_sessions,
    )
    if sample_rows.size == 0:
        raise ValueError(
            f"no non-overlapping decision rows available for horizon={horizon_sessions} "
            f"starting at {decision_start.isoformat()}"
        )

    sample_cutoffs = [_decision_cutoff_for_session(session_dates[int(r)]) for r in sample_rows]
    cache_hit = precomputed_panel_cache is not None and "verified_panel" in precomputed_panel_cache

    if cache_hit and precomputed_panel_cache is not None:
        cik_per_col: list[str | None] = precomputed_panel_cache["cik_per_col"]
        sic_per_col: list[str | int | None] = precomputed_panel_cache["sic_per_col"]
        name_per_col: list[str | None] = precomputed_panel_cache["name_per_col"]
        sector_mat_names: list[list[str]] = precomputed_panel_cache["sector_mat_names"]
        verified_panel: ResearchPanel = precomputed_panel_cache["verified_panel"]
        median_dv_20d: FloatArray = precomputed_panel_cache["median_dv_20d"]
        adv_basis: str = precomputed_panel_cache["adv_basis"]
        realized_vol_20d_mat: FloatArray = precomputed_panel_cache["realized_vol_20d_mat"]
    else:
        # Recompute exact point-in-time sector matrix via sector_classification (never default to Industrials).
        cik_per_col = [normalize_cik(sid) for sid in panel.security_ids]
        sic_per_col = []
        name_per_col = []
        for col_i, cik in enumerate(cik_per_col):
            meta = submissions_meta.get(cik, {}) if cik is not None else submissions_meta.get(panel.security_ids[col_i], {})
            sic_per_col.append(meta.get("sic"))
            raw_name = meta.get("name")
            name_per_col.append(str(raw_name) if isinstance(raw_name, str) and raw_name.strip() else None)

        all_sectors_seen: set[str] = set()
        # Evaluate sectors per (session, col) cleanly so dated overrides (e.g., CXW 2021-01-01) stay exact.
        sector_mat_names = [[UNKNOWN_SECTOR] * n_sec for _ in range(n_sess)]
        for col_i in range(n_sec):
            cik = cik_per_col[col_i]
            sic = sic_per_col[col_i]
            first_s = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[0])
            last_s = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[-1])
            if first_s == last_s:
                all_sectors_seen.add(first_s)
                for r in range(n_sess):
                    sector_mat_names[r][col_i] = first_s
            else:
                for r in range(n_sess):
                    sec_name = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[r])
                    sector_mat_names[r][col_i] = sec_name
                    all_sectors_seen.add(sec_name)

        sorted_sector_names = tuple(sorted(all_sectors_seen))
        sector_to_code = {s: idx for idx, s in enumerate(sorted_sector_names)}
        unknown_code = sector_to_code.get(UNKNOWN_SECTOR, -1)
        sector_code_mat = np.full((n_sess, n_sec), -1, dtype=np.int16)
        for r in range(n_sess):
            for col_i in range(n_sec):
                code = sector_to_code[sector_mat_names[r][col_i]]
                sector_code_mat[r, col_i] = -1 if code == unknown_code else code

        # Build a clean panel copy with verified WP-A2 sectors for sector-relative indicators.
        verified_panel = ResearchPanel(
            sessions=panel.sessions,
            security_ids=panel.security_ids,
            open=panel.open,
            high=panel.high,
            low=panel.low,
            close=panel.close,
            volume=panel.volume,
            eligible=panel.eligible,
            sector=sector_code_mat,
            sector_names=sorted_sector_names,
            spy_open=panel.spy_open,
            spy_close=panel.spy_close,
            qqq_open=panel.qqq_open,
            qqq_close=panel.qqq_close,
            development_end=panel.development_end,
            load_report=panel.load_report,
            input_sha256=panel.input_sha256,
        )

        # Compute causal trailing 20-session median dollar volume.
        # Split-invariant close * volume when raw unadjusted volume is not stored separately.
        adv_close = unadjusted_close.astype(np.float64) if unadjusted_volume is not None else panel.close.astype(np.float64)
        adv_vol = unadjusted_volume.astype(np.float64) if unadjusted_volume is not None else panel.volume.astype(np.float64)
        adv_basis = (
            "unadjusted_close_times_unadjusted_volume"
            if unadjusted_volume is not None
            else "adjusted_close_times_adjusted_volume_split_invariant"
        )
        median_dv_20d = _compute_trailing_median_dv_20d_matrix(adv_close, adv_vol, window=ADV_WINDOW_SESSIONS)
        realized_vol_20d_mat = _compute_trailing_realized_vol_20d_matrix(panel.close.astype(np.float64), window=20)

        if precomputed_panel_cache is not None:
            precomputed_panel_cache["cik_per_col"] = cik_per_col
            precomputed_panel_cache["sic_per_col"] = sic_per_col
            precomputed_panel_cache["name_per_col"] = name_per_col
            precomputed_panel_cache["sector_mat_names"] = sector_mat_names
            precomputed_panel_cache["verified_panel"] = verified_panel
            precomputed_panel_cache["median_dv_20d"] = median_dv_20d
            precomputed_panel_cache["adv_basis"] = adv_basis
            precomputed_panel_cache["realized_vol_20d_mat"] = realized_vol_20d_mat

    # Single memory-safe per-CIK pass over company_facts for:
    #  (a) causal common shares on sampled decision dates,
    #  (b) causal US operating common-stock classification on sampled dates,
    #  (c) causal quarterly fundamental surprise (SUE, rev accel, gross margin delta),
    #  (d) Step-2a causal quality_slow composite.
    n_samp = int(sample_rows.size)
    causal_shares_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    sue_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    rev_acc_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    gm_delta_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    is_us_common_samp = np.zeros((n_samp, n_sec), dtype=bool)
    class_reason_samp: list[list[str | None]] = [[None] * n_sec for _ in range(n_samp)]

    last_filed_iso = panel.development_end.isoformat()
    slim_facts_by_cik: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]] = (
        precomputed_panel_cache.setdefault("slim_facts_by_cik", {})
        if precomputed_panel_cache is not None
        else {}
    )
    need_quality_slow = precomputed_panel_cache is None or "quality_slow_mat" not in precomputed_panel_cache
    issuer_facts_cache: dict[str, IssuerFacts | None] = {}

    def _load_issuer_facts_for_quality(cik_key: str) -> IssuerFacts | None:
        return issuer_facts_cache.get(cik_key)

    sec_issuer_map: dict[str, str] = {}
    processed_ciks = 0
    for col_i, sid in enumerate(panel.security_ids):
        cik = cik_per_col[col_i]
        active_samp_indices = [
            s_i for s_i, r_idx in enumerate(sample_rows) if bool(panel.eligible[int(r_idx), col_i])
        ]
        slim_classify: dict[str, Any] | None = None
        slim_numeric: dict[str, Any] | None = None
        if cik is not None and active_samp_indices:
            if not need_quality_slow and cik in slim_facts_by_cik:
                slim_classify, slim_numeric = slim_facts_by_cik[cik]
            else:
                payload = company_facts_loader(cik)
                if need_quality_slow and payload is not None:
                    sec_issuer_map[sid] = cik
                    kept_facts, _ = keep_filed_by(payload, last_filed_iso)
                    issuer_facts_cache[cik] = kept_facts
                slim_classify, slim_numeric = _slim_company_facts_for_date_queries(payload)
                del payload
                if precomputed_panel_cache is not None:
                    slim_facts_by_cik[cik] = (slim_classify, slim_numeric)

        # Build causal dated SEC forms from retained filings for US common-stock classification.
        filings_list = sec_filings_by_sid.get(sid, ())
        dated_forms_for_sid: list[tuple[str, date]] = [
            (rec.sec_form, rec.available_at_utc.date()) for rec in filings_list
        ]

        for s_i in active_samp_indices:
            as_of = session_dates[int(sample_rows[s_i])]
            is_common, c_reason = classify_us_operating_common_stock(
                entity_name=name_per_col[col_i],
                sic=sic_per_col[col_i],
                dated_sec_forms=dated_forms_for_sid,
                company_facts_payload=slim_classify,
                as_of_date=as_of,
            )
            is_us_common_samp[s_i, col_i] = is_common
            class_reason_samp[s_i][col_i] = c_reason

            if slim_numeric is not None:
                sh = latest_causal_common_shares(slim_numeric, as_of_date=as_of)
                if sh is not None:
                    causal_shares_samp[s_i, col_i] = sh
                fund_s = compute_causal_fundamental_surprise(slim_numeric, as_of_date=as_of)
                if fund_s["sue_eps_surprise"] is not None:
                    sue_samp[s_i, col_i] = float(fund_s["sue_eps_surprise"])
                if fund_s["revenue_acceleration_yoy"] is not None:
                    rev_acc_samp[s_i, col_i] = float(fund_s["revenue_acceleration_yoy"])
                if fund_s["gross_margin_delta_yoy"] is not None:
                    gm_delta_samp[s_i, col_i] = float(fund_s["gross_margin_delta_yoy"])

        processed_ciks += 1
        if processed_ciks % 200 == 0:
            gc.collect()

    # Compute causal quality_slow composite using the retained causal IssuerFacts.
    if not need_quality_slow and precomputed_panel_cache is not None:
        quality_slow_mat: FloatArray = precomputed_panel_cache["quality_slow_mat"]
    else:
        if sec_issuer_map:
            q_res = benchmark_tilt.build_quality_and_market_cap(
                verified_panel,
                unadjusted_close.astype(np.float64),
                sec_issuer_map,
                _load_issuer_facts_for_quality,
            )
            quality_slow_mat = q_res.quality_slow.astype(np.float64)
            del q_res
        else:
            quality_slow_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
        if precomputed_panel_cache is not None:
            precomputed_panel_cache["quality_slow_mat"] = quality_slow_mat
    issuer_facts_cache.clear()
    gc.collect()

    # Evaluate WP-A1 eligibility masks ($2B primary + $5B sensitivity) + causal pinned-buyout vol filter.
    midcap_2b_samp = np.zeros((n_samp, n_sec), dtype=bool)
    midcap_5b_samp = np.zeros((n_samp, n_sec), dtype=bool)
    market_cap_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    decisions_2b_audit: list[tuple[bool, str | None]] = []
    decisions_5b_audit: list[tuple[bool, str | None]] = []
    excluded_pinned_low_vol = 0

    for s_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        for col_i in range(n_sec):
            if not bool(panel.eligible[r, col_i]):
                continue
            raw_px = float(unadjusted_close[r, col_i])
            px_opt = raw_px if math.isfinite(raw_px) and raw_px > 0.0 else None
            sh_val = float(causal_shares_samp[s_i, col_i])
            sh_opt = sh_val if math.isfinite(sh_val) and sh_val > 0.0 else None
            if px_opt is not None and sh_opt is not None:
                mcap = px_opt * sh_opt
                if math.isfinite(mcap) and mcap > 0.0:
                    market_cap_samp[s_i, col_i] = mcap

            if bool(sp500_member_mask[r, col_i]):
                continue

            adv_val = float(median_dv_20d[r, col_i])
            adv_opt = adv_val if math.isfinite(adv_val) and adv_val > 0.0 else None

            if not bool(is_us_common_samp[s_i, col_i]):
                reason = class_reason_samp[s_i][col_i] or "excluded_non_operating_or_non_us"
                decisions_2b_audit.append((False, reason))
                decisions_5b_audit.append((False, reason))
                continue

            rvol_20 = float(realized_vol_20d_mat[r, col_i])
            is_pinned_low_vol = (
                min_realized_vol_20d > 0.0
                and math.isfinite(rvol_20)
                and rvol_20 < min_realized_vol_20d
            )

            dec_2b = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt,
                median_dollar_volume_20d=adv_opt,
                causal_common_shares=sh_opt,
                min_price_usd=min_price_usd,
                min_adv_usd=min_adv_usd,
                min_market_cap_usd=min_market_cap_2b_usd,
            )
            if dec_2b.is_eligible and is_pinned_low_vol:
                excluded_pinned_low_vol += 1
                decisions_2b_audit.append((False, "excluded_pinned_low_vol"))
                midcap_2b_samp[s_i, col_i] = False
            else:
                decisions_2b_audit.append((dec_2b.is_eligible, dec_2b.exclusion_reason))
                midcap_2b_samp[s_i, col_i] = dec_2b.is_eligible

            dec_5b = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt,
                median_dollar_volume_20d=adv_opt,
                causal_common_shares=sh_opt,
                min_price_usd=min_price_usd,
                min_adv_usd=min_adv_usd,
                min_market_cap_usd=min_market_cap_5b_usd,
            )
            if dec_5b.is_eligible and is_pinned_low_vol:
                decisions_5b_audit.append((False, "excluded_pinned_low_vol"))
                midcap_5b_samp[s_i, col_i] = False
            else:
                decisions_5b_audit.append((dec_5b.is_eligible, dec_5b.exclusion_reason))
                midcap_5b_samp[s_i, col_i] = dec_5b.is_eligible

    # Build causal technical + quality + beta-neutral matrices, reusing panel cache when available.
    close_f64 = panel.close.astype(np.float64)
    spy_f64 = panel.spy_close.astype(np.float64)
    if precomputed_panel_cache is not None and "ranked_base" in precomputed_panel_cache:
        ranked_base: dict[str, FloatArray] = precomputed_panel_cache["ranked_base"]
        equal_rank_24_mat: FloatArray = precomputed_panel_cache["equal_rank_24_mat"]
        beta_252d_mat: FloatArray = precomputed_panel_cache["beta_252d_mat"]
        idio_vol_60d_mat: FloatArray = precomputed_panel_cache["idio_vol_60d_mat"]
        stage1_beta_neutral_mat: FloatArray = precomputed_panel_cache["stage1_beta_neutral_mat"]
        session_close_utcs: list[datetime] = precomputed_panel_cache["session_close_utcs"]
    else:
        active_union_mask = panel.eligible.copy()
        raw_px_preds = predictors.compute_predictors(verified_panel)
        beta_252d_mat, idio_vol_60d_mat = _compute_causal_beta_and_idio_vol(
            close_f64,
            spy_f64,
            raw_px_preds["beta_252d"],
            raw_px_preds["idio_vol_60d"],
        )

        ranked_base = {}
        eq_sum = np.zeros((n_sess, n_sec), dtype=np.float64)
        eq_cnt = np.zeros((n_sess, n_sec), dtype=np.int32)

        for pname in predictors.PREDICTOR_NAMES:
            signed_arr = predictors.EXPECTED_SIGNS[pname] * raw_px_preds.pop(pname)
            rk = predictors.centered_rank(signed_arr, active_union_mask)
            ranked_base[f"px_{pname}"] = rk
            fin = np.isfinite(rk)
            eq_sum += np.where(fin, rk, 0.0)
            eq_cnt += fin.astype(np.int32)
        del raw_px_preds

        raw_inds = indicators.compute_indicators(verified_panel)
        for iname in SELECTED_TECHNICAL_INDICATORS:
            rk_i = predictors.centered_rank(raw_inds[iname], active_union_mask)
            ranked_base[f"ind_{iname}"] = rk_i
        del raw_inds

        ranked_quality = predictors.centered_rank(quality_slow_mat, active_union_mask)
        ranked_base["quality_slow"] = ranked_quality
        fin_q = np.isfinite(ranked_quality)
        eq_sum += np.where(fin_q, ranked_quality, 0.0)
        eq_cnt += fin_q.astype(np.int32)

        min_eq_present = max(1, min(8, len(predictors.PREDICTOR_NAMES)))
        with np.errstate(invalid="ignore", divide="ignore"):
            equal_rank_24_mat = np.where(
                active_union_mask & (eq_cnt >= min_eq_present),
                eq_sum / np.maximum(eq_cnt, 1),
                np.nan,
            )
        del eq_sum, eq_cnt

        beta_rk = predictors.centered_rank(beta_252d_mat, active_union_mask)
        ivol_rk = predictors.centered_rank(idio_vol_60d_mat, active_union_mask)
        min_stocks_neutral = 20 if n_sec >= 20 else min(4, n_sec)
        stage1_beta_neutral_mat = beta_neutral.cross_sectional_neutralize(
            equal_rank_24_mat,
            active_union_mask,
            verified_panel.sector,
            beta_rk,
            ivol_rk,
            rerank=True,
            min_stocks=min_stocks_neutral,
        )
        del beta_rk, ivol_rk

        session_close_utcs = [_decision_cutoff_for_session(d) for d in session_dates]
        if precomputed_panel_cache is not None:
            precomputed_panel_cache["ranked_base"] = ranked_base
            precomputed_panel_cache["equal_rank_24_mat"] = equal_rank_24_mat
            precomputed_panel_cache["beta_252d_mat"] = beta_252d_mat
            precomputed_panel_cache["idio_vol_60d_mat"] = idio_vol_60d_mat
            precomputed_panel_cache["stage1_beta_neutral_mat"] = stage1_beta_neutral_mat
            precomputed_panel_cache["session_close_utcs"] = session_close_utcs

    sec_8k_count_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    sec_8k_recency_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    sec_8k_202_rx_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    dil_flag_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    dil_cnt_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    distress_flag_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    act13d_flag_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)

    for col_i, sid in enumerate(panel.security_ids):
        queried = True if sec_queried_sids is None else (sid in sec_queried_sids)
        ev_list = sec_8k_events_by_sid.get(sid, ())
        ev_rows_list: list[int] = []
        ev_202_list: list[bool] = []
        if ev_list:
            # Map each event available_at_utc to the first session index whose close >= available_at_utc.
            for avail_dt, items_str in ev_list:
                avail_utc = avail_dt.astimezone(UTC)
                lo, hi = 0, n_sess
                while lo < hi:
                    mid = (lo + hi) // 2
                    if session_close_utcs[mid] < avail_utc:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < n_sess:
                    ev_rows_list.append(lo)
                    tokens = {tok.strip() for tok in items_str.split(",") if tok.strip()}
                    ev_202_list.append("2.02" in tokens)

        c21, r21, rx202 = _compute_8k_causal_features_for_issuer(
            np.asarray(ev_rows_list, dtype=np.int64),
            np.asarray(ev_202_list, dtype=bool),
            close_f64[:, col_i],
            spy_f64,
            sample_rows,
            queried=queried,
        )
        sec_8k_count_samp[:, col_i] = c21
        sec_8k_recency_samp[:, col_i] = r21
        sec_8k_202_rx_samp[:, col_i] = rx202

        filings_for_sid = sec_filings_by_sid.get(sid, ())
        for s_i in range(n_samp):
            r = int(sample_rows[s_i])
            if not (bool(sp500_member_mask[r, col_i]) or bool(midcap_2b_samp[s_i, col_i])):
                continue
            dd = compute_dilution_and_distress_features(
                filings_for_sid if queried else None,
                decision_cutoff_utc=sample_cutoffs[s_i],
                sec_queried=queried,
            )
            if dd["dilutive_offering_flag_60d"] is not None:
                dil_flag_samp[s_i, col_i] = float(dd["dilutive_offering_flag_60d"])
            if dd["dilutive_offering_count_60d"] is not None:
                dil_cnt_samp[s_i, col_i] = float(dd["dilutive_offering_count_60d"])
            if dd["accounting_distress_flag_60d"] is not None:
                distress_flag_samp[s_i, col_i] = float(dd["accounting_distress_flag_60d"])
            if dd["activist_13d_flag_60d"] is not None:
                act13d_flag_samp[s_i, col_i] = float(dd["activist_13d_flag_60d"])

    # Assemble row-wise CrossSectionalDataset for every eligible sp500 and midcap_liquid row.
    dec_dates_out: list[str] = []
    ent_dates_out: list[str] = []
    ext_dates_out: list[str] = []
    sids_out: list[str] = []
    tickers_out: list[str] = []
    cohorts_out: list[str] = []
    sectors_out: list[str] = []
    biotech_out: list[bool] = []
    m5b_out: list[bool] = []
    base_rows_out: list[list[float]] = []
    sec_rows_out: list[list[float]] = []
    lmc_out: list[float] = []
    eq24_out: list[float] = []
    stage1_bn_out: list[float] = []
    beta252_out: list[float] = []
    ivol60_out: list[float] = []
    fwd_out: list[float] = []
    spy_out: list[float] = []
    unadj_out: list[float] = []

    biotech_flagged_count = 0
    sector_counter: Counter[str] = Counter()
    sp500_row_count = 0
    midcap_2b_row_count = 0
    midcap_5b_row_count = 0

    for s_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        exit_r = r + horizon_sessions
        d_iso = session_isos[r]
        x_iso = session_isos[exit_r]
        d_day = session_dates[r]
        cutoff_utc = sample_cutoffs[s_i]
        spy_r0 = float(spy_f64[r])
        spy_r1 = float(spy_f64[exit_r])
        spy_ok = math.isfinite(spy_r0) and spy_r0 > 0.0 and math.isfinite(spy_r1) and spy_r1 > 0.0
        spy_ret = (spy_r1 / spy_r0 - 1.0) if spy_ok else math.nan

        for col_i, sid in enumerate(panel.security_ids):
            if not bool(panel.eligible[r, col_i]):
                continue
            is_sp500 = bool(sp500_member_mask[r, col_i])
            is_mid2b = (not is_sp500) and bool(midcap_2b_samp[s_i, col_i])
            if not is_sp500 and not is_mid2b:
                continue

            cohort_name = "sp500" if is_sp500 else "midcap_liquid"
            is_mid5b = (not is_sp500) and bool(midcap_5b_samp[s_i, col_i])
            if is_sp500:
                sp500_row_count += 1
            else:
                midcap_2b_row_count += 1
                if is_mid5b:
                    midcap_5b_row_count += 1

            ticker = ticker_lookup(sid, d_day) if ticker_lookup is not None else sid
            sector_val = sector_mat_names[r][col_i]
            sector_counter[sector_val] += 1

            # Phase B WP-B3 binary biotech risk: flag SIC 2834/2836 and run assess_binary_event_risk.
            sic_val = sic_per_col[col_i]
            parsed_sic = parse_sic_code(sic_val)
            is_sic_biotech = parsed_sic in BINARY_BIOTECH_PHARMA_SICS
            bio_assessment = assess_binary_event_risk(
                sic_code=parsed_sic,
                decision_cutoff_utc=cutoff_utc,
                articles=articles_by_sid.get(sid, ()) if articles_by_sid is not None else (),
                sec_8k_mentions=sec_8k_mentions_by_sid.get(sid, ()) if sec_8k_mentions_by_sid is not None else (),
                ticker=ticker,
            )
            is_biotech = bool(is_sic_biotech or bio_assessment.is_binary_clinical_biotech_risk)
            if is_biotech:
                biotech_flagged_count += 1

            c0 = float(close_f64[r, col_i])
            c1 = float(close_f64[exit_r, col_i])
            fwd_ret = (c1 / c0 - 1.0) if (math.isfinite(c0) and c0 > 0.0 and math.isfinite(c1) and c1 > 0.0) else math.nan
            mcap = float(market_cap_samp[s_i, col_i])
            lmc_val = math.log(mcap) if (math.isfinite(mcap) and mcap > 0.0) else math.nan

            dec_dates_out.append(d_iso)
            ent_dates_out.append(d_iso)
            ext_dates_out.append(x_iso)
            sids_out.append(sid)
            tickers_out.append(ticker)
            cohorts_out.append(cohort_name)
            sectors_out.append(sector_val)
            biotech_out.append(is_biotech)
            m5b_out.append(is_mid5b)
            base_rows_out.append([float(ranked_base[name][r, col_i]) for name in BASE_CROSS_SECTIONAL_FEATURE_NAMES])
            sec_rows_out.append(
                [
                    float(dil_flag_samp[s_i, col_i]),
                    float(dil_cnt_samp[s_i, col_i]),
                    float(distress_flag_samp[s_i, col_i]),
                    float(act13d_flag_samp[s_i, col_i]),
                    float(sue_samp[s_i, col_i]),
                    float(rev_acc_samp[s_i, col_i]),
                    float(gm_delta_samp[s_i, col_i]),
                    float(sec_8k_count_samp[s_i, col_i]),
                    float(sec_8k_recency_samp[s_i, col_i]),
                    float(sec_8k_202_rx_samp[s_i, col_i]),
                ]
            )
            lmc_out.append(lmc_val)
            eq24_out.append(float(equal_rank_24_mat[r, col_i]))
            stage1_bn_out.append(float(stage1_beta_neutral_mat[r, col_i]))
            beta252_out.append(float(beta_252d_mat[r, col_i]))
            ivol60_out.append(float(idio_vol_60d_mat[r, col_i]))
            fwd_out.append(fwd_ret)
            spy_out.append(spy_ret)
            unadj_out.append(float(unadjusted_close[r, col_i]))

    dataset = CrossSectionalDataset(
        horizon_sessions=horizon_sessions,
        decision_dates=tuple(dec_dates_out),
        entry_dates=tuple(ent_dates_out),
        exit_dates=tuple(ext_dates_out),
        security_ids=tuple(sids_out),
        tickers=tuple(tickers_out),
        cohorts=tuple(cohorts_out),
        sectors=tuple(sectors_out),
        binary_biotech=np.asarray(biotech_out, dtype=bool),
        midcap_5b_eligible=np.asarray(m5b_out, dtype=bool),
        base_features=np.asarray(base_rows_out, dtype=np.float64).reshape(len(dec_dates_out), len(BASE_CROSS_SECTIONAL_FEATURE_NAMES)),
        sec_features=np.asarray(sec_rows_out, dtype=np.float64).reshape(len(dec_dates_out), len(SEC_CROSS_SECTIONAL_FEATURE_NAMES)),
        log_market_cap=np.asarray(lmc_out, dtype=np.float64),
        equal_rank_24=np.asarray(eq24_out, dtype=np.float64),
        forward_returns=np.asarray(fwd_out, dtype=np.float64),
        spy_returns=np.asarray(spy_out, dtype=np.float64),
        entry_unadjusted_prices=np.asarray(unadj_out, dtype=np.float64),
        base_feature_names=BASE_CROSS_SECTIONAL_FEATURE_NAMES,
        sec_feature_names=SEC_CROSS_SECTIONAL_FEATURE_NAMES,
        sessions_calendar=session_isos,
        stage1_beta_neutral=np.asarray(stage1_bn_out, dtype=np.float64),
        beta_252d=np.asarray(beta252_out, dtype=np.float64),
        idio_vol_60d=np.asarray(ivol60_out, dtype=np.float64),
    )

    audit = {
        "horizon_sessions": horizon_sessions,
        "decision_start": decision_start.isoformat(),
        "development_end": panel.development_end.isoformat(),
        "sampled_decision_dates_count": int(sample_rows.size),
        "first_sampled_decision_date": session_isos[int(sample_rows[0])],
        "last_sampled_decision_date": session_isos[int(sample_rows[-1])],
        "adv_basis": adv_basis,
        "min_realized_vol_20d": min_realized_vol_20d,
        "excluded_pinned_low_vol": excluded_pinned_low_vol,
        "sp500_eligible_issuer_sessions": sp500_row_count,
        "midcap_liquid_2b_eligible_issuer_sessions": midcap_2b_row_count,
        "midcap_liquid_5b_eligible_issuer_sessions": midcap_5b_row_count,
        "total_pooled_issuer_sessions": dataset.n_rows,
        "binary_biotech_flagged_issuer_sessions": biotech_flagged_count,
        "sector_counts": dict(sorted(sector_counter.items())),
        "unknown_sector_issuer_sessions": int(sector_counter.get(UNKNOWN_SECTOR, 0)),
        "midcap_2b_filter_summary": summarize_midcap_filter_counts(decisions_2b_audit),
        "midcap_5b_filter_summary": summarize_midcap_filter_counts(decisions_5b_audit),
    }
    return dataset, audit


# ---------------------------------------------------------------------------
# Controlled model ablations (Purged Time-Block CV + Unseen-Issuer GroupKFold)
# ---------------------------------------------------------------------------


def _make_ridge_pipeline(*, alpha: float = RIDGE_ALPHA) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def _make_hgbr_estimator(
    *,
    min_samples_leaf: int = DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    random_state: int = MODEL_RANDOM_STATE,
) -> NanSafeHistGradientBoostingRegressor:
    return NanSafeHistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=120,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=5.0,
        random_state=random_state,
    )


def _fit_predict_folds(
    x_mat: FloatArray,
    y_target: FloatArray,
    folds: Sequence[Any],
    estimator_factory: Callable[[], _FitPredictEstimator],
) -> tuple[FloatArray, IntArray, Any]:
    """Fit an estimator strictly inside each fold's training indices and score its validation indices."""
    n_rows = x_mat.shape[0]
    oos_scores = np.full(n_rows, np.nan, dtype=np.float64)
    fold_labels = np.full(n_rows, -1, dtype=np.int64)

    for fold in folds:
        tr_idx: IntArray = fold.train_indices
        va_idx: IntArray = fold.val_indices
        fold_labels[va_idx] = int(fold.fold_index)
        if tr_idx.size == 0 or va_idx.size == 0:
            continue
        tr_valid = tr_idx[np.isfinite(y_target[tr_idx])]
        if tr_valid.size < 2:
            continue
        est = estimator_factory()
        est.fit(x_mat[tr_valid], y_target[tr_valid])
        preds = np.asarray(est.predict(x_mat[va_idx]), dtype=np.float64)
        oos_scores[va_idx] = preds

    # Fit final full-development estimator on all finite-target rows.
    all_valid = np.flatnonzero(np.isfinite(y_target))
    final_est: Any = None
    if all_valid.size >= 2:
        final_est = estimator_factory()
        final_est.fit(x_mat[all_valid], y_target[all_valid])
    return oos_scores, fold_labels, final_est


def _evaluate_midcap_5b_slice(
    dataset: CrossSectionalDataset,
    scores: FloatArray,
    fold_labels: IntArray,
    *,
    top_k: int,
    min_stocks_per_date: int,
    newey_west_lag: int,
) -> CohortEvaluationSlice | None:
    idx_5b = np.flatnonzero(dataset.midcap_5b_eligible)
    if idx_5b.size == 0:
        return None
    rep = evaluate_cv_predictions(
        decision_dates=[dataset.decision_dates[int(i)] for i in idx_5b],
        cohort_ids=["midcap_liquid_5b"] * int(idx_5b.size),
        issuer_ids=[dataset.security_ids[int(i)] for i in idx_5b],
        predictions=scores[idx_5b],
        forward_returns=dataset.forward_returns[idx_5b],
        spy_returns=dataset.spy_returns[idx_5b],
        equal_rank_24_scores=dataset.equal_rank_24[idx_5b],
        top_k=top_k,
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
        fold_labels=[int(fold_labels[int(i)]) for i in idx_5b],
    )
    return rep.get_slice("midcap_liquid_5b")


def run_cross_sectional_ablation(
    dataset: CrossSectionalDataset,
    *,
    n_splits: int = 5,
    embargo_sessions: int | None = None,
    min_stocks_per_date: int = 5,
    top_k: int = 15,
    newey_west_lag: int = 3,
    hgbr_min_samples_leaf: int = DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    random_state: int = MODEL_RANDOM_STATE,
) -> dict[str, ModelCVOutcome]:
    """Run controlled cross-sectional model ablation on both Purged Time-Block CV and Unseen-Issuer CV."""
    if dataset.n_rows == 0:
        raise ValueError("CrossSectionalDataset must be non-empty")

    resolved_embargo = dataset.horizon_sessions if embargo_sessions is None else embargo_sessions
    tb_folds = generate_purged_time_block_splits(
        dataset.entry_dates,
        dataset.exit_dates,
        n_splits=n_splits,
        embargo_sessions=resolved_embargo,
        sessions_calendar=dataset.sessions_calendar,
    )
    issuer_folds = generate_issuer_group_splits(dataset.security_ids, n_splits=n_splits)

    y_rank = compute_cross_sectional_rank_target(
        dataset.forward_returns,
        dataset.decision_dates,
        dataset.cohorts,
    )

    x_base_pooled, base_names_pooled, base_contract_sha = build_pooled_cohort_features(
        dataset.base_features,
        dataset.base_feature_names,
        log_market_cap=dataset.log_market_cap,
        cohort_ids=dataset.cohorts,
        cohort_vocabulary=THREE_COHORT_NAMES,
    )
    x_full_raw = np.concatenate([dataset.base_features, dataset.sec_features], axis=1)
    full_raw_names = (*dataset.base_feature_names, *dataset.sec_feature_names)
    x_full_pooled, full_names_pooled, full_contract_sha = build_pooled_cohort_features(
        x_full_raw,
        full_raw_names,
        log_market_cap=dataset.log_market_cap,
        cohort_ids=dataset.cohorts,
        cohort_vocabulary=THREE_COHORT_NAMES,
    )

    tb_fold_labels = np.full(dataset.n_rows, -1, dtype=np.int64)
    for tb_f in tb_folds:
        tb_fold_labels[tb_f.val_indices] = int(tb_f.fold_index)
    iss_fold_labels = np.full(dataset.n_rows, -1, dtype=np.int64)
    for iss_f in issuer_folds:
        iss_fold_labels[iss_f.val_indices] = int(iss_f.fold_index)

    def _package(
        model_name: str,
        feat_names: tuple[str, ...],
        cohort_vocab: tuple[str, ...] | None,
        contract_sha: str,
        tb_scores: FloatArray,
        iss_scores: FloatArray,
        tb_lbls: IntArray,
        iss_lbls: IntArray,
        est: Any,
        feat_mat: FloatArray,
    ) -> ModelCVOutcome:
        tb_rep = evaluate_cv_predictions(
            decision_dates=dataset.decision_dates,
            cohort_ids=dataset.cohorts,
            issuer_ids=dataset.security_ids,
            predictions=tb_scores,
            forward_returns=dataset.forward_returns,
            spy_returns=dataset.spy_returns,
            equal_rank_24_scores=dataset.equal_rank_24,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=tb_lbls.tolist(),
        )
        iss_rep = evaluate_cv_predictions(
            decision_dates=dataset.decision_dates,
            cohort_ids=dataset.cohorts,
            issuer_ids=dataset.security_ids,
            predictions=iss_scores,
            forward_returns=dataset.forward_returns,
            spy_returns=dataset.spy_returns,
            equal_rank_24_scores=dataset.equal_rank_24,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=iss_lbls.tolist(),
        )
        m5b_tb = _evaluate_midcap_5b_slice(
            dataset, tb_scores, tb_lbls, top_k=top_k, min_stocks_per_date=min_stocks_per_date, newey_west_lag=newey_west_lag
        )
        m5b_iss = _evaluate_midcap_5b_slice(
            dataset, iss_scores, iss_lbls, top_k=top_k, min_stocks_per_date=min_stocks_per_date, newey_west_lag=newey_west_lag
        )
        return ModelCVOutcome(
            model_name=model_name,
            feature_names=feat_names,
            cohort_vocabulary=cohort_vocab,
            feature_contract_sha256=contract_sha,
            oos_time_block_scores=tb_scores,
            oos_unseen_issuer_scores=iss_scores,
            fold_time_block=tb_lbls,
            fold_unseen_issuer=iss_lbls,
            time_block_report=tb_rep,
            unseen_issuer_report=iss_rep,
            midcap_5b_time_block_slice=m5b_tb,
            midcap_5b_unseen_issuer_slice=m5b_iss,
            fitted_estimator=est,
            feature_matrix=feat_mat,
        )

    outcomes: dict[str, ModelCVOutcome] = {}

    # 1. Zero-fit baseline: equal_rank_24
    eq_feat_names = tuple(f"px_{n}" for n in predictors.PREDICTOR_NAMES) + ("quality_slow",)
    eq_col_idx = [dataset.base_feature_names.index(n) for n in eq_feat_names]
    eq_mat = dataset.base_features[:, eq_col_idx]
    eq_sha = compute_feature_contract_sha256(eq_feat_names, cohort_vocabulary=None)
    outcomes["equal_rank_24"] = _package(
        "equal_rank_24",
        eq_feat_names,
        None,
        eq_sha,
        dataset.equal_rank_24.copy(),
        dataset.equal_rank_24.copy(),
        tb_fold_labels.copy(),
        iss_fold_labels.copy(),
        ZeroFitBaselineEstimator(feature_names=eq_feat_names, random_state=random_state),
        eq_mat,
    )

    # 2. ridge_base (base technical + quality + pooled cohort/size)
    tb_rb, tb_rb_lbl, rb_est = _fit_predict_folds(x_base_pooled, y_rank, tb_folds, _make_ridge_pipeline)
    iss_rb, iss_rb_lbl, _ = _fit_predict_folds(x_base_pooled, y_rank, issuer_folds, _make_ridge_pipeline)
    outcomes["ridge_base"] = _package(
        "ridge_base",
        base_names_pooled,
        THREE_COHORT_NAMES,
        base_contract_sha,
        tb_rb,
        iss_rb,
        tb_rb_lbl,
        iss_rb_lbl,
        rb_est,
        x_base_pooled,
    )

    # 3. ridge_sec_content (base + Phase B SEC content/dilution/distress/13D/SUE)
    tb_rs, tb_rs_lbl, rs_est = _fit_predict_folds(x_full_pooled, y_rank, tb_folds, _make_ridge_pipeline)
    iss_rs, iss_rs_lbl, _ = _fit_predict_folds(x_full_pooled, y_rank, issuer_folds, _make_ridge_pipeline)
    outcomes["ridge_sec_content"] = _package(
        "ridge_sec_content",
        full_names_pooled,
        THREE_COHORT_NAMES,
        full_contract_sha,
        tb_rs,
        iss_rs,
        tb_rs_lbl,
        iss_rs_lbl,
        rs_est,
        x_full_pooled,
    )

    # 4. hgbr_pooled_sec_content (HistGradientBoostingRegressor with native NaN handling)
    def _hgbr_factory() -> _FitPredictEstimator:
        return _make_hgbr_estimator(min_samples_leaf=hgbr_min_samples_leaf, random_state=random_state)

    tb_hb, tb_hb_lbl, hb_est = _fit_predict_folds(x_full_pooled, y_rank, tb_folds, _hgbr_factory)
    iss_hb, iss_hb_lbl, _ = _fit_predict_folds(x_full_pooled, y_rank, issuer_folds, _hgbr_factory)
    outcomes["hgbr_pooled_sec_content"] = _package(
        "hgbr_pooled_sec_content",
        full_names_pooled,
        THREE_COHORT_NAMES,
        full_contract_sha,
        tb_hb,
        iss_hb,
        tb_hb_lbl,
        iss_hb_lbl,
        hb_est,
        x_full_pooled,
    )

    # 5-7. Factor-neutral Two-Stage Residual Architecture ([sector, beta_252d, idio_vol_60d]-neutralized).
    beta_vec = (
        dataset.beta_252d
        if dataset.beta_252d is not None
        else np.full(dataset.n_rows, np.nan, dtype=np.float64)
    )
    ivol_vec = (
        dataset.idio_vol_60d
        if dataset.idio_vol_60d is not None
        else np.full(dataset.n_rows, np.nan, dtype=np.float64)
    )
    if dataset.stage1_beta_neutral is not None:
        stage1_bn = dataset.stage1_beta_neutral.astype(np.float64)
    else:
        stage1_bn = compute_factor_neutral_rank_target(
            dataset.equal_rank_24,
            dataset.decision_dates,
            dataset.cohorts,
            dataset.sectors,
            beta_vec,
            ivol_vec,
        )

    y_bn_rank = compute_factor_neutral_rank_target(
        dataset.forward_returns,
        dataset.decision_dates,
        dataset.cohorts,
        dataset.sectors,
        beta_vec,
        ivol_vec,
    )

    # 5. stage1_beta_neutral (zero-fit [sector, beta_252d, idio_vol_60d]-neutralized equal_rank_24)
    s1_names: tuple[str, ...] = ("stage1_beta_neutral",)
    s1_mat = stage1_bn.reshape(-1, 1)
    s1_sha = compute_feature_contract_sha256(s1_names, cohort_vocabulary=None)
    outcomes["stage1_beta_neutral"] = _package(
        "stage1_beta_neutral",
        s1_names,
        None,
        s1_sha,
        stage1_bn.copy(),
        stage1_bn.copy(),
        tb_fold_labels.copy(),
        iss_fold_labels.copy(),
        ZeroFitBaselineEstimator(feature_names=s1_names, random_state=random_state),
        s1_mat,
    )

    # 6. stage2_bn_sec_ridge (stage1_beta_neutral + Ridge(alpha=200.0) on causal SEC columns only)
    s2_names = ("stage1_beta_neutral", *dataset.sec_feature_names)
    x_s2 = np.column_stack([stage1_bn, dataset.sec_features])
    s2_sha = compute_feature_contract_sha256(s2_names, cohort_vocabulary=None)

    def _s2_ridge_factory() -> _FitPredictEstimator:
        return Stage2ResidualEstimator(
            residual_estimator=_make_ridge_pipeline(alpha=STAGE2_RIDGE_ALPHA),
            stage1_feature_index=0,
            feature_names=s2_names,
        )

    tb_s2r, tb_s2r_lbl, s2r_est = _fit_predict_folds(x_s2, y_bn_rank, tb_folds, _s2_ridge_factory)
    iss_s2r, iss_s2r_lbl, _ = _fit_predict_folds(x_s2, y_bn_rank, issuer_folds, _s2_ridge_factory)
    outcomes["stage2_bn_sec_ridge"] = _package(
        "stage2_bn_sec_ridge",
        s2_names,
        None,
        s2_sha,
        tb_s2r,
        iss_s2r,
        tb_s2r_lbl,
        iss_s2r_lbl,
        s2r_est,
        x_s2,
    )

    # 7. stage2_bn_sec_hgbr (stage1_beta_neutral + shallow regularized HGBR on causal SEC columns only)
    s2_hgbr_min_leaf = min(120, max(5, (hgbr_min_samples_leaf * 3) // 2))

    def _s2_hgbr_factory() -> _FitPredictEstimator:
        return Stage2ResidualEstimator(
            residual_estimator=NanSafeHistGradientBoostingRegressor(
                max_depth=2,
                learning_rate=0.03,
                max_iter=80,
                min_samples_leaf=s2_hgbr_min_leaf,
                l2_regularization=20.0,
                random_state=random_state,
            ),
            stage1_feature_index=0,
            feature_names=s2_names,
        )

    tb_s2h, tb_s2h_lbl, s2h_est = _fit_predict_folds(x_s2, y_bn_rank, tb_folds, _s2_hgbr_factory)
    iss_s2h, iss_s2h_lbl, _ = _fit_predict_folds(x_s2, y_bn_rank, issuer_folds, _s2_hgbr_factory)
    outcomes["stage2_bn_sec_hgbr"] = _package(
        "stage2_bn_sec_hgbr",
        s2_names,
        None,
        s2_sha,
        tb_s2h,
        iss_s2h,
        tb_s2h_lbl,
        iss_s2h_lbl,
        s2h_est,
        x_s2,
    )

    # 8. sp500_continuous_momentum_two_signal (zero-fit momentum-uptrend + SEC catalyst penalty)
    cm_candidate_names = (
        *CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
        "activist_13d_flag_60d",
        "sec_8k_202_reaction_21d",
    )
    cm_feat_names = tuple(name for name in cm_candidate_names if name in full_raw_names)
    cm_col_idx = [full_raw_names.index(name) for name in cm_feat_names]
    cm_mat = x_full_raw[:, cm_col_idx]
    cm_sha = compute_feature_contract_sha256(cm_feat_names, cohort_vocabulary=None)

    def _cm_factory() -> _FitPredictEstimator:
        return ContinuousMomentumTwoSignalEstimator(feature_names=cm_feat_names)

    tb_cm, tb_cm_lbl, cm_est = _fit_predict_folds(cm_mat, y_rank, tb_folds, _cm_factory)
    iss_cm, iss_cm_lbl, _ = _fit_predict_folds(cm_mat, y_rank, issuer_folds, _cm_factory)
    outcomes["sp500_continuous_momentum_two_signal"] = _package(
        "sp500_continuous_momentum_two_signal",
        cm_feat_names,
        None,
        cm_sha,
        tb_cm,
        iss_cm,
        tb_cm_lbl,
        iss_cm_lbl,
        cm_est,
        cm_mat,
    )

    return outcomes


# ---------------------------------------------------------------------------
# Cohort 3: Catalyst Earnings (S&P 500 + Mid-Cap 8-K Item 2.02 + Day-1 + SEC)
# ---------------------------------------------------------------------------


def _extract_day1_features_at_row(
    panel: ResearchPanel,
    col_i: int,
    entry_row: int,
    session_dates: Sequence[date],
    *,
    implied_move: float | None = None,
) -> list[float]:
    """Compute WP-B1 Day-1 confirmation features at ``entry_row`` close using strictly trailing bars."""
    start_r = max(0, entry_row - 21)
    trailing: list[SessionBar] = []
    for r in range(start_r, entry_row):
        ts = _decision_cutoff_for_session(session_dates[r])
        trailing.append(
            SessionBar(
                open=float(panel.open[r, col_i]),
                high=float(panel.high[r, col_i]),
                low=float(panel.low[r, col_i]),
                close=float(panel.close[r, col_i]),
                volume=float(panel.volume[r, col_i]),
                bar_timestamp_utc=ts,
            )
        )
    cur_cutoff = _decision_cutoff_for_session(session_dates[entry_row])
    cur_bar = SessionBar(
        open=float(panel.open[entry_row, col_i]),
        high=float(panel.high[entry_row, col_i]),
        low=float(panel.low[entry_row, col_i]),
        close=float(panel.close[entry_row, col_i]),
        volume=float(panel.volume[entry_row, col_i]),
        bar_timestamp_utc=cur_cutoff,
    )
    feats = compute_day1_confirmation_single(
        current_bar=cur_bar,
        trailing_bars=trailing,
        decision_cutoff_utc=cur_cutoff,
        decision_mode="close",
        implied_move=implied_move,
    )
    return [float(v) for v in feats.to_feature_array()]


def build_earnings_dataset_from_sources(
    panel: ResearchPanel,
    *,
    unadjusted_close: FloatArray,
    sp500_member_mask: BoolArray,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    releases_202: pd.DataFrame,
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    ticker_lookup: Callable[[str, date], str] | None,
    historical_episodes_path: Path | None = None,
    november_extension_path: Path | None = None,
    include_post_may2024_extension: bool = True,
    decision_start: date = PRIMARY_DECISION_START,
    horizon_sessions: int = EARNINGS_HORIZON_SESSIONS,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_2b_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
) -> tuple[EarningsDataset, EarningsDataset | None, dict[str, Any]]:
    """Build development-period (``<= development_end``) pooled S&P 500 + mid-cap earnings dataset
    and optional post-May-2024 extension dataset.

    Development-period episodes with Day-1 intraday confirmation features use strictly
    close-to-close forward returns ``close[entry + 10] / close[entry] - 1`` so Day-1 intraday
    OHLCV never leaks into the holding return.
    """
    n_sess = len(panel.sessions)
    session_isos = _session_iso_strings(panel.sessions)
    session_dates = _session_date_objects(panel.sessions)
    iso_to_row = {iso: idx for idx, iso in enumerate(session_isos)}
    sid_to_col = {sid: idx for idx, sid in enumerate(panel.security_ids)}
    close_f64 = panel.close.astype(np.float64)
    open_f64 = panel.open.astype(np.float64)
    vol_f64 = panel.volume.astype(np.float64)
    spy_c = panel.spy_close.astype(np.float64)
    spy_o = panel.spy_open.astype(np.float64)
    median_dv_20d = _compute_trailing_median_dv_20d_matrix(close_f64, vol_f64, window=ADV_WINDOW_SESSIONS)

    # Precompute daily returns for trailing 20d realized vol and 20d excess return.
    daily_ret = predictors.daily_returns(close_f64)
    spy_ret_1d = predictors.daily_returns(spy_c)

    # Cache slimmed company_facts (~10 KB/CIK) so repeated earnings dates per CIK stay O(1) and tiny in RAM.
    loaded_facts_cache: dict[str, Mapping[str, Any] | None] = {}

    def _get_facts(cik: str | None) -> Mapping[str, Any] | None:
        if cik is None:
            return None
        if cik not in loaded_facts_cache:
            raw_payload = company_facts_loader(cik)
            slim_cls, slim_num = _slim_company_facts_for_date_queries(raw_payload)
            del raw_payload
            if slim_cls is None and slim_num is None:
                loaded_facts_cache[cik] = None
            else:
                merged_facts: dict[str, dict[str, Any]] = {}
                for src in (slim_cls, slim_num):
                    if src is None:
                        continue
                    for tax, concepts in src.get("facts", {}).items():
                        merged_facts.setdefault(str(tax), {}).update(concepts)
                loaded_facts_cache[cik] = {"facts": merged_facts}
        return loaded_facts_cache[cik]

    dev_ep_ids: list[str] = []
    dev_dec: list[str] = []
    dev_ent: list[str] = []
    dev_ext: list[str] = []
    dev_sids: list[str] = []
    dev_tks: list[str] = []
    dev_cohorts: list[str] = []
    dev_sectors: list[str] = []
    dev_bio: list[bool] = []
    dev_gap: list[list[float]] = []
    dev_d1_sec: list[list[float]] = []
    dev_lmc: list[float] = []
    dev_fwd: list[float] = []
    dev_spy: list[float] = []
    dev_unadj: list[float] = []
    dev_era: list[str] = []

    sp500_hist_total = 0
    sp500_hist_eligible = 0
    sp500_hist_matched_bars = 0
    seen_dev_keys: set[tuple[str, str]] = set()

    # 1. Load retained S&P 500 historical_episodes.jsonl (`2019-07-09..2024-05-28`).
    if historical_episodes_path is not None and historical_episodes_path.is_file():
        with historical_episodes_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                rec = json.loads(text)
                sp500_hist_total += 1
                if not (bool(rec.get("decision_eligible")) and bool(rec.get("outcome_matured_and_valued"))):
                    continue
                entry_iso = str(rec.get("entry_session_date") or "").strip()
                exit_iso = str(rec.get("exit_session_date") or "").strip()
                if not entry_iso or not exit_iso:
                    continue
                if entry_iso < decision_start.isoformat() or exit_iso > panel.development_end.isoformat():
                    continue
                sp500_hist_eligible += 1
                raw_issuer = str(rec.get("issuer_id") or "").strip()
                cik = normalize_cik(raw_issuer) or normalize_cik(rec.get("sec_cik"))
                sid = f"cik:{cik}" if cik is not None else raw_issuer
                tk = str(rec.get("ticker") or sid).strip().upper()
                key = (entry_iso, sid)
                if key in seen_dev_keys:
                    continue
                seen_dev_keys.add(key)

                gap_vec = [
                    float(rec[name]) if rec.get(name) is not None and math.isfinite(float(rec[name])) else math.nan
                    for name in EARNINGS_BASE_FEATURE_NAMES
                ]

                col_i = sid_to_col.get(sid, -1)
                ent_row = iso_to_row.get(entry_iso, -1)
                ext_row = ent_row + horizon_sessions if ent_row >= 0 else -1
                if col_i >= 0 and ent_row >= 0 and ext_row < n_sess:
                    c0, c1 = float(close_f64[ent_row, col_i]), float(close_f64[ext_row, col_i])
                    s0, s1 = float(spy_c[ent_row]), float(spy_c[ext_row])
                    prices_ok = all(math.isfinite(v) and v > 0.0 for v in (c0, c1, s0, s1))
                    if prices_ok:
                        sp500_hist_matched_bars += 1
                        fwd_ret = c1 / c0 - 1.0
                        spy_ret = s1 / s0 - 1.0
                        exit_iso_used = session_isos[ext_row]
                        d1_vec = _extract_day1_features_at_row(panel, col_i, ent_row, session_dates)
                        raw_px = float(unadjusted_close[ent_row, col_i])
                    else:
                        fwd_ret = float(rec["stock_gross_10d_return"]) if rec.get("stock_gross_10d_return") is not None else math.nan
                        spy_ret = float(rec["spy_10d_return"]) if rec.get("spy_10d_return") is not None else math.nan
                        exit_iso_used = exit_iso
                        d1_vec = [math.nan] * len(DAY1_CONFIRMATION_FEATURE_NAMES)
                        raw_px = float(rec["entry_open_raw"]) if rec.get("entry_open_raw") is not None else math.nan
                else:
                    fwd_ret = float(rec["stock_gross_10d_return"]) if rec.get("stock_gross_10d_return") is not None else math.nan
                    spy_ret = float(rec["spy_10d_return"]) if rec.get("spy_10d_return") is not None else math.nan
                    exit_iso_used = exit_iso
                    d1_vec = [math.nan] * len(DAY1_CONFIRMATION_FEATURE_NAMES)
                    raw_px = float(rec["entry_open_raw"]) if rec.get("entry_open_raw") is not None else math.nan

                ent_day = date.fromisoformat(entry_iso)
                cutoff_utc = _decision_cutoff_for_session(ent_day)
                meta = submissions_meta.get(cik, {}) if cik is not None else {}
                sic_val = meta.get("sic")
                sector_val = classify_issuer_sector(sic_val, cik=cik, as_of_date=ent_day)
                if sector_val == UNKNOWN_SECTOR and isinstance(rec.get("sector"), str) and rec["sector"].strip():
                    sector_val = str(rec["sector"]).strip()
                parsed_sic = parse_sic_code(sic_val)
                is_biotech = parsed_sic in BINARY_BIOTECH_PHARMA_SICS

                filings_sid = sec_filings_by_sid.get(sid)
                sec_q = filings_sid is not None
                dd = compute_dilution_and_distress_features(
                    filings_sid,
                    decision_cutoff_utc=cutoff_utc,
                    sec_queried=sec_q,
                )
                payload = _get_facts(cik)
                fund_s = compute_causal_fundamental_surprise(payload, as_of_date=ent_day)
                sh = latest_causal_common_shares(payload, as_of_date=ent_day) if payload is not None else None
                mcap = raw_px * sh if (sh is not None and math.isfinite(raw_px) and raw_px > 0.0) else math.nan
                lmc = math.log(mcap) if (math.isfinite(mcap) and mcap > 0.0) else math.nan

                sec_tail = [
                    _opt_float(dd[k])
                    for k in (
                        "dilutive_offering_flag_60d",
                        "dilutive_offering_count_60d",
                        "accounting_distress_flag_60d",
                        "activist_13d_flag_60d",
                    )
                ] + [
                    _opt_float(fund_s[k])
                    for k in ("sue_eps_surprise", "revenue_acceleration_yoy", "gross_margin_delta_yoy")
                ]

                dev_ep_ids.append(str(rec.get("episode_id") or f"sp500:{sid}:{entry_iso}"))
                dev_dec.append(entry_iso)
                dev_ent.append(entry_iso)
                dev_ext.append(exit_iso_used)
                dev_sids.append(sid)
                dev_tks.append(tk)
                dev_cohorts.append("sp500")
                dev_sectors.append(sector_val)
                dev_bio.append(is_biotech)
                dev_gap.append(gap_vec)
                dev_d1_sec.append(d1_vec + sec_tail)
                dev_lmc.append(lmc)
                dev_fwd.append(fwd_ret)
                dev_spy.append(spy_ret)
                dev_unadj.append(raw_px)
                dev_era.append("development_pre_2024_05_28")

    # 2. Construct mid-cap 8-K Item 2.02 overnight earnings episodes from wider_us_universe (`2019-07-09..2024-05-28`).
    midcap_202_candidates = 0
    midcap_202_overnight = 0
    midcap_202_eligible = 0
    session_close_utcs = [_decision_cutoff_for_session(d) for d in session_dates]
    session_open_utcs = [_session_open_utc_for_session(d) for d in session_dates]

    if not releases_202.empty:
        rel_df = releases_202.copy()
        rel_df["available_at_utc"] = pd.to_datetime(rel_df["available_at_utc"], utc=True)
        for raw_rec in rel_df.itertuples(index=False):
            row_rec: Any = raw_rec
            sid = str(row_rec.security_id)
            col_i = sid_to_col.get(sid, -1)
            if col_i < 0:
                continue
            avail_dt = cast(datetime, pd.Timestamp(row_rec.available_at_utc).tz_convert("UTC").to_pydatetime())
            # Locate first session whose open > avail_dt; verify avail_dt > prior session close (strict overnight).
            lo, hi = 0, n_sess
            while lo < hi:
                mid = (lo + hi) // 2
                if session_open_utcs[mid] <= avail_dt:
                    lo = mid + 1
                else:
                    hi = mid
            ent_row = lo
            if ent_row < 21 or ent_row + horizon_sessions >= n_sess:
                continue
            if session_dates[ent_row] < decision_start or session_dates[ent_row + horizon_sessions] > panel.development_end:
                continue
            midcap_202_candidates += 1
            if not (session_close_utcs[ent_row - 1] < avail_dt < session_open_utcs[ent_row]):
                continue
            midcap_202_overnight += 1
            if bool(sp500_member_mask[ent_row, col_i]) or not bool(panel.eligible[ent_row, col_i]):
                continue
            entry_iso = session_isos[ent_row]
            if (entry_iso, sid) in seen_dev_keys:
                continue

            cik = normalize_cik(sid)
            meta = submissions_meta.get(cik, {}) if cik is not None else {}
            ent_day = session_dates[ent_row]
            payload = _get_facts(cik)
            raw_px = float(unadjusted_close[ent_row - 1, col_i])
            px_opt = raw_px if math.isfinite(raw_px) and raw_px > 0.0 else None
            adv_val = float(median_dv_20d[ent_row - 1, col_i])
            adv_opt = adv_val if math.isfinite(adv_val) and adv_val > 0.0 else None
            filings_sid = sec_filings_by_sid.get(sid, ())
            dated_forms = [(r.sec_form, r.available_at_utc.date()) for r in filings_sid]
            dec = evaluate_midcap_liquid_eligibility(
                unadjusted_close=px_opt,
                median_dollar_volume_20d=adv_opt,
                company_facts_payload=payload,
                as_of_date=ent_day,
                entity_name=str(meta.get("name")) if isinstance(meta.get("name"), str) else None,
                sic=meta.get("sic"),
                dated_sec_forms=dated_forms,
                min_price_usd=min_price_usd,
                min_adv_usd=min_adv_usd,
                min_market_cap_usd=min_market_cap_2b_usd,
            )
            if not dec.is_eligible or dec.market_cap_usd is None:
                continue

            c0 = float(close_f64[ent_row, col_i])
            c1 = float(close_f64[ent_row + horizon_sessions, col_i])
            s0 = float(spy_c[ent_row])
            s1 = float(spy_c[ent_row + horizon_sessions])
            if not all(math.isfinite(v) and v > 0.0 for v in (c0, c1, s0, s1)):
                continue

            prev_c = float(close_f64[ent_row - 1, col_i])
            open_cur = float(open_f64[ent_row, col_i])
            spy_prev_c = float(spy_c[ent_row - 1])
            spy_open_cur = float(spy_o[ent_row])
            if not all(math.isfinite(v) and v > 0.0 for v in (prev_c, open_cur, spy_prev_c, spy_open_cur)):
                continue

            seen_dev_keys.add((entry_iso, sid))
            midcap_202_eligible += 1

            signed_gap = open_cur / prev_c - 1.0
            spy_gap = spy_open_cur / spy_prev_c - 1.0
            abs_gap = abs(signed_gap)
            spy_rel_gap = signed_gap - spy_gap
            # Strictly trailing 20d realized vol & 20d prior return vs SPY (`ent_row-20..ent_row-1`).
            r_win = daily_ret[ent_row - 20 : ent_row, col_i]
            rvol_20 = float(np.std(r_win, ddof=1)) if np.all(np.isfinite(r_win)) else math.nan
            s_win = spy_ret_1d[ent_row - 20 : ent_row]
            if np.all(np.isfinite(r_win)) and np.all(np.isfinite(s_win)):
                prior_20_vs_spy = float(np.prod(1.0 + r_win) - np.prod(1.0 + s_win))
            else:
                prior_20_vs_spy = math.nan
            log_dv_20 = math.log(adv_val) if (math.isfinite(adv_val) and adv_val > 0.0) else math.nan

            # Sector-relative gap approximated vs SPY when sector ETF bars are absent (explicit NaN if unmapped).
            sector_val = classify_issuer_sector(meta.get("sic"), cik=cik, as_of_date=ent_day)
            sector_rel_gap = spy_rel_gap

            d1_vec = _extract_day1_features_at_row(panel, col_i, ent_row, session_dates)
            cutoff_utc = session_close_utcs[ent_row]
            dd = compute_dilution_and_distress_features(
                filings_sid,
                decision_cutoff_utc=cutoff_utc,
                sec_queried=True,
            )
            fund_s = compute_causal_fundamental_surprise(payload, as_of_date=ent_day)
            sec_tail = [
                _opt_float(dd[k])
                for k in (
                    "dilutive_offering_flag_60d",
                    "dilutive_offering_count_60d",
                    "accounting_distress_flag_60d",
                    "activist_13d_flag_60d",
                )
            ] + [
                _opt_float(fund_s[k])
                for k in ("sue_eps_surprise", "revenue_acceleration_yoy", "gross_margin_delta_yoy")
            ]

            parsed_sic = parse_sic_code(meta.get("sic"))
            is_biotech = parsed_sic in BINARY_BIOTECH_PHARMA_SICS
            tk = ticker_lookup(sid, ent_day) if ticker_lookup is not None else str(meta.get("ticker") or sid)

            dev_ep_ids.append(f"midcap8k:{sid}:{entry_iso}:{getattr(row_rec, 'accession_number', '')}")
            dev_dec.append(entry_iso)
            dev_ent.append(entry_iso)
            dev_ext.append(session_isos[ent_row + horizon_sessions])
            dev_sids.append(sid)
            dev_tks.append(tk)
            dev_cohorts.append("midcap_liquid")
            dev_sectors.append(sector_val)
            dev_bio.append(is_biotech)
            dev_gap.append([signed_gap, abs_gap, sector_rel_gap, spy_rel_gap, log_dv_20, rvol_20, prior_20_vs_spy])
            dev_d1_sec.append(d1_vec + sec_tail)
            dev_lmc.append(math.log(dec.market_cap_usd))
            dev_fwd.append(c1 / c0 - 1.0)
            dev_spy.append(s1 / s0 - 1.0)
            dev_unadj.append(float(unadjusted_close[ent_row, col_i]))
            dev_era.append("development_pre_2024_05_28")

    loaded_facts_cache.clear()
    gc.collect()

    dev_dataset = EarningsDataset(
        horizon_sessions=horizon_sessions,
        episode_ids=tuple(dev_ep_ids),
        decision_dates=tuple(dev_dec),
        entry_dates=tuple(dev_ent),
        exit_dates=tuple(dev_ext),
        security_ids=tuple(dev_sids),
        tickers=tuple(dev_tks),
        cohorts=tuple(dev_cohorts),
        sectors=tuple(dev_sectors),
        binary_biotech=np.asarray(dev_bio, dtype=bool),
        gap_features=np.asarray(dev_gap, dtype=np.float64).reshape(len(dev_dec), len(EARNINGS_BASE_FEATURE_NAMES)),
        day1_sec_features=np.asarray(dev_d1_sec, dtype=np.float64).reshape(len(dev_dec), len(EARNINGS_DAY1_SEC_FEATURE_NAMES)),
        log_market_cap=np.asarray(dev_lmc, dtype=np.float64),
        forward_returns=np.asarray(dev_fwd, dtype=np.float64),
        spy_returns=np.asarray(dev_spy, dtype=np.float64),
        entry_unadjusted_prices=np.asarray(dev_unadj, dtype=np.float64),
        gap_feature_names=EARNINGS_BASE_FEATURE_NAMES,
        day1_sec_feature_names=EARNINGS_DAY1_SEC_FEATURE_NAMES,
        sessions_calendar=session_isos,
        era_labels=tuple(dev_era),
    )

    # 3. Optional post-May-2024 extension (`november_extension.parquet`, explicitly isolated).
    ext_dataset: EarningsDataset | None = None
    ext_rows_loaded = 0
    if include_post_may2024_extension and november_extension_path is not None and november_extension_path.is_file():
        ext_df = cast(Any, pq).read_table(november_extension_path, use_threads=False).to_pandas()
        if not ext_df.empty:
            ext_rows_loaded = len(ext_df)
            ext_ep = tuple(str(x) for x in ext_df["episode_id"].astype(str))
            ext_ent_d = tuple(str(x)[:10] for x in ext_df["entry_session_date"].astype(str))
            ext_ext_d = tuple(str(x)[:10] for x in ext_df["exit_session_date"].astype(str))
            ext_sids_t = tuple(str(x) for x in ext_df["issuer_id"].astype(str))
            ext_tks_t = tuple(str(x).upper() for x in ext_df["ticker"].astype(str))
            ext_gap_mat = np.column_stack(
                [pd.to_numeric(ext_df[col], errors="coerce").to_numpy(dtype=np.float64) for col in EARNINGS_BASE_FEATURE_NAMES]
            )
            ext_excess = pd.to_numeric(ext_df["excess"], errors="coerce").to_numpy(dtype=np.float64)
            ext_cal = tuple(sorted(set(ext_ent_d) | set(ext_ext_d)))
            ext_dataset = EarningsDataset(
                horizon_sessions=horizon_sessions,
                episode_ids=ext_ep,
                decision_dates=ext_ent_d,
                entry_dates=ext_ent_d,
                exit_dates=ext_ext_d,
                security_ids=ext_sids_t,
                tickers=ext_tks_t,
                cohorts=tuple("sp500" for _ in ext_ep),
                sectors=tuple(UNKNOWN_SECTOR for _ in ext_ep),
                binary_biotech=np.zeros(len(ext_ep), dtype=bool),
                gap_features=ext_gap_mat,
                day1_sec_features=np.full((len(ext_ep), len(EARNINGS_DAY1_SEC_FEATURE_NAMES)), np.nan, dtype=np.float64),
                log_market_cap=np.full(len(ext_ep), np.nan, dtype=np.float64),
                forward_returns=ext_excess,
                spy_returns=np.zeros(len(ext_ep), dtype=np.float64),
                entry_unadjusted_prices=np.full(len(ext_ep), np.nan, dtype=np.float64),
                gap_feature_names=EARNINGS_BASE_FEATURE_NAMES,
                day1_sec_feature_names=EARNINGS_DAY1_SEC_FEATURE_NAMES,
                sessions_calendar=ext_cal,
                era_labels=tuple("post_may_2024_extension" for _ in ext_ep),
            )

    audit = {
        "sp500_historical_episodes_total_rows": sp500_hist_total,
        "sp500_historical_episodes_eligible_pre_2024_05_28": sp500_hist_eligible,
        "sp500_historical_episodes_matched_daily_bars": sp500_hist_matched_bars,
        "midcap_8k_202_candidates_in_window": midcap_202_candidates,
        "midcap_8k_202_strict_overnight": midcap_202_overnight,
        "midcap_8k_202_eligible_2b": midcap_202_eligible,
        "development_pooled_earnings_episodes": dev_dataset.n_rows,
        "post_may_2024_extension_episodes": ext_rows_loaded,
        "post_may_2024_extension_label_basis": "excess_return_vs_spy (spy_return recorded as 0.0 in extension-only/combined excess slice)",
    }
    return dev_dataset, ext_dataset, audit


def _subset_earnings_dataset(dataset: EarningsDataset, indices: IntArray) -> EarningsDataset:
    idx_list = [int(i) for i in indices]
    return EarningsDataset(
        horizon_sessions=dataset.horizon_sessions,
        episode_ids=tuple(dataset.episode_ids[i] for i in idx_list),
        decision_dates=tuple(dataset.decision_dates[i] for i in idx_list),
        entry_dates=tuple(dataset.entry_dates[i] for i in idx_list),
        exit_dates=tuple(dataset.exit_dates[i] for i in idx_list),
        security_ids=tuple(dataset.security_ids[i] for i in idx_list),
        tickers=tuple(dataset.tickers[i] for i in idx_list),
        cohorts=tuple(dataset.cohorts[i] for i in idx_list),
        sectors=tuple(dataset.sectors[i] for i in idx_list),
        binary_biotech=dataset.binary_biotech[indices].copy(),
        gap_features=dataset.gap_features[indices].copy(),
        day1_sec_features=dataset.day1_sec_features[indices].copy(),
        log_market_cap=dataset.log_market_cap[indices].copy(),
        forward_returns=dataset.forward_returns[indices].copy(),
        spy_returns=dataset.spy_returns[indices].copy(),
        entry_unadjusted_prices=dataset.entry_unadjusted_prices[indices].copy(),
        gap_feature_names=dataset.gap_feature_names,
        day1_sec_feature_names=dataset.day1_sec_feature_names,
        sessions_calendar=dataset.sessions_calendar,
        era_labels=tuple(dataset.era_labels[i] for i in idx_list),
    )


def _concat_earnings_datasets(a: EarningsDataset, b: EarningsDataset) -> EarningsDataset:
    """Concatenate two earnings datasets using excess returns (``fwd - spy``) consistently."""
    a_excess = a.forward_returns - a.spy_returns
    b_excess = b.forward_returns - b.spy_returns
    n_tot = a.n_rows + b.n_rows
    return EarningsDataset(
        horizon_sessions=a.horizon_sessions,
        episode_ids=(*a.episode_ids, *b.episode_ids),
        decision_dates=(*a.decision_dates, *b.decision_dates),
        entry_dates=(*a.entry_dates, *b.entry_dates),
        exit_dates=(*a.exit_dates, *b.exit_dates),
        security_ids=(*a.security_ids, *b.security_ids),
        tickers=(*a.tickers, *b.tickers),
        cohorts=(*a.cohorts, *b.cohorts),
        sectors=(*a.sectors, *b.sectors),
        binary_biotech=np.concatenate([a.binary_biotech, b.binary_biotech]),
        gap_features=np.vstack([a.gap_features, b.gap_features]),
        day1_sec_features=np.vstack([a.day1_sec_features, b.day1_sec_features]),
        log_market_cap=np.concatenate([a.log_market_cap, b.log_market_cap]),
        forward_returns=np.concatenate([a_excess, b_excess]),
        spy_returns=np.zeros(n_tot, dtype=np.float64),
        entry_unadjusted_prices=np.concatenate([a.entry_unadjusted_prices, b.entry_unadjusted_prices]),
        gap_feature_names=a.gap_feature_names,
        day1_sec_feature_names=a.day1_sec_feature_names,
        sessions_calendar=tuple(sorted(set(a.sessions_calendar) | set(b.sessions_calendar))),
        era_labels=(*a.era_labels, *b.era_labels),
    )


def run_earnings_ablation(
    dataset: EarningsDataset,
    *,
    extension_dataset: EarningsDataset | None = None,
    n_splits: int = 5,
    embargo_sessions: int = EARNINGS_HORIZON_SESSIONS,
    min_stocks_per_date: int = 2,
    top_k: int = 5,
    newey_west_lag: int = 5,
) -> tuple[dict[str, ModelCVOutcome], dict[str, Any]]:
    """Run controlled earnings ablation on Purged Time-Block CV and Unseen-Issuer GroupKFold CV."""
    if dataset.n_rows == 0:
        raise ValueError("EarningsDataset must be non-empty")

    def _run_one(
        sub: EarningsDataset,
        model_name: str,
        x_mat: FloatArray,
        feat_names: tuple[str, ...],
        cohort_vocab: tuple[str, ...] | None,
        contract_sha: str,
    ) -> ModelCVOutcome:
        # Target: excess return vs SPY (prevents market-direction fitting on sparse earnings dates).
        y_excess = sub.forward_returns - sub.spy_returns
        tb_folds = generate_purged_time_block_splits(
            sub.entry_dates,
            sub.exit_dates,
            n_splits=n_splits,
            embargo_sessions=embargo_sessions,
            sessions_calendar=sub.sessions_calendar,
        )
        iss_folds = generate_issuer_group_splits(sub.security_ids, n_splits=n_splits)

        tb_scores, tb_lbls, est = _fit_predict_folds(x_mat, y_excess, tb_folds, _make_ridge_pipeline)
        iss_scores, iss_lbls, _ = _fit_predict_folds(x_mat, y_excess, iss_folds, _make_ridge_pipeline)

        # Evaluate both under cohort="catalyst_earnings" (and underlying sub-cohorts).
        tb_rep = evaluate_cv_predictions(
            decision_dates=sub.decision_dates,
            cohort_ids=sub.cohorts,
            issuer_ids=sub.security_ids,
            predictions=tb_scores,
            forward_returns=sub.forward_returns,
            spy_returns=sub.spy_returns,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=tb_lbls.tolist(),
        )
        iss_rep = evaluate_cv_predictions(
            decision_dates=sub.decision_dates,
            cohort_ids=sub.cohorts,
            issuer_ids=sub.security_ids,
            predictions=iss_scores,
            forward_returns=sub.forward_returns,
            spy_returns=sub.spy_returns,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=iss_lbls.tolist(),
        )
        return ModelCVOutcome(
            model_name=model_name,
            feature_names=feat_names,
            cohort_vocabulary=cohort_vocab,
            feature_contract_sha256=contract_sha,
            oos_time_block_scores=tb_scores,
            oos_unseen_issuer_scores=iss_scores,
            fold_time_block=tb_lbls,
            fold_unseen_issuer=iss_lbls,
            time_block_report=tb_rep,
            unseen_issuer_report=iss_rep,
            fitted_estimator=est,
            feature_matrix=x_mat,
        )

    outcomes: dict[str, ModelCVOutcome] = {}
    sp500_idx = np.flatnonzero(np.asarray([c == "sp500" for c in dataset.cohorts], dtype=bool))
    sp500_sub = _subset_earnings_dataset(dataset, sp500_idx) if sp500_idx.size > 0 else dataset

    # 1. sp500_gap_ridge (baseline 7 overnight gap/vol/momentum features)
    gap_sha = compute_feature_contract_sha256(sp500_sub.gap_feature_names, cohort_vocabulary=None)
    outcomes["sp500_gap_ridge"] = _run_one(
        sp500_sub,
        "sp500_gap_ridge",
        sp500_sub.gap_features,
        sp500_sub.gap_feature_names,
        None,
        gap_sha,
    )

    # 2. sp500_gap_plus_day1_sec (baseline 7 + Day-1 intraday confirmation + SEC content/SUE)
    sp500_d1_mat = np.concatenate([sp500_sub.gap_features, sp500_sub.day1_sec_features], axis=1)
    sp500_d1_names = (*sp500_sub.gap_feature_names, *sp500_sub.day1_sec_feature_names)
    sp500_d1_sha = compute_feature_contract_sha256(sp500_d1_names, cohort_vocabulary=None)
    outcomes["sp500_gap_plus_day1_sec"] = _run_one(
        sp500_sub,
        "sp500_gap_plus_day1_sec",
        sp500_d1_mat,
        sp500_d1_names,
        None,
        sp500_d1_sha,
    )

    # 3. pooled_sp500_midcap_earnings (pooled S&P 500 + midcap_liquid + log_market_cap + cohort indicator)
    pooled_raw = np.concatenate([dataset.gap_features, dataset.day1_sec_features], axis=1)
    pooled_raw_names = (*dataset.gap_feature_names, *dataset.day1_sec_feature_names)
    pooled_x, pooled_names, pooled_sha = build_pooled_cohort_features(
        pooled_raw,
        pooled_raw_names,
        log_market_cap=dataset.log_market_cap,
        cohort_ids=dataset.cohorts,
        cohort_vocabulary=THREE_COHORT_NAMES,
    )
    outcomes["pooled_sp500_midcap_earnings"] = _run_one(
        dataset,
        "pooled_sp500_midcap_earnings",
        pooled_x,
        pooled_names,
        THREE_COHORT_NAMES,
        pooled_sha,
    )

    # 4. sp500_day1_sue_quality_gated (causal quality gate + zero-fit equal-rank Day-1/SUE composite)
    dil_col = sp500_sub.day1_sec_feature_names.index("dilutive_offering_flag_60d")
    dist_col = sp500_sub.day1_sec_feature_names.index("accounting_distress_flag_60d")
    quality_ok = (sp500_sub.day1_sec_features[:, dil_col] != 1.0) & (
        sp500_sub.day1_sec_features[:, dist_col] != 1.0
    )

    sp500_all_mat = np.concatenate([sp500_sub.gap_features, sp500_sub.day1_sec_features], axis=1)
    sp500_all_names = (*sp500_sub.gap_feature_names, *sp500_sub.day1_sec_feature_names)
    comp_col_indices = [sp500_all_names.index(fname) for fname in EARNINGS_DAY1_SUE_COMPOSITE_FEATURES]
    comp_raw = sp500_all_mat[:, comp_col_indices].astype(np.float64)

    # Strictly per-decision-date centered ranks among quality-gated S&P 500 episodes (zero lookahead).
    comp_ranked = np.full(comp_raw.shape, np.nan, dtype=np.float64)
    date_groups: dict[str, list[int]] = {}
    for row_i, d_iso in enumerate(sp500_sub.decision_dates):
        if bool(quality_ok[row_i]):
            date_groups.setdefault(d_iso, []).append(row_i)
    for row_indices in date_groups.values():
        idx_arr = np.asarray(row_indices, dtype=np.int64)
        for col_j in range(comp_raw.shape[1]):
            col_vals = comp_raw[idx_arr, col_j]
            fin = np.isfinite(col_vals)
            if int(fin.sum()) >= 2:
                comp_ranked[idx_arr[fin], col_j] = _centered_rank_1d_finite(col_vals[fin])
            elif int(fin.sum()) == 1:
                comp_ranked[idx_arr[fin], col_j] = 0.0

    q_est = ZeroFitBaselineEstimator(
        feature_names=EARNINGS_DAY1_SUE_COMPOSITE_FEATURES,
        random_state=MODEL_RANDOM_STATE,
    )
    q_scores = q_est.predict(comp_ranked)
    q_tb_folds = generate_purged_time_block_splits(
        sp500_sub.entry_dates,
        sp500_sub.exit_dates,
        n_splits=n_splits,
        embargo_sessions=embargo_sessions,
        sessions_calendar=sp500_sub.sessions_calendar,
    )
    q_iss_folds = generate_issuer_group_splits(sp500_sub.security_ids, n_splits=n_splits)
    q_tb_lbls = np.full(sp500_sub.n_rows, -1, dtype=np.int64)
    for q_tb_f in q_tb_folds:
        q_tb_lbls[q_tb_f.val_indices] = int(q_tb_f.fold_index)
    q_iss_lbls = np.full(sp500_sub.n_rows, -1, dtype=np.int64)
    for q_iss_f in q_iss_folds:
        q_iss_lbls[q_iss_f.val_indices] = int(q_iss_f.fold_index)

    q_tb_rep = evaluate_cv_predictions(
        decision_dates=sp500_sub.decision_dates,
        cohort_ids=sp500_sub.cohorts,
        issuer_ids=sp500_sub.security_ids,
        predictions=q_scores,
        forward_returns=sp500_sub.forward_returns,
        spy_returns=sp500_sub.spy_returns,
        top_k=top_k,
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
        fold_labels=q_tb_lbls.tolist(),
    )
    q_iss_rep = evaluate_cv_predictions(
        decision_dates=sp500_sub.decision_dates,
        cohort_ids=sp500_sub.cohorts,
        issuer_ids=sp500_sub.security_ids,
        predictions=q_scores,
        forward_returns=sp500_sub.forward_returns,
        spy_returns=sp500_sub.spy_returns,
        top_k=top_k,
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
        fold_labels=q_iss_lbls.tolist(),
    )
    q_sha = compute_feature_contract_sha256(EARNINGS_DAY1_SUE_COMPOSITE_FEATURES, cohort_vocabulary=None)
    outcomes["sp500_day1_sue_quality_gated"] = ModelCVOutcome(
        model_name="sp500_day1_sue_quality_gated",
        feature_names=EARNINGS_DAY1_SUE_COMPOSITE_FEATURES,
        cohort_vocabulary=None,
        feature_contract_sha256=q_sha,
        oos_time_block_scores=q_scores.copy(),
        oos_unseen_issuer_scores=q_scores.copy(),
        fold_time_block=q_tb_lbls,
        fold_unseen_issuer=q_iss_lbls,
        time_block_report=q_tb_rep,
        unseen_issuer_report=q_iss_rep,
        fitted_estimator=q_est,
        feature_matrix=comp_ranked,
    )

    # Transparent post-May-2024 extension & combined evaluation (clearly separated from development CV).
    extension_summary: dict[str, Any] = {"included": False}
    if extension_dataset is not None and extension_dataset.n_rows >= n_splits:
        ext_out = _run_one(
            extension_dataset,
            "sp500_gap_ridge_post_may_2024_extension",
            extension_dataset.gap_features,
            extension_dataset.gap_feature_names,
            None,
            gap_sha,
        )
        combined_sp500 = _concat_earnings_datasets(sp500_sub, extension_dataset)
        comb_out = _run_one(
            combined_sp500,
            "sp500_gap_ridge_combined_2019_2026",
            combined_sp500.gap_features,
            combined_sp500.gap_feature_names,
            None,
            gap_sha,
        )
        extension_summary = {
            "included": True,
            "post_may_2024_only": {
                "rows": extension_dataset.n_rows,
                "first_entry_date": min(extension_dataset.entry_dates),
                "last_exit_date": max(extension_dataset.exit_dates),
                "time_block_cv": ext_out.time_block_report.to_dict(),
                "unseen_issuer_cv": ext_out.unseen_issuer_report.to_dict(),
            },
            "combined_2019_2026": {
                "rows": combined_sp500.n_rows,
                "first_entry_date": min(combined_sp500.entry_dates),
                "last_exit_date": max(combined_sp500.exit_dates),
                "time_block_cv": comb_out.time_block_report.to_dict(),
                "unseen_issuer_cv": comb_out.unseen_issuer_report.to_dict(),
            },
        }

    return outcomes, extension_summary


# ---------------------------------------------------------------------------
# Funded portfolio evaluation with fail-closed unresolved-exit auditing
# ---------------------------------------------------------------------------


def _build_scheduled_positions_from_arrays(
    *,
    entry_dates: Sequence[str],
    exit_dates: Sequence[str],
    security_ids: Sequence[str],
    tickers: Sequence[str],
    cohorts: Sequence[str],
    scores: FloatArray,
    binary_biotech: BoolArray,
    entry_unadjusted_prices: FloatArray,
    cohort_override: str | None = None,
    row_mask: BoolArray | None = None,
) -> list[ScheduledPosition]:
    positions: list[ScheduledPosition] = []
    seen_keys: set[tuple[str, str]] = set()
    for idx in range(len(entry_dates)):
        if row_mask is not None and not bool(row_mask[idx]):
            continue
        sc = float(scores[idx])
        if not math.isfinite(sc):
            continue
        e_d = entry_dates[idx]
        x_d = exit_dates[idx]
        if x_d <= e_d:
            continue
        sid = security_ids[idx]
        if (e_d, sid) in seen_keys:
            continue
        seen_keys.add((e_d, sid))
        raw_px = float(entry_unadjusted_prices[idx])
        unadj_opt = raw_px if (math.isfinite(raw_px) and raw_px > 0.0) else None
        positions.append(
            ScheduledPosition(
                entry_date=e_d,
                exit_date=x_d,
                security_id=sid,
                ticker=tickers[idx],
                cohort=cohort_override if cohort_override is not None else cohorts[idx],
                score=sc,
                binary_biotech=bool(binary_biotech[idx]),
                entry_unadjusted_price_usd=unadj_opt,
            )
        )
    return positions


def run_audited_portfolio_simulation(
    *,
    label: str,
    description: str,
    sessions: Sequence[str],
    spy_close: FloatArray,
    security_ids: Sequence[str],
    close_prices: FloatArray,
    candidates: Sequence[ScheduledPosition],
    config: SleeveConfig,
    cost_model: CostModel,
    settlements: Sequence[DocumentarySettlement] = (),
    regime_park_dates: frozenset[str] = frozenset(),
    run_2x_cost_stress: bool = True,
    max_unresolved_audit_iterations: int = 50,
) -> PortfolioAuditOutcome:
    """Run ``simulate_with_concentration_sensitivity`` with fail-closed unresolved-exit auditing.

    Never fabricates a delisted exit price. If ``UnresolvedExitError`` is raised for an active
    holding lacking documentary settlement, records every unresolved exit explicitly, marks
    ``portfolio_complete = False``, and runs a clearly labeled diagnostic simulation excluding
    only those unresolved issuers so exact diagnostic numbers and unresolved counts are visible.
    """
    try:
        sens = simulate_with_concentration_sensitivity(
            sessions=sessions,
            spy_close=spy_close,
            security_ids=security_ids,
            close_prices=close_prices,
            candidates=candidates,
            config=config,
            cost_model=cost_model,
            settlements=settlements,
            regime_park_dates=regime_park_dates,
            run_2x_cost_stress=run_2x_cost_stress,
        )
        return PortfolioAuditOutcome(
            label=label,
            description=description,
            config=config,
            cost_model=cost_model,
            sensitivity=sens,
            portfolio_complete=True,
            unresolved_exits=(),
            diagnostic_ex_unresolved=None,
        )
    except UnresolvedExitError as first_err:
        unresolved: list[dict[str, str]] = [
            {
                "security_id": first_err.security_id,
                "entry_date": first_err.entry_date,
                "exit_date": first_err.exit_date,
                "reason": first_err.reason,
            }
        ]
        excluded_unresolved: set[str] = {first_err.security_id}
        diag_sens: ConcentrationSensitivityResult | None = None
        for _ in range(max_unresolved_audit_iterations):
            try:
                diag_sens = simulate_with_concentration_sensitivity(
                    sessions=sessions,
                    spy_close=spy_close,
                    security_ids=security_ids,
                    close_prices=close_prices,
                    candidates=candidates,
                    config=config,
                    cost_model=cost_model,
                    settlements=settlements,
                    excluded_security_ids=frozenset(excluded_unresolved),
                    regime_park_dates=regime_park_dates,
                    run_2x_cost_stress=run_2x_cost_stress,
                )
                break
            except UnresolvedExitError as next_err:
                if next_err.security_id in excluded_unresolved:
                    break
                excluded_unresolved.add(next_err.security_id)
                unresolved.append(
                    {
                        "security_id": next_err.security_id,
                        "entry_date": next_err.entry_date,
                        "exit_date": next_err.exit_date,
                        "reason": next_err.reason,
                    }
                )
        return PortfolioAuditOutcome(
            label=label,
            description=description,
            config=config,
            cost_model=cost_model,
            sensitivity=None,
            portfolio_complete=False,
            unresolved_exits=tuple(unresolved),
            diagnostic_ex_unresolved=diag_sens,
        )


def _portfolio_result_to_dict(res: PortfolioSimulationResult) -> dict[str, Any]:
    return {
        "sessions_count": len(res.sessions),
        "first_session": res.sessions[0] if res.sessions else None,
        "last_session": res.sessions[-1] if res.sessions else None,
        "initial_capital_usd": res.config.initial_capital_usd,
        "final_nav_usd": float(res.daily_nav_usd[-1]) if res.daily_nav_usd.size else None,
        "total_return": res.total_return,
        "annualized_return": res.annualized_return,
        "daily_close_max_drawdown": res.daily_close_max_drawdown,
        "spy_buy_hold_gross_return": res.spy_buy_hold_gross_return,
        "spy_buy_hold_net_return": res.spy_buy_hold_net_return,
        "spy_buy_hold_max_drawdown": res.spy_buy_hold_max_drawdown,
        "excess_return_vs_spy": res.excess_return_vs_spy,
        "positive_excess_year_share": res.positive_excess_year_share,
        "total_transaction_costs_usd": res.total_transaction_costs_usd,
        "total_turnover_notional_usd": res.total_turnover_notional_usd,
        "average_stock_weight": res.average_stock_weight,
        "average_spy_weight": res.average_spy_weight,
        "average_cash_weight": res.average_cash_weight,
        "total_trades": res.total_trades,
        "settlement_events_applied": res.settlement_events_applied,
        "calendar_year_returns": [
            {
                "year": cy.year,
                "sessions_count": cy.sessions_count,
                "portfolio_return": cy.portfolio_return,
                "spy_return": cy.spy_return,
                "excess_return": cy.excess_return,
            }
            for cy in res.calendar_year_returns
        ],
        "top_contributors": [{"security_id": sid, "pnl_usd": pnl} for sid, pnl in res.top_contributors[:5]],
        "bottom_contributors": [{"security_id": sid, "pnl_usd": pnl} for sid, pnl in res.bottom_contributors[:5]],
        "excluded_security_ids": sorted(res.excluded_security_ids),
    }


def _sensitivity_to_dict(sens: ConcentrationSensitivityResult) -> dict[str, Any]:
    return {
        "base": _portfolio_result_to_dict(sens.base),
        "ex_top_1": _portfolio_result_to_dict(sens.ex_top_1),
        "ex_top_3": _portfolio_result_to_dict(sens.ex_top_3),
        "top_1_excluded_ids": list(sens.top_1_excluded_ids),
        "top_3_excluded_ids": list(sens.top_3_excluded_ids),
        "cost_stress_2x": None if sens.cost_stress_2x is None else _portfolio_result_to_dict(sens.cost_stress_2x),
    }


def portfolio_audit_to_dict(outcome: PortfolioAuditOutcome) -> dict[str, Any]:
    return {
        "label": outcome.label,
        "description": outcome.description,
        "portfolio_complete": outcome.portfolio_complete,
        "unresolved_exits_count": len(outcome.unresolved_exits),
        "unresolved_exits": list(outcome.unresolved_exits),
        "config": {
            "initial_capital_usd": outcome.config.initial_capital_usd,
            "idle_mode": outcome.config.idle_mode,
            "core_spy_weight": outcome.config.core_spy_weight,
            "max_names": outcome.config.max_names,
            "max_single_name_weight": outcome.config.max_single_name_weight,
            "max_binary_biotech_weight": outcome.config.max_binary_biotech_weight,
            "overlapping_tranches": outcome.config.overlapping_tranches,
            "hold_rank_buffer": outcome.config.hold_rank_buffer,
        },
        "cost_model": {
            "sp500_cost_bps": outcome.cost_model.sp500_cost_bps,
            "midcap_cost_bps": outcome.cost_model.midcap_cost_bps,
            "catalyst_earnings_cost_bps": outcome.cost_model.catalyst_earnings_cost_bps,
            "spy_cost_bps": outcome.cost_model.spy_cost_bps,
            "cost_multiplier": outcome.cost_model.cost_multiplier,
        },
        "results": None if outcome.sensitivity is None else _sensitivity_to_dict(outcome.sensitivity),
        "diagnostic_excluding_unresolved_exits": (
            None if outcome.diagnostic_ex_unresolved is None else _sensitivity_to_dict(outcome.diagnostic_ex_unresolved)
        ),
    }


# ---------------------------------------------------------------------------
# Pre-registered acceptance gates
# ---------------------------------------------------------------------------


def evaluate_cohort_acceptance_gates(
    *,
    cohort: str,
    time_block_slice: CohortEvaluationSlice,
    unseen_issuer_slice: CohortEvaluationSlice,
    portfolio_audit: PortfolioAuditOutcome | None,
    min_rank_lift_nw_t: float = DEFAULT_MIN_RANK_LIFT_NW_T,
    min_positive_year_share: float = DEFAULT_MIN_POSITIVE_YEAR_SHARE,
) -> dict[str, Any]:
    """Evaluate pre-registered CV + funded portfolio acceptance gates for one cohort."""
    tb_gate = check_cv_acceptance_gates(
        time_block_slice,
        min_rank_lift_nw_t=min_rank_lift_nw_t,
        min_positive_year_share=min_positive_year_share,
    )
    iss_gate = check_cv_acceptance_gates(
        unseen_issuer_slice,
        min_rank_lift_nw_t=min_rank_lift_nw_t,
        min_positive_year_share=min_positive_year_share,
    )

    funded_failures: list[str] = []
    funded_complete = False
    base_excess_pos = False
    year_share_ok = False
    ex_top_1_pos = False
    observed_base_excess: float | None = None
    observed_year_share: float | None = None
    observed_ex_top_1_excess: float | None = None

    if portfolio_audit is None:
        funded_failures.append(f"Cohort '{cohort}' has no funded portfolio simulation result.")
    elif not portfolio_audit.portfolio_complete or portfolio_audit.sensitivity is None:
        funded_failures.append(
            f"Cohort '{cohort}' funded portfolio simulation had {len(portfolio_audit.unresolved_exits)} "
            "unresolved delisted exit(s) lacking documentary cash settlement."
        )
    else:
        funded_complete = True
        sens = portfolio_audit.sensitivity
        observed_base_excess = float(sens.base.excess_return_vs_spy)
        observed_year_share = float(sens.base.positive_excess_year_share)
        observed_ex_top_1_excess = float(sens.ex_top_1.excess_return_vs_spy)

        base_excess_pos = observed_base_excess > 0.0
        if not base_excess_pos:
            funded_failures.append(
                f"Cohort '{cohort}' funded net excess return vs SPY was {100.0 * observed_base_excess:.2f}%, "
                "which is not positive."
            )

        year_share_ok = observed_year_share >= min_positive_year_share
        if not year_share_ok:
            funded_failures.append(
                f"Cohort '{cohort}' funded net excess return vs SPY was positive in "
                f"{100.0 * observed_year_share:.1f}% of calendar years, below the required "
                f"{100.0 * min_positive_year_share:.1f}% minimum."
            )

        ex_top_1_pos = observed_ex_top_1_excess > 0.0
        if not ex_top_1_pos:
            funded_failures.append(
                f"Cohort '{cohort}' funded ex-top-1-winner excess return vs SPY was "
                f"{100.0 * observed_ex_top_1_excess:.2f}%, which is not positive."
            )

    funded_passed = funded_complete and base_excess_pos and year_share_ok and ex_top_1_pos
    overall_passed = bool(tb_gate["passed"]) and bool(iss_gate["passed"]) and funded_passed

    all_failures = [*tb_gate["failures"], *iss_gate["failures"], *funded_failures]
    return {
        "cohort": cohort,
        "passed": overall_passed,
        "actionable": False,
        "actionable_note": "Always false in research lane until prospective shadow tracking passes governance.",
        "time_block_cv": tb_gate,
        "unseen_issuer_cv": iss_gate,
        "funded_portfolio": {
            "passed": funded_passed,
            "portfolio_complete": funded_complete,
            "base_excess_vs_spy": observed_base_excess,
            "base_excess_positive": base_excess_pos,
            "positive_excess_year_share": observed_year_share,
            "required_positive_year_share": min_positive_year_share,
            "positive_year_share_passed": year_share_ok,
            "ex_top_1_excess_vs_spy": observed_ex_top_1_excess,
            "ex_top_1_positive": ex_top_1_pos,
            "failures": funded_failures,
        },
        "failures": all_failures,
    }


# ---------------------------------------------------------------------------
# Frozen Bundle Persistence & Fail-Closed Tamper Verification
# ---------------------------------------------------------------------------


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
    """Fail-closed SHA-256 and governance verification of a three-cohort model bundle.

    Recomputes SHA-256 digests of ``bundle_manifest.json``, ``model.joblib``, and
    ``oos_predictions.parquet`` for all three cohorts, verifies ``feature_contract_sha256``,
    and raises ``ValueError`` on any missing file, hash mismatch, schema error, or
    ``actionable != False`` without an explicit verified governance signature.
    """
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


# ---------------------------------------------------------------------------
# Plain-English Summary Renderer (AGENTS.md §1 compliant)
# ---------------------------------------------------------------------------


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{100.0 * value:.2f}%"


def _fmt_num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def render_plain_english_summary(report: Mapping[str, Any]) -> str:
    """Render a concrete, plain-English Markdown summary following AGENTS.md §1 rules.

    Explicitly introduces SPY as the fund tracking the S&P 500, defines daily-close maximum
    drawdown, states what each portfolio bought, where unused money went, when it sold, and
    reports every count with its exact unit, scope, filter, and denominator.
    """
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


# ---------------------------------------------------------------------------
# Real-Data Loader Helpers & End-to-End Pipeline Orchestrator
# ---------------------------------------------------------------------------


def _load_submissions_meta_map(path: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return meta
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            cik = normalize_cik(obj.get("cik"))
            if cik is not None:
                meta[cik] = {
                    "cik": cik,
                    "name": obj.get("name"),
                    "sic": obj.get("sic"),
                    "ticker": obj.get("ticker"),
                    "first_filing_date": obj.get("first_filing_date"),
                    "last_filing_date": obj.get("last_filing_date"),
                }
    return meta


def _build_pit_ticker_lookup(
    roster_path: Path,
    submissions_meta: Mapping[str, Mapping[str, Any]],
) -> Callable[[str, date], str]:
    spans_by_cik: dict[str, list[tuple[date, date, str]]] = {}
    if roster_path.is_file():
        rdf = cast(Any, pq).read_table(roster_path, use_threads=False).to_pandas()
        if not rdf.empty:
            rdf["valid_from"] = pd.to_datetime(rdf["valid_from"]).dt.date
            rdf["valid_to"] = pd.to_datetime(rdf["valid_to"]).dt.date
            for raw_row in rdf.itertuples(index=False):
                row: Any = raw_row
                cik = normalize_cik(row.cik)
                tk = str(row.ticker).strip().upper()
                if cik is not None and tk:
                    spans_by_cik.setdefault(cik, []).append((row.valid_from, row.valid_to, tk))

    def _lookup(sid: str, as_of: date) -> str:
        cik = normalize_cik(sid)
        if cik is not None:
            for v0, v1, tk in spans_by_cik.get(cik, ()):
                if v0 <= as_of <= v1:
                    return tk
            meta_tk = submissions_meta.get(cik, {}).get("ticker")
            if isinstance(meta_tk, str) and meta_tk.strip():
                return meta_tk.strip().upper()
        return sid

    return _lookup


def _load_sec_filings_and_8k_maps(
    all_8k_events: pd.DataFrame,
    non8k_path: Path,
    *,
    development_end: date,
) -> tuple[dict[str, list[SecFilingRecord]], dict[str, list[tuple[datetime, str]]]]:
    cutoff_utc = (pd.Timestamp(development_end, tz=MARKET_TIMEZONE) + pd.Timedelta(days=1)).tz_convert("UTC")
    sealed_start_utc = pd.Timestamp(date(2024, 5, 29), tz=MARKET_TIMEZONE).tz_convert("UTC")

    filings_by_sid: dict[str, list[SecFilingRecord]] = {}
    ev_8k_by_sid: dict[str, list[tuple[datetime, str]]] = {}

    if not all_8k_events.empty:
        ev_df = all_8k_events.copy()
        ev_df["available_at_utc"] = pd.to_datetime(ev_df["available_at_utc"], utc=True)
        ev_df["accepted_at_utc"] = pd.to_datetime(ev_df["accepted_at_utc"], utc=True)
        ev_df = ev_df.loc[ev_df["available_at_utc"] < cutoff_utc]
        for raw_row in ev_df.itertuples(index=False):
            row: Any = raw_row
            sid = str(row.security_id)
            avail = cast(datetime, pd.Timestamp(row.available_at_utc).tz_convert("UTC").to_pydatetime())
            acc = cast(datetime, pd.Timestamp(row.accepted_at_utc).tz_convert("UTC").to_pydatetime())
            items = str(getattr(row, "item_codes", "") or "")
            accn = str(getattr(row, "accession_number", "") or "") or None
            ev_8k_by_sid.setdefault(sid, []).append((avail, items))
            filings_by_sid.setdefault(sid, []).append(
                SecFilingRecord(
                    sec_form="8-K",
                    available_at_utc=avail,
                    item_codes=items,
                    accepted_at_utc=acc if acc <= avail else None,
                    accession_number=accn,
                )
            )

    if non8k_path.is_file():
        n_tbl = cast(Any, pq).read_table(non8k_path, use_threads=False)
        ndf = n_tbl.to_pandas()
        del n_tbl
        if not ndf.empty:
            ndf["available_at_utc"] = pd.to_datetime(ndf["available_at_utc"], utc=True)
            if bool((ndf["available_at_utc"] >= sealed_start_utc).any()):
                raise SealedPeriodError(f"{non8k_path} contains timestamps >= 2024-05-29")
            ndf = ndf.loc[ndf["available_at_utc"] < cutoff_utc]
            for raw_n_row in ndf.itertuples(index=False):
                n_row: Any = raw_n_row
                sid = str(n_row.security_id)
                avail = cast(datetime, pd.Timestamp(n_row.available_at_utc).tz_convert("UTC").to_pydatetime())
                form = str(getattr(n_row, "sec_form", "") or "").strip()
                accn = str(getattr(n_row, "accession_number", "") or "") or None
                if form:
                    filings_by_sid.setdefault(sid, []).append(
                        SecFilingRecord(
                            sec_form=form,
                            available_at_utc=avail,
                            accession_number=accn,
                        )
                    )
        del ndf

    return filings_by_sid, ev_8k_by_sid


def _load_documentary_settlements(
    *,
    settlement_ledger_path: Path | None,
    corporate_actions_json_path: Path | None,
    ticker_to_sid: dict[str, str],
) -> tuple[DocumentarySettlement, ...]:
    records: list[DocumentarySettlement] = []
    if settlement_ledger_path is not None and settlement_ledger_path.is_file():
        records.extend(load_verified_settlement_ledger(settlement_ledger_path))
    if corporate_actions_json_path is not None and corporate_actions_json_path.is_file():
        raw = json.loads(corporate_actions_json_path.read_text(encoding="utf-8"))
        blocks = raw if isinstance(raw, list) else [raw]
        records.extend(
            build_alpaca_cash_merger_settlements(
                blocks,
                ticker_to_security_id=ticker_to_sid,
                source_reference=corporate_actions_json_path.as_posix(),
                source_sha256=file_sha256(corporate_actions_json_path),
            )
        )
    # Deduplicate by (security_id, effective_date).
    deduped: dict[tuple[str, str], DocumentarySettlement] = {}
    for rec in records:
        deduped.setdefault((rec.security_id, rec.effective_date), rec)
    return tuple(deduped.values())


def _load_vix_backwardation_dates(
    path: Path,
    *,
    development_end: date,
) -> tuple[frozenset[str], dict[str, Any]]:
    """Load strictly causal ``VIX > VIX3M`` backwardation dates (``<= development_end``) from CBOE parquet."""
    if not path.is_file():
        return frozenset(), {
            "available": False,
            "path": path.as_posix(),
            "sha256": None,
            "total_rows_le_development_end": 0,
            "backwardation_dates_count": 0,
            "first_date": None,
            "last_date": None,
        }

    dev_end_iso = development_end.isoformat()
    df = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    if df.empty or "session_date" not in df.columns or "vix" not in df.columns or "vix3m" not in df.columns:
        return frozenset(), {
            "available": False,
            "path": path.as_posix(),
            "sha256": file_sha256(path),
            "total_rows_le_development_end": 0,
            "backwardation_dates_count": 0,
            "first_date": None,
            "last_date": None,
        }

    df = df.copy()
    df["session_date"] = df["session_date"].astype(str).str.slice(0, 10)
    df = df.loc[df["session_date"] <= dev_end_iso]
    vix = pd.to_numeric(df["vix"], errors="coerce")
    vix3m = pd.to_numeric(df["vix3m"], errors="coerce")
    mask = vix.notna() & vix3m.notna() & (vix > vix3m)
    dates = frozenset(str(d) for d in df.loc[mask, "session_date"].tolist())
    return dates, {
        "available": True,
        "path": path.as_posix(),
        "sha256": file_sha256(path),
        "total_rows_le_development_end": int(len(df)),
        "backwardation_dates_count": len(dates),
        "first_date": min(dates) if dates else None,
        "last_date": max(dates) if dates else None,
    }


def _select_best_model_for_cohort(
    outcomes: Mapping[str, ModelCVOutcome],
    cohort_key: str,
    candidate_order: Sequence[str],
) -> ModelCVOutcome:
    """Deterministically pick the model with the highest Time-Block CV rank-lift Newey-West t."""
    best: ModelCVOutcome | None = None
    best_score = -math.inf
    for name in candidate_order:
        if name not in outcomes:
            continue
        out = outcomes[name]
        sl = out.time_block_report.overall if cohort_key == "all" else out.time_block_report.get_slice(cohort_key)
        t_val = sl.rank_lift.t_stat
        metric = float(t_val) if (t_val is not None and math.isfinite(t_val)) else -1e9
        if best is None or metric > best_score:
            best = out
            best_score = metric
    assert best is not None
    return best


def run_three_cohort_training(
    *,
    root: Path,
    data_root: Path | None = None,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    development_end: date = DEFAULT_DEVELOPMENT_END,
    decision_start: date = PRIMARY_DECISION_START,
    settlement_ledger_path: Path | None = None,
    corporate_actions_json_path: Path | None = None,
    historical_episodes_path: Path = HISTORICAL_EARNINGS_PATH,
    november_extension_path: Path = NOVEMBER_EXTENSION_EARNINGS_PATH,
    include_post_may2024_earnings_extension: bool = True,
    use_heavy_job_lease: bool = True,
) -> dict[str, Any]:
    """Execute the full WP-C3 real-data three-cohort training, CV, portfolio, and bundle pipeline."""
    check_development_end(development_end, unseal_final_test_period=False)
    paths = EvidencePaths(root, data_root)
    project_root = paths.project_root
    runtime = heavy_job_runtime_dir()
    runtime_path = runtime if runtime.is_absolute() else project_root / runtime

    resolved_bundle_dir = bundle_dir if bundle_dir.is_absolute() else project_root / bundle_dir
    resolved_report_dir = report_dir if report_dir.is_absolute() else project_root / report_dir
    resolved_hist_ep = historical_episodes_path if historical_episodes_path.is_absolute() else project_root / historical_episodes_path
    resolved_ext_ep = november_extension_path if november_extension_path.is_absolute() else project_root / november_extension_path

    lease_ctx = heavy_job_lease(COMMAND_NAME, runtime_dir=runtime_path) if use_heavy_job_lease else nullcontext()
    with lease_ctx:
        guard("three-cohort training start")

        # Stage 1: Load wider_us_universe (`all_top1200`, strictly <= 2024-05-28).
        wider_data = wider_universe.load_wider_universe_data(
            paths,
            development_end=development_end,
            subset="all_top1200",
            unseal_final_test_period=False,
        )
        wider_dir = paths.directory(wider_universe.WIDER_UNIVERSE_DIRECTORY)
        submissions_meta = _load_submissions_meta_map(wider_dir / "submissions_meta.jsonl")
        ticker_lookup = _build_pit_ticker_lookup(wider_dir / "roster_spans.parquet", submissions_meta)
        non8k_path = wider_dir / "wider_non8k_catalysts.parquet"
        filings_by_sid, ev_8k_by_sid = _load_sec_filings_and_8k_maps(
            wider_data.all_8k_events,
            non8k_path,
            development_end=development_end,
        )

        input_hashes = dict(wider_data.input_sha256)
        for key_name, fpath in (
            ("wider_submissions_meta_sha256", wider_dir / "submissions_meta.jsonl"),
            ("wider_non8k_catalysts_sha256", non8k_path),
            ("historical_earnings_episodes_sha256", resolved_hist_ep),
            ("november_extension_earnings_sha256", resolved_ext_ep),
        ):
            if fpath.is_file():
                input_hashes[key_name] = file_sha256(fpath)

        def _facts_loader(cik: str) -> Mapping[str, Any] | None:
            fpath = wider_data.company_facts_paths.get(cik)
            if fpath is None or not fpath.is_file():
                return None
            try:
                loaded = json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            return loaded if isinstance(loaded, Mapping) else None

        ticker_to_sid: dict[str, str] = {}
        for sid in wider_data.panel.security_ids:
            tk = ticker_lookup(sid, development_end)
            ticker_to_sid.setdefault(tk, sid)
        settlements = _load_documentary_settlements(
            settlement_ledger_path=settlement_ledger_path,
            corporate_actions_json_path=corporate_actions_json_path,
            ticker_to_sid=ticker_to_sid,
        )

        guard("after loading wider_us_universe")
        release_unused_process_memory()
        print(
            f"[three_cohort] Stage 1 loaded wider_us_universe: "
            f"{len(wider_data.panel.sessions)} sessions x {len(wider_data.panel.security_ids)} securities",
            flush=True,
        )

        # Stage 2: Build primary (21d) and secondary (10d) cross-sectional datasets & ablations.
        # Share precomputed panel cache across 21d and 10d so company_facts, predictors, indicators,
        # quality_slow, beta_252d, idio_vol_60d, and stage1_beta_neutral are computed strictly ONCE.
        panel_cache: dict[str, Any] = {}
        cs_21_dataset, cs_21_audit = build_cross_sectional_dataset_from_panel(
            wider_data.panel,
            unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask,
            submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid,
            sec_8k_events_by_sid=ev_8k_by_sid,
            company_facts_loader=_facts_loader,
            ticker_lookup=ticker_lookup,
            horizon_sessions=PRIMARY_HORIZON_SESSIONS,
            decision_start=decision_start,
            precomputed_panel_cache=panel_cache,
        )
        print(
            f"[three_cohort] Stage 2a built 21d dataset: {len(cs_21_dataset.decision_dates)} rows",
            flush=True,
        )
        cs_21_outcomes = run_cross_sectional_ablation(
            cs_21_dataset,
            n_splits=5,
            embargo_sessions=PRIMARY_HORIZON_SESSIONS,
            min_stocks_per_date=5,
            top_k=15,
            newey_west_lag=3,
            hgbr_min_samples_leaf=DEFAULT_HGBR_MIN_SAMPLES_LEAF,
            random_state=MODEL_RANDOM_STATE,
        )
        guard("after 21-session cross-sectional ablation")
        release_unused_process_memory()
        print("[three_cohort] Stage 2a finished 21d CV ablation", flush=True)

        cs_10_dataset, cs_10_audit = build_cross_sectional_dataset_from_panel(
            wider_data.panel,
            unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask,
            submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid,
            sec_8k_events_by_sid=ev_8k_by_sid,
            company_facts_loader=_facts_loader,
            ticker_lookup=ticker_lookup,
            horizon_sessions=SECONDARY_HORIZON_SESSIONS,
            decision_start=decision_start,
            precomputed_panel_cache=panel_cache,
        )
        panel_cache.clear()
        gc.collect()
        print(
            f"[three_cohort] Stage 2b built 10d dataset: {len(cs_10_dataset.decision_dates)} rows",
            flush=True,
        )
        cs_10_outcomes = run_cross_sectional_ablation(
            cs_10_dataset,
            n_splits=5,
            embargo_sessions=SECONDARY_HORIZON_SESSIONS,
            min_stocks_per_date=5,
            top_k=15,
            newey_west_lag=5,
            hgbr_min_samples_leaf=DEFAULT_HGBR_MIN_SAMPLES_LEAF,
            random_state=MODEL_RANDOM_STATE,
        )
        guard("after 10-session cross-sectional ablation")
        release_unused_process_memory()
        print("[three_cohort] Stage 2b finished 10d CV ablation", flush=True)

        # Select primary 21d winner per cohort for funded portfolio evaluation & bundling.
        model_order = (
            "stage2_bn_sec_ridge",
            "stage2_bn_sec_hgbr",
            "stage1_beta_neutral",
            "hgbr_pooled_sec_content",
            "ridge_sec_content",
            "ridge_base",
            "equal_rank_24",
        )
        best_sp500 = (
            cs_21_outcomes["sp500_continuous_momentum_two_signal"]
            if "sp500_continuous_momentum_two_signal" in cs_21_outcomes
            else _select_best_model_for_cohort(cs_21_outcomes, "sp500", model_order)
        )
        best_midcap = _select_best_model_for_cohort(cs_21_outcomes, "midcap_liquid", model_order)
        best_pooled = cs_21_outcomes["hgbr_pooled_sec_content"]

        # Load causal CBOE VIX/VIX3M backwardation dates (strictly <= development_end).
        resolved_cboe_path = (
            CBOE_VOL_INDICES_PATH if CBOE_VOL_INDICES_PATH.is_absolute() else project_root / CBOE_VOL_INDICES_PATH
        )
        vix_backwardation_dates, vix_regime_audit = _load_vix_backwardation_dates(
            resolved_cboe_path,
            development_end=development_end,
        )
        if vix_regime_audit.get("sha256") is not None:
            input_hashes["cboe_vol_indices_sha256"] = str(vix_regime_audit["sha256"])

        # Slice trading sessions to decision_start..development_end for funded simulation.
        all_sessions = _session_iso_strings(wider_data.panel.sessions)
        start_row = int(np.searchsorted(wider_data.panel.sessions, np.datetime64(decision_start, "D"), side="left"))
        sim_sessions = all_sessions[start_row:]
        sim_spy_close = wider_data.panel.spy_close[start_row:].astype(np.float64)
        sim_close = wider_data.panel.close[start_row:, :].astype(np.float64)

        cost_cs = CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, spy_cost_bps=2.0)

        sp500_mask = np.asarray([c == "sp500" for c in cs_21_dataset.cohorts], dtype=bool)
        mid2b_mask = np.asarray([c == "midcap_liquid" for c in cs_21_dataset.cohorts], dtype=bool)
        mid5b_mask = cs_21_dataset.midcap_5b_eligible

        portfolios: dict[str, PortfolioAuditOutcome] = {}
        portfolios["standalone_sp500"] = run_audited_portfolio_simulation(
            label="standalone_sp500",
            description=(
                f"Standalone S&P 500 21-session sleeve ({best_sp500.model_name}), "
                "selling each position at market close 21 trading sessions after entry."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=_build_scheduled_positions_from_arrays(
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                scores=best_sp500.oos_time_block_scores,
                binary_biotech=cs_21_dataset.binary_biotech,
                entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
                row_mask=sp500_mask,
            ),
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.0,
                max_names=15,
                max_single_name_weight=0.08,
                max_binary_biotech_weight=1.0,
                overlapping_tranches=1,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["standalone_midcap_liquid_2b"] = run_audited_portfolio_simulation(
            label="standalone_midcap_liquid_2b",
            description=(
                f"Standalone mid-cap liquid ($2B floor) 21-session sleeve ({best_midcap.model_name}), "
                "excluding binary biotech and selling 21 trading sessions later."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=_build_scheduled_positions_from_arrays(
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                scores=best_midcap.oos_time_block_scores,
                binary_biotech=cs_21_dataset.binary_biotech,
                entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
                row_mask=mid2b_mask,
            ),
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.0,
                max_names=15,
                max_single_name_weight=0.08,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["standalone_midcap_liquid_5b_sensitivity"] = run_audited_portfolio_simulation(
            label="standalone_midcap_liquid_5b_sensitivity",
            description=(
                f"Sensitivity slice: standalone mid-cap liquid ($5B floor) 21-session sleeve "
                f"({best_midcap.model_name}), excluding binary biotech and selling 21 trading sessions later."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=_build_scheduled_positions_from_arrays(
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                scores=best_midcap.oos_time_block_scores,
                binary_biotech=cs_21_dataset.binary_biotech,
                entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
                row_mask=mid5b_mask,
            ),
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.0,
                max_names=15,
                max_single_name_weight=0.08,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["core_70_spy_30_midcap_liquid"] = run_audited_portfolio_simulation(
            label="core_70_spy_30_midcap_liquid",
            description=(
                f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session catalyst sleeve "
                f"({best_midcap.model_name}), selling stock holdings at market close 21 trading sessions later."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=_build_scheduled_positions_from_arrays(
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                scores=best_midcap.oos_time_block_scores,
                binary_biotech=cs_21_dataset.binary_biotech,
                entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
                row_mask=mid2b_mask,
            ),
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=15,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["core_70_spy_30_pooled_sp500_midcap"] = run_audited_portfolio_simulation(
            label="core_70_spy_30_pooled_sp500_midcap",
            description=(
                f"Core 70% SPY plus 30% pooled S&P 500 + mid-cap liquid 21-session sleeve "
                f"({best_pooled.model_name}), selling stock holdings at market close 21 trading sessions later."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=_build_scheduled_positions_from_arrays(
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                scores=best_pooled.oos_time_block_scores,
                binary_biotech=cs_21_dataset.binary_biotech,
                entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
            ),
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=15,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        mid2b_candidates = _build_scheduled_positions_from_arrays(
            entry_dates=cs_21_dataset.entry_dates,
            exit_dates=cs_21_dataset.exit_dates,
            security_ids=cs_21_dataset.security_ids,
            tickers=cs_21_dataset.tickers,
            cohorts=cs_21_dataset.cohorts,
            scores=best_midcap.oos_time_block_scores,
            binary_biotech=cs_21_dataset.binary_biotech,
            entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
            row_mask=mid2b_mask,
        )
        sp500_candidates = _build_scheduled_positions_from_arrays(
            entry_dates=cs_21_dataset.entry_dates,
            exit_dates=cs_21_dataset.exit_dates,
            security_ids=cs_21_dataset.security_ids,
            tickers=cs_21_dataset.tickers,
            cohorts=cs_21_dataset.cohorts,
            scores=best_sp500.oos_time_block_scores,
            binary_biotech=cs_21_dataset.binary_biotech,
            entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
            row_mask=sp500_mask,
        )

        portfolios["buffered_midcap_liquid_2b"] = run_audited_portfolio_simulation(
            label="buffered_midcap_liquid_2b",
            description=(
                f"Standalone mid-cap liquid ($2B floor) 21-session hysteresis-buffered sleeve "
                f"({best_midcap.model_name}, hold_rank_buffer=50), excluding binary biotech."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=mid2b_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.0,
                max_names=15,
                max_single_name_weight=0.08,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
                hold_rank_buffer=50,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["core_70_spy_30_midcap_buffered"] = run_audited_portfolio_simulation(
            label="core_70_spy_30_midcap_buffered",
            description=(
                f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session hysteresis-buffered sleeve "
                f"({best_midcap.model_name}, hold_rank_buffer=50), excluding binary biotech."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=mid2b_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=15,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
                hold_rank_buffer=50,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["core_70_spy_30_midcap_buffered_vix_shield"] = run_audited_portfolio_simulation(
            label="core_70_spy_30_midcap_buffered_vix_shield",
            description=(
                f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session hysteresis-buffered sleeve "
                f"({best_midcap.model_name}, hold_rank_buffer=50) with VIX > VIX3M regime shield "
                "parking new sleeve entries in SPY during volatility backwardation."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=mid2b_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=15,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=1,
                hold_rank_buffer=50,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            regime_park_dates=vix_backwardation_dates,
            run_2x_cost_stress=True,
        )

        portfolios["core_70_spy_30_sp500_buffered_vix_shield"] = run_audited_portfolio_simulation(
            label="core_70_spy_30_sp500_buffered_vix_shield",
            description=(
                f"Core 70% SPY plus 30% S&P 500 21-session hysteresis-buffered sleeve "
                f"({best_sp500.model_name}, hold_rank_buffer=50) with VIX > VIX3M regime shield "
                "parking new sleeve entries in SPY during volatility backwardation."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=sp500_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=15,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=1.0,
                overlapping_tranches=1,
                hold_rank_buffer=50,
            ),
            cost_model=cost_cs,
            settlements=settlements,
            regime_park_dates=vix_backwardation_dates,
            run_2x_cost_stress=True,
        )

        guard("after cross-sectional funded portfolios")
        release_unused_process_memory()

        # Stage 3: Cohort 3 (`catalyst_earnings`) dataset, ablation, and rolling-tranche portfolios.
        earn_dev_dataset, earn_ext_dataset, earn_audit = build_earnings_dataset_from_sources(
            wider_data.panel,
            unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask,
            submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid,
            releases_202=wider_data.releases_202,
            company_facts_loader=_facts_loader,
            ticker_lookup=ticker_lookup,
            historical_episodes_path=resolved_hist_ep,
            november_extension_path=resolved_ext_ep,
            include_post_may2024_extension=include_post_may2024_earnings_extension,
            decision_start=decision_start,
            horizon_sessions=EARNINGS_HORIZON_SESSIONS,
        )
        earn_outcomes, earn_ext_summary = run_earnings_ablation(
            earn_dev_dataset,
            extension_dataset=earn_ext_dataset,
            n_splits=5,
            embargo_sessions=EARNINGS_HORIZON_SESSIONS,
            min_stocks_per_date=2,
            top_k=5,
            newey_west_lag=5,
        )
        best_earnings = earn_outcomes["pooled_sp500_midcap_earnings"]

        panel_sid_set = set(wider_data.panel.security_ids)
        earn_in_panel_mask = np.asarray([sid in panel_sid_set for sid in earn_dev_dataset.security_ids], dtype=bool)
        earn_candidates = _build_scheduled_positions_from_arrays(
            entry_dates=earn_dev_dataset.entry_dates,
            exit_dates=earn_dev_dataset.exit_dates,
            security_ids=earn_dev_dataset.security_ids,
            tickers=earn_dev_dataset.tickers,
            cohorts=earn_dev_dataset.cohorts,
            scores=best_earnings.oos_time_block_scores,
            binary_biotech=earn_dev_dataset.binary_biotech,
            entry_unadjusted_prices=earn_dev_dataset.entry_unadjusted_prices,
            cohort_override="catalyst_earnings",
            row_mask=earn_in_panel_mask,
        )
        cost_earn = CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, catalyst_earnings_cost_bps=25.0, spy_cost_bps=2.0)

        portfolios["earnings_rolling_10d_idle_cash"] = run_audited_portfolio_simulation(
            label="earnings_rolling_10d_idle_cash",
            description=(
                "Overnight earnings 10-session rolling-tranche portfolio (pooled S&P 500 + mid-cap), "
                "selling each position at market close 10 trading sessions after entry."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=earn_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="cash",
                core_spy_weight=0.0,
                max_names=5,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=10,
            ),
            cost_model=cost_earn,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["earnings_rolling_10d_idle_spy"] = run_audited_portfolio_simulation(
            label="earnings_rolling_10d_idle_spy",
            description=(
                "Overnight earnings 10-session rolling-tranche portfolio (pooled S&P 500 + mid-cap), "
                "selling each position at market close 10 trading sessions after entry."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=earn_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.0,
                max_names=5,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=10,
            ),
            cost_model=cost_earn,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        portfolios["core_70_spy_30_earnings_sleeve"] = run_audited_portfolio_simulation(
            label="core_70_spy_30_earnings_sleeve",
            description=(
                "Core 70% SPY plus 30% overnight earnings 10-session rolling-tranche sleeve "
                "(pooled S&P 500 + mid-cap), selling stock holdings at market close 10 trading sessions later."
            ),
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            close_prices=sim_close,
            candidates=earn_candidates,
            config=SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=5,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=10,
            ),
            cost_model=cost_earn,
            settlements=settlements,
            run_2x_cost_stress=True,
        )

        guard("after earnings ablation and portfolios")
        release_unused_process_memory()

        # Stage 4: Pre-registered acceptance gates per cohort.
        acceptance_gates = {
            "sp500": evaluate_cohort_acceptance_gates(
                cohort="sp500",
                time_block_slice=best_sp500.time_block_report.get_slice("sp500"),
                unseen_issuer_slice=best_sp500.unseen_issuer_report.get_slice("sp500"),
                portfolio_audit=portfolios["core_70_spy_30_sp500_buffered_vix_shield"],
            ),
            "midcap_liquid": evaluate_cohort_acceptance_gates(
                cohort="midcap_liquid",
                time_block_slice=best_midcap.time_block_report.get_slice("midcap_liquid"),
                unseen_issuer_slice=best_midcap.unseen_issuer_report.get_slice("midcap_liquid"),
                portfolio_audit=portfolios["core_70_spy_30_midcap_buffered_vix_shield"],
            ),
            "catalyst_earnings": evaluate_cohort_acceptance_gates(
                cohort="catalyst_earnings",
                time_block_slice=best_earnings.time_block_report.overall,
                unseen_issuer_slice=best_earnings.unseen_issuer_report.overall,
                portfolio_audit=portfolios["core_70_spy_30_earnings_sleeve"],
            ),
        }

        # Stage 5: Persist frozen three-cohort bundle and verify immediately fail-closed.
        sp500_rows = np.flatnonzero(sp500_mask)
        midcap_rows = np.flatnonzero(mid2b_mask)
        earn_rows = np.arange(earn_dev_dataset.n_rows, dtype=np.int64)

        assert best_sp500.feature_matrix is not None
        assert best_midcap.feature_matrix is not None
        assert best_earnings.feature_matrix is not None

        source_cutoffs = {
            "development_end": development_end.isoformat(),
            "decision_start": decision_start.isoformat(),
            "unseal_final_test_period": False,
        }
        training_window = {
            "first_decision_date": decision_start.isoformat(),
            "last_development_date": development_end.isoformat(),
        }

        cohort_payloads: dict[str, CohortBundlePayload] = {
            "sp500": CohortBundlePayload(
                cohort="sp500",
                model_name=best_sp500.model_name,
                horizon_sessions=PRIMARY_HORIZON_SESSIONS,
                estimator=best_sp500.fitted_estimator,
                feature_names=best_sp500.feature_names,
                cohort_vocabulary=best_sp500.cohort_vocabulary,
                feature_contract_sha256=best_sp500.feature_contract_sha256,
                oos_predictions=_build_oos_predictions_frame(
                    decision_dates=cs_21_dataset.decision_dates,
                    entry_dates=cs_21_dataset.entry_dates,
                    exit_dates=cs_21_dataset.exit_dates,
                    security_ids=cs_21_dataset.security_ids,
                    tickers=cs_21_dataset.tickers,
                    cohorts=cs_21_dataset.cohorts,
                    sectors=cs_21_dataset.sectors,
                    binary_biotech=cs_21_dataset.binary_biotech,
                    scores=best_sp500.oos_time_block_scores,
                    forward_returns=cs_21_dataset.forward_returns,
                    spy_returns=cs_21_dataset.spy_returns,
                    fold_time_block=best_sp500.fold_time_block,
                    fold_unseen_issuer=best_sp500.fold_unseen_issuer,
                    model_name=best_sp500.model_name,
                    feature_matrix=best_sp500.feature_matrix,
                    feature_names=best_sp500.feature_names,
                    row_indices=sp500_rows,
                ),
                training_window=training_window,
                source_cutoffs=source_cutoffs,
                acceptance_gates=acceptance_gates["sp500"],
                cv_summary={
                    "time_block_cv": best_sp500.time_block_report.get_slice("sp500").to_dict(),
                    "unseen_issuer_cv": best_sp500.unseen_issuer_report.get_slice("sp500").to_dict(),
                },
                portfolio_summary=portfolio_audit_to_dict(portfolios["core_70_spy_30_sp500_buffered_vix_shield"]),
            ),
            "midcap_liquid": CohortBundlePayload(
                cohort="midcap_liquid",
                model_name=best_midcap.model_name,
                horizon_sessions=PRIMARY_HORIZON_SESSIONS,
                estimator=best_midcap.fitted_estimator,
                feature_names=best_midcap.feature_names,
                cohort_vocabulary=best_midcap.cohort_vocabulary,
                feature_contract_sha256=best_midcap.feature_contract_sha256,
                oos_predictions=_build_oos_predictions_frame(
                    decision_dates=cs_21_dataset.decision_dates,
                    entry_dates=cs_21_dataset.entry_dates,
                    exit_dates=cs_21_dataset.exit_dates,
                    security_ids=cs_21_dataset.security_ids,
                    tickers=cs_21_dataset.tickers,
                    cohorts=cs_21_dataset.cohorts,
                    sectors=cs_21_dataset.sectors,
                    binary_biotech=cs_21_dataset.binary_biotech,
                    scores=best_midcap.oos_time_block_scores,
                    forward_returns=cs_21_dataset.forward_returns,
                    spy_returns=cs_21_dataset.spy_returns,
                    fold_time_block=best_midcap.fold_time_block,
                    fold_unseen_issuer=best_midcap.fold_unseen_issuer,
                    model_name=best_midcap.model_name,
                    feature_matrix=best_midcap.feature_matrix,
                    feature_names=best_midcap.feature_names,
                    row_indices=midcap_rows,
                ),
                training_window=training_window,
                source_cutoffs=source_cutoffs,
                acceptance_gates=acceptance_gates["midcap_liquid"],
                cv_summary={
                    "time_block_cv": best_midcap.time_block_report.get_slice("midcap_liquid").to_dict(),
                    "unseen_issuer_cv": best_midcap.unseen_issuer_report.get_slice("midcap_liquid").to_dict(),
                    "midcap_5b_time_block_cv": (
                        None if best_midcap.midcap_5b_time_block_slice is None else best_midcap.midcap_5b_time_block_slice.to_dict()
                    ),
                },
                portfolio_summary=portfolio_audit_to_dict(portfolios["core_70_spy_30_midcap_buffered_vix_shield"]),
            ),
            "catalyst_earnings": CohortBundlePayload(
                cohort="catalyst_earnings",
                model_name=best_earnings.model_name,
                horizon_sessions=EARNINGS_HORIZON_SESSIONS,
                estimator=best_earnings.fitted_estimator,
                feature_names=best_earnings.feature_names,
                cohort_vocabulary=best_earnings.cohort_vocabulary,
                feature_contract_sha256=best_earnings.feature_contract_sha256,
                oos_predictions=_build_oos_predictions_frame(
                    decision_dates=earn_dev_dataset.decision_dates,
                    entry_dates=earn_dev_dataset.entry_dates,
                    exit_dates=earn_dev_dataset.exit_dates,
                    security_ids=earn_dev_dataset.security_ids,
                    tickers=earn_dev_dataset.tickers,
                    cohorts=tuple("catalyst_earnings" for _ in earn_dev_dataset.cohorts),
                    sectors=earn_dev_dataset.sectors,
                    binary_biotech=earn_dev_dataset.binary_biotech,
                    scores=best_earnings.oos_time_block_scores,
                    forward_returns=earn_dev_dataset.forward_returns,
                    spy_returns=earn_dev_dataset.spy_returns,
                    fold_time_block=best_earnings.fold_time_block,
                    fold_unseen_issuer=best_earnings.fold_unseen_issuer,
                    model_name=best_earnings.model_name,
                    feature_matrix=best_earnings.feature_matrix,
                    feature_names=best_earnings.feature_names,
                    row_indices=earn_rows,
                ),
                training_window=training_window,
                source_cutoffs=source_cutoffs,
                acceptance_gates=acceptance_gates["catalyst_earnings"],
                cv_summary={
                    "time_block_cv": best_earnings.time_block_report.to_dict(),
                    "unseen_issuer_cv": best_earnings.unseen_issuer_report.to_dict(),
                },
                portfolio_summary=portfolio_audit_to_dict(portfolios["core_70_spy_30_earnings_sleeve"]),
            ),
        }

        git_info = git_identity(project_root)
        bundle_manifest = write_three_cohort_bundle(
            bundle_dir=resolved_bundle_dir,
            cohort_payloads=cohort_payloads,
            code_commit=git_info.get("commit"),
        )
        verification = verify_three_cohort_bundle(resolved_bundle_dir)

        # Stage 6: Write report.json, summary.md, and append trial log entry.
        report: dict[str, Any] = {
            "schema": THREE_COHORT_BUNDLE_SCHEMA,
            "command": COMMAND_NAME,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "code": git_info,
            "research_only": True,
            "actionable": False,
            "label_kind": "research label (provider split- and dividend-adjusted daily prices)",
            "window": {
                "decision_start": decision_start.isoformat(),
                "development_end": development_end.isoformat(),
                "primary_horizon_sessions": PRIMARY_HORIZON_SESSIONS,
                "secondary_horizon_sessions": SECONDARY_HORIZON_SESSIONS,
                "earnings_horizon_sessions": EARNINGS_HORIZON_SESSIONS,
            },
            "cross_sectional_audit": cs_21_audit,
            "cross_sectional_10d_audit": cs_10_audit,
            "earnings_audit": earn_audit,
            "vix_regime_audit": vix_regime_audit,
            "cross_sectional_ablation_21d": {
                name: {
                    "feature_contract_sha256": out.feature_contract_sha256,
                    "time_block_cv": out.time_block_report.to_dict(),
                    "unseen_issuer_cv": out.unseen_issuer_report.to_dict(),
                    "midcap_5b_time_block_cv": (
                        None if out.midcap_5b_time_block_slice is None else out.midcap_5b_time_block_slice.to_dict()
                    ),
                    "midcap_5b_unseen_issuer_cv": (
                        None if out.midcap_5b_unseen_issuer_slice is None else out.midcap_5b_unseen_issuer_slice.to_dict()
                    ),
                }
                for name, out in cs_21_outcomes.items()
            },
            "cross_sectional_ablation_10d": {
                name: {
                    "feature_contract_sha256": out.feature_contract_sha256,
                    "time_block_cv": out.time_block_report.to_dict(),
                    "unseen_issuer_cv": out.unseen_issuer_report.to_dict(),
                }
                for name, out in cs_10_outcomes.items()
            },
            "earnings_ablation_10d": {
                name: {
                    "feature_contract_sha256": out.feature_contract_sha256,
                    "time_block_cv": out.time_block_report.to_dict(),
                    "unseen_issuer_cv": out.unseen_issuer_report.to_dict(),
                }
                for name, out in earn_outcomes.items()
            },
            "earnings_post_may_2024_extension": earn_ext_summary,
            "portfolios": {k: portfolio_audit_to_dict(v) for k, v in portfolios.items()},
            "acceptance_gates": acceptance_gates,
            "bundle_manifest": bundle_manifest,
            "bundle_verification": verification,
            "input_sha256": input_hashes,
        }

        resolved_report_dir.mkdir(parents=True, exist_ok=True)
        report_json_path = resolved_report_dir / "report.json"
        summary_md_path = resolved_report_dir / "summary.md"
        _write_json_atomic(report_json_path, report)
        _write_text_atomic(summary_md_path, render_plain_english_summary(report))

        append_trial(
            project_root / TRIAL_LOG_REL_PATH,
            root=project_root,
            command=COMMAND_NAME,
            output=report_json_path,
            input_sha256=input_hashes,
            settings={
                "decision_start": decision_start.isoformat(),
                "development_end": development_end.isoformat(),
                "primary_horizon_sessions": PRIMARY_HORIZON_SESSIONS,
                "secondary_horizon_sessions": SECONDARY_HORIZON_SESSIONS,
                "earnings_horizon_sessions": EARNINGS_HORIZON_SESSIONS,
                "random_state": MODEL_RANDOM_STATE,
                "bundle_dir": resolved_bundle_dir.as_posix(),
            },
            scoreboard={
                "two_stage": {
                    "acceptance_summary": {
                        cohort: {
                            "passed": bool(acceptance_gates[cohort]["passed"]),
                            "actionable": False,
                        }
                        for cohort in THREE_COHORT_NAMES
                    }
                }
            },
        )
        release_unused_process_memory()
        return report


def main(argv: Sequence[str] | None = None) -> int:
    from market_predictor.research_lane.run_config import (
        ThreeCohortTrainingRunConfig,
        load_run_config,
    )

    parser = argparse.ArgumentParser(
        prog=COMMAND_NAME,
        description="Train, cross-validate, evaluate, and bundle the three research-lane equity cohorts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional TOML run configuration file (e.g. configs/runs/three_cohort_train.toml).",
    )
    parser.add_argument("--root", type=Path, default=None, help="Workspace root directory.")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional alternate evidence data root.")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Output directory for three-cohort bundle.")
    parser.add_argument("--report-dir", type=Path, default=None, help="Output directory for report.json and summary.md.")
    parser.add_argument(
        "--decision-start",
        type=date.fromisoformat,
        default=None,
        help="First decision date (ISO YYYY-MM-DD).",
    )
    parser.add_argument(
        "--development-end",
        type=date.fromisoformat,
        default=None,
        help="Last development date (ISO YYYY-MM-DD).",
    )
    parser.add_argument("--settlement-ledger", type=Path, default=None, help="Optional verified documentary settlement ledger JSON.")
    parser.add_argument("--corporate-actions-json", type=Path, default=None, help="Optional Alpaca corporate_actions.json bundle.")
    parser.add_argument(
        "--skip-post-may2024-earnings-extension",
        action="store_true",
        default=None,
        help="Skip evaluating the post-May-2024 earnings extension parquet.",
    )
    parser.add_argument(
        "--no-lease",
        action="store_true",
        default=None,
        help="Bypass heavy-job.lock when explicitly authorized for disjoint read-only historical training.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_run_config(args.config, ThreeCohortTrainingRunConfig) if args.config is not None else ThreeCohortTrainingRunConfig()
    run_three_cohort_training(
        root=args.root if args.root is not None else (Path.cwd() if cfg.root == Path(".") else cfg.root),
        data_root=args.data_root if args.data_root is not None else cfg.data_root,
        bundle_dir=args.bundle_dir if args.bundle_dir is not None else cfg.bundle_dir,
        report_dir=args.report_dir if args.report_dir is not None else cfg.report_dir,
        development_end=args.development_end if args.development_end is not None else cfg.development_end,
        decision_start=args.decision_start if args.decision_start is not None else cfg.decision_start,
        settlement_ledger_path=args.settlement_ledger if args.settlement_ledger is not None else cfg.settlement_ledger,
        corporate_actions_json_path=(
            args.corporate_actions_json if args.corporate_actions_json is not None else cfg.corporate_actions_json
        ),
        include_post_may2024_earnings_extension=(
            (not bool(args.skip_post_may2024_earnings_extension))
            if args.skip_post_may2024_earnings_extension is not None
            else cfg.include_post_may2024_earnings_extension
        ),
        use_heavy_job_lease=(
            (not bool(args.no_lease)) if args.no_lease is not None else cfg.use_heavy_job_lease
        ),
    )
    return 0


__all__ = [
    "BASE_CROSS_SECTIONAL_FEATURE_NAMES",
    "COMMAND_NAME",
    "CohortBundlePayload",
    "CrossSectionalDataset",
    "DEFAULT_BUNDLE_DIR",
    "DEFAULT_REPORT_DIR",
    "EARNINGS_BASE_FEATURE_NAMES",
    "EARNINGS_DAY1_SEC_FEATURE_NAMES",
    "EarningsDataset",
    "ModelCVOutcome",
    "NanSafeHistGradientBoostingRegressor",
    "OOS_PREDICTIONS_REQUIRED_COLUMNS",
    "PortfolioAuditOutcome",
    "SEC_CROSS_SECTIONAL_FEATURE_NAMES",
    "Stage2ResidualEstimator",
    "THREE_COHORT_BUNDLE_SCHEMA",
    "THREE_COHORT_NAMES",
    "ZeroFitBaselineEstimator",
    "build_cross_sectional_dataset_from_panel",
    "build_earnings_dataset_from_sources",
    "compute_cross_sectional_rank_target",
    "compute_factor_neutral_rank_target",
    "compute_feature_contract_sha256",
    "evaluate_cohort_acceptance_gates",
    "main",
    "portfolio_audit_to_dict",
    "render_plain_english_summary",
    "run_audited_portfolio_simulation",
    "run_cross_sectional_ablation",
    "run_earnings_ablation",
    "run_three_cohort_training",
    "verify_three_cohort_bundle",
    "write_three_cohort_bundle",
]


if __name__ == "__main__":
    raise SystemExit(main())
