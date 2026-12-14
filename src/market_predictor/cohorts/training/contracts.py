"""Typed contracts, constants, and session-clock helpers for three-cohort training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.core.calendar import MARKET_TIMEZONE, resolve_xnys_session_clock
from market_predictor.evidence.trial_log import TRIAL_LOG_NAME
from market_predictor.features.intraday import (
    DAY1_CONFIRMATION_FEATURE_NAMES,
    resolve_decision_cutoff_utc,
)
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical import predictors
from market_predictor.modeling.portfolio import (
    ConcentrationSensitivityResult,
    CostModel,
    SleeveConfig,
)
from market_predictor.modeling.purged_cv import CohortEvaluationSlice, CVEvaluationReport

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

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
RIDGE_ALPHA: Final[float] = 100.0
STAGE2_RIDGE_ALPHA: Final[float] = 200.0
DEFAULT_MIN_REALIZED_VOL_20D: Final[float] = 0.006
DEFAULT_MIN_RANK_LIFT_NW_T: Final[float] = 2.0
DEFAULT_MIN_POSITIVE_YEAR_SHARE: Final[float] = 0.65
PRIMARY_MIDCAP_PORTFOLIO_KEY: Final[str] = "standalone_midcap_buffered_macro_2of3_dtc_veto_alpaca_5bps"
STRESS_25BPS_MIDCAP_PORTFOLIO_KEY: Final[str] = "standalone_midcap_buffered_macro_2of3_dtc_veto_stress_25bps"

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


def _session_iso_strings(sessions: npt.NDArray[np.datetime64]) -> tuple[str, ...]:
    return tuple(str(np.datetime_as_string(s, unit="D")) for s in sessions)


def _session_date_objects(sessions: npt.NDArray[np.datetime64]) -> tuple[date, ...]:
    return tuple(date.fromisoformat(iso) for iso in _session_iso_strings(sessions))


def _decision_cutoff_for_session(session_day: date) -> datetime:
    """Exact XNYS market-close UTC cutoff for ``session_day``."""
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


def _opt_float(value: float | None) -> float:
    return float(value) if (value is not None and math.isfinite(value)) else math.nan


@dataclass(frozen=True)
class WiderUniverseData:
    """Survivorship-checked wider US common-stock panel, unadjusted closes, SEC releases/events, and CIK facts."""

    panel: ResearchPanel
    unadjusted_close: FloatArray
    releases_202: pd.DataFrame
    all_8k_events: pd.DataFrame
    security_cik_map: dict[str, str]
    company_facts_paths: dict[str, Path]
    sp500_member_mask: BoolArray
    input_sha256: dict[str, str]
    report: dict[str, Any]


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
    rate_features: FloatArray | None = None
    rate_feature_names: tuple[str, ...] = RATE_TRANSMISSION_FEATURE_NAMES

    @property
    def n_rows(self) -> int:
        return len(self.decision_dates)


@dataclass(frozen=True)
class AuxiliaryRatePanel:
    """Multi-cycle (2017+) weekly causal rate-transmission training rows for fold-purged Stage-2 fitting."""

    decision_dates: npt.NDArray[np.str_]
    entry_dates: npt.NDArray[np.str_]
    exit_dates: npt.NDArray[np.str_]
    security_ids: npt.NDArray[np.str_]
    rate_features: FloatArray
    y_bn_rank: FloatArray
    sample_weights: FloatArray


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
    oos_walk_forward_scores: FloatArray | None = None
    fold_walk_forward: IntArray | None = None
    walk_forward_report: CVEvaluationReport | None = None
    midcap_5b_walk_forward_slice: CohortEvaluationSlice | None = None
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


__all__ = [
    "AuxiliaryRatePanel",
    "BASE_CROSS_SECTIONAL_FEATURE_NAMES",
    "CBOE_VOL_INDICES_PATH",
    "COMMAND_NAME",
    "DEFAULT_MIN_POSITIVE_YEAR_SHARE",
    "DEFAULT_MIN_RANK_LIFT_NW_T",
    "DEFAULT_MIN_REALIZED_VOL_20D",
    "DEFAULT_REPORT_DIR",
    "EARNINGS_BASE_FEATURE_NAMES",
    "EARNINGS_DAY1_SEC_FEATURE_NAMES",
    "EARNINGS_DAY1_SUE_COMPOSITE_FEATURES",
    "EARNINGS_HORIZON_SESSIONS",
    "HISTORICAL_EARNINGS_PATH",
    "NOVEMBER_EXTENSION_EARNINGS_PATH",
    "PRIMARY_DECISION_START",
    "PRIMARY_HORIZON_SESSIONS",
    "PRIMARY_MIDCAP_PORTFOLIO_KEY",
    "RIDGE_ALPHA",
    "SECONDARY_HORIZON_SESSIONS",
    "SEC_CROSS_SECTIONAL_FEATURE_NAMES",
    "SELECTED_TECHNICAL_INDICATORS",
    "STAGE2_RIDGE_ALPHA",
    "STRESS_25BPS_MIDCAP_PORTFOLIO_KEY",
    "TRIAL_LOG_REL_PATH",
    "BoolArray",
    "CrossSectionalDataset",
    "EarningsDataset",
    "FloatArray",
    "IntArray",
    "ModelCVOutcome",
    "PortfolioAuditOutcome",
    "WiderUniverseData",
    "_decision_cutoff_for_session",
    "_opt_float",
    "_session_date_objects",
    "_session_iso_strings",
    "_session_open_utc_for_session",
]
