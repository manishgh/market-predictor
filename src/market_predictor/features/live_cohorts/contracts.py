"""Typed contracts and feature vocabularies for zero-ML causal live cross-sectional cohort features."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.features.technical import predictors

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

LIVE_SELECTED_TECHNICAL_INDICATORS: Final[tuple[str, ...]] = (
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

LIVE_BASE_CROSS_SECTIONAL_FEATURES: Final[tuple[str, ...]] = (
    *(f"px_{name}" for name in predictors.PREDICTOR_NAMES),
    *(f"ind_{name}" for name in LIVE_SELECTED_TECHNICAL_INDICATORS),
    "quality_slow",
)

LIVE_SEC_CROSS_SECTIONAL_FEATURES: Final[tuple[str, ...]] = (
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

LIVE_STAGE2_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "stage1_beta_neutral",
    *LIVE_SEC_CROSS_SECTIONAL_FEATURES,
    *RATE_TRANSMISSION_FEATURE_NAMES,
)

LIVE_SUPPORTED_FEATURE_NAMES: Final[frozenset[str]] = frozenset(
    (
        *LIVE_BASE_CROSS_SECTIONAL_FEATURES,
        *LIVE_SEC_CROSS_SECTIONAL_FEATURES,
        *RATE_TRANSMISSION_FEATURE_NAMES,
        "stage1_beta_neutral",
        "equal_rank_24",
        "log_market_cap",
        "beta_252d",
        "idio_vol_60d",
    )
)


@dataclass(frozen=True)
class LiveSecCorpus:
    """Strictly causal SEC metadata, filings, 8-K events, and company-facts loader for a ``decision_date``."""

    submissions_meta: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]] = field(default_factory=dict)
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]] = field(default_factory=dict)
    company_facts_loader: Callable[[str], Mapping[str, Any] | None] = lambda _cik: None
    ticker_to_cik: Mapping[str, str] = field(default_factory=dict)
    sec_queried_sids: frozenset[str] = field(default_factory=frozenset)
    fred_dir: Path | None = None


@dataclass(frozen=True)
class LiveCrossSectionalRow:
    """Causal cross-sectional feature vector and market metrics for one eligible security on ``decision_date``."""

    security_id: str
    ticker: str
    cohort: str
    sector: str
    binary_biotech: bool
    midcap_5b_eligible: bool
    ref_close_usd: float
    unadjusted_close_usd: float | None
    market_cap_usd: float | None
    median_dollar_volume_20d: float | None
    realized_vol_20d: float | None
    atr_14_pct: float | None
    above_sma50: bool | None
    above_sma200: bool | None
    single_day_excess_return: float | None
    volume_ratio_20d: float | None
    features: Mapping[str, float]
    unavailable_features: tuple[str, ...]


@dataclass(frozen=True)
class LiveCrossSectionalSlice:
    """Complete ``sp500`` and ``midcap_liquid`` causal cross-sectional feature slice for ``decision_date``."""

    decision_date: date
    cutoff_utc: datetime
    rows_by_cohort: Mapping[str, tuple[LiveCrossSectionalRow, ...]]
    exclusion_counts: Mapping[str, int]
    audit: Mapping[str, Any]

    def can_satisfy_contract(
        self,
        feature_names: Sequence[str],
        cohort_vocabulary: Sequence[str] | None = None,
    ) -> bool:
        vocab_cols = (
            frozenset(f"cohort_is_{c}" for c in cohort_vocabulary)
            if cohort_vocabulary is not None
            else frozenset()
        )
        allowed = LIVE_SUPPORTED_FEATURE_NAMES | vocab_cols
        return bool(feature_names) and all(name in allowed for name in feature_names)

    def build_estimator_matrix(
        self,
        cohort: str,
        feature_names: Sequence[str],
        *,
        cohort_vocabulary: Sequence[str] | None = None,
    ) -> tuple[tuple[LiveCrossSectionalRow, ...], FloatArray]:
        if not self.can_satisfy_contract(feature_names, cohort_vocabulary=cohort_vocabulary):
            unsupported = [
                n
                for n in feature_names
                if n not in LIVE_SUPPORTED_FEATURE_NAMES
                and (cohort_vocabulary is None or n not in {f"cohort_is_{c}" for c in cohort_vocabulary})
            ]
            raise ValueError(f"Unsupported feature contract columns for {cohort!r}: {unsupported!r}")
        rows = tuple(self.rows_by_cohort.get(cohort, ()))
        if not rows:
            return (), np.empty((0, len(feature_names)), dtype=np.float64)
        mat = np.full((len(rows), len(feature_names)), np.nan, dtype=np.float64)
        for r_i, row in enumerate(rows):
            for c_i, fname in enumerate(feature_names):
                if cohort_vocabulary is not None and fname.startswith("cohort_is_"):
                    target_c = fname[len("cohort_is_") :]
                    mat[r_i, c_i] = 1.0 if row.cohort == target_c else 0.0
                else:
                    mat[r_i, c_i] = float(row.features.get(fname, np.nan))
        return rows, mat


__all__ = [
    "BoolArray",
    "FloatArray",
    "LIVE_BASE_CROSS_SECTIONAL_FEATURES",
    "LIVE_SEC_CROSS_SECTIONAL_FEATURES",
    "LIVE_SELECTED_TECHNICAL_INDICATORS",
    "LIVE_STAGE2_FEATURE_NAMES",
    "LIVE_SUPPORTED_FEATURE_NAMES",
    "LiveCrossSectionalRow",
    "LiveCrossSectionalSlice",
    "LiveSecCorpus",
]
