"""Typed contracts and input validators for purged, embargoed cross-validation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

DEFAULT_COHORT_VOCABULARY: Final[tuple[str, ...]] = (
    "sp500",
    "midcap_liquid",
    "catalyst_earnings",
)
_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RESERVED_COHORT_ID: Final[str] = "all"


def _parse_iso_date_ordinal(value: str, *, field_name: str) -> int:
    """Validate canonical ISO YYYY-MM-DD string and return its proleptic Gregorian ordinal."""
    if not isinstance(value, str) or _ISO_DATE_RE.match(value) is None:
        raise ValueError(f"{field_name} contains invalid ISO YYYY-MM-DD date: {value!r}")
    try:
        return date.fromisoformat(value).toordinal()
    except ValueError as exc:
        raise ValueError(f"{field_name} contains invalid calendar date: {value!r}") from exc


def _validate_and_map_dates(dates: Sequence[str], *, field_name: str) -> tuple[IntArray, dict[str, int]]:
    """Validate a sequence of ISO YYYY-MM-DD dates and return integer ordinals plus unique map."""
    ordinal_map: dict[str, int] = {}
    ordinals = np.empty(len(dates), dtype=np.int64)
    for idx, raw in enumerate(dates):
        cached = ordinal_map.get(raw)
        if cached is None:
            cached = _parse_iso_date_ordinal(raw, field_name=field_name)
            ordinal_map[raw] = cached
        ordinals[idx] = cached
    return ordinals, ordinal_map


def _validate_non_blank_strings(values: Sequence[str], *, field_name: str) -> tuple[str, ...]:
    """Validate that every item is a non-empty, non-whitespace string."""
    cleaned: list[str] = []
    for idx, item in enumerate(values):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{idx}] must be a non-empty string, got {item!r}")
        cleaned.append(item)
    return tuple(cleaned)


def _validate_int_param(value: int, *, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True, slots=True)
class TimeBlockFold:
    """One chronologically contiguous validation block with symmetric purging and embargo."""

    fold_index: int
    train_indices: IntArray
    val_indices: IntArray
    val_start_date: str
    val_end_date: str
    embargo_start_date: str
    embargo_end_date: str
    purged_count: int
    embargoed_count: int
    embargo_sessions: int


@dataclass(frozen=True, slots=True)
class IssuerGroupFold:
    """One unseen-issuer GroupKFold split where no issuer appears in both train and val."""

    fold_index: int
    train_indices: IntArray
    val_indices: IntArray
    train_issuer_count: int
    val_issuer_count: int


@dataclass(frozen=True, slots=True)
class NeweyWestSummary:
    """Newey-West mean, standard error, t-statistic, and sample count."""

    mean: float | None
    standard_error: float | None
    t_stat: float | None
    count: int
    lag: int

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "mean": self.mean,
            "standard_error": self.standard_error,
            "t": self.t_stat,
            "count": self.count,
            "newey_west_lag": self.lag,
        }


@dataclass(frozen=True, slots=True)
class CohortEvaluationSlice:
    """Cross-sectional CV evaluation metrics for one cohort slice (or ``'all'``)."""

    cohort_id: str
    scored_dates: int
    total_rows: int
    scored_rows: int
    rank_ic: NeweyWestSummary
    top_basket_return: NeweyWestSummary
    equal_weight_peers_return: NeweyWestSummary
    rank_lift: NeweyWestSummary
    positive_year_share: float | None
    years_scored: int
    positive_years: int
    matched_spy_return: NeweyWestSummary
    excess_vs_spy: NeweyWestSummary
    equal_rank_24_top_basket_return: NeweyWestSummary | None
    equal_rank_24_rank_ic: NeweyWestSummary | None
    top_basket_minus_eq24: NeweyWestSummary | None
    ic_minus_eq24: NeweyWestSummary | None
    by_year: dict[str, dict[str, float | int | None]]
    by_fold: dict[int, dict[str, float | int | None]] | None
    selected_top_picks: int = 0
    unresolved_top_picks_count: int = 0
    unresolved_top_baskets_count: int = 0
    unresolved_top_picks: tuple[dict[str, Any], ...] = ()
    complete_basket_dates: int = 0
    complete_basket_rank_lift_mean: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "scored_dates": self.scored_dates,
            "total_rows": self.total_rows,
            "scored_rows": self.scored_rows,
            "selected_top_picks": self.selected_top_picks,
            "unresolved_top_picks_count": self.unresolved_top_picks_count,
            "unresolved_top_baskets_count": self.unresolved_top_baskets_count,
            "unresolved_top_picks": list(self.unresolved_top_picks),
            "complete_basket_dates": self.complete_basket_dates,
            "complete_basket_rank_lift_mean": self.complete_basket_rank_lift_mean,
            "rank_ic": self.rank_ic.to_dict(),
            "top_basket_return": self.top_basket_return.to_dict(),
            "equal_weight_peers_return": self.equal_weight_peers_return.to_dict(),
            "rank_lift": self.rank_lift.to_dict(),
            "positive_year_share": self.positive_year_share,
            "years_scored": self.years_scored,
            "positive_years": self.positive_years,
            "matched_spy_return": self.matched_spy_return.to_dict(),
            "excess_vs_spy": self.excess_vs_spy.to_dict(),
            "equal_rank_24_top_basket_return": (
                None
                if self.equal_rank_24_top_basket_return is None
                else self.equal_rank_24_top_basket_return.to_dict()
            ),
            "equal_rank_24_rank_ic": (
                None if self.equal_rank_24_rank_ic is None else self.equal_rank_24_rank_ic.to_dict()
            ),
            "top_basket_minus_eq24": (
                None if self.top_basket_minus_eq24 is None else self.top_basket_minus_eq24.to_dict()
            ),
            "ic_minus_eq24": (
                None if self.ic_minus_eq24 is None else self.ic_minus_eq24.to_dict()
            ),
            "by_year": self.by_year,
            "by_fold": self.by_fold,
        }


@dataclass(frozen=True, slots=True)
class CVEvaluationReport:
    """Complete out-of-sample CV evaluation report across ``'all'`` and each cohort."""

    overall: CohortEvaluationSlice
    cohorts: dict[str, CohortEvaluationSlice]
    top_k: int | None
    top_fraction: float
    min_stocks_per_date: int
    newey_west_lag: int
    has_equal_rank_24: bool
    has_fold_labels: bool

    @property
    def slices(self) -> dict[str, CohortEvaluationSlice]:
        return {_RESERVED_COHORT_ID: self.overall, **self.cohorts}

    def get_slice(self, cohort_id: str) -> CohortEvaluationSlice:
        if cohort_id == _RESERVED_COHORT_ID:
            return self.overall
        if cohort_id not in self.cohorts:
            raise KeyError(f"Unknown cohort slice: {cohort_id!r}")
        return self.cohorts[cohort_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_dict(),
            "cohorts": {name: sl.to_dict() for name, sl in self.cohorts.items()},
            "top_k": self.top_k,
            "top_fraction": self.top_fraction,
            "min_stocks_per_date": self.min_stocks_per_date,
            "newey_west_lag": self.newey_west_lag,
            "has_equal_rank_24": self.has_equal_rank_24,
            "has_fold_labels": self.has_fold_labels,
        }


__all__ = [
    "DEFAULT_COHORT_VOCABULARY",
    "CVEvaluationReport",
    "CohortEvaluationSlice",
    "FloatArray",
    "IntArray",
    "IssuerGroupFold",
    "NeweyWestSummary",
    "TimeBlockFold",
    "_RESERVED_COHORT_ID",
    "_parse_iso_date_ordinal",
    "_validate_and_map_dates",
    "_validate_int_param",
    "_validate_non_blank_strings",
]
