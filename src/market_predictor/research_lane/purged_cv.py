"""Purged, embargoed time-block CV, unseen-issuer GroupKFold CV, pooled cohort
features, and cross-sectional evaluation for the research lane.

All date inputs use canonical ISO ``YYYY-MM-DD`` strings so chronological and
lexicographical ordering coincide. Missing numeric values remain ``NaN`` and
are never coerced to zero.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from market_predictor.research_lane.scoreboard import newey_west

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


def _resolve_embargo_bounds(
    val_start: str,
    val_end: str,
    *,
    calendar: tuple[str, ...],
    embargo_sessions: int,
) -> tuple[str, str]:
    """Compute embargo start/end dates around [val_start, val_end] on the sorted trading calendar."""
    cal_len = len(calendar)
    start_pos = bisect_left(calendar, val_start)
    if start_pos < cal_len and calendar[start_pos] == val_start:
        embargo_start = calendar[max(0, start_pos - embargo_sessions)]
    elif embargo_sessions == 0:
        embargo_start = val_start
    else:
        embargo_start = calendar[max(0, start_pos - embargo_sessions)]

    end_pos = bisect_right(calendar, val_end) - 1
    if 0 <= end_pos < cal_len and calendar[end_pos] == val_end:
        embargo_end = calendar[min(cal_len - 1, end_pos + embargo_sessions)]
    elif embargo_sessions == 0:
        embargo_end = val_end
    else:
        embargo_end = calendar[min(cal_len - 1, end_pos + embargo_sessions)]

    if embargo_start > val_start:
        embargo_start = val_start
    if embargo_end < val_end:
        embargo_end = val_end
    return embargo_start, embargo_end


def generate_purged_time_block_splits(
    entry_dates: Sequence[str],
    exit_dates: Sequence[str],
    *,
    n_splits: int = 5,
    embargo_sessions: int = 10,
    sessions_calendar: Sequence[str] | None = None,
) -> tuple[TimeBlockFold, ...]:
    """Generate purged and embargoed chronological time-block cross-validation splits.

    Each row represents an observation with label interval ``[entry_dates[i], exit_dates[i]]``.
    Validation blocks partition sorted unique ``entry_dates`` into ``n_splits`` contiguous
    chronological chunks. For every validation block with span
    ``[val_start, val_end] = [min(entry[val]), max(exit[val])]``, non-validation rows are:
      - purged when ``exit >= val_start`` and ``entry <= val_end``;
      - embargoed when not purged and ``exit >= embargo_start`` and ``entry <= embargo_end``;
      - included in training otherwise.
    """
    _validate_int_param(n_splits, name="n_splits", minimum=2)
    _validate_int_param(embargo_sessions, name="embargo_sessions", minimum=0)

    n_rows = len(entry_dates)
    if n_rows != len(exit_dates):
        raise ValueError(
            f"entry_dates and exit_dates must have equal length, got {n_rows} and {len(exit_dates)}"
        )
    if n_rows == 0:
        raise ValueError("entry_dates and exit_dates must be non-empty")

    entry_ordinals, entry_ord_map = _validate_and_map_dates(entry_dates, field_name="entry_dates")
    exit_ordinals, exit_ord_map = _validate_and_map_dates(exit_dates, field_name="exit_dates")

    invalid_span = np.flatnonzero(entry_ordinals > exit_ordinals)
    if invalid_span.size > 0:
        bad_idx = int(invalid_span[0])
        raise ValueError(
            f"entry_dates[{bad_idx}] ({entry_dates[bad_idx]}) must be <= "
            f"exit_dates[{bad_idx}] ({exit_dates[bad_idx]})"
        )

    unique_entry_dates = sorted(entry_ord_map.keys())
    if len(unique_entry_dates) < n_splits:
        raise ValueError(
            f"Need at least n_splits={n_splits} unique entry_dates, got {len(unique_entry_dates)}"
        )

    all_ord_map: dict[str, int] = {**entry_ord_map, **exit_ord_map}
    if sessions_calendar is not None:
        if len(sessions_calendar) == 0:
            raise ValueError("sessions_calendar must be non-empty when provided")
        _, cal_ord_map = _validate_and_map_dates(sessions_calendar, field_name="sessions_calendar")
        calendar = tuple(sorted(cal_ord_map.keys()))
        all_ord_map.update(cal_ord_map)
        min_entry_date = unique_entry_dates[0]
        max_exit_date = max(exit_ord_map.keys())
        if min_entry_date < calendar[0] or max_exit_date > calendar[-1]:
            raise ValueError(
                f"sessions_calendar [{calendar[0]}, {calendar[-1]}] does not cover "
                f"observation span [{min_entry_date}, {max_exit_date}]"
            )
    else:
        calendar = tuple(sorted(all_ord_map.keys()))

    # Partition sorted unique entry dates into n_splits contiguous chronological blocks.
    base_size, remainder = divmod(len(unique_entry_dates), n_splits)
    blocks: list[list[str]] = []
    cursor = 0
    for split_idx in range(n_splits):
        block_len = base_size + (1 if split_idx < remainder else 0)
        blocks.append(unique_entry_dates[cursor : cursor + block_len])
        cursor += block_len

    # Reverse map from ordinal to ISO string for O(1) lookup.
    ordinal_to_date: dict[int, str] = {ord_val: iso for iso, ord_val in all_ord_map.items()}

    folds: list[TimeBlockFold] = []
    for fold_idx, block_dates in enumerate(blocks):
        block_start_ord = all_ord_map[block_dates[0]]
        block_end_ord = all_ord_map[block_dates[-1]]
        val_mask = (entry_ordinals >= block_start_ord) & (entry_ordinals <= block_end_ord)
        val_indices = np.flatnonzero(val_mask).astype(np.int64, copy=False)

        val_start_ord = int(entry_ordinals[val_indices].min())
        val_end_ord = int(exit_ordinals[val_indices].max())
        val_start_date = ordinal_to_date[val_start_ord]
        val_end_date = ordinal_to_date[val_end_ord]

        embargo_start_date, embargo_end_date = _resolve_embargo_bounds(
            val_start_date,
            val_end_date,
            calendar=calendar,
            embargo_sessions=embargo_sessions,
        )
        embargo_start_ord = all_ord_map[embargo_start_date]
        embargo_end_ord = all_ord_map[embargo_end_date]

        non_val_mask = ~val_mask
        purged_mask = non_val_mask & (exit_ordinals >= val_start_ord) & (entry_ordinals <= val_end_ord)
        embargoed_mask = (
            non_val_mask
            & (~purged_mask)
            & (exit_ordinals >= embargo_start_ord)
            & (entry_ordinals <= embargo_end_ord)
        )
        train_mask = non_val_mask & (~purged_mask) & (~embargoed_mask)
        train_indices = np.flatnonzero(train_mask).astype(np.int64, copy=False)

        # Explicit zero-overlap guarantee between training rows and [embargo_start, embargo_end] / [val_start, val_end].
        if train_indices.size > 0:
            train_strictly_outside = (exit_ordinals[train_indices] < embargo_start_ord) | (
                entry_ordinals[train_indices] > embargo_end_ord
            )
            if not bool(np.all(train_strictly_outside)):
                raise RuntimeError(
                    f"Fold {fold_idx} violated zero-overlap invariant between train intervals and embargo span"
                )
            train_outside_val = (exit_ordinals[train_indices] < val_start_ord) | (
                entry_ordinals[train_indices] > val_end_ord
            )
            if not bool(np.all(train_outside_val)):
                raise RuntimeError(
                    f"Fold {fold_idx} violated zero-overlap invariant between train intervals and validation span"
                )

        purged_count = int(purged_mask.sum())
        embargoed_count = int(embargoed_mask.sum())
        if int(train_indices.size) + int(val_indices.size) + purged_count + embargoed_count != n_rows:
            raise RuntimeError(f"Fold {fold_idx} row accounting mismatch")

        folds.append(
            TimeBlockFold(
                fold_index=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                val_start_date=val_start_date,
                val_end_date=val_end_date,
                embargo_start_date=embargo_start_date,
                embargo_end_date=embargo_end_date,
                purged_count=purged_count,
                embargoed_count=embargoed_count,
                embargo_sessions=embargo_sessions,
            )
        )

    return tuple(folds)


@dataclass(frozen=True, slots=True)
class IssuerGroupFold:
    """One unseen-issuer GroupKFold split where no issuer appears in both train and val."""

    fold_index: int
    train_indices: IntArray
    val_indices: IntArray
    train_issuer_count: int
    val_issuer_count: int


def generate_issuer_group_splits(
    issuer_ids: Sequence[str],
    *,
    n_splits: int = 5,
) -> tuple[IssuerGroupFold, ...]:
    """Generate deterministic, row-balanced GroupKFold splits partitioned by issuer_id."""
    _validate_int_param(n_splits, name="n_splits", minimum=2)
    if len(issuer_ids) == 0:
        raise ValueError("issuer_ids must be non-empty")

    validated = _validate_non_blank_strings(issuer_ids, field_name="issuer_ids")
    counts = Counter(validated)
    if len(counts) < n_splits:
        raise ValueError(
            f"Need at least n_splits={n_splits} unique issuer_ids, got {len(counts)}"
        )

    # Sort unique issuers by (-count, issuer_id) and greedily assign to the lightest fold.
    sorted_issuers = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    fold_row_totals = [0] * n_splits
    issuer_to_fold: dict[str, int] = {}
    fold_issuer_counts = [0] * n_splits
    for issuer, row_count in sorted_issuers:
        target_fold = min(range(n_splits), key=lambda f_idx: (fold_row_totals[f_idx], f_idx))
        issuer_to_fold[issuer] = target_fold
        fold_row_totals[target_fold] += row_count
        fold_issuer_counts[target_fold] += 1

    row_folds = np.fromiter(
        (issuer_to_fold[issuer] for issuer in validated),
        dtype=np.int64,
        count=len(validated),
    )
    total_issuers = len(counts)
    folds: list[IssuerGroupFold] = []
    seen_val_indices: list[IntArray] = []

    for fold_idx in range(n_splits):
        val_mask = row_folds == fold_idx
        val_indices = np.flatnonzero(val_mask).astype(np.int64, copy=False)
        train_indices = np.flatnonzero(~val_mask).astype(np.int64, copy=False)
        seen_val_indices.append(val_indices)

        # Explicit zero-shared-issuer guarantee.
        val_issuers = {validated[int(i)] for i in val_indices}
        train_issuers = {validated[int(i)] for i in train_indices}
        if not val_issuers.isdisjoint(train_issuers):
            raise RuntimeError(f"IssuerGroupFold {fold_idx} has overlapping issuers between train and val")

        folds.append(
            IssuerGroupFold(
                fold_index=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                train_issuer_count=total_issuers - fold_issuer_counts[fold_idx],
                val_issuer_count=fold_issuer_counts[fold_idx],
            )
        )

    # Exact partition of all row indices across validation folds.
    concatenated = np.sort(np.concatenate(seen_val_indices))
    if not np.array_equal(concatenated, np.arange(len(validated), dtype=np.int64)):
        raise RuntimeError("IssuerGroupFold validation indices do not form an exact partition of all rows")

    return tuple(folds)


def build_pooled_cohort_features(
    feature_matrix: FloatArray,
    feature_names: Sequence[str],
    *,
    log_market_cap: FloatArray,
    cohort_ids: Sequence[str],
    cohort_vocabulary: tuple[str, ...] = DEFAULT_COHORT_VOCABULARY,
) -> tuple[FloatArray, tuple[str, ...], str]:
    """Append ``log_market_cap`` (NaN-preserving) and binary ``cohort_is_<name>`` columns.

    Returns ``(augmented_matrix, ordered_feature_names, contract_sha256)``.
    """
    base = np.asarray(feature_matrix, dtype=np.float64)
    if base.ndim != 2:
        raise ValueError(f"feature_matrix must be 2D, got shape {base.shape}")
    n_rows, n_cols = base.shape

    validated_names = _validate_non_blank_strings(feature_names, field_name="feature_names")
    if len(validated_names) != n_cols:
        raise ValueError(
            f"feature_names length ({len(validated_names)}) must match feature_matrix columns ({n_cols})"
        )
    if len(set(validated_names)) != len(validated_names):
        raise ValueError("feature_names must not contain duplicate names")

    if len(cohort_vocabulary) == 0:
        raise ValueError("cohort_vocabulary must be non-empty")
    validated_vocab = _validate_non_blank_strings(cohort_vocabulary, field_name="cohort_vocabulary")
    if len(set(validated_vocab)) != len(validated_vocab):
        raise ValueError("cohort_vocabulary must not contain duplicate cohort names")
    vocab_set = set(validated_vocab)

    lmc = np.asarray(log_market_cap, dtype=np.float64)
    if lmc.ndim != 1 or lmc.shape[0] != n_rows:
        raise ValueError(
            f"log_market_cap must be 1D with length {n_rows}, got shape {lmc.shape}"
        )
    if bool(np.isinf(lmc).any()):
        raise ValueError("log_market_cap must not contain +/-inf; use NaN for unavailable values")

    if len(cohort_ids) != n_rows:
        raise ValueError(f"cohort_ids length ({len(cohort_ids)}) must match feature_matrix rows ({n_rows})")
    validated_cohorts = _validate_non_blank_strings(cohort_ids, field_name="cohort_ids")
    unknown_cohorts = sorted({c for c in validated_cohorts if c not in vocab_set})
    if unknown_cohorts:
        raise ValueError(
            f"cohort_ids contains values outside cohort_vocabulary {validated_vocab!r}: {unknown_cohorts!r}"
        )

    appended_names = ("log_market_cap", *(f"cohort_is_{name}" for name in validated_vocab))
    collisions = sorted(set(validated_names) & set(appended_names))
    if collisions:
        raise ValueError(f"feature_names collides with pooled cohort columns: {collisions!r}")

    indicators = np.zeros((n_rows, len(validated_vocab)), dtype=np.float64)
    cohort_to_col = {name: col_idx for col_idx, name in enumerate(validated_vocab)}
    for row_idx, cohort_name in enumerate(validated_cohorts):
        indicators[row_idx, cohort_to_col[cohort_name]] = 1.0

    augmented = np.concatenate([base, lmc.reshape(n_rows, 1), indicators], axis=1)
    ordered_feature_names = (*validated_names, *appended_names)
    contract_payload = json.dumps(
        {
            "ordered_feature_names": list(ordered_feature_names),
            "cohort_vocabulary": list(validated_vocab),
        },
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    contract_sha256 = hashlib.sha256(contract_payload).hexdigest()
    return augmented, ordered_feature_names, contract_sha256


def _average_ranks(values: FloatArray) -> FloatArray:
    """Compute 1-based average ranks (ties receive their mean rank) for a finite 1D array."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_1d(x: FloatArray, y: FloatArray) -> float:
    """Exact Spearman rank correlation for two equal-length finite 1D arrays (NaN if degenerate)."""
    if x.size < 2:
        return float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    dx = rx - float(rx.mean())
    dy = ry - float(ry.mean())
    denom = float(np.sqrt(float(dx @ dx) * float(dy @ dy)))
    if denom <= 0.0 or not np.isfinite(denom):
        return float("nan")
    return float((dx @ dy) / denom)


def _select_top_indices(
    row_indices: IntArray,
    scores: FloatArray,
    issuer_ids: tuple[str, ...],
    *,
    top_k: int | None,
    top_fraction: float,
) -> IntArray:
    """Select top-ranked rows deterministically (higher score first, tie-break by issuer_id ascending)."""
    n = int(row_indices.size)
    k = min(n, top_k) if top_k is not None else max(1, int(math.floor(n * top_fraction)))
    ordered = sorted(
        (int(idx) for idx in row_indices),
        key=lambda idx: (-float(scores[idx]), issuer_ids[idx], idx),
    )
    return np.asarray(ordered[:k], dtype=np.int64)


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


def _nw_summary(series: Sequence[float] | FloatArray, lag: int) -> NeweyWestSummary:
    raw = newey_west(series, lag)
    mean_val = raw["mean"]
    se_val = raw["standard_error"]
    t_val = raw["t"]
    count_val = raw["count"]
    return NeweyWestSummary(
        mean=None if mean_val is None else float(mean_val),
        standard_error=None if se_val is None else float(se_val),
        t_stat=None if t_val is None else float(t_val),
        count=int(count_val) if count_val is not None else 0,
        lag=lag,
    )


def _finite_mean(values: FloatArray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size > 0 else None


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "scored_dates": self.scored_dates,
            "total_rows": self.total_rows,
            "scored_rows": self.scored_rows,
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


@dataclass(frozen=True, slots=True)
class _DailySeriesBundle:
    dates: tuple[str, ...]
    scored_rows: int
    rank_ic: FloatArray
    top_basket: FloatArray
    peers: FloatArray
    rank_lift: FloatArray
    matched_spy: FloatArray
    excess_vs_spy: FloatArray
    eq24_top_basket: FloatArray | None
    eq24_ic: FloatArray | None
    top_minus_eq24: FloatArray | None
    ic_minus_eq24: FloatArray | None


def _compute_daily_series(
    subset_indices: IntArray,
    *,
    decision_dates: tuple[str, ...],
    issuer_ids: tuple[str, ...],
    predictions: FloatArray,
    forward_returns: FloatArray,
    spy_returns: FloatArray,
    equal_rank_24_scores: FloatArray | None,
    top_k: int | None,
    top_fraction: float,
    min_stocks_per_date: int,
) -> _DailySeriesBundle:
    """Compute chronologically ordered daily cross-sectional series for a row subset."""
    by_date: dict[str, list[int]] = {}
    for raw_idx in subset_indices:
        idx = int(raw_idx)
        if (
            np.isfinite(predictions[idx])
            and np.isfinite(forward_returns[idx])
            and np.isfinite(spy_returns[idx])
        ):
            by_date.setdefault(decision_dates[idx], []).append(idx)

    scored_dates_list: list[str] = []
    rank_ic_list: list[float] = []
    top_basket_list: list[float] = []
    peers_list: list[float] = []
    rank_lift_list: list[float] = []
    matched_spy_list: list[float] = []
    excess_vs_spy_list: list[float] = []
    eq24_top_list: list[float] = []
    eq24_ic_list: list[float] = []
    top_minus_eq24_list: list[float] = []
    ic_minus_eq24_list: list[float] = []
    scored_rows = 0

    for decision_date in sorted(by_date.keys()):
        day_indices = np.asarray(by_date[decision_date], dtype=np.int64)
        if day_indices.size < min_stocks_per_date:
            continue

        scored_dates_list.append(decision_date)
        scored_rows += int(day_indices.size)

        day_preds = predictions[day_indices]
        day_fwd = forward_returns[day_indices]

        ic_val = _spearman_1d(day_preds, day_fwd)
        top_idx = _select_top_indices(
            day_indices,
            predictions,
            issuer_ids,
            top_k=top_k,
            top_fraction=top_fraction,
        )
        top_ret = float(forward_returns[top_idx].mean())
        peers_ret = float(day_fwd.mean())
        lift = top_ret - peers_ret
        # Matched SPY return over the exact selected basket (identical to day SPY when constant per date).
        spy_ret = float(spy_returns[top_idx].mean())
        excess_spy = top_ret - spy_ret

        rank_ic_list.append(ic_val)
        top_basket_list.append(top_ret)
        peers_list.append(peers_ret)
        rank_lift_list.append(lift)
        matched_spy_list.append(spy_ret)
        excess_vs_spy_list.append(excess_spy)

        if equal_rank_24_scores is not None:
            eq24_vals = equal_rank_24_scores[day_indices]
            finite_eq24_mask = np.isfinite(eq24_vals)
            eq24_indices = day_indices[finite_eq24_mask]
            if eq24_indices.size >= min_stocks_per_date:
                eq24_top_idx = _select_top_indices(
                    eq24_indices,
                    equal_rank_24_scores,
                    issuer_ids,
                    top_k=top_k,
                    top_fraction=top_fraction,
                )
                eq24_top_ret = float(forward_returns[eq24_top_idx].mean())
                eq24_ic_val = _spearman_1d(
                    equal_rank_24_scores[eq24_indices],
                    forward_returns[eq24_indices],
                )
                eq24_top_list.append(eq24_top_ret)
                eq24_ic_list.append(eq24_ic_val)
                top_minus_eq24_list.append(top_ret - eq24_top_ret)
                ic_minus_eq24_list.append(
                    ic_val - eq24_ic_val
                    if np.isfinite(ic_val) and np.isfinite(eq24_ic_val)
                    else float("nan")
                )
            else:
                eq24_top_list.append(float("nan"))
                eq24_ic_list.append(float("nan"))
                top_minus_eq24_list.append(float("nan"))
                ic_minus_eq24_list.append(float("nan"))

    has_eq24 = equal_rank_24_scores is not None
    return _DailySeriesBundle(
        dates=tuple(scored_dates_list),
        scored_rows=scored_rows,
        rank_ic=np.asarray(rank_ic_list, dtype=np.float64),
        top_basket=np.asarray(top_basket_list, dtype=np.float64),
        peers=np.asarray(peers_list, dtype=np.float64),
        rank_lift=np.asarray(rank_lift_list, dtype=np.float64),
        matched_spy=np.asarray(matched_spy_list, dtype=np.float64),
        excess_vs_spy=np.asarray(excess_vs_spy_list, dtype=np.float64),
        eq24_top_basket=np.asarray(eq24_top_list, dtype=np.float64) if has_eq24 else None,
        eq24_ic=np.asarray(eq24_ic_list, dtype=np.float64) if has_eq24 else None,
        top_minus_eq24=np.asarray(top_minus_eq24_list, dtype=np.float64) if has_eq24 else None,
        ic_minus_eq24=np.asarray(ic_minus_eq24_list, dtype=np.float64) if has_eq24 else None,
    )


def _evaluate_slice(
    cohort_id: str,
    subset_indices: IntArray,
    *,
    decision_dates: tuple[str, ...],
    issuer_ids: tuple[str, ...],
    predictions: FloatArray,
    forward_returns: FloatArray,
    spy_returns: FloatArray,
    equal_rank_24_scores: FloatArray | None,
    fold_labels_arr: IntArray | None,
    top_k: int | None,
    top_fraction: float,
    min_stocks_per_date: int,
    newey_west_lag: int,
) -> CohortEvaluationSlice:
    bundle = _compute_daily_series(
        subset_indices,
        decision_dates=decision_dates,
        issuer_ids=issuer_ids,
        predictions=predictions,
        forward_returns=forward_returns,
        spy_returns=spy_returns,
        equal_rank_24_scores=equal_rank_24_scores,
        top_k=top_k,
        top_fraction=top_fraction,
        min_stocks_per_date=min_stocks_per_date,
    )

    # Calendar-year breakdown on the scored dates.
    years = tuple(d[:4] for d in bundle.dates)
    unique_years = sorted(set(years))
    by_year: dict[str, dict[str, float | int | None]] = {}
    positive_years = 0
    for year in unique_years:
        mask = np.asarray([y == year for y in years], dtype=np.bool_)
        year_lift_mean = _finite_mean(bundle.rank_lift[mask])
        if year_lift_mean is not None and year_lift_mean > 0.0:
            positive_years += 1
        by_year[year] = {
            "scored_dates": int(mask.sum()),
            "rank_ic_mean": _finite_mean(bundle.rank_ic[mask]),
            "top_basket_mean": _finite_mean(bundle.top_basket[mask]),
            "equal_weight_peers_mean": _finite_mean(bundle.peers[mask]),
            "rank_lift_mean": year_lift_mean,
            "matched_spy_mean": _finite_mean(bundle.matched_spy[mask]),
            "excess_vs_spy_mean": _finite_mean(bundle.excess_vs_spy[mask]),
            "top_basket_minus_eq24_mean": (
                None if bundle.top_minus_eq24 is None else _finite_mean(bundle.top_minus_eq24[mask])
            ),
            "ic_minus_eq24_mean": (
                None if bundle.ic_minus_eq24 is None else _finite_mean(bundle.ic_minus_eq24[mask])
            ),
        }

    years_scored = len(unique_years)
    positive_year_share: float | None = (
        positive_years / years_scored if years_scored > 0 else None
    )

    # Optional per-fold breakdown (supports both time-block folds and unseen-issuer folds).
    by_fold: dict[int, dict[str, float | int | None]] | None = None
    if fold_labels_arr is not None:
        by_fold = {}
        subset_folds = fold_labels_arr[subset_indices]
        for fold_id in sorted({int(f) for f in subset_folds}):
            fold_subset = subset_indices[subset_folds == fold_id]
            fold_bundle = _compute_daily_series(
                fold_subset,
                decision_dates=decision_dates,
                issuer_ids=issuer_ids,
                predictions=predictions,
                forward_returns=forward_returns,
                spy_returns=spy_returns,
                equal_rank_24_scores=equal_rank_24_scores,
                top_k=top_k,
                top_fraction=top_fraction,
                min_stocks_per_date=min_stocks_per_date,
            )
            fold_ic_nw = _nw_summary(fold_bundle.rank_ic, newey_west_lag)
            fold_lift_nw = _nw_summary(fold_bundle.rank_lift, newey_west_lag)
            fold_spy_nw = _nw_summary(fold_bundle.excess_vs_spy, newey_west_lag)
            by_fold[fold_id] = {
                "scored_dates": len(fold_bundle.dates),
                "scored_rows": fold_bundle.scored_rows,
                "rank_ic_mean": fold_ic_nw.mean,
                "rank_ic_nw_t": fold_ic_nw.t_stat,
                "top_basket_mean": _finite_mean(fold_bundle.top_basket),
                "equal_weight_peers_mean": _finite_mean(fold_bundle.peers),
                "rank_lift_mean": fold_lift_nw.mean,
                "rank_lift_nw_t": fold_lift_nw.t_stat,
                "matched_spy_mean": _finite_mean(fold_bundle.matched_spy),
                "excess_vs_spy_mean": fold_spy_nw.mean,
                "excess_vs_spy_nw_t": fold_spy_nw.t_stat,
                "top_basket_minus_eq24_mean": (
                    None
                    if fold_bundle.top_minus_eq24 is None
                    else _finite_mean(fold_bundle.top_minus_eq24)
                ),
                "ic_minus_eq24_mean": (
                    None
                    if fold_bundle.ic_minus_eq24 is None
                    else _finite_mean(fold_bundle.ic_minus_eq24)
                ),
            }

    return CohortEvaluationSlice(
        cohort_id=cohort_id,
        scored_dates=len(bundle.dates),
        total_rows=int(subset_indices.size),
        scored_rows=bundle.scored_rows,
        rank_ic=_nw_summary(bundle.rank_ic, newey_west_lag),
        top_basket_return=_nw_summary(bundle.top_basket, newey_west_lag),
        equal_weight_peers_return=_nw_summary(bundle.peers, newey_west_lag),
        rank_lift=_nw_summary(bundle.rank_lift, newey_west_lag),
        positive_year_share=positive_year_share,
        years_scored=years_scored,
        positive_years=positive_years,
        matched_spy_return=_nw_summary(bundle.matched_spy, newey_west_lag),
        excess_vs_spy=_nw_summary(bundle.excess_vs_spy, newey_west_lag),
        equal_rank_24_top_basket_return=(
            None
            if bundle.eq24_top_basket is None
            else _nw_summary(bundle.eq24_top_basket, newey_west_lag)
        ),
        equal_rank_24_rank_ic=(
            None if bundle.eq24_ic is None else _nw_summary(bundle.eq24_ic, newey_west_lag)
        ),
        top_basket_minus_eq24=(
            None
            if bundle.top_minus_eq24 is None
            else _nw_summary(bundle.top_minus_eq24, newey_west_lag)
        ),
        ic_minus_eq24=(
            None
            if bundle.ic_minus_eq24 is None
            else _nw_summary(bundle.ic_minus_eq24, newey_west_lag)
        ),
        by_year=by_year,
        by_fold=by_fold,
    )


def evaluate_cv_predictions(
    decision_dates: Sequence[str],
    cohort_ids: Sequence[str],
    issuer_ids: Sequence[str],
    predictions: Sequence[float] | FloatArray,
    forward_returns: Sequence[float] | FloatArray,
    spy_returns: Sequence[float] | FloatArray,
    *,
    equal_rank_24_scores: Sequence[float] | FloatArray | None = None,
    top_k: int | None = None,
    top_fraction: float = 0.10,
    min_stocks_per_date: int = 5,
    newey_west_lag: int = 10,
    fold_labels: Sequence[int] | None = None,
) -> CVEvaluationReport:
    """Evaluate out-of-sample CV predictions overall ('all') and per cohort across 4 baselines.

    Baselines evaluated on identical scored dates:
      1. Top basket mean forward return (top_k if set else max(1, floor(n * top_fraction)),
         deterministic tie-breaking by issuer_id ascending).
      2. Equal-weight peers mean forward return -> rank_lift = top_basket - peers.
      3. Matched SPY return -> excess_vs_spy = top_basket - spy.
      4. equal_rank_24 baseline (when provided) -> top_basket_minus_eq24 and ic_minus_eq24.
    """
    n_rows = len(decision_dates)
    if n_rows == 0:
        raise ValueError("decision_dates must be non-empty")

    _validate_and_map_dates(decision_dates, field_name="decision_dates")
    validated_dates = tuple(decision_dates)
    validated_cohorts = _validate_non_blank_strings(cohort_ids, field_name="cohort_ids")
    validated_issuers = _validate_non_blank_strings(issuer_ids, field_name="issuer_ids")

    if _RESERVED_COHORT_ID in validated_cohorts:
        raise ValueError(
            f"cohort_ids must not contain reserved aggregate label {_RESERVED_COHORT_ID!r}"
        )

    pred_arr = np.asarray(predictions, dtype=np.float64)
    fwd_arr = np.asarray(forward_returns, dtype=np.float64)
    spy_arr = np.asarray(spy_returns, dtype=np.float64)

    if len(validated_cohorts) != n_rows or len(validated_issuers) != n_rows:
        raise ValueError(
            f"decision_dates ({n_rows}), cohort_ids ({len(validated_cohorts)}), and "
            f"issuer_ids ({len(validated_issuers)}) must have equal length"
        )
    for arr_name, arr in (
        ("predictions", pred_arr),
        ("forward_returns", fwd_arr),
        ("spy_returns", spy_arr),
    ):
        if arr.ndim != 1 or arr.shape[0] != n_rows:
            raise ValueError(f"{arr_name} must be 1D with length {n_rows}, got shape {arr.shape}")

    eq24_arr: FloatArray | None = None
    if equal_rank_24_scores is not None:
        eq24_arr = np.asarray(equal_rank_24_scores, dtype=np.float64)
        if eq24_arr.ndim != 1 or eq24_arr.shape[0] != n_rows:
            raise ValueError(
                f"equal_rank_24_scores must be 1D with length {n_rows}, got shape {eq24_arr.shape}"
            )

    fold_arr: IntArray | None = None
    if fold_labels is not None:
        if len(fold_labels) != n_rows:
            raise ValueError(
                f"fold_labels length ({len(fold_labels)}) must match decision_dates ({n_rows})"
            )
        for idx, label in enumerate(fold_labels):
            if isinstance(label, bool) or not isinstance(label, (int, np.integer)):
                raise ValueError(f"fold_labels[{idx}] must be an integer, got {label!r}")
        fold_arr = np.asarray(fold_labels, dtype=np.int64)

    if top_k is not None:
        _validate_int_param(top_k, name="top_k", minimum=1)
    if (
        isinstance(top_fraction, bool)
        or not isinstance(top_fraction, (int, float))
        or not np.isfinite(top_fraction)
        or not (0.0 < float(top_fraction) <= 1.0)
    ):
        raise ValueError(f"top_fraction must be finite in (0, 1], got {top_fraction!r}")
    _validate_int_param(min_stocks_per_date, name="min_stocks_per_date", minimum=2)
    _validate_int_param(newey_west_lag, name="newey_west_lag", minimum=0)

    all_indices = np.arange(n_rows, dtype=np.int64)
    overall = _evaluate_slice(
        _RESERVED_COHORT_ID,
        all_indices,
        decision_dates=validated_dates,
        issuer_ids=validated_issuers,
        predictions=pred_arr,
        forward_returns=fwd_arr,
        spy_returns=spy_arr,
        equal_rank_24_scores=eq24_arr,
        fold_labels_arr=fold_arr,
        top_k=top_k,
        top_fraction=float(top_fraction),
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
    )

    cohort_indices: dict[str, list[int]] = {}
    for row_idx, cohort_name in enumerate(validated_cohorts):
        cohort_indices.setdefault(cohort_name, []).append(row_idx)

    cohort_slices: dict[str, CohortEvaluationSlice] = {}
    for cohort_name in sorted(cohort_indices.keys()):
        cohort_slices[cohort_name] = _evaluate_slice(
            cohort_name,
            np.asarray(cohort_indices[cohort_name], dtype=np.int64),
            decision_dates=validated_dates,
            issuer_ids=validated_issuers,
            predictions=pred_arr,
            forward_returns=fwd_arr,
            spy_returns=spy_arr,
            equal_rank_24_scores=eq24_arr,
            fold_labels_arr=fold_arr,
            top_k=top_k,
            top_fraction=float(top_fraction),
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
        )

    return CVEvaluationReport(
        overall=overall,
        cohorts=cohort_slices,
        top_k=top_k,
        top_fraction=float(top_fraction),
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
        has_equal_rank_24=eq24_arr is not None,
        has_fold_labels=fold_arr is not None,
    )


def check_cv_acceptance_gates(
    slice_report: CohortEvaluationSlice,
    *,
    min_rank_lift_nw_t: float = 2.0,
    min_positive_year_share: float = 0.65,
) -> dict[str, Any]:
    """Check concrete out-of-sample CV acceptance gates and return plain-English explanations."""
    if not np.isfinite(min_rank_lift_nw_t):
        raise ValueError(f"min_rank_lift_nw_t must be finite, got {min_rank_lift_nw_t!r}")
    if not np.isfinite(min_positive_year_share) or not (0.0 <= min_positive_year_share <= 1.0):
        raise ValueError(
            f"min_positive_year_share must be in [0, 1], got {min_positive_year_share!r}"
        )

    failures: list[str] = []

    has_scored_dates = slice_report.scored_dates >= 2
    if not has_scored_dates:
        failures.append(
            f"Cohort '{slice_report.cohort_id}' has only {slice_report.scored_dates} scored "
            f"decision date(s) out of {slice_report.total_rows} rows; at least 2 scored dates "
            f"are required to estimate a Newey-West standard error and t-statistic."
        )

    lift_t = slice_report.rank_lift.t_stat
    lift_mean = slice_report.rank_lift.mean
    rank_lift_passed = lift_t is not None and lift_t >= min_rank_lift_nw_t
    if not rank_lift_passed:
        if lift_t is None:
            failures.append(
                f"Cohort '{slice_report.cohort_id}' could not compute a Newey-West t-statistic "
                f"for top-basket minus equal-weight peers return across "
                f"{slice_report.rank_lift.count} scored date(s) "
                f"(mean={lift_mean}, standard_error={slice_report.rank_lift.standard_error}), "
                f"so it does not meet the required >= {min_rank_lift_nw_t:.2f} threshold."
            )
        else:
            mean_desc = "None" if lift_mean is None else f"{lift_mean:.6f}"
            failures.append(
                f"Cohort '{slice_report.cohort_id}' top-basket minus equal-weight peers return "
                f"achieved a Newey-West t-statistic of {lift_t:.3f} "
                f"(mean={mean_desc} per period across {slice_report.rank_lift.count} scored dates, "
                f"lag={slice_report.rank_lift.lag}), which is below the required minimum of "
                f"{min_rank_lift_nw_t:.2f}."
            )

    pos_share = slice_report.positive_year_share
    positive_year_passed = pos_share is not None and pos_share >= min_positive_year_share
    if not positive_year_passed:
        if pos_share is None:
            failures.append(
                f"Cohort '{slice_report.cohort_id}' has 0 scored calendar years, so the share of "
                f"calendar years with positive top-basket minus equal-weight peers return cannot "
                f"meet the required minimum of {min_positive_year_share:.2%}."
            )
        else:
            failures.append(
                f"Cohort '{slice_report.cohort_id}' beat equal-weight peers in "
                f"{slice_report.positive_years} of {slice_report.years_scored} scored calendar "
                f"years ({pos_share:.2%}), which is below the required minimum of "
                f"{min_positive_year_share:.2%}."
            )

    passed = has_scored_dates and rank_lift_passed and positive_year_passed
    if passed:
        assert lift_t is not None and pos_share is not None
        summary = (
            f"Cohort '{slice_report.cohort_id}' passed all CV acceptance gates: "
            f"top-basket minus equal-weight peers Newey-West t={lift_t:.3f} "
            f"(>= {min_rank_lift_nw_t:.2f}) across {slice_report.scored_dates} scored dates, "
            f"with {slice_report.positive_years}/{slice_report.years_scored} "
            f"({pos_share:.2%} >= {min_positive_year_share:.2%}) calendar years positive."
        )
    else:
        summary = (
            f"Cohort '{slice_report.cohort_id}' failed {len(failures)} CV acceptance gate(s): "
            + " ".join(failures)
        )

    return {
        "cohort_id": slice_report.cohort_id,
        "passed": passed,
        "gates": {
            "has_scored_dates": {
                "passed": has_scored_dates,
                "observed": slice_report.scored_dates,
                "required": 2,
            },
            "rank_lift_nw_t": {
                "passed": rank_lift_passed,
                "observed": lift_t,
                "required": min_rank_lift_nw_t,
            },
            "positive_year_share": {
                "passed": positive_year_passed,
                "observed": pos_share,
                "required": min_positive_year_share,
            },
        },
        "failures": failures,
        "summary": summary,
    }
