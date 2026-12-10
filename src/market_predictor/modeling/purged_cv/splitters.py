"""Purged chronological time-block splits, unseen-issuer GroupKFold splits, and pooled cohort features."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence

import numpy as np

from market_predictor.modeling.purged_cv.contracts import (
    DEFAULT_COHORT_VOCABULARY,
    FloatArray,
    IntArray,
    IssuerGroupFold,
    TimeBlockFold,
    _validate_and_map_dates,
    _validate_int_param,
    _validate_non_blank_strings,
)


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
    """Generate purged and embargoed chronological time-block cross-validation splits."""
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

    base_size, remainder = divmod(len(unique_entry_dates), n_splits)
    blocks: list[list[str]] = []
    cursor = 0
    for split_idx in range(n_splits):
        block_len = base_size + (1 if split_idx < remainder else 0)
        blocks.append(unique_entry_dates[cursor : cursor + block_len])
        cursor += block_len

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
    """Append ``log_market_cap`` (NaN-preserving) and binary ``cohort_is_<name>`` columns."""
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


__all__ = [
    "build_pooled_cohort_features",
    "generate_issuer_group_splits",
    "generate_purged_time_block_splits",
]
