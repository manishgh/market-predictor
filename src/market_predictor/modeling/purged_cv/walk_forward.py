"""Strictly prior-only expanding walk-forward cross-validation splitter.

Complements symmetric Purged Time-Block K-Fold by training each validation block
exclusively on earlier observations whose outcomes have already matured prior to
the validation block's first decision cutoff (and strictly before any pre-block
embargo boundary), never using future blocks.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from market_predictor.modeling.purged_cv.contracts import (
    TimeBlockFold,
    _validate_and_map_dates,
    _validate_int_param,
)
from market_predictor.modeling.purged_cv.splitters import _resolve_embargo_bounds


def generate_expanding_walk_forward_splits(
    entry_dates: Sequence[str],
    exit_dates: Sequence[str],
    *,
    n_splits: int = 5,
    embargo_sessions: int = 0,
    sessions_calendar: Sequence[str] | None = None,
    decision_dates: Sequence[str] | None = None,
) -> tuple[TimeBlockFold, ...]:
    """Generate strictly prior-only expanding walk-forward folds with matured-outcome purging.

    Chronologically partitions unique ``entry_dates`` into ``n_splits`` contiguous blocks:
    block ``0`` serves purely as initial historical warm-up, and blocks ``1 .. n_splits - 1``
    form expanding validation folds where training rows must satisfy ``exit_date < embargo_start_date``
    (and ``exit_date <= first_val_decision_date`` when ``decision_dates`` is supplied).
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
    if decision_dates is not None and len(decision_dates) != n_rows:
        raise ValueError(
            f"decision_dates length ({len(decision_dates)}) must match entry_dates ({n_rows})"
        )

    entry_ordinals, entry_ord_map = _validate_and_map_dates(entry_dates, field_name="entry_dates")
    exit_ordinals, exit_ord_map = _validate_and_map_dates(exit_dates, field_name="exit_dates")
    decision_ordinals = (
        _validate_and_map_dates(decision_dates, field_name="decision_dates")[0]
        if decision_dates is not None
        else None
    )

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

    for fold_idx in range(1, n_splits):
        block_dates = blocks[fold_idx]
        block_start_ord = all_ord_map[block_dates[0]]
        block_end_ord = all_ord_map[block_dates[-1]]
        val_mask = (entry_ordinals >= block_start_ord) & (entry_ordinals <= block_end_ord)
        val_indices = np.flatnonzero(val_mask).astype(np.int64, copy=False)

        val_start_ord = int(entry_ordinals[val_indices].min())
        val_end_ord = int(exit_ordinals[val_indices].max())
        val_start_date = ordinal_to_date[val_start_ord]
        val_end_date = ordinal_to_date[val_end_ord]

        embargo_start_date, _ = _resolve_embargo_bounds(
            val_start_date,
            val_end_date,
            calendar=calendar,
            embargo_sessions=embargo_sessions,
        )
        embargo_start_ord = all_ord_map[embargo_start_date]

        prior_candidate_mask = (~val_mask) & (entry_ordinals < val_start_ord)
        matured_before_embargo = exit_ordinals < embargo_start_ord
        if decision_ordinals is not None:
            first_val_decision_ord = int(decision_ordinals[val_indices].min())
            matured_before_embargo = matured_before_embargo & (exit_ordinals <= first_val_decision_ord)

        train_mask = prior_candidate_mask & matured_before_embargo
        purged_mask = prior_candidate_mask & (exit_ordinals >= val_start_ord)
        embargoed_mask = prior_candidate_mask & (~train_mask) & (~purged_mask)
        train_indices = np.flatnonzero(train_mask).astype(np.int64, copy=False)

        if train_indices.size > 0:
            if not bool(np.all(exit_ordinals[train_indices] < embargo_start_ord)):
                raise RuntimeError(f"Walk-forward fold {fold_idx} violated prior-only embargo invariant")
            if not bool(np.all(entry_ordinals[train_indices] < val_start_ord)):
                raise RuntimeError(f"Walk-forward fold {fold_idx} leaked future entry rows")

        folds.append(
            TimeBlockFold(
                fold_index=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                val_start_date=val_start_date,
                val_end_date=val_end_date,
                embargo_start_date=embargo_start_date,
                embargo_end_date=val_end_date,
                purged_count=int(purged_mask.sum()),
                embargoed_count=int(embargoed_mask.sum()),
                embargo_sessions=embargo_sessions,
            )
        )

    return tuple(folds)


__all__ = ["generate_expanding_walk_forward_splits"]
