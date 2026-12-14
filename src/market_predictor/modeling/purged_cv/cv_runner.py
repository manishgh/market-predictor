"""Out-of-sample cross-validation slice and multi-cohort evaluation runner."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from market_predictor.modeling.purged_cv.contracts import (
    _RESERVED_COHORT_ID,
    CohortEvaluationSlice,
    CVEvaluationReport,
    FloatArray,
    IntArray,
    _validate_and_map_dates,
    _validate_int_param,
    _validate_non_blank_strings,
)
from market_predictor.modeling.purged_cv.rank_metrics import (
    _compute_daily_series,
    _finite_mean,
    _nw_summary,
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

    by_fold: dict[int, dict[str, float | int | None]] | None = None
    if fold_labels_arr is not None:
        by_fold = {}
        subset_folds = fold_labels_arr[subset_indices]
        for fold_id in sorted({int(f) for f in subset_folds if int(f) >= 0}):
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
                "selected_top_picks": fold_bundle.selected_top_picks,
                "unresolved_top_picks_count": fold_bundle.unresolved_top_picks_count,
                "unresolved_top_baskets_count": fold_bundle.unresolved_top_baskets_count,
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

    complete_dates = int(bundle.basket_complete.sum())
    complete_lift_mean = (
        _finite_mean(bundle.rank_lift[bundle.basket_complete]) if complete_dates > 0 else None
    )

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
        selected_top_picks=bundle.selected_top_picks,
        unresolved_top_picks_count=bundle.unresolved_top_picks_count,
        unresolved_top_baskets_count=bundle.unresolved_top_baskets_count,
        unresolved_top_picks=bundle.unresolved_top_picks,
        complete_basket_dates=complete_dates,
        complete_basket_rank_lift_mean=complete_lift_mean,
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
    """Evaluate out-of-sample CV predictions overall ('all') and per cohort across 4 baselines."""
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


__all__ = ["evaluate_cv_predictions"]
