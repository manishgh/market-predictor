"""Pre-registered cross-validation acceptance-gate checker with plain-English diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from market_predictor.modeling.purged_cv.contracts import CohortEvaluationSlice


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


__all__ = ["check_cv_acceptance_gates"]
