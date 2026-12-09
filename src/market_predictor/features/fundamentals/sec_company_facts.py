"""Point-in-time SEC company-facts quarterly extraction and per-session state evaluation.

Rule 2: facts filed after ``development_end`` are dropped on parse before any processing.
Rule 3: a value is usable at session ``t`` close only when its filing date precedes ``t``.
Rule 4: the earliest filing per period is retained; restatements never overwrite earlier reports.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import numpy.typing as npt

from market_predictor.features.fundamentals.sec_company_facts_schema import (
    COMPANY_FACTS_DIRECTORY,
    COMPANY_FACTS_FILE,
    COMPANY_FACTS_MANIFEST,
    COMPANY_FACTS_SOURCES,
    COMPONENTS,
    DILUTED_SHARES_TAG,
    DURATION_BANDS,
    EPOCH,
    FLOW_TAGS,
    FULL_YEAR_DAYS,
    HALF_YEAR_DAYS,
    INCOMPLETE_HISTORY,
    INSTANT_TAGS,
    ISSUER_SHARED_BY_SECURITIES,
    MISSING_REASONS,
    NEEDED_UNITS,
    NINE_MONTH_DAYS,
    NO_COMPANY_FACTS,
    NO_DAY,
    NO_UNADJUSTED_CLOSE,
    NO_USABLE_RELEASE,
    NONPOSITIVE_DENOMINATOR,
    NOT_YET_REPORTED,
    PRESENT,
    QUARTER_DAYS,
    REACTION_PRICES_MISSING,
    RELEASE_EXPIRED,
    SHARE_CHANGE_OVER_LIMIT,
    SHARE_COUNT_AMBIGUOUS,
    SHARE_COUNT_UNAVAILABLE,
    SHARE_PRIOR_FILING_DAYS,
    SHARE_TAGS,
    SHARES_OUTSTANDING_TAG,
    SPLIT_AFTER_SHARE_COUNT,
    SPLIT_CHECK_NOT_POSSIBLE,
    STALE,
    STALE_AFTER_DAYS,
    SURPRISE_MINIMUM_DIFFERENCES,
    SURPRISE_QUARTERS,
    SURPRISE_WINDOW_DAYS,
    TRAILING_YEAR_DAYS,
    TTM_COMPONENTS,
    YEAR_EARLIER_DAYS,
    ZERO_DISPERSION,
    DayArray,
    Fact,
    FloatArray,
    IssuerFacts,
    IssuerPeriods,
    IssuerSeries,
    Period,
    ReasonArray,
    ShareState,
    State,
    first_reported,
    gross_profit_quarters,
    instants,
    keep_filed_by,
    period_days,
    read_company_facts,
    single_quarters,
    within_band,
)


def _missing(reason: int, period_end: date | None = None) -> State:
    return State(math.nan, reason, period_end)


def trailing_year(quarters: Sequence[Period]) -> State:
    """Sum of the latest four contiguous usable quarters (ends 80-100d apart, 350-380d covered)."""
    if not quarters:
        return _missing(NOT_YET_REPORTED)
    latest = quarters[-1]
    last = list(quarters[-4:])
    if len(last) < 4:
        return _missing(INCOMPLETE_HISTORY, latest.end)
    gaps_ok = all(within_band((later.end - earlier.end).days, QUARTER_DAYS) for earlier, later in zip(last, last[1:], strict=False))
    first_start = last[0].start
    if not gaps_ok or first_start is None or not within_band((latest.end - first_start).days, TRAILING_YEAR_DAYS):
        return _missing(INCOMPLETE_HISTORY, latest.end)
    return State(float(sum(q.value for q in last)), PRESENT, latest.end, tuple(last))


def _year_earlier(periods: Sequence[Period], end: date) -> Period | None:
    matches = [p for p in periods if within_band((end - p.end).days, YEAR_EARLIER_DAYS)]
    return min(matches, key=lambda p: (abs((end - p.end).days - 365), -p.end.toordinal())) if matches else None


def standardized_change(quarters: Sequence[Period]) -> State:
    """``(X_q - X_{q-4})`` divided by sample std over the latest 8 quarters (>= 6 needed)."""
    if not quarters:
        return _missing(NOT_YET_REPORTED)
    latest = quarters[-1]
    window = [q for q in quarters[-SURPRISE_QUARTERS:] if (latest.end - q.end).days < SURPRISE_WINDOW_DAYS]
    differences: list[float] = []
    used: list[Period] = []
    current: float | None = None
    for quarter in window:
        prior = _year_earlier(quarters, quarter.end)
        if prior is None:
            continue
        difference = quarter.value - prior.value
        differences.append(difference)
        used.extend((quarter, prior))
        if quarter is latest:
            current = difference
    if current is None or len(differences) < SURPRISE_MINIMUM_DIFFERENCES:
        return _missing(INCOMPLETE_HISTORY, latest.end)
    spread = float(np.std(np.asarray(differences, dtype=np.float64), ddof=1))
    if not spread > 0:
        return _missing(ZERO_DISPERSION, latest.end)
    return State(current / spread, PRESENT, latest.end, tuple(used))


def latest_instant(values: Sequence[Period]) -> State:
    if not values:
        return _missing(NOT_YET_REPORTED)
    latest = values[-1]
    return State(latest.value, PRESENT, latest.end, (latest,))


def instant_growth(values: Sequence[Period]) -> State:
    """Latest instant / the instant 350-380 days earlier - 1."""
    if not values:
        return _missing(NOT_YET_REPORTED)
    latest = values[-1]
    prior = _year_earlier(values, latest.end)
    if prior is None:
        return _missing(INCOMPLETE_HISTORY, latest.end)
    if not prior.value > 0:
        return _missing(NONPOSITIVE_DENOMINATOR, latest.end)
    return State(latest.value / prior.value - 1.0, PRESENT, latest.end, (latest, prior))


def _share_prior(periods: Sequence[Period], current: Period) -> Period | None:
    low, high = SHARE_PRIOR_FILING_DAYS
    matches = [p for p in periods if not p.conflict and low <= (current.usable - p.usable).days <= high]
    return (
        min(matches, key=lambda p: (abs((current.usable - p.usable).days - 365), -p.end.toordinal()))
        if matches
        else None
    )


def share_state(outstanding: Sequence[Period], diluted: Sequence[Period]) -> ShareState:
    """Most recent usable dei share count (or diluted quarterly count while no dei count is usable)."""
    source, tag = (
        (outstanding, "EntityCommonStockSharesOutstanding")
        if outstanding
        else (diluted, "WeightedAverageNumberOfDilutedSharesOutstanding")
    )
    if not source:
        return ShareState(_missing(NOT_YET_REPORTED), _missing(NOT_YET_REPORTED), None)
    current = max(source, key=lambda p: (p.usable, p.end))
    if current.conflict:
        return ShareState(_missing(SHARE_COUNT_AMBIGUOUS, current.end), _missing(SHARE_COUNT_AMBIGUOUS, current.end), tag)
    if not current.value > 0:
        return ShareState(_missing(NONPOSITIVE_DENOMINATOR, current.end), _missing(NONPOSITIVE_DENOMINATOR, current.end), tag)
    count = State(current.value, PRESENT, current.end, (current,))
    prior = _share_prior(source, current)
    if prior is None:
        return ShareState(count, _missing(INCOMPLETE_HISTORY, current.end), tag)
    if not prior.value > 0:
        return ShareState(count, _missing(NONPOSITIVE_DENOMINATOR, current.end), tag)
    change = current.value / prior.value - 1.0
    if abs(change) > 0.5:
        return ShareState(count, _missing(SHARE_CHANGE_OVER_LIMIT, current.end), tag)
    return ShareState(count, State(change, PRESENT, current.end, (current, prior)), tag)


def issuer_periods(facts: IssuerFacts) -> IssuerPeriods:
    def facts_for(tags: Sequence[str]) -> list[Fact]:
        return [fact for tag in tags for fact in facts.get(tag, [])]

    conflicts: Counter[str] = Counter()
    durations: dict[str, dict[tuple[date | None, date], Period]] = {}
    for item, tags in FLOW_TAGS.items():
        durations[item] = first_reported(facts_for(tags), tags)
        conflicts[item] = sum(1 for p in durations[item].values() if p.conflict)
    quarters = {item: single_quarters(periods) for item, periods in durations.items()}
    quarters["gross_profit"] = gross_profit_quarters(
        quarters["gross_profit"], quarters["revenue"], quarters.pop("cost_of_revenue")
    )
    balance = {}
    for item, tags in INSTANT_TAGS.items():
        periods = first_reported(facts_for(tags), tags)
        conflicts[item] = sum(1 for p in periods.values() if p.conflict)
        balance[item] = instants(periods)
    outstanding_periods = first_reported(facts_for((SHARES_OUTSTANDING_TAG,)), (SHARES_OUTSTANDING_TAG,))
    outstanding = sorted((p for p in outstanding_periods.values() if p.start is None), key=lambda p: (p.usable, p.end))
    conflicts["shares_outstanding"] = sum(1 for p in outstanding if p.conflict)
    diluted_periods = first_reported(facts_for((DILUTED_SHARES_TAG,)), (DILUTED_SHARES_TAG,))
    diluted = sorted(
        (p for p in diluted_periods.values() if p.start is not None and not p.conflict and within_band(period_days(p), QUARTER_DAYS)),
        key=lambda p: (p.usable, p.end),
    )
    return IssuerPeriods(
        quarters=quarters, assets=balance["total_assets"], equity=balance["stockholders_equity"],
        outstanding=outstanding, diluted=diluted, conflicts=+conflicts,
    )


def _usable(periods: Sequence[Period], day: date) -> list[Period]:
    return [p for p in periods if p.usable <= day]


def _states_on(periods: IssuerPeriods, day: date) -> tuple[dict[str, State], ShareState]:
    states: dict[str, State] = {}
    for item in TTM_COMPONENTS:
        states[f"{item}_ttm"] = trailing_year(_usable(periods.quarters[item], day))
    assets = _usable(periods.assets, day)
    states["total_assets"] = latest_instant(assets)
    states["stockholders_equity"] = latest_instant(_usable(periods.equity, day))
    states["asset_growth"] = instant_growth(assets)
    states["net_income_change"] = standardized_change(_usable(periods.quarters["net_income"], day))
    states["revenue_change"] = standardized_change(_usable(periods.quarters["revenue"], day))
    shares = share_state(_usable(periods.outstanding, day), _usable(periods.diluted, day))
    states["shares"] = shares.count
    states["share_issuance"] = shares.issuance
    return states, shares


def _day_number(day: date | None) -> int:
    return NO_DAY if day is None else (day - EPOCH).days


def day_numbers(days: npt.NDArray[np.datetime64]) -> DayArray:
    return np.asarray(days, dtype="datetime64[D]").astype(np.int64)


def evaluate_issuer(facts: IssuerFacts, sessions: npt.NDArray[np.datetime64]) -> IssuerSeries:
    """Per-session component series; a period filed on calendar day ``d`` is used from the first session after ``d``."""
    periods = issuer_periods(facts)
    session_days = day_numbers(sessions)
    count = len(session_days)
    every = [
        *(p for qs in periods.quarters.values() for p in qs),
        *periods.assets, *periods.equity, *periods.outstanding, *periods.diluted,
    ]
    change_dates = sorted({p.usable for p in every})
    first_session = EPOCH + timedelta(days=int(session_days[0])) if count else date.max
    begin = max(0, bisect_left(change_dates, first_session) - 1)
    change_dates = change_dates[begin:]
    change_days = np.asarray([_day_number(d) for d in change_dates], dtype=np.int64)
    states = [_states_on(periods, day) for day in change_dates]
    index = np.searchsorted(change_days, session_days, side="left") - 1
    values: dict[str, FloatArray] = {}
    reasons: dict[str, ReasonArray] = {}
    tag_usage: Counter[str] = Counter()
    accessions: set[str] = set()
    used_keys: set[tuple[str, date, str]] = set()
    reached = {int(i) for i in np.unique(index) if i >= 0}
    for name in COMPONENTS:
        value_by_state = np.asarray([s[0][name].value for s in states] + [math.nan], dtype=np.float64)
        reason_by_state = np.asarray([s[0][name].reason for s in states] + [NOT_YET_REPORTED], dtype=np.int8)
        end_by_state = np.asarray([_day_number(s[0][name].period_end) for s in states] + [NO_DAY], dtype=np.int64)
        value = value_by_state[index]
        reason = reason_by_state[index].copy()
        period_end = end_by_state[index]
        stale = (period_end != NO_DAY) & (session_days - period_end > STALE_AFTER_DAYS)
        reason[stale] = STALE
        values[name] = np.where(reason == PRESENT, value, np.nan)
        reasons[name] = reason
        for position in reached:
            state = states[position][0][name]
            if state.reason != PRESENT:
                continue
            for period in state.used:
                key = (name, period.end, period.tag)
                if key not in used_keys:
                    used_keys.add(key)
                    tag_usage[f"{name}:{period.tag}"] += 1
                    accessions.update(period.accessions)
    share_as_of = np.asarray([_day_number(s[0]["shares"].period_end) for s in states] + [NO_DAY], dtype=np.int64)[index]
    tag_code = {None: 0, "EntityCommonStockSharesOutstanding": 1, "WeightedAverageNumberOfDilutedSharesOutstanding": 2}
    share_tag = np.asarray([tag_code[s[1].tag] for s in states] + [0], dtype=np.int8)[index]
    share_tag = np.where(reasons["shares"] == PRESENT, share_tag, 0).astype(np.int8)
    return IssuerSeries(
        values=values,
        reasons=reasons,
        share_as_of=np.where(reasons["shares"] == PRESENT, share_as_of, NO_DAY),
        share_tag=share_tag,
        tag_usage=tag_usage,
        accessions=accessions,
        conflicts=periods.conflicts,
    )


__all__ = [
    "COMPANY_FACTS_DIRECTORY", "COMPANY_FACTS_FILE", "COMPANY_FACTS_MANIFEST", "COMPANY_FACTS_SOURCES",
    "COMPONENTS", "DILUTED_SHARES_TAG", "DURATION_BANDS", "DayArray", "EPOCH", "FLOW_TAGS",
    "FULL_YEAR_DAYS", "Fact", "FloatArray", "HALF_YEAR_DAYS", "INCOMPLETE_HISTORY", "INSTANT_TAGS",
    "ISSUER_SHARED_BY_SECURITIES", "IssuerFacts", "IssuerPeriods", "IssuerSeries", "MISSING_REASONS",
    "NEEDED_UNITS", "NINE_MONTH_DAYS", "NONPOSITIVE_DENOMINATOR", "NOT_YET_REPORTED", "NO_COMPANY_FACTS",
    "NO_DAY", "NO_UNADJUSTED_CLOSE", "NO_USABLE_RELEASE", "PRESENT", "Period", "QUARTER_DAYS",
    "REACTION_PRICES_MISSING", "RELEASE_EXPIRED", "ReasonArray", "SHARES_OUTSTANDING_TAG",
    "SHARE_CHANGE_OVER_LIMIT", "SHARE_COUNT_AMBIGUOUS", "SHARE_COUNT_UNAVAILABLE", "SHARE_PRIOR_FILING_DAYS",
    "SHARE_TAGS", "SPLIT_AFTER_SHARE_COUNT", "SPLIT_CHECK_NOT_POSSIBLE", "STALE", "STALE_AFTER_DAYS",
    "SURPRISE_MINIMUM_DIFFERENCES", "SURPRISE_QUARTERS", "SURPRISE_WINDOW_DAYS", "ShareState", "State",
    "TRAILING_YEAR_DAYS", "TTM_COMPONENTS", "YEAR_EARLIER_DAYS", "ZERO_DISPERSION",
    "day_numbers", "evaluate_issuer", "first_reported", "gross_profit_quarters", "instant_growth",
    "instants", "issuer_periods", "keep_filed_by", "latest_instant", "read_company_facts",
    "share_state", "single_quarters", "standardized_change", "trailing_year",
]
