"""Causal quarterly fundamental surprise computation and unified SEC content feature assembly."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final

import numpy as np

from market_predictor.catalysts.sec_filings.content_features.filing_signals import (
    FUNDAMENTAL_SURPRISE_FEATURE_NAMES,
    SEC_CONTENT_FEATURE_NAMES,
    SecFilingRecord,
    compute_dilution_and_distress_features,
    compute_insider_cluster_features,
)
from market_predictor.catalysts.sec_filings.content_features.form4_parser import (
    Form4OpenMarketBuy,
    parse_iso_date,
)

SINGLE_QUARTER_MIN_DAYS: Final[int] = 70
SINGLE_QUARTER_MAX_DAYS: Final[int] = 110
PREV_QUARTER_MIN_DAYS: Final[int] = 70
PREV_QUARTER_MAX_DAYS: Final[int] = 120
YOY_MIN_DAYS: Final[int] = 335
YOY_MAX_DAYS: Final[int] = 395
SUE_MIN_QUARTERS: Final[int] = 4
SUE_MAX_QUARTERS: Final[int] = 8
SUE_MAX_HISTORY_SPAN_DAYS: Final[int] = 1150

EPS_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("us-gaap", "EarningsPerShareDiluted"),
    ("us-gaap", "EarningsPerShareBasicAndDiluted"),
    ("us-gaap", "EarningsPerShareBasic"),
)
REVENUE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("us-gaap", "Revenues"),
    ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
    ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
    ("us-gaap", "SalesRevenueNet"),
    ("us-gaap", "SalesRevenueGoodsNet"),
    ("us-gaap", "SalesRevenueServicesNet"),
)
GROSS_PROFIT_TAGS: Final[tuple[tuple[str, str], ...]] = (("us-gaap", "GrossProfit"),)
COST_OF_REVENUE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("us-gaap", "CostOfRevenue"),
    ("us-gaap", "CostOfGoodsAndServicesSold"),
    ("us-gaap", "CostOfGoodsSold"),
)


@dataclass(frozen=True, slots=True)
class QuarterlyFact:
    """One single-quarter (70..110 day) causal SEC ``company_facts`` observation."""

    start: date
    end: date
    filed: date
    value: float
    tag: str


def _extract_single_quarter_series(
    company_facts_payload: Mapping[str, Any],
    *,
    tags: Sequence[tuple[str, str]],
    unit_name: str,
    as_of_date: date,
) -> list[QuarterlyFact]:
    """Extract point-in-time single-quarter (70..110 day) observations filed and ended ``<= as_of_date``."""
    facts_root = company_facts_payload.get("facts")
    if not isinstance(facts_root, Mapping):
        return []

    target_unit_lower = unit_name.lower()
    candidates_by_end: dict[date, list[tuple[date, int, str, date, float]]] = defaultdict(list)

    for priority, (taxonomy, tag) in enumerate(tags):
        tax_obj = facts_root.get(taxonomy)
        if not isinstance(tax_obj, Mapping):
            continue
        concept_obj = tax_obj.get(tag)
        if not isinstance(concept_obj, Mapping):
            continue
        units_obj = concept_obj.get("units")
        if not isinstance(units_obj, Mapping):
            continue

        matched_rows: list[Any] = []
        for u_key, rows in units_obj.items():
            if not isinstance(u_key, str) or u_key.strip().lower() != target_unit_lower:
                continue
            if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
                matched_rows.extend(rows)

        tag_label = f"{taxonomy}:{tag}"
        for row in matched_rows:
            if not isinstance(row, Mapping):
                continue
            filed_day = parse_iso_date(row.get("filed"))
            start_day = parse_iso_date(row.get("start"))
            end_day = parse_iso_date(row.get("end"))
            if filed_day is None or start_day is None or end_day is None:
                continue
            if filed_day > as_of_date or end_day > as_of_date:
                continue
            duration_days = (end_day - start_day).days
            if not (SINGLE_QUARTER_MIN_DAYS <= duration_days <= SINGLE_QUARTER_MAX_DAYS):
                continue

            raw_val = row.get("val")
            if raw_val is None or isinstance(raw_val, bool):
                continue
            if not isinstance(raw_val, (int, float, np.integer, np.floating)):
                continue
            val = float(raw_val)
            if not math.isfinite(val):
                continue

            candidates_by_end[end_day].append((filed_day, priority, tag_label, start_day, val))

    series: list[QuarterlyFact] = []
    for end_day in sorted(candidates_by_end):
        items = candidates_by_end[end_day]
        earliest_filed = min(item[0] for item in items)
        earliest_items = [item for item in items if item[0] == earliest_filed]
        best_priority = min(item[1] for item in earliest_items)
        chosen = [item for item in earliest_items if item[1] == best_priority]
        if len({item[4] for item in chosen}) != 1:
            continue
        filed_day, _, tag_label, start_day, value = chosen[0]
        series.append(QuarterlyFact(start=start_day, end=end_day, filed=filed_day, value=value, tag=tag_label))

    return series


def _match_year_ago_quarter(series: Sequence[QuarterlyFact], target: QuarterlyFact) -> QuarterlyFact | None:
    matches = [item for item in series if YOY_MIN_DAYS <= (target.end - item.end).days <= YOY_MAX_DAYS]
    if not matches:
        return None
    return min(matches, key=lambda item: (abs((target.end - item.end).days - 365), -item.end.toordinal()))


def _match_previous_quarter(series: Sequence[QuarterlyFact], target: QuarterlyFact) -> QuarterlyFact | None:
    matches = [item for item in series if PREV_QUARTER_MIN_DAYS <= (target.end - item.end).days <= PREV_QUARTER_MAX_DAYS]
    if not matches:
        return None
    return min(matches, key=lambda item: (abs((target.end - item.end).days - 91), -item.end.toordinal()))


def _is_stale(latest_end: date, as_of_date: date, max_staleness_days: int | None) -> bool:
    return max_staleness_days is not None and (as_of_date - latest_end).days > max_staleness_days


def _compute_sue_eps_surprise(
    eps_series: Sequence[QuarterlyFact],
    *,
    as_of_date: date,
    max_staleness_days: int | None,
) -> float | None:
    if not eps_series:
        return None
    latest = eps_series[-1]
    if _is_stale(latest.end, as_of_date, max_staleness_days):
        return None

    yoy_diffs: list[tuple[date, float]] = []
    for quarter in eps_series:
        if (latest.end - quarter.end).days > SUE_MAX_HISTORY_SPAN_DAYS:
            continue
        prior = _match_year_ago_quarter(eps_series, quarter)
        if prior is None:
            continue
        diff = quarter.value - prior.value
        if math.isfinite(diff):
            yoy_diffs.append((quarter.end, diff))

    if not yoy_diffs or yoy_diffs[-1][0] != latest.end:
        return None

    trailing = [diff for _, diff in yoy_diffs[-SUE_MAX_QUARTERS:]]
    if len(trailing) < SUE_MIN_QUARTERS:
        return None

    std = float(np.std(np.asarray(trailing, dtype=np.float64), ddof=1))
    if not math.isfinite(std) or std <= 0.0:
        return None

    sue = trailing[-1] / std
    return float(sue) if math.isfinite(sue) else None


def _compute_revenue_acceleration_yoy(
    rev_series: Sequence[QuarterlyFact],
    *,
    as_of_date: date,
    max_staleness_days: int | None,
) -> float | None:
    if len(rev_series) < 2:
        return None
    q0 = rev_series[-1]
    if _is_stale(q0.end, as_of_date, max_staleness_days):
        return None

    q1 = _match_previous_quarter(rev_series, q0)
    if q1 is None:
        return None

    q0_yoy = _match_year_ago_quarter(rev_series, q0)
    q1_yoy = _match_year_ago_quarter(rev_series, q1)
    if q0_yoy is None or q1_yoy is None:
        return None
    if q0_yoy.value <= 0.0 or q1_yoy.value <= 0.0:
        return None

    yoy_growth_q0 = (q0.value - q0_yoy.value) / q0_yoy.value
    yoy_growth_q1 = (q1.value - q1_yoy.value) / q1_yoy.value
    accel = yoy_growth_q0 - yoy_growth_q1
    return float(accel) if math.isfinite(accel) else None


def _compute_gross_margin_delta_yoy(
    rev_series: Sequence[QuarterlyFact],
    gp_series: Sequence[QuarterlyFact],
    cor_series: Sequence[QuarterlyFact],
    *,
    as_of_date: date,
    max_staleness_days: int | None,
) -> float | None:
    if not rev_series:
        return None

    gp_by_end: dict[date, QuarterlyFact] = {q.end: q for q in gp_series}
    cor_by_end: dict[date, QuarterlyFact] = {q.end: q for q in cor_series}

    margin_series: list[QuarterlyFact] = []
    for rev in rev_series:
        if rev.value <= 0.0:
            continue
        gp = gp_by_end.get(rev.end)
        if gp is not None:
            margin_val = gp.value / rev.value
            filed = max(rev.filed, gp.filed)
            tag = f"{gp.tag}/{rev.tag}"
        else:
            cor = cor_by_end.get(rev.end)
            if cor is None:
                continue
            margin_val = (rev.value - cor.value) / rev.value
            filed = max(rev.filed, cor.filed)
            tag = f"({rev.tag}-{cor.tag})/{rev.tag}"
        if math.isfinite(margin_val):
            margin_series.append(
                QuarterlyFact(start=rev.start, end=rev.end, filed=filed, value=margin_val, tag=tag)
            )

    if not margin_series:
        return None

    q0 = margin_series[-1]
    if _is_stale(q0.end, as_of_date, max_staleness_days):
        return None
    if q0.end != rev_series[-1].end:
        return None

    q_minus_4 = _match_year_ago_quarter(margin_series, q0)
    if q_minus_4 is None:
        return None

    delta = q0.value - q_minus_4.value
    return float(delta) if math.isfinite(delta) else None


def compute_causal_fundamental_surprise(
    company_facts_payload: Mapping[str, Any] | None,
    *,
    as_of_date: date,
    max_staleness_days: int | None = None,
) -> dict[str, float | None]:
    """Compute strictly causal quarterly SUE, revenue acceleration, and gross margin YoY delta."""
    if isinstance(as_of_date, datetime) or not isinstance(as_of_date, date):
        raise TypeError("as_of_date must be a datetime.date instance (not datetime)")
    if max_staleness_days is not None and max_staleness_days < 1:
        raise ValueError(f"max_staleness_days must be >= 1 when set, got {max_staleness_days}")

    if company_facts_payload is None or not isinstance(company_facts_payload, Mapping):
        return {name: None for name in FUNDAMENTAL_SURPRISE_FEATURE_NAMES}

    eps_series = _extract_single_quarter_series(
        company_facts_payload,
        tags=EPS_TAGS,
        unit_name="USD/shares",
        as_of_date=as_of_date,
    )
    rev_series = _extract_single_quarter_series(
        company_facts_payload,
        tags=REVENUE_TAGS,
        unit_name="USD",
        as_of_date=as_of_date,
    )
    gp_series = _extract_single_quarter_series(
        company_facts_payload,
        tags=GROSS_PROFIT_TAGS,
        unit_name="USD",
        as_of_date=as_of_date,
    )
    cor_series = _extract_single_quarter_series(
        company_facts_payload,
        tags=COST_OF_REVENUE_TAGS,
        unit_name="USD",
        as_of_date=as_of_date,
    )

    return {
        "sue_eps_surprise": _compute_sue_eps_surprise(
            eps_series,
            as_of_date=as_of_date,
            max_staleness_days=max_staleness_days,
        ),
        "revenue_acceleration_yoy": _compute_revenue_acceleration_yoy(
            rev_series,
            as_of_date=as_of_date,
            max_staleness_days=max_staleness_days,
        ),
        "gross_margin_delta_yoy": _compute_gross_margin_delta_yoy(
            rev_series,
            gp_series,
            cor_series,
            as_of_date=as_of_date,
            max_staleness_days=max_staleness_days,
        ),
    }


def assemble_sec_content_features(
    *,
    decision_cutoff_utc: datetime,
    as_of_date: date,
    form4_buys: Sequence[Form4OpenMarketBuy] | None = None,
    median_dollar_vol_20d: float | None = None,
    form4_queried: bool = False,
    insider_window_start_utc: datetime | None = None,
    session_dates: Sequence[date] | None = None,
    sec_filings: Sequence[SecFilingRecord | Mapping[str, Any]] | None = None,
    sec_queried: bool = False,
    company_facts_payload: Mapping[str, Any] | None = None,
    max_staleness_days: int | None = None,
) -> dict[str, float | None]:
    """Assemble all 10 ordered SEC content features matching ``SEC_CONTENT_FEATURE_NAMES``."""
    insider = compute_insider_cluster_features(
        form4_buys,
        decision_cutoff_utc=decision_cutoff_utc,
        median_dollar_vol_20d=median_dollar_vol_20d,
        window_start_utc=insider_window_start_utc,
        session_dates=session_dates,
        form4_queried=form4_queried,
    )
    distress = compute_dilution_and_distress_features(
        sec_filings,
        decision_cutoff_utc=decision_cutoff_utc,
        sec_queried=sec_queried,
    )
    fundamental = compute_causal_fundamental_surprise(
        company_facts_payload,
        as_of_date=as_of_date,
        max_staleness_days=max_staleness_days,
    )
    combined: dict[str, float | None] = {**insider, **distress, **fundamental}
    return {name: combined[name] for name in SEC_CONTENT_FEATURE_NAMES}


__all__ = [
    "COST_OF_REVENUE_TAGS",
    "EPS_TAGS",
    "GROSS_PROFIT_TAGS",
    "PREV_QUARTER_MAX_DAYS",
    "PREV_QUARTER_MIN_DAYS",
    "QuarterlyFact",
    "REVENUE_TAGS",
    "SINGLE_QUARTER_MAX_DAYS",
    "SINGLE_QUARTER_MIN_DAYS",
    "SUE_MAX_HISTORY_SPAN_DAYS",
    "SUE_MAX_QUARTERS",
    "SUE_MIN_QUARTERS",
    "YOY_MAX_DAYS",
    "YOY_MIN_DAYS",
    "assemble_sec_content_features",
    "compute_causal_fundamental_surprise",
]
