"""Constants, missing-value reason codes, and Rule-2 SEC company-facts reader."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from market_predictor.core.errors import SealedPeriodError

COMPANY_FACTS_DIRECTORY: Final = Path("data/research/investment_financial_coverage_20261107")
COMPANY_FACTS_MANIFEST: Final = "final/_manifest.json"
COMPANY_FACTS_SOURCES: Final = "sources"
COMPANY_FACTS_FILE: Final = "company_facts.json"

FLOW_TAGS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({
    "revenue": (
        "us-gaap:Revenues",
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
        "us-gaap:SalesRevenueNet",
    ),
    "net_income": ("us-gaap:NetIncomeLoss",),
    "operating_income": ("us-gaap:OperatingIncomeLoss",),
    "operating_cash_flow": ("us-gaap:NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditure": ("us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",),
    "gross_profit": ("us-gaap:GrossProfit",),
    "cost_of_revenue": ("us-gaap:CostOfRevenue", "us-gaap:CostOfGoodsAndServicesSold"),
})
INSTANT_TAGS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({
    "total_assets": ("us-gaap:Assets",),
    "stockholders_equity": ("us-gaap:StockholdersEquity",),
})
SHARES_OUTSTANDING_TAG: Final = "dei:EntityCommonStockSharesOutstanding"
DILUTED_SHARES_TAG: Final = "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding"
SHARE_TAGS: Final = (SHARES_OUTSTANDING_TAG, DILUTED_SHARES_TAG)
NEEDED_UNITS: Final[Mapping[str, str]] = MappingProxyType({
    **{tag: "USD" for tags in FLOW_TAGS.values() for tag in tags},
    **{tag: "USD" for tags in INSTANT_TAGS.values() for tag in tags},
    SHARES_OUTSTANDING_TAG: "shares",
    DILUTED_SHARES_TAG: "shares",
})

QUARTER_DAYS: Final = (80, 100)
HALF_YEAR_DAYS: Final = (170, 200)
NINE_MONTH_DAYS: Final = (260, 290)
FULL_YEAR_DAYS: Final = (350, 380)
DURATION_BANDS: Final = (QUARTER_DAYS, HALF_YEAR_DAYS, NINE_MONTH_DAYS, FULL_YEAR_DAYS)
TRAILING_YEAR_DAYS: Final = (350, 380)
YEAR_EARLIER_DAYS: Final = (350, 380)
SHARE_PRIOR_FILING_DAYS: Final = (330, 400)
SURPRISE_QUARTERS: Final = 8
SURPRISE_MINIMUM_DIFFERENCES: Final = 6
SURPRISE_WINDOW_DAYS: Final = 730
STALE_AFTER_DAYS: Final = 200

PRESENT: Final = 0
NO_COMPANY_FACTS: Final = 1
NOT_YET_REPORTED: Final = 2
STALE: Final = 3
INCOMPLETE_HISTORY: Final = 4
NONPOSITIVE_DENOMINATOR: Final = 5
ZERO_DISPERSION: Final = 6
NO_UNADJUSTED_CLOSE: Final = 7
SHARE_COUNT_UNAVAILABLE: Final = 8
SPLIT_AFTER_SHARE_COUNT: Final = 9
SPLIT_CHECK_NOT_POSSIBLE: Final = 10
SHARE_COUNT_AMBIGUOUS: Final = 11
SHARE_CHANGE_OVER_LIMIT: Final = 12
ISSUER_SHARED_BY_SECURITIES: Final = 13
NO_USABLE_RELEASE: Final = 14
RELEASE_EXPIRED: Final = 15
REACTION_PRICES_MISSING: Final = 16
MISSING_REASONS: Final[Mapping[int, str]] = MappingProxyType({
    NO_COMPANY_FACTS: "no_company_facts_for_security",
    NOT_YET_REPORTED: "no_usable_reported_value_yet",
    STALE: "latest_period_end_more_than_200_days_before_decision",
    INCOMPLETE_HISTORY: "incomplete_quarter_history",
    NONPOSITIVE_DENOMINATOR: "denominator_not_positive",
    ZERO_DISPERSION: "zero_standard_deviation",
    NO_UNADJUSTED_CLOSE: "no_unadjusted_close_on_decision_session",
    SHARE_COUNT_UNAVAILABLE: "no_usable_share_count",
    SPLIT_AFTER_SHARE_COUNT: "split_after_share_count_date",
    SPLIT_CHECK_NOT_POSSIBLE: "split_check_not_possible",
    SHARE_COUNT_AMBIGUOUS: "share_count_filing_reports_several_values",
    SHARE_CHANGE_OVER_LIMIT: "share_count_change_over_50_percent",
    ISSUER_SHARED_BY_SECURITIES: "issuer_shared_by_several_panel_securities",
    NO_USABLE_RELEASE: "no_usable_earnings_release",
    RELEASE_EXPIRED: "latest_release_more_than_63_sessions_old",
    REACTION_PRICES_MISSING: "reaction_window_close_missing",
})

FloatArray = npt.NDArray[np.float64]
ReasonArray = npt.NDArray[np.int8]
DayArray = npt.NDArray[np.int64]
NO_DAY: Final = -1
EPOCH: Final = date(1970, 1, 1)

TTM_COMPONENTS: Final = (
    "revenue", "net_income", "operating_income", "operating_cash_flow", "capital_expenditure", "gross_profit",
)
COMPONENTS: Final = (
    *(f"{item}_ttm" for item in TTM_COMPONENTS),
    "total_assets", "stockholders_equity", "asset_growth", "net_income_change",
    "revenue_change", "shares", "share_issuance",
)


@dataclass(frozen=True)
class Fact:
    tag: str
    start: date | None
    end: date
    value: float
    filed: date
    accession: str


IssuerFacts = dict[str, list[Fact]]


@dataclass(frozen=True)
class Period:
    start: date | None
    end: date
    value: float
    usable: date
    tag: str
    accessions: frozenset[str]
    derived: bool = False
    conflict: bool = False


@dataclass(frozen=True)
class State:
    value: float
    reason: int
    period_end: date | None
    used: tuple[Period, ...] = ()


@dataclass(frozen=True)
class ShareState:
    count: State
    issuance: State
    tag: str | None


@dataclass(frozen=True)
class IssuerPeriods:
    quarters: Mapping[str, list[Period]]
    assets: list[Period]
    equity: list[Period]
    outstanding: list[Period]
    diluted: list[Period]
    conflicts: Counter[str]


@dataclass
class IssuerSeries:
    """Per-session values and reason codes (stale values already removed) for one issuer."""

    values: dict[str, FloatArray]
    reasons: dict[str, ReasonArray]
    share_as_of: DayArray
    share_tag: npt.NDArray[np.int8]
    tag_usage: Counter[str] = field(default_factory=Counter)
    accessions: set[str] = field(default_factory=set)
    conflicts: Counter[str] = field(default_factory=Counter)


def _date(text: Any) -> date | None:
    if not isinstance(text, str) or len(text) != 10:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def keep_filed_by(document: Mapping[str, Any], last_filed: str) -> tuple[IssuerFacts, Counter[str]]:
    """Rule 2 first: keep needed-tag rows filed on or before ``last_filed``; everything else is discarded."""
    counts: Counter[str] = Counter()
    taxonomies = document.get("facts", {}) if isinstance(document, Mapping) else {}
    result: IssuerFacts = {}
    for key, unit in NEEDED_UNITS.items():
        taxonomy, tag = key.split(":", 1)
        rows = taxonomies.get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
        kept = [
            row for row in rows
            if isinstance(row, Mapping) and isinstance(row.get("filed"), str) and row["filed"] <= last_filed
        ]
        facts: list[Fact] = []
        for row in kept:
            end, filed, start = _date(row.get("end")), _date(row.get("filed")), _date(row.get("start"))
            value = row.get("val")
            if (
                end is None
                or filed is None
                or not isinstance(value, int | float)
                or not math.isfinite(float(value))
                or ("start" in row and start is None)
            ):
                counts["malformed_rows_skipped"] += 1
                continue
            facts.append(
                Fact(tag=key, start=start, end=end, value=float(value), filed=filed, accession=str(row.get("accn", "")))
            )
        if facts:
            result[key] = facts
            counts[f"rows:{key}"] += len(facts)
    return result, counts


def read_company_facts(path: Path, development_end: date) -> tuple[IssuerFacts, Counter[str]]:
    """Parse one issuer and apply rule 2 in the same statement; the full JSON is released on return."""
    facts, counts = keep_filed_by(json.loads(path.read_bytes()), development_end.isoformat())
    if any(fact.filed > development_end for items in facts.values() for fact in items):
        raise SealedPeriodError(f"company facts filed after {development_end} reached memory from {path}")
    return facts, counts


def first_reported(facts: Iterable[Fact], tag_order: Sequence[str]) -> dict[tuple[date | None, date], Period]:
    """Rule 4: one value per ``(start, end)`` from earliest filing; tag priority breaks ties."""
    groups: dict[tuple[date | None, date], list[Fact]] = defaultdict(list)
    for fact in facts:
        if fact.tag in tag_order:
            groups[(fact.start, fact.end)].append(fact)
    result: dict[tuple[date | None, date], Period] = {}
    for (start, end), items in groups.items():
        first = min(fact.filed for fact in items)
        earliest = [fact for fact in items if fact.filed == first]
        tag = min((fact.tag for fact in earliest), key=tag_order.index)
        chosen = [fact for fact in earliest if fact.tag == tag]
        values = {fact.value for fact in chosen}
        result[(start, end)] = Period(
            start=start,
            end=end,
            value=chosen[0].value if len(values) == 1 else math.nan,
            usable=first,
            tag=tag.split(":", 1)[1],
            accessions=frozenset(fact.accession for fact in chosen),
            conflict=len(values) > 1,
        )
    return result


def period_days(period: Period) -> int:
    assert period.start is not None
    return (period.end - period.start).days


def within_band(value: int, band: tuple[int, int]) -> bool:
    return band[0] <= value <= band[1]


def _band(period: Period) -> int | None:
    days = period_days(period)
    for index, band in enumerate(DURATION_BANDS):
        if within_band(days, band):
            return index
    return None


def single_quarters(durations: Mapping[tuple[date | None, date], Period]) -> list[Period]:
    """Single-quarter values per quarter end, direct (80-100 days) or derived from YTD facts."""
    valid = [period for period in durations.values() if period.start is not None and not period.conflict]
    by_start: dict[date, list[tuple[int, Period]]] = defaultdict(list)
    candidates: dict[date, list[Period]] = defaultdict(list)
    for period in valid:
        band = _band(period)
        if band is None:
            continue
        assert period.start is not None
        by_start[period.start].append((band, period))
        if band == 0:
            candidates[period.end].append(period)
    for items in by_start.values():
        for band, long in items:
            if band == 0:
                continue
            for short_band, short in items:
                if short_band != band - 1 or short.end >= long.end:
                    continue
                start = short.end + timedelta(days=1)
                if not within_band((long.end - start).days, QUARTER_DAYS):
                    continue
                tag = long.tag if long.tag == short.tag else f"{long.tag}-{short.tag}"
                candidates[long.end].append(
                    Period(
                        start=start,
                        end=long.end,
                        value=long.value - short.value,
                        usable=max(long.usable, short.usable),
                        tag=tag,
                        accessions=long.accessions | short.accessions,
                        derived=True,
                    )
                )
    chosen = [min(items, key=lambda p: (p.usable, p.derived, p.start or date.min)) for items in candidates.values()]
    return sorted(chosen, key=lambda p: p.end)


def gross_profit_quarters(gross: Sequence[Period], revenue: Sequence[Period], cost: Sequence[Period]) -> list[Period]:
    """GrossProfit quarters, else revenue minus cost of revenue for the same quarter end."""
    candidates: dict[date, list[tuple[int, Period]]] = defaultdict(list)
    for period in gross:
        candidates[period.end].append((0, period))
    costs = {period.end: period for period in cost}
    for period in revenue:
        other = costs.get(period.end)
        if other is None:
            continue
        candidates[period.end].append(
            (
                1,
                Period(
                    start=period.start,
                    end=period.end,
                    value=period.value - other.value,
                    usable=max(period.usable, other.usable),
                    tag=f"{period.tag}-minus-{other.tag}",
                    accessions=period.accessions | other.accessions,
                    derived=period.derived or other.derived,
                ),
            )
        )
    chosen = [min(items, key=lambda item: (item[1].usable, item[0]))[1] for items in candidates.values()]
    return sorted(chosen, key=lambda p: p.end)


def instants(periods: Mapping[tuple[date | None, date], Period]) -> list[Period]:
    return sorted((p for p in periods.values() if p.start is None and not p.conflict), key=lambda p: p.end)

