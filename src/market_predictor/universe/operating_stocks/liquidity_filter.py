"""Point-in-time common share count extraction and mid-cap liquidity eligibility screening.

Combines causal SEC ``company_facts`` common share extraction (``filed <= as_of_date`` and
``end <= as_of_date``), trailing 20-session median dollar volume, and configurable price,
liquidity, and market-capitalization floors, failing closed on missing or invalid inputs.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np

from market_predictor.universe.operating_stocks.sec_screen import (
    REASON_ETF_OR_COMMODITY_TRUST,
    classify_us_operating_common_stock,
    normalize_positive_float,
    parse_iso_date,
)

DEFAULT_MIN_PRICE_USD: Final[float] = 5.0
DEFAULT_MIN_ADV_USD: Final[float] = 15_000_000.0
DEFAULT_MIN_MARKET_CAP_USD: Final[float] = 2_000_000_000.0
SENSITIVITY_MIN_MARKET_CAP_USD: Final[float] = 5_000_000_000.0
ADV_WINDOW_SESSIONS: Final[int] = 20

# Explicit fail-closed missingness / floor exclusion reasons
REASON_MISSING_OR_INVALID_PRICE: Final[str] = "missing_or_invalid_unadjusted_close"
REASON_BELOW_MIN_PRICE: Final[str] = "below_min_price_usd"
REASON_MISSING_OR_INVALID_ADV: Final[str] = "missing_or_invalid_median_dollar_volume_20d"
REASON_BELOW_MIN_ADV: Final[str] = "below_min_adv_usd"
REASON_MISSING_OR_INVALID_SHARES: Final[str] = "missing_or_invalid_causal_shares"
REASON_BELOW_MIN_MARKET_CAP: Final[str] = "below_min_market_cap_usd"

PRIMARY_SHARE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)
FALLBACK_SHARE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
)


@dataclass(frozen=True)
class CausalShareCount:
    """Point-in-time common share count verified from SEC ``company_facts``."""

    shares: float
    tag: str
    filed_date: date
    period_end_date: date
    form: str | None
    accession: str | None


@dataclass(frozen=True)
class MidcapEligibilityDecision:
    """Point-in-time mid-cap liquid US common-stock eligibility decision."""

    is_eligible: bool
    exclusion_reason: str | None
    is_us_operating_common_stock: bool
    classification_reason: str | None
    unadjusted_close: float | None
    median_dollar_volume_20d: float | None
    causal_common_shares: float | None
    market_cap_usd: float | None
    min_price_usd: float
    min_adv_usd: float
    min_market_cap_usd: float


def latest_causal_common_shares_record(
    company_facts_payload: Mapping[str, Any] | None,
    as_of_date: date,
    *,
    allow_weighted_average_fallback: bool = True,
) -> CausalShareCount | None:
    """Return the latest causal common share-count record filed on or before ``as_of_date``.

    Fails closed (``None``) when ``filed`` is missing or future, when no positive observation
    exists, or when the latest ``(end_date, filed_date)`` reports conflicting share counts.
    """
    as_of = parse_iso_date(as_of_date)
    if as_of is None or not isinstance(company_facts_payload, Mapping):
        return None
    facts = company_facts_payload.get("facts")
    if not isinstance(facts, Mapping):
        return None

    tag_groups: tuple[tuple[str, str], ...] = (
        PRIMARY_SHARE_TAGS + FALLBACK_SHARE_TAGS if allow_weighted_average_fallback else PRIMARY_SHARE_TAGS
    )
    for taxonomy, concept in tag_groups:
        tax_obj = facts.get(taxonomy)
        if not isinstance(tax_obj, Mapping):
            continue
        concept_obj = tax_obj.get(concept)
        if not isinstance(concept_obj, Mapping):
            continue
        units = concept_obj.get("units")
        if not isinstance(units, Mapping):
            continue
        rows = units.get("shares")
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            continue

        valid_candidates: list[tuple[CausalShareCount, date]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            filed_day = parse_iso_date(row.get("filed"))
            end_day = parse_iso_date(row.get("end"))
            if filed_day is None or end_day is None:
                continue
            if filed_day > as_of or end_day > as_of:
                continue
            start_day = parse_iso_date(row.get("start"))
            if start_day is not None and start_day > end_day:
                continue
            val = normalize_positive_float(row.get("val"))
            if val is None:
                continue
            raw_form = row.get("form")
            form_str = raw_form.strip().upper() if isinstance(raw_form, str) and raw_form.strip() else None
            raw_acc = row.get("accn")
            acc_str = raw_acc.strip() if isinstance(raw_acc, str) and raw_acc.strip() else None
            valid_candidates.append(
                (
                    CausalShareCount(
                        shares=val,
                        tag=f"{taxonomy}:{concept}",
                        filed_date=filed_day,
                        period_end_date=end_day,
                        form=form_str,
                        accession=acc_str,
                    ),
                    start_day or date.min,
                )
            )

        if not valid_candidates:
            continue

        latest_key = max((c.period_end_date, c.filed_date, s_day) for c, s_day in valid_candidates)
        at_latest = [c for c, s_day in valid_candidates if (c.period_end_date, c.filed_date, s_day) == latest_key]
        distinct_values = {c.shares for c in at_latest}
        if len(distinct_values) != 1:
            return None
        return at_latest[0]

    return None


def latest_causal_common_shares(
    company_facts_payload: Mapping[str, Any] | None,
    as_of_date: date,
    *,
    allow_weighted_average_fallback: bool = True,
) -> float | None:
    """Return the latest causal common share count filed on or before ``as_of_date``, or ``None``."""
    record = latest_causal_common_shares_record(
        company_facts_payload,
        as_of_date,
        allow_weighted_average_fallback=allow_weighted_average_fallback,
    )
    return record.shares if record is not None else None


def compute_median_dollar_volume_20d(
    closes: Sequence[float] | np.ndarray[Any, Any],
    volumes: Sequence[float] | np.ndarray[Any, Any],
    *,
    window: int = ADV_WINDOW_SESSIONS,
) -> float | None:
    """Compute trailing ``window``-session median dollar volume; fail closed to ``None`` on invalid data."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    close_arr = np.asarray(closes, dtype=np.float64)
    vol_arr = np.asarray(volumes, dtype=np.float64)
    if close_arr.ndim != 1 or vol_arr.ndim != 1 or len(close_arr) != len(vol_arr):
        raise ValueError("closes and volumes must be 1-D sequences of equal length")
    if len(close_arr) < window:
        return None
    tail_c = close_arr[-window:]
    tail_v = vol_arr[-window:]
    if not (
        bool(np.isfinite(tail_c).all())
        and bool(np.isfinite(tail_v).all())
        and bool((tail_c > 0.0).all())
        and bool((tail_v > 0.0).all())
    ):
        return None
    median_dv = float(np.median(tail_c * tail_v))
    return median_dv if math.isfinite(median_dv) and median_dv > 0.0 else None


def evaluate_midcap_liquid_eligibility(
    *,
    unadjusted_close: float | None,
    median_dollar_volume_20d: float | None,
    causal_common_shares: float | CausalShareCount | None = None,
    company_facts_payload: Mapping[str, Any] | None = None,
    submissions_payload: Mapping[str, Any] | None = None,
    as_of_date: date | None = None,
    entity_name: str | None = None,
    sic: str | int | None = None,
    sec_forms: Iterable[str] | None = None,
    dated_sec_forms: Iterable[tuple[str, date | str]] | None = None,
    entity_type: str | None = None,
    is_partnership: bool | None = None,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
    allow_weighted_average_fallback: bool = True,
) -> MidcapEligibilityDecision:
    """Evaluate strictly causal, fail-closed mid-cap liquid US common-stock eligibility."""
    for label, threshold in (
        ("min_price_usd", min_price_usd),
        ("min_adv_usd", min_adv_usd),
        ("min_market_cap_usd", min_market_cap_usd),
    ):
        if normalize_positive_float(threshold) is None:
            raise ValueError(f"{label} must be a finite positive number, got {threshold!r}")

    is_common, class_reason = classify_us_operating_common_stock(
        entity_name=entity_name,
        sic=sic,
        sec_forms=sec_forms,
        dated_sec_forms=dated_sec_forms,
        company_facts_payload=company_facts_payload,
        submissions_payload=submissions_payload,
        as_of_date=as_of_date,
        entity_type=entity_type,
        is_partnership=is_partnership,
    )

    clean_price = normalize_positive_float(unadjusted_close)
    clean_adv = normalize_positive_float(median_dollar_volume_20d)

    clean_shares: float | None
    if isinstance(causal_common_shares, CausalShareCount):
        clean_shares = normalize_positive_float(causal_common_shares.shares)
    elif causal_common_shares is not None:
        clean_shares = normalize_positive_float(causal_common_shares)
    elif company_facts_payload is not None and as_of_date is not None:
        clean_shares = latest_causal_common_shares(
            company_facts_payload,
            as_of_date,
            allow_weighted_average_fallback=allow_weighted_average_fallback,
        )
    else:
        clean_shares = None

    market_cap: float | None = None
    if clean_price is not None and clean_shares is not None:
        raw_cap = clean_price * clean_shares
        if math.isfinite(raw_cap) and raw_cap > 0.0:
            market_cap = raw_cap

    exclusion_reason: str | None = None
    if not is_common:
        exclusion_reason = class_reason or REASON_ETF_OR_COMMODITY_TRUST
    elif clean_price is None:
        exclusion_reason = REASON_MISSING_OR_INVALID_PRICE
    elif clean_price < min_price_usd:
        exclusion_reason = REASON_BELOW_MIN_PRICE
    elif clean_adv is None:
        exclusion_reason = REASON_MISSING_OR_INVALID_ADV
    elif clean_adv < min_adv_usd:
        exclusion_reason = REASON_BELOW_MIN_ADV
    elif clean_shares is None or market_cap is None:
        exclusion_reason = REASON_MISSING_OR_INVALID_SHARES
    elif market_cap < min_market_cap_usd:
        exclusion_reason = REASON_BELOW_MIN_MARKET_CAP

    return MidcapEligibilityDecision(
        is_eligible=exclusion_reason is None,
        exclusion_reason=exclusion_reason,
        is_us_operating_common_stock=is_common,
        classification_reason=class_reason,
        unadjusted_close=clean_price,
        median_dollar_volume_20d=clean_adv,
        causal_common_shares=clean_shares,
        market_cap_usd=market_cap,
        min_price_usd=float(min_price_usd),
        min_adv_usd=float(min_adv_usd),
        min_market_cap_usd=float(min_market_cap_usd),
    )


def summarize_midcap_filter_counts(
    decisions: Iterable[MidcapEligibilityDecision | Mapping[str, Any] | tuple[bool, str | None]],
) -> dict[str, Any]:
    """Summarize eligible/excluded counts and shares per exclusion reason against the full denominator."""
    total = 0
    eligible = 0
    reason_counts: Counter[str] = Counter()

    for item in decisions:
        if isinstance(item, MidcapEligibilityDecision):
            is_ok = item.is_eligible
            reason = item.exclusion_reason
        elif isinstance(item, tuple) and len(item) == 2:
            is_ok = bool(item[0])
            reason = item[1]
        elif isinstance(item, Mapping):
            is_ok = bool(item.get("is_eligible"))
            raw_reason = item.get("exclusion_reason")
            reason = str(raw_reason) if raw_reason is not None else None
        else:
            raise TypeError(f"unsupported decision record type: {type(item).__name__}")

        total += 1
        if is_ok:
            if reason is not None:
                raise ValueError(f"eligible record unexpectedly carries exclusion_reason={reason!r}")
            eligible += 1
        else:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("excluded record must carry an explicit non-empty exclusion_reason")
            reason_counts[reason.strip()] += 1

    excluded = total - eligible
    ordered_reasons = sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "total_evaluated": total,
        "eligible_count": eligible,
        "eligible_share": (eligible / total) if total > 0 else None,
        "excluded_count": excluded,
        "excluded_share": (excluded / total) if total > 0 else None,
        "exclusion_reason_counts": dict(ordered_reasons),
        "exclusion_reason_shares": {k: v / total for k, v in ordered_reasons} if total > 0 else {},
    }


__all__ = [
    "ADV_WINDOW_SESSIONS",
    "CausalShareCount",
    "DEFAULT_MIN_ADV_USD",
    "DEFAULT_MIN_MARKET_CAP_USD",
    "DEFAULT_MIN_PRICE_USD",
    "FALLBACK_SHARE_TAGS",
    "MidcapEligibilityDecision",
    "PRIMARY_SHARE_TAGS",
    "REASON_BELOW_MIN_ADV",
    "REASON_BELOW_MIN_MARKET_CAP",
    "REASON_BELOW_MIN_PRICE",
    "REASON_MISSING_OR_INVALID_ADV",
    "REASON_MISSING_OR_INVALID_PRICE",
    "REASON_MISSING_OR_INVALID_SHARES",
    "SENSITIVITY_MIN_MARKET_CAP_USD",
    "compute_median_dollar_volume_20d",
    "evaluate_midcap_liquid_eligibility",
    "latest_causal_common_shares",
    "latest_causal_common_shares_record",
    "summarize_midcap_filter_counts",
]
