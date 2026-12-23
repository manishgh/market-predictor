"""Causal Form 4 insider cluster, dilution, accounting distress, and activist 13D filing signals."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final

from market_predictor.catalysts.sec_filings.content_features.form4_parser import (
    parse_utc_datetime,
)

SEC_CONTENT_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "insider_unique_buyers_20d",
    "insider_buy_usd_vs_adv",
    "ceo_cfo_buy_flag_20d",
    "dilutive_offering_flag_60d",
    "dilutive_offering_count_60d",
    "accounting_distress_flag_60d",
    "activist_13d_flag_60d",
    "sue_eps_surprise",
    "revenue_acceleration_yoy",
    "gross_margin_delta_yoy",
)

DISTRESS_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[3:7]
FUNDAMENTAL_SURPRISE_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[7:10]

DISTRESS_LOOKBACK_DAYS: Final[int] = 60

# Only forms the saved 2018-2024 history was collected with. Counting any other form (424B3 or an amendment) live
# would raise the live rate above anything the models were tested on.
DILUTIVE_OFFERING_FORMS: Final[frozenset[str]] = frozenset({"424B5", "S-3", "S-3ASR", "S-1"})
ACCOUNTING_DISTRESS_FORMS: Final[frozenset[str]] = frozenset({"NT 10-K", "NT 10-Q"})
NON_RELIANCE_8K_FORMS: Final[frozenset[str]] = frozenset({"8-K"})
NON_RELIANCE_ITEM_CODE: Final[str] = "4.02"
ACTIVIST_13D_FORMS: Final[frozenset[str]] = frozenset(
    {
        "SC 13D",
        "SC 13D/A",
        "SCHEDULE 13D",
        "SCHEDULE 13D/A",
    }
)

_ITEM_CODE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,;|\s]+")


@dataclass(frozen=True, slots=True)
class SecFilingRecord:
    """One point-in-time SEC filing record with explicit UTC availability timestamp."""

    sec_form: str
    available_at_utc: datetime
    item_codes: str | Sequence[str] | None = None
    accepted_at_utc: datetime | None = None
    accession_number: str | None = None


def _parse_item_codes(raw_items: Any) -> frozenset[str]:
    if raw_items is None:
        return frozenset()
    if isinstance(raw_items, str):
        tokens = _ITEM_CODE_SPLIT_RE.split(raw_items.strip())
        return frozenset(token.strip() for token in tokens if token.strip())
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, (bytes, bytearray)):
        found: set[str] = set()
        for item in raw_items:
            if isinstance(item, str):
                for token in _ITEM_CODE_SPLIT_RE.split(item.strip()):
                    if token.strip():
                        found.add(token.strip())
        return frozenset(found)
    return frozenset()


def _normalize_filing_entry(
    entry: SecFilingRecord | Mapping[str, Any],
) -> tuple[str, datetime, frozenset[str], datetime | None, str | None] | None:
    if isinstance(entry, SecFilingRecord):
        raw_form: Any = entry.sec_form
        raw_available: Any = entry.available_at_utc
        raw_accepted: Any = entry.accepted_at_utc
        raw_items: Any = entry.item_codes
        raw_accn: Any = entry.accession_number
    elif isinstance(entry, Mapping):
        raw_form = entry.get("sec_form") if "sec_form" in entry else entry.get("form")
        raw_available = entry.get("available_at_utc")
        raw_accepted = entry.get("accepted_at_utc")
        raw_items = entry.get("item_codes") if "item_codes" in entry else entry.get("items")
        raw_accn = entry.get("accession_number") if "accession_number" in entry else entry.get("accn")
    else:
        return None

    if not isinstance(raw_form, str) or not raw_form.strip():
        return None
    sec_form = " ".join(raw_form.strip().upper().split())

    available_utc = parse_utc_datetime(raw_available, field_name="available_at_utc", required=False)
    if available_utc is None:
        return None
    accepted_utc = parse_utc_datetime(raw_accepted, field_name="accepted_at_utc", required=False)
    if accepted_utc is not None and available_utc < accepted_utc:
        raise ValueError("SEC filing available_at_utc cannot precede accepted_at_utc")

    items = _parse_item_codes(raw_items)
    accn = raw_accn.strip() if isinstance(raw_accn, str) and raw_accn.strip() else None
    return sec_form, available_utc, items, accepted_utc, accn


def compute_dilution_and_distress_features(
    filings: Sequence[SecFilingRecord | Mapping[str, Any]] | None,
    *,
    decision_cutoff_utc: datetime,
    lookback_days: int = DISTRESS_LOOKBACK_DAYS,
    sec_queried: bool = True,
) -> dict[str, float | None]:
    """Compute trailing 60-calendar-day causal dilution, accounting distress, and 13D features."""
    cutoff_utc = parse_utc_datetime(decision_cutoff_utc, field_name="decision_cutoff_utc", required=True)
    assert cutoff_utc is not None
    if lookback_days < 1:
        raise ValueError(f"lookback_days must be >= 1, got {lookback_days}")

    if not sec_queried or filings is None:
        return {name: None for name in DISTRESS_FEATURE_NAMES}

    window_start = cutoff_utc - timedelta(days=lookback_days)

    dilutive_count = 0
    seen_dilutive_accns: set[str] = set()
    accounting_distress = False
    activist_13d = False

    for entry in filings:
        normalized = _normalize_filing_entry(entry)
        if normalized is None:
            continue
        sec_form, available_utc, items, accepted_utc, accn = normalized
        if available_utc > cutoff_utc or available_utc < window_start:
            continue
        if accepted_utc is not None and accepted_utc > cutoff_utc:
            continue

        if sec_form in DILUTIVE_OFFERING_FORMS:
            if accn is not None:
                if accn not in seen_dilutive_accns:
                    seen_dilutive_accns.add(accn)
                    dilutive_count += 1
            else:
                dilutive_count += 1

        if sec_form in ACCOUNTING_DISTRESS_FORMS or (
            sec_form in NON_RELIANCE_8K_FORMS and NON_RELIANCE_ITEM_CODE in items
        ):
            accounting_distress = True

        if sec_form in ACTIVIST_13D_FORMS:
            activist_13d = True

    return {
        "dilutive_offering_flag_60d": 1.0 if dilutive_count > 0 else 0.0,
        "dilutive_offering_count_60d": float(dilutive_count),
        "accounting_distress_flag_60d": 1.0 if accounting_distress else 0.0,
        "activist_13d_flag_60d": 1.0 if activist_13d else 0.0,
    }


__all__ = [
    "ACCOUNTING_DISTRESS_FORMS", "ACTIVIST_13D_FORMS", "DILUTIVE_OFFERING_FORMS", "DISTRESS_FEATURE_NAMES",
    "DISTRESS_LOOKBACK_DAYS", "FUNDAMENTAL_SURPRISE_FEATURE_NAMES", "NON_RELIANCE_8K_FORMS", "NON_RELIANCE_ITEM_CODE",
    "SEC_CONTENT_FEATURE_NAMES", "SecFilingRecord", "compute_dilution_and_distress_features",
]
