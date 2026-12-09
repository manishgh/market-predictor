"""Causal Form 4 insider cluster, dilution, accounting distress, and activist 13D filing signals."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Final, cast

import pandas as pd

from market_predictor.catalysts.sec_filings.content_features.form4_parser import (
    Form4OpenMarketBuy,
    parse_positive_float,
    parse_utc_datetime,
)
from market_predictor.core.calendar import MARKET_TIMEZONE, get_xnys_calendar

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

INSIDER_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[0:3]
DISTRESS_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[3:7]
FUNDAMENTAL_SURPRISE_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[7:10]

INSIDER_WINDOW_SESSIONS: Final[int] = 20
DISTRESS_LOOKBACK_DAYS: Final[int] = 60

DILUTIVE_OFFERING_FORMS: Final[frozenset[str]] = frozenset(
    {
        "424B5",
        "424B3",
        "S-3",
        "S-3/A",
        "S-3ASR",
        "S-1",
        "S-1/A",
        "F-3",
        "F-3/A",
        "F-3ASR",
    }
)
ACCOUNTING_DISTRESS_FORMS: Final[frozenset[str]] = frozenset(
    {
        "NT 10-K",
        "NT 10-K/A",
        "NT 10-Q",
        "NT 10-Q/A",
    }
)
NON_RELIANCE_8K_FORMS: Final[frozenset[str]] = frozenset({"8-K", "8-K/A"})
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


def sec_content_feature_contract_sha256(
    feature_names: Sequence[str] = SEC_CONTENT_FEATURE_NAMES,
) -> str:
    """Deterministic SHA-256 digest of the ordered SEC content feature contract."""
    payload = json.dumps(list(feature_names), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class SecFilingRecord:
    """One point-in-time SEC filing record with explicit UTC availability timestamp."""

    sec_form: str
    available_at_utc: datetime
    item_codes: str | Sequence[str] | None = None
    accepted_at_utc: datetime | None = None
    accession_number: str | None = None


def _session_start_utc(session_day: date) -> datetime:
    """00:00:00 America/New_York on ``session_day`` converted to UTC."""
    ts = pd.Timestamp(session_day).tz_localize(MARKET_TIMEZONE).tz_convert("UTC")
    return cast(datetime, ts.to_pydatetime())


def _resolve_insider_window_start_utc(
    decision_cutoff_utc: datetime,
    *,
    window_start_utc: datetime | None,
    session_dates: Sequence[date] | None,
    window_sessions: int,
) -> datetime:
    """Resolve the inclusive UTC start timestamp for the rolling ``window_sessions`` window."""
    if window_sessions < 1:
        raise ValueError(f"window_sessions must be >= 1, got {window_sessions}")

    if window_start_utc is not None:
        resolved = parse_utc_datetime(window_start_utc, field_name="window_start_utc", required=True)
        assert resolved is not None
        if resolved > decision_cutoff_utc:
            raise ValueError("window_start_utc cannot be after decision_cutoff_utc")
        return resolved

    ny_decision_date = pd.Timestamp(decision_cutoff_utc).tz_convert(MARKET_TIMEZONE).date()

    if session_dates is not None:
        causal_sessions = sorted({day for day in session_dates if day <= ny_decision_date})
        if not causal_sessions:
            return _session_start_utc(ny_decision_date - timedelta(days=int(math.ceil(window_sessions * 1.45))))
        start_day = causal_sessions[-min(len(causal_sessions), window_sessions)]
        return _session_start_utc(start_day)

    cal = get_xnys_calendar()
    end_ts = pd.Timestamp(ny_decision_date)
    lookback_start_ts = pd.Timestamp(ny_decision_date - timedelta(days=max(window_sessions * 2 + 15, 45)))
    first_cal = pd.Timestamp(cal.first_session)
    last_cal = pd.Timestamp(cal.last_session)
    if end_ts >= first_cal and lookback_start_ts <= last_cal:
        bounded_start = max(lookback_start_ts, first_cal)
        bounded_end = min(end_ts, last_cal)
        if bounded_start <= bounded_end:
            sessions = cal.sessions_in_range(bounded_start, bounded_end)
            if len(sessions) > 0:
                start_day = pd.Timestamp(sessions[-min(len(sessions), window_sessions)]).date()
                return _session_start_utc(start_day)

    return _session_start_utc(ny_decision_date - timedelta(days=int(math.ceil(window_sessions * 1.45))))


def compute_insider_cluster_features(
    buys: Sequence[Form4OpenMarketBuy] | None,
    *,
    decision_cutoff_utc: datetime,
    median_dollar_vol_20d: float | None,
    window_start_utc: datetime | None = None,
    session_dates: Sequence[date] | None = None,
    window_sessions: int = INSIDER_WINDOW_SESSIONS,
    form4_queried: bool = True,
) -> dict[str, float | None]:
    """Compute strictly causal rolling 20-session Form 4 open-market insider purchase features."""
    cutoff_utc = parse_utc_datetime(decision_cutoff_utc, field_name="decision_cutoff_utc", required=True)
    assert cutoff_utc is not None

    if not form4_queried or buys is None:
        return {name: None for name in INSIDER_FEATURE_NAMES}

    resolved_start = _resolve_insider_window_start_utc(
        cutoff_utc,
        window_start_utc=window_start_utc,
        session_dates=session_dates,
        window_sessions=window_sessions,
    )

    unique_buyers: set[str] = set()
    total_buy_usd = 0.0
    ceo_cfo_bought = False

    for buy in buys:
        if buy.transaction_code.strip().upper() != "P" or buy.acquired_disposed.strip().upper() != "A":
            continue
        if buy.accepted_at_utc is None:
            continue
        accepted = parse_utc_datetime(buy.accepted_at_utc, field_name="buy.accepted_at_utc", required=True)
        assert accepted is not None
        if accepted > cutoff_utc or accepted < resolved_start:
            continue
        shares = parse_positive_float(buy.shares)
        price = parse_positive_float(buy.price_per_share)
        usd_val = parse_positive_float(buy.usd_value)
        if shares is None or price is None or usd_val is None:
            continue

        unique_buyers.add(buy.buyer_id)
        total_buy_usd += usd_val
        if buy.is_ceo_cfo:
            ceo_cfo_bought = True

    adv = parse_positive_float(median_dollar_vol_20d)
    buy_usd_vs_adv: float | None = float(total_buy_usd / adv) if adv is not None else None

    return {
        "insider_unique_buyers_20d": float(len(unique_buyers)),
        "insider_buy_usd_vs_adv": buy_usd_vs_adv,
        "ceo_cfo_buy_flag_20d": 1.0 if ceo_cfo_bought else 0.0,
    }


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
    "ACCOUNTING_DISTRESS_FORMS",
    "ACTIVIST_13D_FORMS",
    "DILUTIVE_OFFERING_FORMS",
    "DISTRESS_FEATURE_NAMES",
    "DISTRESS_LOOKBACK_DAYS",
    "FUNDAMENTAL_SURPRISE_FEATURE_NAMES",
    "INSIDER_FEATURE_NAMES",
    "INSIDER_WINDOW_SESSIONS",
    "NON_RELIANCE_8K_FORMS",
    "NON_RELIANCE_ITEM_CODE",
    "SEC_CONTENT_FEATURE_NAMES",
    "SecFilingRecord",
    "compute_dilution_and_distress_features",
    "compute_insider_cluster_features",
    "sec_content_feature_contract_sha256",
]
