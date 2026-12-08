"""Strictly causal, fail-closed SEC content features for research lane (`WP-B2`).

Implements three point-in-time SEC content feature groups without silently coercing
missing or unqueried source coverage into zero:

1. **Form 4 Open-Market Insider Purchase Cluster (`parse_form4_open_market_buys`,
   `compute_insider_cluster_features`):**
   Parses SEC Form 4 XML ``nonDerivativeTransaction`` records and keeps strictly
   open-market stock purchases (``transactionCode == "P"`` and
   ``transactionAcquiredDisposedCode == "A"`` with finite positive shares and price),
   rejecting grants (``A``), option exercises (``M``), tax withholdings (``F``),
   gifts (``G``), sales (``S``), equity swaps, and derivative transactions. Aggregates
   rolling 20-session insider buying cluster metrics strictly for filings with
   ``accepted_at_utc <= decision_cutoff_utc``.

2. **Dilution, Accounting Distress, and Activist 13D Risk
   (`compute_dilution_and_distress_features`):**
   Evaluates causal SEC filings (``available_at_utc <= decision_cutoff_utc``) over a
   trailing 60-calendar-day window for dilutive equity/shelf offerings (``424B5``,
   ``424B3``, ``S-3``, ``S-3ASR``, ``S-1``, ``F-3`` and amendments), accounting
   distress (``NT 10-K``, ``NT 10-Q``, and ``8-K`` Item ``4.02`` non-reliance /
   restatement), and activist ``SC 13D`` / ``SC 13D/A`` filings. Unqueried or missing
   SEC filing coverage returns ``None`` for every feature.

3. **Causal Quarterly Fundamental Surprise & Acceleration
   (`compute_causal_fundamental_surprise`):**
   Extracts single-quarter (``70..110`` calendar-day duration) SEC ``company_facts``
   series using ONLY facts with ``filed <= as_of_date`` and ``end <= as_of_date``,
   keeping the earliest causal filing per quarter end (Rule 4 point-in-time
   non-restatement), and computes standardized seasonal EPS surprise
   (``sue_eps_surprise``), year-over-year revenue acceleration
   (``revenue_acceleration_yoy``), and year-over-year gross margin delta
   (``gross_margin_delta_yoy``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from market_predictor.research_lane.panel import MARKET_TIMEZONE
from market_predictor.research_lane.prospective_contracts import get_xnys_calendar

SEC_CONTENT_FEATURE_NAMES: Final[tuple[str, ...]] = (
    # A. Form 4 open-market insider purchase cluster (rolling 20 sessions)
    "insider_unique_buyers_20d",
    "insider_buy_usd_vs_adv",
    "ceo_cfo_buy_flag_20d",
    # B. Dilution, accounting distress, and activist 13D risk (trailing 60 calendar days)
    "dilutive_offering_flag_60d",
    "dilutive_offering_count_60d",
    "accounting_distress_flag_60d",
    "activist_13d_flag_60d",
    # C. Causal quarterly fundamental surprise & acceleration (SEC company_facts)
    "sue_eps_surprise",
    "revenue_acceleration_yoy",
    "gross_margin_delta_yoy",
)

INSIDER_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[0:3]
DISTRESS_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[3:7]
FUNDAMENTAL_SURPRISE_FEATURE_NAMES: Final[tuple[str, ...]] = SEC_CONTENT_FEATURE_NAMES[7:10]

INSIDER_WINDOW_SESSIONS: Final[int] = 20
DISTRESS_LOOKBACK_DAYS: Final[int] = 60

SINGLE_QUARTER_MIN_DAYS: Final[int] = 70
SINGLE_QUARTER_MAX_DAYS: Final[int] = 110
PREV_QUARTER_MIN_DAYS: Final[int] = 70
PREV_QUARTER_MAX_DAYS: Final[int] = 120
YOY_MIN_DAYS: Final[int] = 335
YOY_MAX_DAYS: Final[int] = 395
SUE_MIN_QUARTERS: Final[int] = 4
SUE_MAX_QUARTERS: Final[int] = 8
SUE_MAX_HISTORY_SPAN_DAYS: Final[int] = 1150

FORM4_ACCEPTED_DOCUMENT_TYPES: Final[frozenset[str]] = frozenset({"4", "4/A"})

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

# Reject XML entity / DTD declarations before parsing to prevent XXE/entity expansion.
_UNSAFE_XML_DECL_RE: Final[re.Pattern[str]] = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)

# Match CEO / CFO / Chief Executive / Chief Financial / standalone President (excluding Vice President).
_CEO_CFO_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:CO-)?CEO\b"
    r"|\b(?:CO-)?CFO\b"
    r"|\bCHIEF\s+EXECUTIVE(?:\s+OFFICER)?\b"
    r"|\bCHIEF\s+FINANCIAL(?:\s+OFFICER)?\b"
    r"|(?<!VICE\s)(?<!V\.P\.\s)(?<!ASSISTANT\s)(?<!FORMER\s)\b(?:CO-)?PRESIDENT\b"
    r")",
    re.IGNORECASE,
)
_ITEM_CODE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,;|\s]+")


def sec_content_feature_contract_sha256(
    feature_names: Sequence[str] = SEC_CONTENT_FEATURE_NAMES,
) -> str:
    """Deterministic SHA-256 digest of the ordered SEC content feature contract."""
    payload = json.dumps(list(feature_names), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class Form4OpenMarketBuy:
    """One verified SEC Form 4 open-market non-derivative stock purchase (`P` / `A`)."""

    buyer_id: str
    owner_cik: str | None
    owner_name: str | None
    is_director: bool
    is_officer: bool
    is_ceo_cfo: bool
    officer_title: str | None
    transaction_code: str
    acquired_disposed: str
    transaction_date: date | None
    shares: float
    price_per_share: float
    usd_value: float
    accepted_at_utc: datetime | None
    accession_number: str | None = None
    issuer_cik: str | None = None
    issuer_symbol: str | None = None


@dataclass(frozen=True, slots=True)
class SecFilingRecord:
    """One point-in-time SEC filing record with explicit UTC availability timestamp."""

    sec_form: str
    available_at_utc: datetime
    item_codes: str | Sequence[str] | None = None
    accepted_at_utc: datetime | None = None
    accession_number: str | None = None


@dataclass(frozen=True, slots=True)
class QuarterlyFact:
    """One single-quarter (70..110 day) causal SEC `company_facts` observation."""

    start: date
    end: date
    filed: date
    value: float
    tag: str


def _parse_iso_date(value: Any) -> date | None:
    """Strictly parse a `YYYY-MM-DD` date string or `date` (rejecting `datetime`)."""
    if isinstance(value, datetime):
        return None
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) != 10:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _parse_utc_datetime(value: Any, *, field_name: str, required: bool = True) -> datetime | None:
    """Parse a timezone-aware datetime or ISO-8601 string and convert to UTC.

    Fails closed by raising ``ValueError`` if a naive timestamp is supplied.
    """
    if value is None:
        if required:
            raise ValueError(f"{field_name} must be a timezone-aware UTC datetime, got None")
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            if required:
                raise ValueError(f"{field_name} must be a valid timestamp, got NaT")
            return None
        if value.tzinfo is None:
            raise ValueError(f"{field_name} must be timezone-aware, got naive Timestamp")
        return cast(datetime, value.tz_convert("UTC").to_pydatetime())
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field_name} must be timezone-aware, got naive datetime")
        return value.astimezone(UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if required:
                raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp")
            return None
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            if required:
                raise ValueError(f"{field_name} is not a valid ISO-8601 timestamp: {value!r}") from exc
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{field_name} must include a timezone offset or 'Z': {value!r}")
        return parsed.astimezone(UTC)
    raise ValueError(f"{field_name} must be a timezone-aware datetime or ISO-8601 string, got {type(value).__name__}")


def _parse_positive_float(value: Any) -> float | None:
    """Return a finite positive float or ``None``; never coerce booleans, NaN, inf, or <= 0."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            parsed = float(text)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) and parsed > 0.0 else None
    if isinstance(value, (int, float, np.integer, np.floating)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed > 0.0 else None
    return None


def _parse_xml_bool(text: str | None) -> bool | None:
    """Parse SEC Form 4 XML boolean text (`1`/`0`/`true`/`false`/`Y`/`N`)."""
    if text is None:
        return None
    cleaned = text.strip().lower()
    if not cleaned:
        return None
    if cleaned in {"1", "true", "yes", "y"}:
        return True
    if cleaned in {"0", "false", "no", "n"}:
        return False
    return None


def _normalize_cik(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return cleaned.zfill(10)
    return cleaned


def _normalize_whitespace(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = " ".join(raw.strip().split())
    return cleaned if cleaned else None


def _local_tag(tag: str) -> str:
    """Strip an optional XML Clark-notation namespace prefix (`{uri}name` -> `name`)."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(element: ET.Element, *path: str) -> ET.Element | None:
    """Find a direct child chain ignoring XML namespaces."""
    current: ET.Element | None = element
    for segment in path:
        if current is None:
            return None
        matched: ET.Element | None = None
        for child in current:
            if _local_tag(child.tag) == segment:
                matched = child
                break
        current = matched
    return current


def _find_children(element: ET.Element, name: str) -> list[ET.Element]:
    """Return all direct children with local tag ``name``."""
    return [child for child in element if _local_tag(child.tag) == name]


def _child_text(element: ET.Element, *path: str) -> str | None:
    node = _find_child(element, *path)
    if node is None or node.text is None:
        return None
    text = node.text.strip()
    return text if text else None


def _child_value_text(element: ET.Element, *path: str) -> str | None:
    """Read `<path>/<value>` when present, falling back to direct `<path>` text."""
    node = _find_child(element, *path)
    if node is None:
        return None
    val_node = _find_child(node, "value")
    if val_node is not None and val_node.text is not None:
        text = val_node.text.strip()
        return text if text else None
    if node.text is not None:
        text = node.text.strip()
        return text if text else None
    return None


def is_ceo_cfo_title(officer_title: str | None) -> bool:
    """Return True iff ``officer_title`` denotes CEO, CFO, Chief Executive, Chief Financial, or President."""
    if not officer_title:
        return False
    cleaned = _normalize_whitespace(officer_title)
    if not cleaned:
        return False
    return _CEO_CFO_TITLE_RE.search(cleaned) is not None


# ---------------------------------------------------------------------------
# A. Form 4 Open-Market Insider Purchase Parser & Rolling 20-Session Features
# ---------------------------------------------------------------------------


def parse_form4_open_market_buys(
    xml_payload: str | bytes,
    *,
    accepted_at_utc: datetime | str | None = None,
    accession_number: str | None = None,
) -> tuple[Form4OpenMarketBuy, ...]:
    """Parse standard SEC Form 4 XML and extract ONLY open-market purchases (`P` / `A`).

    Strictly inspects ``nonDerivativeTransaction`` nodes (ignoring derivative tables and
    holdings) and retains ONLY rows where:
      - ``transactionCoding/transactionCode == "P"`` (open-market or private purchase)
      - ``transactionAmounts/transactionAcquiredDisposedCode/value == "A"`` (acquired)
      - ``transactionCoding/equitySwapInvolved`` is not true
      - ``transactionShares/value`` and ``transactionPricePerShare/value`` are finite and ``> 0``

    Grants (``A``), option exercises (``M``), tax withholdings (``F``), gifts (``G``),
    and sales (``S``) are strictly rejected.
    """
    accepted_dt = _parse_utc_datetime(accepted_at_utc, field_name="accepted_at_utc", required=False)

    if isinstance(xml_payload, bytes):
        try:
            xml_text = xml_payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Form 4 XML bytes could not be decoded as UTF-8") from exc
    elif isinstance(xml_payload, str):
        xml_text = xml_payload
    else:
        raise ValueError(f"xml_payload must be str or bytes, got {type(xml_payload).__name__}")

    if not xml_text.strip():
        raise ValueError("Form 4 XML payload is empty")
    if _UNSAFE_XML_DECL_RE.search(xml_text):
        raise ValueError("Form 4 XML payload contains disallowed DOCTYPE or ENTITY declaration")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"malformed Form 4 XML payload: {exc}") from exc

    doc_type_raw = _child_text(root, "documentType")
    if doc_type_raw is not None:
        doc_type = " ".join(doc_type_raw.strip().upper().split())
        if doc_type not in FORM4_ACCEPTED_DOCUMENT_TYPES:
            return ()

    issuer_cik = _normalize_cik(_child_text(root, "issuer", "issuerCik"))
    issuer_symbol = _normalize_whitespace(_child_text(root, "issuer", "issuerTradingSymbol"))
    if issuer_symbol is not None:
        issuer_symbol = issuer_symbol.upper()

    # Aggregate reportingOwner metadata across joint filers without double-counting transactions.
    owners = _find_children(root, "reportingOwner")
    is_director = False
    is_officer = False
    is_ceo_cfo = False
    primary_owner_cik: str | None = None
    primary_owner_name: str | None = None
    primary_officer_title: str | None = None

    for owner in owners:
        o_cik = _normalize_cik(_child_text(owner, "reportingOwnerId", "rptOwnerCik"))
        o_name = _normalize_whitespace(_child_text(owner, "reportingOwnerId", "rptOwnerName"))
        rel = _find_child(owner, "reportingOwnerRelationship")
        o_dir_raw = _parse_xml_bool(_child_text(rel, "isDirector")) if rel is not None else None
        o_off_raw = _parse_xml_bool(_child_text(rel, "isOfficer")) if rel is not None else None
        o_title = _normalize_whitespace(_child_text(rel, "officerTitle")) if rel is not None else None

        o_dir = bool(o_dir_raw)
        o_off = bool(o_off_raw) if o_off_raw is not None else bool(o_title)
        o_ceo_cfo = (o_off_raw is not False) and is_ceo_cfo_title(o_title)

        is_director = is_director or o_dir
        is_officer = is_officer or o_off
        is_ceo_cfo = is_ceo_cfo or o_ceo_cfo

        # Prefer the executive/officer owner as canonical buyer identity in joint filings.
        if primary_owner_cik is None and o_cik is not None:
            primary_owner_cik = o_cik
        elif o_ceo_cfo and o_cik is not None:
            primary_owner_cik = o_cik

        if primary_owner_name is None and o_name is not None:
            primary_owner_name = o_name
        elif o_ceo_cfo and o_name is not None:
            primary_owner_name = o_name

        if o_title is not None and (primary_officer_title is None or o_ceo_cfo):
            primary_officer_title = o_title

    if primary_owner_cik is not None:
        buyer_id = f"cik:{primary_owner_cik}"
    elif primary_owner_name is not None:
        buyer_id = f"name:{primary_owner_name.upper()}"
    elif accession_number is not None and accession_number.strip():
        buyer_id = f"accn:{accession_number.strip()}"
    else:
        buyer_id = "unknown"

    # Extract strictly nonDerivativeTransaction elements (never derivativeTable).
    tx_nodes: list[ET.Element] = []
    for table in _find_children(root, "nonDerivativeTable"):
        tx_nodes.extend(_find_children(table, "nonDerivativeTransaction"))
    # Also tolerate top-level nonDerivativeTransaction if a compact XML omits nonDerivativeTable.
    tx_nodes.extend(_find_children(root, "nonDerivativeTransaction"))

    buys: list[Form4OpenMarketBuy] = []
    for tx in tx_nodes:
        tx_code_raw = _child_text(tx, "transactionCoding", "transactionCode")
        if tx_code_raw is None or tx_code_raw.strip().upper() != "P":
            continue

        swap_raw = _parse_xml_bool(_child_text(tx, "transactionCoding", "equitySwapInvolved"))
        if swap_raw is True:
            continue

        ad_code_raw = _child_value_text(tx, "transactionAmounts", "transactionAcquiredDisposedCode")
        if ad_code_raw is None or ad_code_raw.strip().upper() != "A":
            continue

        shares = _parse_positive_float(_child_value_text(tx, "transactionAmounts", "transactionShares"))
        price = _parse_positive_float(_child_value_text(tx, "transactionAmounts", "transactionPricePerShare"))
        if shares is None or price is None:
            continue

        usd_value = shares * price
        if not math.isfinite(usd_value) or usd_value <= 0.0:
            continue

        tx_date = _parse_iso_date(_child_value_text(tx, "transactionDate"))
        buys.append(
            Form4OpenMarketBuy(
                buyer_id=buyer_id,
                owner_cik=primary_owner_cik,
                owner_name=primary_owner_name,
                is_director=is_director,
                is_officer=is_officer,
                is_ceo_cfo=is_ceo_cfo,
                officer_title=primary_officer_title,
                transaction_code="P",
                acquired_disposed="A",
                transaction_date=tx_date,
                shares=shares,
                price_per_share=price,
                usd_value=usd_value,
                accepted_at_utc=accepted_dt,
                accession_number=accession_number.strip() if isinstance(accession_number, str) and accession_number.strip() else None,
                issuer_cik=issuer_cik,
                issuer_symbol=issuer_symbol,
            )
        )

    return tuple(buys)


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
        resolved = _parse_utc_datetime(window_start_utc, field_name="window_start_utc", required=True)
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

    # Default: resolve exact XNYS sessions ending on or before ny_decision_date.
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
    """Compute strictly causal rolling 20-session Form 4 open-market insider purchase features.

    Fail-closed rules:
      - When ``form4_queried=False`` or ``buys is None``, all three features return ``None``.
      - Any transaction with ``accepted_at_utc is None`` or ``accepted_at_utc > decision_cutoff_utc``
        is strictly excluded.
      - Any transaction outside ``[window_start_utc, decision_cutoff_utc]``, or not ``P``/``A``,
        or with non-positive/non-finite USD value is strictly excluded.
      - When ``median_dollar_vol_20d`` is ``None``, non-finite, or ``<= 0``,
        ``insider_buy_usd_vs_adv`` returns ``None`` (never ``0.0`` or ``inf``).
    """
    cutoff_utc = _parse_utc_datetime(decision_cutoff_utc, field_name="decision_cutoff_utc", required=True)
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
        accepted = _parse_utc_datetime(buy.accepted_at_utc, field_name="buy.accepted_at_utc", required=True)
        assert accepted is not None
        if accepted > cutoff_utc or accepted < resolved_start:
            continue
        shares = _parse_positive_float(buy.shares)
        price = _parse_positive_float(buy.price_per_share)
        usd_val = _parse_positive_float(buy.usd_value)
        if shares is None or price is None or usd_val is None:
            continue

        unique_buyers.add(buy.buyer_id)
        total_buy_usd += usd_val
        if buy.is_ceo_cfo:
            ceo_cfo_bought = True

    adv = _parse_positive_float(median_dollar_vol_20d)
    buy_usd_vs_adv: float | None = float(total_buy_usd / adv) if adv is not None else None

    return {
        "insider_unique_buyers_20d": float(len(unique_buyers)),
        "insider_buy_usd_vs_adv": buy_usd_vs_adv,
        "ceo_cfo_buy_flag_20d": 1.0 if ceo_cfo_bought else 0.0,
    }


# ---------------------------------------------------------------------------
# B. Dilution, Accounting Distress & Activist 13D Risk Features
# ---------------------------------------------------------------------------


def _parse_item_codes(raw_items: Any) -> frozenset[str]:
    """Extract normalized SEC 8-K item codes from a string or sequence of strings."""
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
    """Normalize a ``SecFilingRecord`` or mapping entry into canonical typed fields."""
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

    available_utc = _parse_utc_datetime(raw_available, field_name="available_at_utc", required=False)
    if available_utc is None:
        return None
    accepted_utc = _parse_utc_datetime(raw_accepted, field_name="accepted_at_utc", required=False)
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
    """Compute trailing 60-calendar-day causal dilution, accounting distress, and 13D features.

    Strictly uses filings with ``decision_cutoff_utc - timedelta(days=lookback_days)
    <= available_at_utc <= decision_cutoff_utc`` (and ``accepted_at_utc <= decision_cutoff_utc``
    when provided). When ``sec_queried=False`` or ``filings is None``, returns ``None`` for all
    four features rather than coercing unqueried SEC coverage to ``0.0``.
    """
    cutoff_utc = _parse_utc_datetime(decision_cutoff_utc, field_name="decision_cutoff_utc", required=True)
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


# ---------------------------------------------------------------------------
# C. Causal Quarterly Fundamental Surprise & Acceleration (SEC company_facts)
# ---------------------------------------------------------------------------


def _extract_single_quarter_series(
    company_facts_payload: Mapping[str, Any],
    *,
    tags: Sequence[tuple[str, str]],
    unit_name: str,
    as_of_date: date,
) -> list[QuarterlyFact]:
    """Extract point-in-time single-quarter (70..110 day) observations filed and ended `<= as_of_date`.

    For each quarter end date, retains the earliest causal filing (`filed <= as_of_date`);
    tag priority breaks same-filing ties. Drops a period fail-closed if the earliest filing
    reports conflicting distinct values for the winning tag and quarter end.
    """
    facts_root = company_facts_payload.get("facts")
    if not isinstance(facts_root, Mapping):
        return []

    target_unit_lower = unit_name.lower()
    # Map end_date -> list of (filed_date, tag_priority, tag_label, start_date, value)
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
            filed_day = _parse_iso_date(row.get("filed"))
            start_day = _parse_iso_date(row.get("start"))
            end_day = _parse_iso_date(row.get("end"))
            if filed_day is None or start_day is None or end_day is None:
                continue
            # Strict point-in-time causality guard: drop future filings and future period ends immediately.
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
        distinct_values = {item[4] for item in chosen}
        if len(distinct_values) != 1:
            # Fail closed on conflicting numbers reported in the same earliest filing.
            continue
        filed_day, _, tag_label, start_day, value = chosen[0]
        series.append(QuarterlyFact(start=start_day, end=end_day, filed=filed_day, value=value, tag=tag_label))

    return series


def _match_year_ago_quarter(series: Sequence[QuarterlyFact], target: QuarterlyFact) -> QuarterlyFact | None:
    """Find the single-quarter observation ~1 year (`335..395` days) prior to ``target.end``."""
    matches = [
        item
        for item in series
        if YOY_MIN_DAYS <= (target.end - item.end).days <= YOY_MAX_DAYS
    ]
    if not matches:
        return None
    return min(matches, key=lambda item: (abs((target.end - item.end).days - 365), -item.end.toordinal()))


def _match_previous_quarter(series: Sequence[QuarterlyFact], target: QuarterlyFact) -> QuarterlyFact | None:
    """Find the immediately preceding single-quarter observation (`70..120` days before ``target.end``)."""
    matches = [
        item
        for item in series
        if PREV_QUARTER_MIN_DAYS <= (target.end - item.end).days <= PREV_QUARTER_MAX_DAYS
    ]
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
    """Seasonal YoY EPS change divided by trailing 4..8 quarter sample std of YoY EPS changes."""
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
    """Compute ``yoy_rev_growth_q0 - yoy_rev_growth_q1`` from contiguous causal quarters."""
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
    """Compute ``gross_margin_q0 - gross_margin_q_minus_4`` using direct GrossProfit or Revenue - CostOfRevenue."""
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

    # Require gross margin to cover the issuer's latest revenue quarter (not an older stale quarter).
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
    """Compute strictly causal quarterly SUE, revenue acceleration, and gross margin YoY delta.

    Uses ONLY single-quarter (``70..110`` calendar-day) facts with ``filed <= as_of_date``
    and ``end <= as_of_date``. Mutating or adding any filing with ``filed > as_of_date``
    produces bit-for-bit identical outputs.
    """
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
