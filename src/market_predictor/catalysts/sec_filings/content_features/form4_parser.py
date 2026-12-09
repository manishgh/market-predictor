"""Strict SEC Form 4 XML parser extracting verified open-market non-derivative purchases."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Final, cast

import numpy as np
import pandas as pd

FORM4_ACCEPTED_DOCUMENT_TYPES: Final[frozenset[str]] = frozenset({"4", "4/A"})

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


@dataclass(frozen=True, slots=True)
class Form4OpenMarketBuy:
    """One verified SEC Form 4 open-market non-derivative stock purchase (``P`` / ``A``)."""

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


def parse_iso_date(value: Any) -> date | None:
    """Strictly parse a ``YYYY-MM-DD`` date string or ``date`` (rejecting ``datetime``)."""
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


def parse_utc_datetime(value: Any, *, field_name: str, required: bool = True) -> datetime | None:
    """Parse a timezone-aware datetime or ISO-8601 string and convert to UTC."""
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


def parse_positive_float(value: Any) -> float | None:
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
    return cleaned.zfill(10) if cleaned.isdigit() else cleaned


def _normalize_whitespace(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = " ".join(raw.strip().split())
    return cleaned if cleaned else None


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _find_child(element: ET.Element, *path: str) -> ET.Element | None:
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
    return [child for child in element if _local_tag(child.tag) == name]


def _child_text(element: ET.Element, *path: str) -> str | None:
    node = _find_child(element, *path)
    if node is None or node.text is None:
        return None
    text = node.text.strip()
    return text if text else None


def _child_value_text(element: ET.Element, *path: str) -> str | None:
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


def parse_form4_open_market_buys(
    xml_payload: str | bytes,
    *,
    accepted_at_utc: datetime | str | None = None,
    accession_number: str | None = None,
) -> tuple[Form4OpenMarketBuy, ...]:
    """Parse standard SEC Form 4 XML and extract ONLY open-market purchases (``P`` / ``A``)."""
    accepted_dt = parse_utc_datetime(accepted_at_utc, field_name="accepted_at_utc", required=False)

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

    tx_nodes: list[ET.Element] = []
    for table in _find_children(root, "nonDerivativeTable"):
        tx_nodes.extend(_find_children(table, "nonDerivativeTransaction"))
    tx_nodes.extend(_find_children(root, "nonDerivativeTransaction"))

    buys: list[Form4OpenMarketBuy] = []
    for tx in tx_nodes:
        tx_code_raw = _child_text(tx, "transactionCoding", "transactionCode")
        if tx_code_raw is None or tx_code_raw.strip().upper() != "P":
            continue
        if _parse_xml_bool(_child_text(tx, "transactionCoding", "equitySwapInvolved")) is True:
            continue
        ad_code_raw = _child_value_text(tx, "transactionAmounts", "transactionAcquiredDisposedCode")
        if ad_code_raw is None or ad_code_raw.strip().upper() != "A":
            continue
        shares = parse_positive_float(_child_value_text(tx, "transactionAmounts", "transactionShares"))
        price = parse_positive_float(_child_value_text(tx, "transactionAmounts", "transactionPricePerShare"))
        if shares is None or price is None:
            continue
        usd_value = shares * price
        if not math.isfinite(usd_value) or usd_value <= 0.0:
            continue
        tx_date = parse_iso_date(_child_value_text(tx, "transactionDate"))
        clean_accn = accession_number.strip() if isinstance(accession_number, str) and accession_number.strip() else None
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
                accession_number=clean_accn,
                issuer_cik=issuer_cik,
                issuer_symbol=issuer_symbol,
            )
        )

    return tuple(buys)


__all__ = [
    "FORM4_ACCEPTED_DOCUMENT_TYPES",
    "Form4OpenMarketBuy",
    "is_ceo_cfo_title",
    "parse_form4_open_market_buys",
    "parse_iso_date",
    "parse_positive_float",
    "parse_utc_datetime",
]
