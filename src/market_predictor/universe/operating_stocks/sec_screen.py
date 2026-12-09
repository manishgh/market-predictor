"""Point-in-time SEC issuer hygiene screening for US operating common stocks.

Deterministically excludes non-operating and non-US-common securities (ETFs, ETNs,
grantor/commodity trusts, 1940 Act investment companies, 20-F/40-F/IFRS foreign private
issuers, MLPs/limited partnerships, and royalty trusts) as of ``as_of_date``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from typing import Any, Final

import numpy as np

# Explicit classification exclusion reasons
REASON_ETF_OR_COMMODITY_TRUST: Final[str] = "excluded_etf_or_commodity_trust"
REASON_INVESTMENT_COMPANY: Final[str] = "excluded_investment_company"
REASON_FOREIGN_PRIVATE_ISSUER: Final[str] = "excluded_foreign_private_issuer"
REASON_MLP_OR_PARTNERSHIP: Final[str] = "excluded_mlp_or_partnership"
REASON_ROYALTY_TRUST: Final[str] = "excluded_royalty_trust"

# SIC code authorities
ETF_COMMODITY_TRUST_SICS: Final[frozenset[str]] = frozenset({"6221", "6722", "6726"})
ROYALTY_TRUST_SICS: Final[frozenset[str]] = frozenset({"6792"})
MLP_CANDIDATE_SICS: Final[frozenset[str]] = frozenset({"1311", "4610", "4922"})

# SEC form sets (uppercase normalized)
INVESTMENT_COMPANY_FORMS: Final[frozenset[str]] = frozenset({
    "N-CSR",
    "N-CSR/A",
    "N-CSRS",
    "N-CSRS/A",
    "N-PORT",
    "N-PORT/A",
    "N-PORT-P",
    "N-PORT-P/A",
    "485BPOS",
    "485APOS",
    "N-1A",
    "N-1A/A",
    "N-CEN",
    "N-CEN/A",
    "N-Q",
    "N-Q/A",
    "N-2",
    "N-2/A",
})
FOREIGN_PRIVATE_ISSUER_ANNUAL_FORMS: Final[frozenset[str]] = frozenset({
    "20-F",
    "20-F/A",
    "40-F",
    "40-F/A",
})
FOREIGN_PRIVATE_ISSUER_FORMS: Final[frozenset[str]] = frozenset({
    "20-F",
    "20-F/A",
    "40-F",
    "40-F/A",
    "6-K",
    "6-K/A",
})
DOMESTIC_OPERATING_FORMS: Final[frozenset[str]] = frozenset({
    "10-K",
    "10-K/A",
    "10-Q",
    "10-Q/A",
})

_NON_OPERATING_ENTITY_TYPES: Final[frozenset[str]] = frozenset({
    "etf",
    "etn",
    "fund",
    "grantor_trust",
    "investment_company",
})
_PARTNERSHIP_ENTITY_TYPES: Final[frozenset[str]] = frozenset({
    "mlp",
    "limited_partnership",
    "partnership",
})

_ETF_OR_COMMODITY_TRUST_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:ETF|ETN|EXCHANGE[\s-]TRADED)\b"
    r"|\bGRANTOR\s+TRUST\b"
    r"|\b(?:GOLD|SILVER|PLATINUM|PALLADIUM|BITCOIN|ETHER|CRYPTO|COMMODITY|CURRENCY|BULLION)\s+(?:ETF\s+)?TRUST\b"
    r"|\b(?:OIL|NATURAL\s+GAS|AGRICULTURE|COMMODITY\s+INDEX|US\s+DOLLAR\s+INDEX)\b.*\bFUND\b"
    r"|\b(?:SPDR|ISHARES|PROSHARES|GRAYSCALE|WISDOMTREE|VANECK)\b.*\b(?:TRUST|ETF|FUND)\b"
    r"|\bINVESCO\s+DB\b"
    r"|\b(?:SECURED\s+LENDING|CLOSED[\s-]END|INCOME|OPPORTUNITY)\s+FUND\b"
    r")",
    re.IGNORECASE,
)
_ROYALTY_TRUST_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ROYALTY|MINERAL|LIQUIDATING)\s+TRUST\b",
    re.IGNORECASE,
)
_MLP_OR_LP_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"(?:,\s*|\s+)(?:L\.?\s*P\.?|LIMITED\s+PARTNERSHIP|MASTER\s+LIMITED\s+PARTNERSHIP)\s*$"
    r"|\b(?:LIMITED\s+PARTNERSHIP|MASTER\s+LIMITED\s+PARTNERSHIP)\b"
    r"|\bPARTNERS(?:,\s*|\s+)L\.?\s*P\.?(?:\s*$|\b)"
    r")",
    re.IGNORECASE,
)
_CORPORATE_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|PLC)\b",
    re.IGNORECASE,
)


def parse_iso_date(value: Any) -> date | None:
    """Strictly parse a ``date`` or ``YYYY-MM-DD`` string; reject datetimes and malformed strings."""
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


def normalize_sic(sic: str | int | None) -> str:
    if sic is None or isinstance(sic, bool):
        return ""
    text = str(sic).strip()
    if not text:
        return ""
    if text.isdigit():
        return text.zfill(4)
    return text


def normalize_entity_name(name: str | None) -> str:
    if not isinstance(name, str):
        return ""
    cleaned = name.replace("\u00ae", " ").replace("\u2122", " ").replace("\xa0", " ")
    return " ".join(cleaned.split())


def normalize_positive_float(value: Any) -> float | None:
    """Return a finite positive float or ``None``; never coerce booleans, NaN, inf, or <= 0."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        return None
    return result


def _extract_causal_forms_from_company_facts(
    company_facts_payload: Mapping[str, Any],
    as_of_date: date | None,
) -> tuple[list[tuple[str, date]], date | None]:
    """Extract causal ``(form, filed_date)`` pairs and latest ``ifrs-full`` filing date."""
    dated_forms: list[tuple[str, date]] = []
    latest_ifrs: date | None = None
    facts = company_facts_payload.get("facts")
    if not isinstance(facts, Mapping):
        return dated_forms, latest_ifrs
    for taxonomy, concepts in facts.items():
        if not isinstance(concepts, Mapping):
            continue
        is_ifrs = str(taxonomy).strip().lower() == "ifrs-full"
        for concept_obj in concepts.values():
            if not isinstance(concept_obj, Mapping):
                continue
            units = concept_obj.get("units")
            if not isinstance(units, Mapping):
                continue
            for rows in units.values():
                if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                    continue
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    filed_day = parse_iso_date(row.get("filed"))
                    if filed_day is None:
                        continue
                    if as_of_date is not None and filed_day > as_of_date:
                        continue
                    if is_ifrs and (latest_ifrs is None or filed_day > latest_ifrs):
                        latest_ifrs = filed_day
                    raw_form = row.get("form")
                    if isinstance(raw_form, str) and raw_form.strip():
                        dated_forms.append((raw_form.strip().upper(), filed_day))
    return dated_forms, latest_ifrs


def _extract_causal_forms_from_submissions(
    submissions_payload: Mapping[str, Any],
    as_of_date: date | None,
) -> list[tuple[str, date]]:
    """Extract causal ``(form, filed_date)`` pairs from SEC EDGAR submissions JSON."""
    dated_forms: list[tuple[str, date]] = []
    filings = submissions_payload.get("filings")
    if not isinstance(filings, Mapping):
        return dated_forms
    recent = filings.get("recent")
    if not isinstance(recent, Mapping):
        return dated_forms
    forms = recent.get("form")
    dates = recent.get("filingDate")
    if not isinstance(forms, Sequence) or isinstance(forms, (str, bytes)):
        return dated_forms
    if not isinstance(dates, Sequence) or isinstance(dates, (str, bytes)):
        return dated_forms
    for raw_form, raw_date in zip(forms, dates, strict=False):
        filed_day = parse_iso_date(raw_date)
        if filed_day is None:
            continue
        if as_of_date is not None and filed_day > as_of_date:
            continue
        if isinstance(raw_form, str) and raw_form.strip():
            dated_forms.append((raw_form.strip().upper(), filed_day))
    return dated_forms


def classify_us_operating_common_stock(
    *,
    entity_name: str | None = None,
    sic: str | int | None = None,
    sec_forms: Iterable[str] | None = None,
    dated_sec_forms: Iterable[tuple[str, date | str]] | None = None,
    company_facts_payload: Mapping[str, Any] | None = None,
    submissions_payload: Mapping[str, Any] | None = None,
    as_of_date: date | None = None,
    entity_type: str | None = None,
    is_partnership: bool | None = None,
) -> tuple[bool, str | None]:
    """Deterministically classify whether an issuer is a US operating common stock as of ``as_of_date``.

    Returns ``(is_eligible, exclusion_reason)`` where ``exclusion_reason`` is ``None`` iff eligible.
    """
    resolved_name = normalize_entity_name(entity_name)
    if not resolved_name and isinstance(submissions_payload, Mapping):
        resolved_name = normalize_entity_name(
            submissions_payload.get("name") if isinstance(submissions_payload.get("name"), str) else None
        )
    if not resolved_name and isinstance(company_facts_payload, Mapping):
        resolved_name = normalize_entity_name(
            company_facts_payload.get("entityName")
            if isinstance(company_facts_payload.get("entityName"), str)
            else None
        )

    resolved_sic = normalize_sic(sic)
    if not resolved_sic and isinstance(submissions_payload, Mapping):
        resolved_sic = normalize_sic(submissions_payload.get("sic"))

    resolved_entity_type = (entity_type or "").strip().lower()
    if not resolved_entity_type and isinstance(submissions_payload, Mapping):
        raw_et = submissions_payload.get("entityType")
        if isinstance(raw_et, str):
            resolved_entity_type = raw_et.strip().lower()

    causal_dated_forms: list[tuple[str, date]] = []
    if dated_sec_forms is not None:
        for raw_form, raw_filed in dated_sec_forms:
            filed_day = parse_iso_date(raw_filed)
            if filed_day is None:
                continue
            if as_of_date is not None and filed_day > as_of_date:
                continue
            if isinstance(raw_form, str) and raw_form.strip():
                causal_dated_forms.append((raw_form.strip().upper(), filed_day))

    latest_ifrs_date: date | None = None
    if isinstance(company_facts_payload, Mapping):
        cf_forms, latest_ifrs_date = _extract_causal_forms_from_company_facts(company_facts_payload, as_of_date)
        causal_dated_forms.extend(cf_forms)
    if isinstance(submissions_payload, Mapping):
        causal_dated_forms.extend(_extract_causal_forms_from_submissions(submissions_payload, as_of_date))

    undated_forms: set[str] = set()
    if sec_forms is not None:
        for raw_form in sec_forms:
            if isinstance(raw_form, str) and raw_form.strip():
                undated_forms.add(raw_form.strip().upper())

    all_observed_forms = undated_forms | {form for form, _ in causal_dated_forms}

    if resolved_entity_type in _NON_OPERATING_ENTITY_TYPES:
        return False, REASON_ETF_OR_COMMODITY_TRUST
    if resolved_sic in ETF_COMMODITY_TRUST_SICS:
        return False, REASON_ETF_OR_COMMODITY_TRUST
    if all_observed_forms & INVESTMENT_COMPANY_FORMS:
        return False, REASON_INVESTMENT_COMPANY
    if resolved_name and _ETF_OR_COMMODITY_TRUST_NAME_RE.search(resolved_name):
        return False, REASON_ETF_OR_COMMODITY_TRUST

    latest_fpi_date = max(
        (filed for form, filed in causal_dated_forms if form in FOREIGN_PRIVATE_ISSUER_FORMS),
        default=None,
    )
    latest_dom_date = max(
        (filed for form, filed in causal_dated_forms if form in DOMESTIC_OPERATING_FORMS),
        default=None,
    )
    if latest_fpi_date is not None and (latest_dom_date is None or latest_fpi_date >= latest_dom_date):
        return False, REASON_FOREIGN_PRIVATE_ISSUER
    if latest_ifrs_date is not None and (latest_dom_date is None or latest_ifrs_date >= latest_dom_date):
        return False, REASON_FOREIGN_PRIVATE_ISSUER
    if undated_forms & FOREIGN_PRIVATE_ISSUER_ANNUAL_FORMS and latest_dom_date is None:
        return False, REASON_FOREIGN_PRIVATE_ISSUER
    if (
        (undated_forms & FOREIGN_PRIVATE_ISSUER_FORMS)
        and not (undated_forms & DOMESTIC_OPERATING_FORMS)
        and latest_dom_date is None
    ):
        return False, REASON_FOREIGN_PRIVATE_ISSUER

    if resolved_sic in ROYALTY_TRUST_SICS:
        return False, REASON_ROYALTY_TRUST
    if resolved_name and _ROYALTY_TRUST_NAME_RE.search(resolved_name):
        return False, REASON_ROYALTY_TRUST

    if is_partnership is True or resolved_entity_type in _PARTNERSHIP_ENTITY_TYPES:
        return False, REASON_MLP_OR_PARTNERSHIP
    if resolved_name and _MLP_OR_LP_NAME_RE.search(resolved_name):
        return False, REASON_MLP_OR_PARTNERSHIP
    if (
        resolved_sic in MLP_CANDIDATE_SICS
        and resolved_name
        and re.search(r"\bPARTNERS\b", resolved_name, re.IGNORECASE)
        and not _CORPORATE_SUFFIX_RE.search(resolved_name)
    ):
        return False, REASON_MLP_OR_PARTNERSHIP

    return True, None


__all__ = [
    "DOMESTIC_OPERATING_FORMS",
    "ETF_COMMODITY_TRUST_SICS",
    "FOREIGN_PRIVATE_ISSUER_ANNUAL_FORMS",
    "FOREIGN_PRIVATE_ISSUER_FORMS",
    "INVESTMENT_COMPANY_FORMS",
    "MLP_CANDIDATE_SICS",
    "REASON_ETF_OR_COMMODITY_TRUST",
    "REASON_FOREIGN_PRIVATE_ISSUER",
    "REASON_INVESTMENT_COMPANY",
    "REASON_MLP_OR_PARTNERSHIP",
    "REASON_ROYALTY_TRUST",
    "ROYALTY_TRUST_SICS",
    "classify_us_operating_common_stock",
    "normalize_entity_name",
    "normalize_positive_float",
    "normalize_sic",
    "parse_iso_date",
]
