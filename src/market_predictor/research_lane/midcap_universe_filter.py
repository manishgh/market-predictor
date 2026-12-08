"""Point-in-time US operating common-stock classifier and mid-cap liquidity filter (`WP-A1`).

Provides strictly causal, fail-closed hygiene and liquidity screening for the
`mid_small_ex_sp500` research cohort:
  1. Excludes non-operating / non-US-common securities (ETFs, grantor/commodity trusts,
     ETNs, 1940 Act investment companies, 20-F/40-F foreign private issuers, MLPs /
     limited partnerships, and royalty trusts) with explicit exclusion reasons.
  2. Extracts latest point-in-time common share count strictly from SEC `company_facts`
     filings with `filed <= as_of_date` and `end <= as_of_date`, failing closed when
     filing dates are missing, malformed, future, non-positive, or ambiguous.
  3. Evaluates configurable point-in-time price, 20-day median dollar volume, and
     market-capitalization floors (default `$5.00`, `$15M` ADV, `$2B` market cap;
     cleanly configurable for `$5B` sensitivity), failing closed on missing/NaN inputs.
  4. Audits exact eligible/excluded counts and shares against the full original
     denominator (`AGENTS.md` §1 & §4.4).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final

import numpy as np

DEFAULT_MIN_PRICE_USD: Final[float] = 5.0
DEFAULT_MIN_ADV_USD: Final[float] = 15_000_000.0
DEFAULT_MIN_MARKET_CAP_USD: Final[float] = 2_000_000_000.0
SENSITIVITY_MIN_MARKET_CAP_USD: Final[float] = 5_000_000_000.0
ADV_WINDOW_SESSIONS: Final[int] = 20

# Explicit classification exclusion reasons
REASON_ETF_OR_COMMODITY_TRUST: Final[str] = "excluded_etf_or_commodity_trust"
REASON_INVESTMENT_COMPANY: Final[str] = "excluded_investment_company"
REASON_FOREIGN_PRIVATE_ISSUER: Final[str] = "excluded_foreign_private_issuer"
REASON_MLP_OR_PARTNERSHIP: Final[str] = "excluded_mlp_or_partnership"
REASON_ROYALTY_TRUST: Final[str] = "excluded_royalty_trust"

# Explicit fail-closed missingness / floor exclusion reasons
REASON_MISSING_OR_INVALID_PRICE: Final[str] = "missing_or_invalid_unadjusted_close"
REASON_BELOW_MIN_PRICE: Final[str] = "below_min_price_usd"
REASON_MISSING_OR_INVALID_ADV: Final[str] = "missing_or_invalid_median_dollar_volume_20d"
REASON_BELOW_MIN_ADV: Final[str] = "below_min_adv_usd"
REASON_MISSING_OR_INVALID_SHARES: Final[str] = "missing_or_invalid_causal_shares"
REASON_BELOW_MIN_MARKET_CAP: Final[str] = "below_min_market_cap_usd"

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

PRIMARY_SHARE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)
FALLBACK_SHARE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
)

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


@dataclass(frozen=True)
class CausalShareCount:
    """Point-in-time common share count verified from SEC `company_facts`."""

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


def _parse_iso_date(value: Any) -> date | None:
    """Strictly parse a `date` or `YYYY-MM-DD` string; reject datetimes and malformed strings."""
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


def _normalize_sic(sic: str | int | None) -> str:
    if sic is None or isinstance(sic, bool):
        return ""
    text = str(sic).strip()
    if not text:
        return ""
    if text.isdigit():
        return text.zfill(4)
    return text


def _normalize_entity_name(name: str | None) -> str:
    if not isinstance(name, str):
        return ""
    cleaned = name.replace("\u00ae", " ").replace("\u2122", " ").replace("\xa0", " ")
    return " ".join(cleaned.split())


def _normalize_positive_float(value: Any) -> float | None:
    """Return a finite positive float or `None`; never coerce booleans, NaN, inf, or <= 0."""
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
    """Extract causal `(form, filed_date)` pairs and latest `ifrs-full` filing date."""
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
                    filed_day = _parse_iso_date(row.get("filed"))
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
    """Extract causal `(form, filed_date)` pairs from SEC EDGAR submissions JSON."""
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
        filed_day = _parse_iso_date(raw_date)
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
    """Deterministically classify whether an issuer is a US operating common stock as of `as_of_date`.

    Excludes:
      - ETFs, ETNs, commodity pools, grantor trusts, and 1940 Act investment companies
        (SIC `6221`/`6722`/`6726`, investment-company forms `N-CSR`/`N-PORT`/`485BPOS`/`N-1A`/`N-2`,
        or explicit trust/ETF/fund entity indicators).
      - Foreign private issuers (`20-F`/`40-F`/`6-K` active filers or `ifrs-full` filers not
        superseded by a newer domestic `10-K`/`10-Q` filed on or before `as_of_date`).
      - Royalty trusts (SIC `6792` or explicit royalty/mineral/liquidating trust names).
      - Master Limited Partnerships and limited partnerships (explicit partnership flag, LP /
        Limited Partnership entity suffixes, or SIC `1311`/`4610`/`4922` partnership entities).

    Returns `(is_eligible, exclusion_reason)` where `exclusion_reason` is `None` iff eligible.
    """
    resolved_name = _normalize_entity_name(entity_name)
    if not resolved_name and isinstance(submissions_payload, Mapping):
        resolved_name = _normalize_entity_name(
            submissions_payload.get("name") if isinstance(submissions_payload.get("name"), str) else None
        )
    if not resolved_name and isinstance(company_facts_payload, Mapping):
        resolved_name = _normalize_entity_name(
            company_facts_payload.get("entityName") if isinstance(company_facts_payload.get("entityName"), str) else None
        )

    resolved_sic = _normalize_sic(sic)
    if not resolved_sic and isinstance(submissions_payload, Mapping):
        resolved_sic = _normalize_sic(submissions_payload.get("sic"))

    resolved_entity_type = (entity_type or "").strip().lower()
    if not resolved_entity_type and isinstance(submissions_payload, Mapping):
        raw_et = submissions_payload.get("entityType")
        if isinstance(raw_et, str):
            resolved_entity_type = raw_et.strip().lower()

    causal_dated_forms: list[tuple[str, date]] = []
    if dated_sec_forms is not None:
        for raw_form, raw_filed in dated_sec_forms:
            filed_day = _parse_iso_date(raw_filed)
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

    # 1. ETFs, grantor/commodity trusts, ETNs, and 1940 Act investment companies
    if resolved_entity_type in _NON_OPERATING_ENTITY_TYPES:
        return False, REASON_ETF_OR_COMMODITY_TRUST
    if resolved_sic in ETF_COMMODITY_TRUST_SICS:
        return False, REASON_ETF_OR_COMMODITY_TRUST
    if all_observed_forms & INVESTMENT_COMPANY_FORMS:
        return False, REASON_INVESTMENT_COMPANY
    if resolved_name and _ETF_OR_COMMODITY_TRUST_NAME_RE.search(resolved_name):
        return False, REASON_ETF_OR_COMMODITY_TRUST

    # 2. Foreign private issuers (20-F / 40-F / 6-K / IFRS), evaluated point-in-time when dated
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

    # 3. Royalty trusts
    if resolved_sic in ROYALTY_TRUST_SICS:
        return False, REASON_ROYALTY_TRUST
    if resolved_name and _ROYALTY_TRUST_NAME_RE.search(resolved_name):
        return False, REASON_ROYALTY_TRUST

    # 4. Master Limited Partnerships and limited partnerships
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


def latest_causal_common_shares_record(
    company_facts_payload: Mapping[str, Any] | None,
    as_of_date: date,
    *,
    allow_weighted_average_fallback: bool = True,
) -> CausalShareCount | None:
    """Return the latest causal common share-count record filed on or before `as_of_date`.

    Strictly requires every accepted fact to have:
      - a valid ISO `filed` date with `filed <= as_of_date`,
      - a valid ISO `end` date with `end <= as_of_date`,
      - a finite strictly positive `val` under unit `"shares"`.

    Fails closed (`None`) when `filed` is missing or future, when no positive observation exists,
    or when the latest `(end_date, filed_date)` reports conflicting distinct share counts.
    """
    as_of = _parse_iso_date(as_of_date)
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
            filed_day = _parse_iso_date(row.get("filed"))
            end_day = _parse_iso_date(row.get("end"))
            if filed_day is None or end_day is None:
                continue
            if filed_day > as_of or end_day > as_of:
                continue
            start_day = _parse_iso_date(row.get("start"))
            if start_day is not None and start_day > end_day:
                continue
            val = _normalize_positive_float(row.get("val"))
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
    """Return the latest causal common share count filed on or before `as_of_date`, or `None`."""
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
    """Compute trailing `window`-session median dollar volume; fail closed to `None` on missing/invalid data."""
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
    """Evaluate strictly causal, fail-closed mid-cap liquid US common-stock eligibility.

    Requires all four gates to pass:
      (a) `classify_us_operating_common_stock(...)` returns `(True, None)`
      (b) finite `unadjusted_close >= min_price_usd` (default `$5.00`)
      (c) finite `median_dollar_volume_20d >= min_adv_usd` (default `$15,000,000`)
      (d) finite `market_cap_usd = unadjusted_close * causal_common_shares >= min_market_cap_usd`
          (default `$2,000,000,000`; configurable for `$5,000,000,000` sensitivity)

    Missing, `None`, `NaN`, or non-positive price, shares, or ADV always fail closed with an
    explicit exclusion reason and are never coerced to `0`.
    """
    for label, threshold in (
        ("min_price_usd", min_price_usd),
        ("min_adv_usd", min_adv_usd),
        ("min_market_cap_usd", min_market_cap_usd),
    ):
        if _normalize_positive_float(threshold) is None:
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

    clean_price = _normalize_positive_float(unadjusted_close)
    clean_adv = _normalize_positive_float(median_dollar_volume_20d)

    clean_shares: float | None
    if isinstance(causal_common_shares, CausalShareCount):
        clean_shares = _normalize_positive_float(causal_common_shares.shares)
    elif causal_common_shares is not None:
        clean_shares = _normalize_positive_float(causal_common_shares)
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
    "DOMESTIC_OPERATING_FORMS",
    "ETF_COMMODITY_TRUST_SICS",
    "FALLBACK_SHARE_TAGS",
    "FOREIGN_PRIVATE_ISSUER_ANNUAL_FORMS",
    "FOREIGN_PRIVATE_ISSUER_FORMS",
    "INVESTMENT_COMPANY_FORMS",
    "MLP_CANDIDATE_SICS",
    "MidcapEligibilityDecision",
    "PRIMARY_SHARE_TAGS",
    "REASON_BELOW_MIN_ADV",
    "REASON_BELOW_MIN_MARKET_CAP",
    "REASON_BELOW_MIN_PRICE",
    "REASON_ETF_OR_COMMODITY_TRUST",
    "REASON_FOREIGN_PRIVATE_ISSUER",
    "REASON_INVESTMENT_COMPANY",
    "REASON_MISSING_OR_INVALID_ADV",
    "REASON_MISSING_OR_INVALID_PRICE",
    "REASON_MISSING_OR_INVALID_SHARES",
    "REASON_MLP_OR_PARTNERSHIP",
    "REASON_ROYALTY_TRUST",
    "ROYALTY_TRUST_SICS",
    "SENSITIVITY_MIN_MARKET_CAP_USD",
    "classify_us_operating_common_stock",
    "compute_median_dollar_volume_20d",
    "evaluate_midcap_liquid_eligibility",
    "latest_causal_common_shares",
    "latest_causal_common_shares_record",
    "summarize_midcap_filter_counts",
]
