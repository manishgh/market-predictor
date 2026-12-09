"""Point-in-time GICS sector resolver combining dated CIK overrides and SEC SIC mappings."""

from __future__ import annotations

from datetime import date, datetime

from market_predictor.universe.sectors.issuer_overrides import ISSUER_SECTOR_OVERRIDES
from market_predictor.universe.sectors.sic_mapping import (
    EXACT_SIC_TO_SECTOR,
    SIC_RANGE_RULES,
    UNKNOWN_SECTOR,
    IssuerSectorOverride,
    SectorClassification,
    parse_sic_code,
)


def normalize_cik(value: str | int | None) -> str | None:
    """Normalize a CIK or ``cik:0001070985[:ticker:...]`` security_id to a 10-digit canonical CIK."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        if value <= 0 or value > 9_999_999_999:
            return None
        return str(value).zfill(10)
    raw = value.strip()
    if not raw:
        return None
    lower = raw.lower()
    if lower.startswith("cik:"):
        raw = raw[4:].split(":", 1)[0].strip()
    if not raw.isdigit() or len(raw) > 10:
        return None
    if int(raw) <= 0:
        return None
    return raw.zfill(10)


def _coerce_as_of_date(as_of_date: date | datetime | str | None) -> date | None:
    """Coerce an optional ``as_of_date`` into ``datetime.date``; raise ``ValueError`` on invalid input."""
    if as_of_date is None:
        return None
    if isinstance(as_of_date, datetime):
        return as_of_date.date()
    if isinstance(as_of_date, date):
        return as_of_date
    text = as_of_date.strip()
    if not text:
        return None
    if len(text) >= 10:
        return date.fromisoformat(text[:10])
    raise ValueError(f"Invalid as_of_date value: {as_of_date!r}")


def _resolve_issuer_override(
    canonical_cik: str | None,
    as_of_date: date | None,
) -> IssuerSectorOverride | None:
    """Return the latest active dated issuer override with ``effective_from <= as_of_date``."""
    if canonical_cik is None:
        return None
    entries = ISSUER_SECTOR_OVERRIDES.get(canonical_cik)
    if not entries:
        return None
    if as_of_date is None:
        return entries[-1]
    active: IssuerSectorOverride | None = None
    for entry in entries:
        if entry.effective_from <= as_of_date:
            active = entry
        else:
            break
    return active


def classify_issuer_sector_with_basis(
    sic_value: str | int | float | None,
    *,
    cik: str | int | None = None,
    as_of_date: date | datetime | str | None = None,
) -> SectorClassification:
    """Classify an issuer into a canonical GICS sector (or ``"Unknown"``) with auditable rule provenance.

    Precedence:
    1. Dated point-in-time issuer override in ``ISSUER_SECTOR_OVERRIDES`` matching ``cik`` with
       ``effective_from <= as_of_date`` (or latest override if ``as_of_date`` is omitted).
    2. Exact 4-digit SEC SIC mapping in ``EXACT_SIC_TO_SECTOR``.
    3. Ordered 4-digit SEC SIC range mapping in ``SIC_RANGE_RULES``.
    4. Explicit ``"Unknown"`` when SIC is missing, malformed, or unmapped (e.g., 9995/9999).
    """
    canonical_cik = normalize_cik(cik)
    resolved_date = _coerce_as_of_date(as_of_date)
    sic_code = parse_sic_code(sic_value)

    override = _resolve_issuer_override(canonical_cik, resolved_date)
    if override is not None:
        return SectorClassification(
            sector=override.sector,
            source="dated_issuer_override",
            sic_code=sic_code,
            cik=canonical_cik,
            as_of_date=resolved_date,
            rule_detail=(
                f"cik={override.cik} ({override.ticker_hint}) effective_from={override.effective_from.isoformat()}: "
                f"{override.basis}"
            ),
        )

    if sic_code is None:
        return SectorClassification(
            sector=UNKNOWN_SECTOR,
            source="unknown",
            sic_code=None,
            cik=canonical_cik,
            as_of_date=resolved_date,
            rule_detail="missing_or_invalid_sic",
        )

    exact = EXACT_SIC_TO_SECTOR.get(sic_code)
    if exact is not None:
        sector, desc = exact
        return SectorClassification(
            sector=sector,
            source="sic_exact",
            sic_code=sic_code,
            cik=canonical_cik,
            as_of_date=resolved_date,
            rule_detail=desc,
        )

    for rule in SIC_RANGE_RULES:
        if rule.low <= sic_code <= rule.high:
            return SectorClassification(
                sector=rule.sector,
                source="sic_range",
                sic_code=sic_code,
                cik=canonical_cik,
                as_of_date=resolved_date,
                rule_detail=rule.description,
            )

    return SectorClassification(
        sector=UNKNOWN_SECTOR,
        source="unknown",
        sic_code=sic_code,
        cik=canonical_cik,
        as_of_date=resolved_date,
        rule_detail=f"unmapped_sic_{sic_code:04d}",
    )


def classify_issuer_sector(
    sic_value: str | int | float | None,
    *,
    cik: str | int | None = None,
    as_of_date: date | datetime | str | None = None,
) -> str:
    """Return the canonical GICS sector name (or ``"Unknown"``) for an issuer as of ``as_of_date``."""
    return classify_issuer_sector_with_basis(
        sic_value,
        cik=cik,
        as_of_date=as_of_date,
    ).sector


def sic_to_sector(sic_value: str | int | float | None) -> str:
    """Pure SIC-only convenience wrapper delegating to ``classify_issuer_sector`` (never defaults to Industrials)."""
    return classify_issuer_sector(sic_value)


__all__ = [
    "ISSUER_SECTOR_OVERRIDES",
    "IssuerSectorOverride",
    "SectorClassification",
    "classify_issuer_sector",
    "classify_issuer_sector_with_basis",
    "normalize_cik",
    "parse_sic_code",
    "sic_to_sector",
]
