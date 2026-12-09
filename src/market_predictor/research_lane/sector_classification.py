"""Compatibility facade re-exporting from ``market_predictor.universe.sectors``."""

from __future__ import annotations

from market_predictor.universe.sectors import (
    EXACT_SIC_TO_SECTOR,
    GICS_SECTORS,
    ISSUER_SECTOR_OVERRIDES,
    SIC_RANGE_RULES,
    UNKNOWN_SECTOR,
    VALID_SECTORS,
    ClassificationSource,
    IssuerSectorOverride,
    SectorClassification,
    classify_issuer_sector,
    classify_issuer_sector_with_basis,
    normalize_cik,
    parse_sic_code,
    sic_to_sector,
)

__all__ = [
    "ClassificationSource",
    "EXACT_SIC_TO_SECTOR",
    "GICS_SECTORS",
    "ISSUER_SECTOR_OVERRIDES",
    "IssuerSectorOverride",
    "SIC_RANGE_RULES",
    "SectorClassification",
    "UNKNOWN_SECTOR",
    "VALID_SECTORS",
    "classify_issuer_sector",
    "classify_issuer_sector_with_basis",
    "normalize_cik",
    "parse_sic_code",
    "sic_to_sector",
]
