"""Canonical point-in-time GICS sector classification from SEC SIC codes and dated CIK overrides."""

from __future__ import annotations

from market_predictor.universe.sectors.issuer_overrides import ISSUER_SECTOR_OVERRIDES
from market_predictor.universe.sectors.sector_resolver import (
    classify_issuer_sector,
    classify_issuer_sector_with_basis,
    normalize_cik,
    sic_to_sector,
)
from market_predictor.universe.sectors.sic_mapping import (
    EXACT_SIC_TO_SECTOR,
    GICS_SECTORS,
    SIC_RANGE_RULES,
    UNKNOWN_SECTOR,
    VALID_SECTORS,
    ClassificationSource,
    IssuerSectorOverride,
    SectorClassification,
    parse_sic_code,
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
