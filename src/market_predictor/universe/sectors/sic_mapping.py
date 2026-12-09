"""Canonical GICS sector vocabulary and 4-digit SEC SIC exact/range mapping tables.

Design invariants:
1. Canonical vocabulary: strictly the 11 GICS equity sector names plus explicit ``"Unknown"``.
2. Fail-closed missingness: missing, empty, non-numeric, out-of-range, or unmapped SIC codes
   return ``"Unknown"`` — never silently defaulted to ``"Industrials"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Final, Literal

GICS_SECTORS: Final[tuple[str, ...]] = (
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
)

UNKNOWN_SECTOR: Final[str] = "Unknown"
VALID_SECTORS: Final[frozenset[str]] = frozenset((*GICS_SECTORS, UNKNOWN_SECTOR))

ClassificationSource = Literal["dated_issuer_override", "sic_exact", "sic_range", "unknown"]


@dataclass(frozen=True, slots=True)
class IssuerSectorOverride:
    """One dated, documentary issuer-level GICS sector assignment keyed by canonical 10-digit CIK."""

    cik: str
    ticker_hint: str
    effective_from: date
    sector: str
    basis: str

    def __post_init__(self) -> None:
        if len(self.cik) != 10 or not self.cik.isdigit():
            raise ValueError(f"IssuerSectorOverride.cik must be a 10-digit string, got {self.cik!r}")
        if self.sector not in GICS_SECTORS:
            raise ValueError(f"IssuerSectorOverride.sector must be a canonical GICS sector, got {self.sector!r}")
        if not self.basis.strip():
            raise ValueError("IssuerSectorOverride.basis must be a non-empty documentary rationale")


@dataclass(frozen=True, slots=True)
class SectorClassification:
    """Auditable GICS sector classification result with provenance of the matched rule."""

    sector: str
    source: ClassificationSource
    sic_code: int | None
    cik: str | None
    as_of_date: date | None
    rule_detail: str


@dataclass(frozen=True, slots=True)
class _SicRangeRule:
    """Inclusive 4-digit SEC SIC numeric range mapped to one canonical GICS sector."""

    low: int
    high: int
    sector: str
    description: str


EXACT_SIC_TO_SECTOR: Final[dict[int, tuple[str, str]]] = {
    1531: ("Consumer Discretionary", "SIC 1531 Operative Builders (Homebuilding)"),
    2451: ("Consumer Discretionary", "SIC 2451 Mobile / Manufactured Homes (Homebuilding)"),
    3011: ("Consumer Discretionary", "SIC 3011 Tires and Inner Tubes (Auto Components)"),
    3021: ("Consumer Discretionary", "SIC 3021 Rubber and Plastics Footwear (Apparel/Footwear)"),
    3140: ("Consumer Discretionary", "SIC 3140 Footwear, Except Rubber (Apparel/Footwear)"),
    3651: ("Consumer Discretionary", "SIC 3651 Household Audio and Video Equipment"),
    3652: ("Consumer Discretionary", "SIC 3652 Phonograph Records and Prerecorded Media"),
    3751: ("Consumer Discretionary", "SIC 3751 Motorcycles, Bicycles, and Parts"),
    3790: ("Consumer Discretionary", "SIC 3790 Miscellaneous Transportation Equipment (Recreational Vehicles)"),
    3792: ("Consumer Discretionary", "SIC 3792 Travel Trailers and Campers"),
    3799: ("Consumer Discretionary", "SIC 3799 Transportation Equipment, NEC (Powersports/RVs)"),
    8351: ("Consumer Discretionary", "SIC 8351 Child Day Care Services (Diversified Consumer Services)"),
    5912: ("Consumer Staples", "SIC 5912 Drug Stores and Proprietary Stores"),
    3533: ("Energy", "SIC 3533 Oil and Gas Field Machinery and Equipment"),
    4922: ("Energy", "SIC 4922 Natural Gas Transmission (Midstream Pipelines)"),
    5171: ("Energy", "SIC 5171 Petroleum Bulk Stations and Terminals"),
    5172: ("Energy", "SIC 5172 Petroleum and Petroleum Products Wholesalers"),
    3826: ("Health Care", "SIC 3826 Laboratory Analytical Instruments (Life Sciences Tools)"),
    5047: ("Health Care", "SIC 5047 Medical, Dental, and Hospital Equipment Wholesale"),
    5122: ("Health Care", "SIC 5122 Drugs, Drug Proprietaries, and Druggists' Sundries Wholesale"),
    6324: ("Health Care", "SIC 6324 Hospital and Medical Service Plans (Managed Health Care)"),
    8731: ("Health Care", "SIC 8731 Commercial Physical and Biological Research (CRO/Life Sciences)"),
    8734: ("Health Care", "SIC 8734 Testing Laboratories (Clinical Diagnostics)"),
    2750: ("Industrials", "SIC 2750 Commercial Printing"),
    2780: ("Industrials", "SIC 2780 Blankbooks, Looseleaf Binders, and Bookbinding"),
    3579: ("Industrials", "SIC 3579 Office Machines, NEC (Commercial Equipment/Mailing)"),
    3812: ("Industrials", "SIC 3812 Search, Detection, Navigation, Guidance Systems (Aerospace/Defense)"),
    3861: ("Industrials", "SIC 3861 Photographic Equipment and Supplies"),
    7510: ("Industrials", "SIC 7510 Automotive Rental and Leasing (Ground Transportation)"),
    5045: ("Information Technology", "SIC 5045 Computers, Peripherals, and Software Wholesale (Tech Distributors)"),
    5065: ("Information Technology", "SIC 5065 Electronic Parts and Equipment Wholesale (Tech Distributors)"),
    3411: ("Materials", "SIC 3411 Metal Cans (Metal & Glass Packaging)"),
    3412: ("Materials", "SIC 3412 Metal Shipping Barrels, Drums, Kegs, and Pails (Packaging)"),
    6795: ("Materials", "SIC 6795 Mineral Royalty Traders (Metals & Mining)"),
    6798: ("Real Estate", "SIC 6798 Real Estate Investment Trusts"),
}

SIC_RANGE_RULES: Final[tuple[_SicRangeRule, ...]] = (
    _SicRangeRule(100, 999, "Consumer Staples", "SIC 0100-0999 Agriculture, Forestry, and Fishing"),
    _SicRangeRule(1000, 1099, "Materials", "SIC 1000-1099 Metal Mining"),
    _SicRangeRule(1200, 1299, "Materials", "SIC 1200-1299 Coal Mining"),
    _SicRangeRule(1300, 1399, "Energy", "SIC 1300-1399 Oil and Gas Extraction and Field Services"),
    _SicRangeRule(1400, 1499, "Materials", "SIC 1400-1499 Mining and Quarrying of Nonmetallic Minerals"),
    _SicRangeRule(1500, 1799, "Industrials", "SIC 1500-1799 Building, Heavy, and Special Trade Construction"),
    _SicRangeRule(2000, 2199, "Consumer Staples", "SIC 2000-2199 Food, Beverages, and Tobacco"),
    _SicRangeRule(2200, 2399, "Consumer Discretionary", "SIC 2200-2399 Textile Mill Products and Apparel"),
    _SicRangeRule(2400, 2499, "Materials", "SIC 2400-2499 Lumber and Wood Products"),
    _SicRangeRule(2500, 2599, "Consumer Discretionary", "SIC 2500-2599 Furniture and Fixtures"),
    _SicRangeRule(2600, 2699, "Materials", "SIC 2600-2699 Paper and Allied Products"),
    _SicRangeRule(2700, 2749, "Communication Services", "SIC 2700-2749 Newspapers, Periodicals, and Book Publishing"),
    _SicRangeRule(2750, 2799, "Industrials", "SIC 2750-2799 Commercial Printing and Allied Services"),
    _SicRangeRule(2830, 2836, "Health Care", "SIC 2830-2836 Medicinal Chemicals, Pharmaceuticals, and Biologics"),
    _SicRangeRule(2840, 2844, "Consumer Staples", "SIC 2840-2844 Soap, Detergents, Cosmetics, and Toiletries"),
    _SicRangeRule(2800, 2899, "Materials", "SIC 2800-2899 Chemicals and Allied Products"),
    _SicRangeRule(2900, 2999, "Energy", "SIC 2900-2999 Petroleum Refining and Related Industries"),
    _SicRangeRule(3050, 3069, "Industrials", "SIC 3050-3069 Industrial Gaskets, Hose, and Fabricated Rubber"),
    _SicRangeRule(3000, 3099, "Materials", "SIC 3000-3099 Rubber and Miscellaneous Plastics Products"),
    _SicRangeRule(3100, 3199, "Consumer Discretionary", "SIC 3100-3199 Leather, Luggage, and Footwear"),
    _SicRangeRule(3200, 3299, "Materials", "SIC 3200-3299 Stone, Clay, Glass, and Concrete Products"),
    _SicRangeRule(3300, 3399, "Materials", "SIC 3300-3399 Primary Metal Industries"),
    _SicRangeRule(3400, 3499, "Industrials", "SIC 3400-3499 Fabricated Metal Products and Structural Hardware"),
    _SicRangeRule(3570, 3578, "Information Technology", "SIC 3570-3578 Computers, Storage, and Electronic Office Equipment"),
    _SicRangeRule(3500, 3599, "Industrials", "SIC 3500-3599 Industrial and Commercial Machinery"),
    _SicRangeRule(3630, 3639, "Consumer Discretionary", "SIC 3630-3639 Household Appliances"),
    _SicRangeRule(3660, 3679, "Information Technology", "SIC 3660-3679 Communications Equipment and Semiconductors"),
    _SicRangeRule(3600, 3699, "Industrials", "SIC 3600-3699 Electrical Industrial Apparatus and Equipment"),
    _SicRangeRule(3710, 3716, "Consumer Discretionary", "SIC 3710-3716 Motor Vehicles, Parts, and Motor Homes"),
    _SicRangeRule(3700, 3799, "Industrials", "SIC 3700-3799 Aerospace, Defense, Rail, and Marine Equipment"),
    _SicRangeRule(3840, 3851, "Health Care", "SIC 3840-3851 Surgical, Medical, Dental, and Ophthalmic Instruments"),
    _SicRangeRule(3810, 3829, "Information Technology", "SIC 3810-3829 Measuring, Test, and Electronic Instruments"),
    _SicRangeRule(3800, 3899, "Industrials", "SIC 3800-3899 Miscellaneous Precision Instruments"),
    _SicRangeRule(3900, 3999, "Consumer Discretionary", "SIC 3900-3999 Toys, Sporting Goods, Jewelry, and Consumer Goods"),
    _SicRangeRule(4600, 4699, "Energy", "SIC 4600-4699 Oil and Petroleum Pipelines"),
    _SicRangeRule(4000, 4799, "Industrials", "SIC 4000-4799 Rail, Trucking, Marine, Air Transport, and Logistics"),
    _SicRangeRule(4800, 4899, "Communication Services", "SIC 4800-4899 Telecom, Broadcasting, Cable, and Satellite"),
    _SicRangeRule(4900, 4949, "Utilities", "SIC 4900-4949 Electric, Regulated Gas Distribution, and Water Utilities"),
    _SicRangeRule(4950, 4999, "Industrials", "SIC 4950-4999 Sanitary, Environmental, and Waste Services"),
    _SicRangeRule(5010, 5015, "Consumer Discretionary", "SIC 5010-5015 Motor Vehicles and Auto Parts Wholesale"),
    _SicRangeRule(5140, 5159, "Consumer Staples", "SIC 5140-5159 Groceries and Farm-Product Raw Materials Wholesale"),
    _SicRangeRule(5000, 5199, "Industrials", "SIC 5000-5199 Industrial and Commercial Wholesale Distribution"),
    _SicRangeRule(5400, 5499, "Consumer Staples", "SIC 5400-5499 Food Stores and Supermarkets"),
    _SicRangeRule(
        5200,
        5999,
        "Consumer Discretionary",
        "SIC 5200-5999 Specialty, General Merchandise, Auto, Apparel, and Restaurant Retail",
    ),
    _SicRangeRule(6500, 6599, "Real Estate", "SIC 6500-6599 Real Estate Operators, Developers, and Agents"),
    _SicRangeRule(6000, 6499, "Financials", "SIC 6000-6499 Banking, Credit, Capital Markets, and Insurance"),
    _SicRangeRule(6700, 6799, "Financials", "SIC 6700-6799 Holding and Investment Offices"),
    _SicRangeRule(7000, 7299, "Consumer Discretionary", "SIC 7000-7299 Hotels, Lodging, and Personal Services"),
    _SicRangeRule(7310, 7319, "Communication Services", "SIC 7310-7319 Advertising Agencies and Media Buying"),
    _SicRangeRule(7370, 7379, "Information Technology", "SIC 7370-7379 Software, IT Services, and Data Processing"),
    _SicRangeRule(7300, 7399, "Industrials", "SIC 7300-7399 Business, Staffing, Security, and Commercial Services"),
    _SicRangeRule(7500, 7699, "Consumer Discretionary", "SIC 7500-7699 Automotive and Miscellaneous Repair Services"),
    _SicRangeRule(7800, 7849, "Communication Services", "SIC 7800-7849 Motion Pictures, Production, and Theaters"),
    _SicRangeRule(7920, 7929, "Communication Services", "SIC 7920-7929 Theatrical Producers and Entertainment"),
    _SicRangeRule(7900, 7999, "Consumer Discretionary", "SIC 7900-7999 Amusement, Casinos, Resorts, and Recreation"),
    _SicRangeRule(8000, 8099, "Health Care", "SIC 8000-8099 Health Services, Hospitals, and Clinics"),
    _SicRangeRule(8200, 8299, "Consumer Discretionary", "SIC 8200-8299 Educational Services"),
    _SicRangeRule(8300, 8399, "Consumer Discretionary", "SIC 8300-8399 Social and Family Care Services"),
    _SicRangeRule(8700, 8799, "Industrials", "SIC 8700-8799 Engineering, Accounting, and Management Consulting"),
    _SicRangeRule(8900, 8999, "Industrials", "SIC 8900-8999 Professional Services, NEC"),
)


def parse_sic_code(sic_value: str | int | float | None) -> int | None:
    """Parse a valid 4-digit SEC SIC integer in ``[100, 9999]``; return ``None`` if missing or malformed."""
    if sic_value is None or isinstance(sic_value, bool):
        return None
    if isinstance(sic_value, float):
        if not math.isfinite(sic_value) or not sic_value.is_integer():
            return None
        code = int(sic_value)
        return code if 100 <= code <= 9999 else None
    if isinstance(sic_value, int):
        return sic_value if 100 <= sic_value <= 9999 else None
    raw = sic_value.strip()
    if not raw:
        return None
    if raw.isdigit():
        if len(raw) > 4:
            return None
        code = int(raw)
        return code if 100 <= code <= 9999 else None
    return None


__all__ = [
    "ClassificationSource",
    "EXACT_SIC_TO_SECTOR",
    "GICS_SECTORS",
    "IssuerSectorOverride",
    "SIC_RANGE_RULES",
    "SectorClassification",
    "UNKNOWN_SECTOR",
    "VALID_SECTORS",
    "parse_sic_code",
]
