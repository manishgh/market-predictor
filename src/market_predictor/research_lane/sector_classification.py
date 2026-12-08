"""Canonical, point-in-time GICS sector classification from SEC SIC codes and dated CIK overrides.

Replaces the legacy coarse numeric-range fallback in ``wider_universe.sic_to_sector`` which
misclassified footwear (3021/3140) and fabricated metals (34xx) as ``Materials``, mineral royalty
miners (6795) and managed care (6324) as ``Financials``, natural-gas midstream pipelines (4922) as
``Utilities``, homebuilders (1531) and oilfield equipment (3533) as ``Industrials``, and silently
dumped missing or unmapped SIC codes into ``Industrials``.

Design invariants:
1. Canonical vocabulary: strictly the 11 GICS equity sector names plus explicit ``"Unknown"``.
2. Fail-closed missingness: missing, empty, non-numeric, out-of-range, or unmapped SIC codes
   (including SEC non-operating/nonclassifiable codes 9995/9999) return ``"Unknown"`` unless an
   explicit dated CIK override applies — never silently defaulted to ``"Industrials"``.
3. Point-in-time causality: issuer-level overrides in ``ISSUER_SECTOR_OVERRIDES`` are keyed by
   canonical 10-digit SEC CIK with explicit ``effective_from`` dates and documentary bases.
   When ``as_of_date`` is supplied, only overrides with ``effective_from <= as_of_date`` may apply,
   so corporate conversions (e.g., CoreCivic ``CXW`` revoking REIT status effective ``2021-01-01``)
   never leak backward into earlier historical decision dates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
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

# Earliest sentinel date used strictly for permanent issuer-level GICS/SIC discrepancies where the
# issuer has belonged to that GICS sector throughout its public history (as opposed to corporate
# conversions such as CXW's 2021-01-01 REIT-to-C-corp conversion, which carry exact effective dates).
_STATIC_OVERRIDE_EFFECTIVE_FROM: Final[date] = date(1900, 1, 1)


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


# Exact 4-digit SIC mappings take precedence over broad range rules so narrow GICS exceptions
# (e.g., 1531 homebuilders, 3021 footwear, 3411 metal cans, 3533 oilfield equipment, 3579 office
# machines, 3826 lab analytical instruments, 4922 natural gas transmission, 6324 managed health
# care, 6795 mineral royalty traders, 6798 REITs, 7510 truck/auto rental) are never shadowed.
EXACT_SIC_TO_SECTOR: Final[dict[int, tuple[str, str]]] = {
    # Consumer Discretionary exceptions inside Construction / Lumber / Rubber / Appliances / Vehicles / Services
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
    # Consumer Staples exceptions inside Retail
    5912: ("Consumer Staples", "SIC 5912 Drug Stores and Proprietary Stores"),
    # Energy exceptions inside Machinery / Utilities / Wholesale
    3533: ("Energy", "SIC 3533 Oil and Gas Field Machinery and Equipment"),
    4922: ("Energy", "SIC 4922 Natural Gas Transmission (Midstream Pipelines)"),
    5171: ("Energy", "SIC 5171 Petroleum Bulk Stations and Terminals"),
    5172: ("Energy", "SIC 5172 Petroleum and Petroleum Products Wholesalers"),
    # Health Care exceptions inside Instruments / Wholesale / Insurance / Research Labs
    3826: ("Health Care", "SIC 3826 Laboratory Analytical Instruments (Life Sciences Tools)"),
    5047: ("Health Care", "SIC 5047 Medical, Dental, and Hospital Equipment Wholesale"),
    5122: ("Health Care", "SIC 5122 Drugs, Drug Proprietaries, and Druggists' Sundries Wholesale"),
    6324: ("Health Care", "SIC 6324 Hospital and Medical Service Plans (Managed Health Care)"),
    8731: ("Health Care", "SIC 8731 Commercial Physical and Biological Research (CRO/Life Sciences)"),
    8734: ("Health Care", "SIC 8734 Testing Laboratories (Clinical Diagnostics)"),
    # Industrials exceptions inside Publishing / Machinery / Instruments / Auto Services
    2750: ("Industrials", "SIC 2750 Commercial Printing"),
    2780: ("Industrials", "SIC 2780 Blankbooks, Looseleaf Binders, and Bookbinding"),
    3579: ("Industrials", "SIC 3579 Office Machines, NEC (Commercial Equipment/Mailing)"),
    3812: ("Industrials", "SIC 3812 Search, Detection, Navigation, Guidance Systems (Aerospace/Defense)"),
    3861: ("Industrials", "SIC 3861 Photographic Equipment and Supplies"),
    7510: ("Industrials", "SIC 7510 Automotive Rental and Leasing (Ground Transportation)"),
    # Information Technology exceptions inside Wholesale
    5045: ("Information Technology", "SIC 5045 Computers, Peripherals, and Software Wholesale (Tech Distributors)"),
    5065: ("Information Technology", "SIC 5065 Electronic Parts and Equipment Wholesale (Tech Distributors)"),
    # Materials exceptions inside Fabricated Metals / Holding & Royalty Offices
    3411: ("Materials", "SIC 3411 Metal Cans (Metal & Glass Packaging)"),
    3412: ("Materials", "SIC 3412 Metal Shipping Barrels, Drums, Kegs, and Pails (Packaging)"),
    6795: ("Materials", "SIC 6795 Mineral Royalty Traders (Metals & Mining)"),
    # Real Estate exact code
    6798: ("Real Estate", "SIC 6798 Real Estate Investment Trusts"),
}

# Ordered non-overlapping 4-digit SEC SIC ranges evaluated strictly AFTER exact codes.
# Every legitimate SIC division (0100..8999) is explicitly assigned; missing, out-of-range,
# or non-operating/nonclassifiable SIC codes (e.g., 9995, 9999) fall through to "Unknown".
SIC_RANGE_RULES: Final[tuple[_SicRangeRule, ...]] = (
    # Agriculture, Forestry, Fishing (0100-0999)
    _SicRangeRule(100, 999, "Consumer Staples", "SIC 0100-0999 Agriculture, Forestry, and Fishing"),
    # Mining (1000-1499)
    _SicRangeRule(1000, 1099, "Materials", "SIC 1000-1099 Metal Mining"),
    _SicRangeRule(1200, 1299, "Materials", "SIC 1200-1299 Coal Mining"),
    _SicRangeRule(1300, 1399, "Energy", "SIC 1300-1399 Oil and Gas Extraction and Field Services"),
    _SicRangeRule(1400, 1499, "Materials", "SIC 1400-1499 Mining and Quarrying of Nonmetallic Minerals"),
    # Construction (1500-1799; 1531 homebuilders handled in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(1500, 1799, "Industrials", "SIC 1500-1799 Building, Heavy, and Special Trade Construction"),
    # Food, Beverages, Tobacco (2000-2199)
    _SicRangeRule(2000, 2199, "Consumer Staples", "SIC 2000-2199 Food, Beverages, and Tobacco"),
    # Textiles & Apparel (2200-2399)
    _SicRangeRule(2200, 2399, "Consumer Discretionary", "SIC 2200-2399 Textile Mill Products and Apparel"),
    # Lumber & Wood (2400-2499; 2451 mobile homes handled in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(2400, 2499, "Materials", "SIC 2400-2499 Lumber and Wood Products"),
    # Furniture (2500-2599)
    _SicRangeRule(2500, 2599, "Consumer Discretionary", "SIC 2500-2599 Furniture and Fixtures"),
    # Paper & Allied Products (2600-2699)
    _SicRangeRule(2600, 2699, "Materials", "SIC 2600-2699 Paper and Allied Products"),
    # Publishing & Printing (2700-2799; 2750/2780 commercial printing in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(2700, 2749, "Communication Services", "SIC 2700-2749 Newspapers, Periodicals, and Book Publishing"),
    _SicRangeRule(2750, 2799, "Industrials", "SIC 2750-2799 Commercial Printing and Allied Services"),
    # Chemicals & Pharmaceuticals (2800-2899)
    _SicRangeRule(2830, 2836, "Health Care", "SIC 2830-2836 Medicinal Chemicals, Pharmaceuticals, and Biologics"),
    _SicRangeRule(2840, 2844, "Consumer Staples", "SIC 2840-2844 Soap, Detergents, Cosmetics, and Toiletries"),
    _SicRangeRule(2800, 2899, "Materials", "SIC 2800-2899 Chemicals and Allied Products"),
    # Petroleum Refining (2900-2999)
    _SicRangeRule(2900, 2999, "Energy", "SIC 2900-2999 Petroleum Refining and Related Industries"),
    # Rubber & Plastics (3000-3099; 3011 tires and 3021 footwear in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(3050, 3069, "Industrials", "SIC 3050-3069 Industrial Gaskets, Hose, and Fabricated Rubber"),
    _SicRangeRule(3000, 3099, "Materials", "SIC 3000-3099 Rubber and Miscellaneous Plastics Products"),
    # Leather & Footwear (3100-3199)
    _SicRangeRule(3100, 3199, "Consumer Discretionary", "SIC 3100-3199 Leather, Luggage, and Footwear"),
    # Stone, Clay, Glass, Concrete (3200-3299)
    _SicRangeRule(3200, 3299, "Materials", "SIC 3200-3299 Stone, Clay, Glass, and Concrete Products"),
    # Primary Metals (3300-3399)
    _SicRangeRule(3300, 3399, "Materials", "SIC 3300-3399 Primary Metal Industries"),
    # Fabricated Metal Products (3400-3499; 3411/3412 metal cans in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(3400, 3499, "Industrials", "SIC 3400-3499 Fabricated Metal Products and Structural Hardware"),
    # Machinery & Computer Equipment (3500-3599; 3533 oilfield and 3579 office machines in EXACT)
    _SicRangeRule(3570, 3578, "Information Technology", "SIC 3570-3578 Computers, Storage, and Electronic Office Equipment"),
    _SicRangeRule(3500, 3599, "Industrials", "SIC 3500-3599 Industrial and Commercial Machinery"),
    # Electronic & Electrical Equipment (3600-3699)
    _SicRangeRule(3630, 3639, "Consumer Discretionary", "SIC 3630-3639 Household Appliances"),
    _SicRangeRule(3660, 3679, "Information Technology", "SIC 3660-3679 Communications Equipment and Semiconductors"),
    _SicRangeRule(3600, 3699, "Industrials", "SIC 3600-3699 Electrical Industrial Apparatus and Equipment"),
    # Transportation Equipment (3700-3799; 3751/3790/3792/3799 in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(3710, 3716, "Consumer Discretionary", "SIC 3710-3716 Motor Vehicles, Parts, and Motor Homes"),
    _SicRangeRule(3700, 3799, "Industrials", "SIC 3700-3799 Aerospace, Defense, Rail, and Marine Equipment"),
    # Measuring, Analyzing, Medical Instruments (3800-3899; 3812 defense, 3826 lab, 3861 photo in EXACT)
    _SicRangeRule(3840, 3851, "Health Care", "SIC 3840-3851 Surgical, Medical, Dental, and Ophthalmic Instruments"),
    _SicRangeRule(3810, 3829, "Information Technology", "SIC 3810-3829 Measuring, Test, and Electronic Instruments"),
    _SicRangeRule(3800, 3899, "Industrials", "SIC 3800-3899 Miscellaneous Precision Instruments"),
    # Miscellaneous Manufacturing (3900-3999)
    _SicRangeRule(3900, 3999, "Consumer Discretionary", "SIC 3900-3999 Toys, Sporting Goods, Jewelry, and Consumer Goods"),
    # Transportation & Logistics (4000-4799)
    _SicRangeRule(4600, 4699, "Energy", "SIC 4600-4699 Oil and Petroleum Pipelines"),
    _SicRangeRule(4000, 4799, "Industrials", "SIC 4000-4799 Rail, Trucking, Marine, Air Transport, and Logistics"),
    # Communications (4800-4899)
    _SicRangeRule(4800, 4899, "Communication Services", "SIC 4800-4899 Telecom, Broadcasting, Cable, and Satellite"),
    # Electric, Gas, Water, Sanitary Services (4900-4999; 4922 natural gas pipelines in EXACT)
    _SicRangeRule(4900, 4949, "Utilities", "SIC 4900-4949 Electric, Regulated Gas Distribution, and Water Utilities"),
    _SicRangeRule(4950, 4999, "Industrials", "SIC 4950-4999 Sanitary, Environmental, and Waste Services"),
    # Wholesale Trade (5000-5199; 5045/5065 IT, 5047/5122 Health Care, 5171/5172 Energy in EXACT)
    _SicRangeRule(5010, 5015, "Consumer Discretionary", "SIC 5010-5015 Motor Vehicles and Auto Parts Wholesale"),
    _SicRangeRule(5140, 5159, "Consumer Staples", "SIC 5140-5159 Groceries and Farm-Product Raw Materials Wholesale"),
    _SicRangeRule(5000, 5199, "Industrials", "SIC 5000-5199 Industrial and Commercial Wholesale Distribution"),
    # Retail Trade (5200-5999; 5912 drug stores in EXACT_SIC_TO_SECTOR)
    _SicRangeRule(5400, 5499, "Consumer Staples", "SIC 5400-5499 Food Stores and Supermarkets"),
    _SicRangeRule(
        5200,
        5999,
        "Consumer Discretionary",
        "SIC 5200-5999 Specialty, General Merchandise, Auto, Apparel, and Restaurant Retail",
    ),
    # Finance, Insurance, and Real Estate (6000-6799; 6324 Health Care, 6795 Materials, 6798 Real Estate in EXACT)
    _SicRangeRule(6500, 6599, "Real Estate", "SIC 6500-6599 Real Estate Operators, Developers, and Agents"),
    _SicRangeRule(6000, 6499, "Financials", "SIC 6000-6499 Banking, Credit, Capital Markets, and Insurance"),
    _SicRangeRule(6700, 6799, "Financials", "SIC 6700-6799 Holding and Investment Offices"),
    # Services (7000-8999; 7510 rental, 8351 childcare, 8731/8734 life-science labs in EXACT)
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

# Verified point-in-time issuer-level overrides keyed by canonical 10-digit SEC CIK.
# Every tuple is strictly ordered ascending by ``effective_from``.
ISSUER_SECTOR_OVERRIDES: Final[dict[str, tuple[IssuerSectorOverride, ...]]] = {
    # --- Audit-verified core discrepancies ---
    "0001070985": (
        IssuerSectorOverride(
            cik="0001070985",
            ticker_hint="CXW",
            effective_from=date(1900, 1, 1),
            sector="Industrials",
            basis=(
                "CoreCivic (formerly Corrections Corp of America) operated as a C-corp in "
                "Commercial Services prior to its 2013 REIT conversion."
            ),
        ),
        IssuerSectorOverride(
            cik="0001070985",
            ticker_hint="CXW",
            effective_from=date(2013, 1, 1),
            sector="Real Estate",
            basis="CoreCivic elected REIT status effective 2013-01-01 through 2020-12-31 (SEC Form 10-K; SIC 6798).",
        ),
        IssuerSectorOverride(
            cik="0001070985",
            ticker_hint="CXW",
            effective_from=date(2021, 1, 1),
            sector="Industrials",
            basis=(
                "CoreCivic announced 2020-08-05 and revoked REIT status effective 2021-01-01, "
                "converting back to a taxable C-corp (SEC Form 8-K/10-K); GICS Industrials "
                "(Commercial Services & Supplies)."
            ),
        ),
    ),
    "0001524358": (
        IssuerSectorOverride(
            cik="0001524358",
            ticker_hint="VAC",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Consumer Discretionary",
            basis=(
                "Marriott Vacations Worldwide Corp operates vacation-ownership/timeshare resorts "
                "(GICS Consumer Discretionary — Hotels, Resorts & Cruise Lines; SEC SIC 6531 is "
                "real estate agents)."
            ),
        ),
    ),
    "0001334036": (
        IssuerSectorOverride(
            cik="0001334036",
            ticker_hint="CROX",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Consumer Discretionary",
            basis=(
                "Crocs, Inc. designs and markets casual footwear "
                "(GICS Consumer Discretionary — Footwear; SEC SIC 3021)."
            ),
        ),
    ),
    "0000921638": (
        IssuerSectorOverride(
            cik="0000921638",
            ticker_hint="SSRM",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Materials",
            basis=(
                "SSR Mining Inc. is a precious-metals gold/silver producer "
                "(GICS Materials — Metals & Mining; SEC SIC 6795)."
            ),
        ),
    ),
    "0001830043": (
        IssuerSectorOverride(
            cik="0001830043",
            ticker_hint="BMBL",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Communication Services",
            basis=(
                "Bumble Inc. operates online dating/social platforms "
                "(GICS Communication Services — Interactive Media & Services; SEC SIC 7370)."
            ),
        ),
    ),
    "0001142750": (
        IssuerSectorOverride(
            cik="0001142750",
            ticker_hint="AMN",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Health Care",
            basis=(
                "AMN Healthcare Services, Inc. provides clinical workforce and healthcare staffing "
                "solutions (GICS Health Care — Health Care Services; SEC SIC 7363 is generic staffing)."
            ),
        ),
    ),
    "0000078814": (
        IssuerSectorOverride(
            cik="0000078814",
            ticker_hint="PBI",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Industrials",
            basis=(
                "Pitney Bowes Inc. provides shipping, mailing, and presort logistics "
                "(GICS Industrials — Commercial Services & Supplies; SEC SIC 3579)."
            ),
        ),
    ),
    # --- Additional verified major GICS vs. SIC outliers observed in 2026-11-27 scores.parquet ---
    "0000003570": (
        IssuerSectorOverride(
            cik="0000003570",
            ticker_hint="LNG",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Energy",
            basis=(
                "Cheniere Energy, Inc. operates LNG liquefaction and export terminals "
                "(GICS Energy — Oil & Gas Storage & Transportation; SEC SIC 4924 is regulated gas distribution)."
            ),
        ),
    ),
    "0000891103": (
        IssuerSectorOverride(
            cik="0000891103",
            ticker_hint="MTCH",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Communication Services",
            basis=(
                "Match Group, Inc. operates online dating platforms "
                "(GICS Communication Services — Interactive Media & Services; SEC SIC 7370)."
            ),
        ),
    ),
    "0001526520": (
        IssuerSectorOverride(
            cik="0001526520",
            ticker_hint="TRIP",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Communication Services",
            basis=(
                "TripAdvisor, Inc. operates online travel media and review platforms "
                "(GICS Communication Services — Interactive Media & Services; SEC SIC 7370)."
            ),
        ),
    ),
    "0001595974": (
        IssuerSectorOverride(
            cik="0001595974",
            ticker_hint="MGNI",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Communication Services",
            basis=(
                "Magnite, Inc. operates a sell-side digital advertising platform "
                "(GICS Communication Services — Advertising; SEC SIC 7370)."
            ),
        ),
    ),
    "0001345016": (
        IssuerSectorOverride(
            cik="0001345016",
            ticker_hint="YELP",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Communication Services",
            basis=(
                "Yelp Inc. operates a local consumer-review and advertising platform "
                "(GICS Communication Services — Interactive Media & Services; SEC SIC 7200)."
            ),
        ),
    ),
    "0000921582": (
        IssuerSectorOverride(
            cik="0000921582",
            ticker_hint="IMAX",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Communication Services",
            basis=(
                "IMAX Corp. operates premium cinema technology and entertainment "
                "(GICS Communication Services — Movies & Entertainment; SEC SIC 3861)."
            ),
        ),
    ),
    "0001755672": (
        IssuerSectorOverride(
            cik="0001755672",
            ticker_hint="CTVA",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Materials",
            basis=(
                "Corteva, Inc. produces agricultural seed and crop-protection chemicals "
                "(GICS Materials — Fertilizers & Agricultural Chemicals; SEC SIC 0100)."
            ),
        ),
    ),
    "0001577552": (
        IssuerSectorOverride(
            cik="0001577552",
            ticker_hint="BABA",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Consumer Discretionary",
            basis=(
                "Alibaba Group Holding Ltd. operates e-commerce retail marketplaces "
                "(GICS Consumer Discretionary — Broadline Retail; SEC SIC 7389)."
            ),
        ),
    ),
    "0001099590": (
        IssuerSectorOverride(
            cik="0001099590",
            ticker_hint="MELI",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Consumer Discretionary",
            basis=(
                "MercadoLibre, Inc. operates Latin American e-commerce retail marketplaces "
                "(GICS Consumer Discretionary — Broadline Retail; SEC SIC 7389)."
            ),
        ),
    ),
    "0001370637": (
        IssuerSectorOverride(
            cik="0001370637",
            ticker_hint="ETSY",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Consumer Discretionary",
            basis=(
                "Etsy, Inc. operates online retail marketplaces "
                "(GICS Consumer Discretionary — Broadline Retail; SEC SIC 7389)."
            ),
        ),
    ),
    "0001617406": (
        IssuerSectorOverride(
            cik="0001617406",
            ticker_hint="PK",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Real Estate",
            basis=(
                "Park Hotels & Resorts Inc. is a lodging equity REIT spun off from Hilton "
                "(GICS Real Estate — Hotel & Resort REITs; SEC SIC 7011)."
            ),
        ),
    ),
    # 1940-Act Business Development Companies (SEC EDGAR omits SIC for registered investment companies)
    "0001287750": (
        IssuerSectorOverride(
            cik="0001287750",
            ticker_hint="ARCC",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Financials",
            basis=(
                "Ares Capital Corp. is a 1940-Act Business Development Company with blank SEC SIC "
                "(GICS Financials — Asset Management & Custody Banks)."
            ),
        ),
    ),
    "0001396440": (
        IssuerSectorOverride(
            cik="0001396440",
            ticker_hint="MAIN",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Financials",
            basis=(
                "Main Street Capital Corp. is a 1940-Act Business Development Company with blank SEC SIC "
                "(GICS Financials — Asset Management & Custody Banks)."
            ),
        ),
    ),
    "0001422183": (
        IssuerSectorOverride(
            cik="0001422183",
            ticker_hint="FSK",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Financials",
            basis=(
                "FS KKR Capital Corp. is a 1940-Act Business Development Company with blank SEC SIC "
                "(GICS Financials — Asset Management & Custody Banks)."
            ),
        ),
    ),
    "0001655888": (
        IssuerSectorOverride(
            cik="0001655888",
            ticker_hint="OBDC",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Financials",
            basis=(
                "Blue Owl Capital Corp. is a 1940-Act Business Development Company with blank SEC SIC "
                "(GICS Financials — Asset Management & Custody Banks)."
            ),
        ),
    ),
    "0001736035": (
        IssuerSectorOverride(
            cik="0001736035",
            ticker_hint="BXSL",
            effective_from=_STATIC_OVERRIDE_EFFECTIVE_FROM,
            sector="Financials",
            basis=(
                "Blackstone Secured Lending Fund is a 1940-Act Business Development Company with "
                "blank SEC SIC (GICS Financials — Asset Management & Custody Banks)."
            ),
        ),
    ),
}


def _validate_override_table() -> None:
    """Assert module-load invariants: canonical CIK keys and strictly ascending effective_from dates."""
    for cik_key, entries in ISSUER_SECTOR_OVERRIDES.items():
        if not entries:
            raise ValueError(f"Empty override tuple for CIK {cik_key!r}")
        prev_date: date | None = None
        for entry in entries:
            if entry.cik != cik_key:
                raise ValueError(f"Override key {cik_key!r} does not match entry.cik {entry.cik!r}")
            if prev_date is not None and entry.effective_from <= prev_date:
                raise ValueError(
                    f"Overrides for CIK {cik_key!r} must have strictly ascending effective_from dates: "
                    f"{prev_date.isoformat()} then {entry.effective_from.isoformat()}"
                )
            prev_date = entry.effective_from


_validate_override_table()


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
    # Accept YYYY-MM-DD or full ISO-8601 timestamp prefix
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
