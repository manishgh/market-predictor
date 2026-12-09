"""Verified point-in-time issuer-level GICS sector overrides keyed by 10-digit SEC CIK."""

from __future__ import annotations

from datetime import date
from typing import Final

from market_predictor.universe.sectors.sic_mapping import IssuerSectorOverride

_STATIC_OVERRIDE_EFFECTIVE_FROM: Final[date] = date(1900, 1, 1)

# Every tuple is strictly ordered ascending by ``effective_from``.
ISSUER_SECTOR_OVERRIDES: Final[dict[str, tuple[IssuerSectorOverride, ...]]] = {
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

__all__ = ["ISSUER_SECTOR_OVERRIDES", "IssuerSectorOverride"]
