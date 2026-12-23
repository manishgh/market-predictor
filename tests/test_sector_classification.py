"""Unit, point-in-time causality, and real-data regression tests for GICS sector classification."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from market_predictor.universe.sectors import (
    UNKNOWN_SECTOR,
    classify_issuer_sector,
    classify_issuer_sector_with_basis,
    normalize_cik,
    parse_sic_code,
)


class TestVerifiedAuditDiscrepancies:
    """Regression coverage for every audit-verified issuer misclassification."""

    @pytest.mark.parametrize(
        ("ticker", "cik", "sic", "expected_sector"),
        [
            ("CROX", "0001334036", "3021", "Consumer Discretionary"),
            ("SSRM", "0000921638", "6795", "Materials"),
            ("VAC", "0001524358", "6531", "Consumer Discretionary"),
            ("CXW", "0001070985", "6798", "Industrials"),
            ("BMBL", "0001830043", "7370", "Communication Services"),
            ("AMN", "0001142750", "7363", "Health Care"),
            ("PBI", "0000078814", "3579", "Industrials"),
            ("LNG", "0000003570", "4924", "Energy"),
            ("MTCH", "0000891103", "7370", "Communication Services"),
            ("TRIP", "0001526520", "7370", "Communication Services"),
            ("MGNI", "0001595974", "7370", "Communication Services"),
            ("YELP", "0001345016", "7200", "Communication Services"),
            ("IMAX", "0000921582", "3861", "Communication Services"),
            ("CTVA", "0001755672", "0100", "Materials"),
            ("BABA", "0001577552", "7389", "Consumer Discretionary"),
            ("MELI", "0001099590", "7389", "Consumer Discretionary"),
            ("ETSY", "0001370637", "7389", "Consumer Discretionary"),
            ("PK", "0001617406", "7011", "Real Estate"),
            ("ARCC", "0001287750", "", "Financials"),
        ],
    )
    def test_verified_issuer_classifications_as_of_2026_11_27(
        self,
        ticker: str,
        cik: str,
        sic: str,
        expected_sector: str,
    ) -> None:
        result = classify_issuer_sector_with_basis(sic, cik=cik, as_of_date=date(2026, 11, 27))
        assert result.sector == expected_sector, f"{ticker} ({cik}) mapped to {result.sector!r}"
        assert result.source == "dated_issuer_override"
        assert result.cik == cik
        assert result.as_of_date == date(2026, 11, 27)
        assert ticker in result.rule_detail

    def test_security_id_cik_prefix_accepted(self) -> None:
        assert (
            classify_issuer_sector("6798", cik="cik:0001070985", as_of_date="2026-11-27")
            == "Industrials"
        )
        assert (
            classify_issuer_sector("6531", cik="cik:0001524358:ticker:VAC", as_of_date="2026-11-27")
            == "Consumer Discretionary"
        )


class TestPointInTimeCausality:
    """Ensure corporate conversions never leak backward into pre-conversion decision dates."""

    def test_cxw_reit_to_ccorp_conversion_is_strictly_causal(self) -> None:
        # Pre-2013 C-corp era
        pre_reit = classify_issuer_sector_with_basis("6798", cik="0001070985", as_of_date=date(2012, 12, 31))
        assert pre_reit.sector == "Industrials"
        assert pre_reit.source == "dated_issuer_override"

        # 2013-2020 REIT era: 2021-01-01 C-corp conversion MUST NOT backdate to 2020
        for d in (date(2013, 1, 1), date(2019, 7, 9), date(2020, 6, 15), date(2020, 12, 31)):
            reit_era = classify_issuer_sector_with_basis("6798", cik="0001070985", as_of_date=d)
            assert reit_era.sector == "Real Estate", f"Expected Real Estate on {d.isoformat()}"
            assert reit_era.source == "dated_issuer_override"

        # 2021-01-01 onward: post-conversion C-corp
        for d in (date(2021, 1, 1), date(2021, 1, 4), date(2024, 5, 28), date(2026, 11, 27)):
            ccorp_era = classify_issuer_sector_with_basis("6798", cik="0001070985", as_of_date=d)
            assert ccorp_era.sector == "Industrials", f"Expected Industrials on {d.isoformat()}"
            assert ccorp_era.source == "dated_issuer_override"

    def test_datetime_and_iso_string_as_of_dates(self) -> None:
        dt_before = datetime(2020, 12, 31, 23, 59, tzinfo=UTC)
        dt_on = datetime(2021, 1, 1, 0, 0, tzinfo=UTC)
        assert classify_issuer_sector("6798", cik="0001070985", as_of_date=dt_before) == "Real Estate"
        assert classify_issuer_sector("6798", cik="0001070985", as_of_date=dt_on) == "Industrials"
        assert classify_issuer_sector("6798", cik="0001070985", as_of_date="2020-12-31T16:00:00Z") == "Real Estate"
        assert classify_issuer_sector("6798", cik="0001070985", as_of_date="2021-01-01T14:30:00Z") == "Industrials"

    def test_invalid_as_of_date_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            classify_issuer_sector("6798", cik="0001070985", as_of_date="not-a-date")


class TestFailClosedMissingAndUnmapped:
    """Missing, empty, malformed, or nonclassifiable SICs MUST return 'Unknown', never 'Industrials'."""

    @pytest.mark.parametrize(
        "bad_sic",
        [
            None,
            "",
            "   ",
            float("nan"),
            float("inf"),
            "N/A",
            "0000",
            0,
            50,
            99,
            10000,
            "12345",
            "3021a",
            "9995",  # SEC Non-Operating Establishments
            "9999",  # SEC Nonclassifiable Establishments
            "9100",  # Public Administration (not equity sector)
            "1100",  # Unassigned gap
            "1800",  # Unassigned gap
            "6600",  # Unassigned gap
            True,
        ],
    )
    def test_missing_or_unmapped_returns_unknown_never_industrials(
        self,
        bad_sic: str | int | float | bool | None,
    ) -> None:
        res = classify_issuer_sector_with_basis(bad_sic)
        assert res.sector == UNKNOWN_SECTOR
        assert res.sector != "Industrials"
        assert res.source == "unknown"
        assert classify_issuer_sector(bad_sic) == UNKNOWN_SECTOR

    def test_normalize_cik_and_parse_sic_helpers(self) -> None:
        assert normalize_cik("1070985") == "0001070985"
        assert normalize_cik(1070985) == "0001070985"
        assert normalize_cik("cik:0001070985") == "0001070985"
        assert normalize_cik("cik:0001070985:ticker:CXW") == "0001070985"
        assert normalize_cik(None) is None
        assert normalize_cik("") is None
        assert normalize_cik("0") is None
        assert normalize_cik(0) is None
        assert normalize_cik(True) is None
        assert normalize_cik("abc") is None
        assert normalize_cik("12345678901") is None

        assert parse_sic_code("0100") == 100
        assert parse_sic_code(3021.0) == 3021
        assert parse_sic_code(3021.5) is None
        assert parse_sic_code(True) is None
        assert parse_sic_code(None) is None
