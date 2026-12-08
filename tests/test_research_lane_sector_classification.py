"""Unit, point-in-time causality, and real-data regression tests for GICS sector classification."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from market_predictor.research_lane.sector_classification import (
    GICS_SECTORS,
    ISSUER_SECTOR_OVERRIDES,
    UNKNOWN_SECTOR,
    VALID_SECTORS,
    classify_issuer_sector,
    classify_issuer_sector_with_basis,
    normalize_cik,
    parse_sic_code,
    sic_to_sector,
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


class TestSicMappingPrecision:
    """Verify exact 4-digit SIC and range rules without issuer overrides."""

    @pytest.mark.parametrize(
        ("sic", "expected_sector", "expected_source"),
        [
            # Footwear & leather fixed out of Materials -> Consumer Discretionary
            ("3021", "Consumer Discretionary", "sic_exact"),
            ("3140", "Consumer Discretionary", "sic_exact"),
            ("3100", "Consumer Discretionary", "sic_range"),
            # Fabricated metals fixed out of Materials -> Industrials (except metal cans 3411 -> Materials)
            ("3420", "Industrials", "sic_range"),
            ("3440", "Industrials", "sic_range"),
            ("3490", "Industrials", "sic_range"),
            ("3411", "Materials", "sic_exact"),
            # Mining & mineral royalty fixed -> Materials
            ("1000", "Materials", "sic_range"),
            ("1040", "Materials", "sic_range"),
            ("1400", "Materials", "sic_range"),
            ("6795", "Materials", "sic_exact"),
            # Natural gas midstream & oilfield machinery fixed -> Energy
            ("4922", "Energy", "sic_exact"),
            ("3533", "Energy", "sic_exact"),
            ("5172", "Energy", "sic_exact"),
            ("1311", "Energy", "sic_range"),
            # Regulated utilities stay Utilities
            ("4911", "Utilities", "sic_range"),
            ("4924", "Utilities", "sic_range"),
            ("4941", "Utilities", "sic_range"),
            # Waste/sanitary stays Industrials
            ("4953", "Industrials", "sic_range"),
            # Homebuilders & mobile homes fixed -> Consumer Discretionary
            ("1531", "Consumer Discretionary", "sic_exact"),
            ("2451", "Consumer Discretionary", "sic_exact"),
            # Health Care precision fixes
            ("3826", "Health Care", "sic_exact"),
            ("6324", "Health Care", "sic_exact"),
            ("8731", "Health Care", "sic_exact"),
            ("8734", "Health Care", "sic_exact"),
            ("2834", "Health Care", "sic_range"),
            # Generic staffing (7363) stays Industrials (only AMN overridden to Health Care)
            ("7363", "Industrials", "sic_range"),
            # Generic 7370 stays IT (only verified interactive-media issuers overridden to Comm Services)
            ("7370", "Information Technology", "sic_range"),
            ("3579", "Industrials", "sic_exact"),
            ("5045", "Information Technology", "sic_exact"),
            ("5065", "Information Technology", "sic_exact"),
            # Communication Services & Advertising
            ("7310", "Communication Services", "sic_range"),
            ("7311", "Communication Services", "sic_range"),
            ("4833", "Communication Services", "sic_range"),
            ("7830", "Communication Services", "sic_range"),
            # Auto/truck rental -> Industrials; education & childcare -> Consumer Discretionary
            ("7510", "Industrials", "sic_exact"),
            ("8200", "Consumer Discretionary", "sic_range"),
            ("8351", "Consumer Discretionary", "sic_exact"),
            # Real Estate & Financials
            ("6798", "Real Estate", "sic_exact"),
            ("6500", "Real Estate", "sic_range"),
            ("6022", "Financials", "sic_range"),
            # Consumer Staples
            ("0100", "Consumer Staples", "sic_range"),
            (100, "Consumer Staples", "sic_range"),
            ("2000", "Consumer Staples", "sic_range"),
            ("5912", "Consumer Staples", "sic_exact"),
        ],
    )
    def test_sic_only_rules(
        self,
        sic: str | int,
        expected_sector: str,
        expected_source: str,
    ) -> None:
        res = classify_issuer_sector_with_basis(sic)
        assert res.sector == expected_sector
        assert res.source == expected_source
        assert sic_to_sector(sic) == expected_sector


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

    def test_vocabulary_and_override_table_invariants(self) -> None:
        assert len(GICS_SECTORS) == 11
        assert UNKNOWN_SECTOR not in GICS_SECTORS
        assert VALID_SECTORS == frozenset((*GICS_SECTORS, UNKNOWN_SECTOR))
        for cik_key, entries in ISSUER_SECTOR_OVERRIDES.items():
            assert len(cik_key) == 10 and cik_key.isdigit()
            dates = [e.effective_from for e in entries]
            assert dates == sorted(set(dates))
            for e in entries:
                assert e.sector in GICS_SECTORS


class TestRealScoresCohortAudit:
    """Read-only sanity check against retained 2026-11-27 scores.parquet when present."""

    def test_real_2026_11_27_cohort_classifies_cleanly(self) -> None:
        scores_path = Path("data/research/research_lane/forward_records_prospective/2026-11-27/scores.parquet")
        meta_path = Path("data/research/research_lane/wider_us_universe/submissions_meta.jsonl")
        if not scores_path.exists() or not meta_path.exists():
            pytest.skip("Retained prospective cohort data not present in workspace")

        scores = pd.read_parquet(scores_path, columns=["security_id", "ticker", "sector"])
        sic_by_cik: dict[str, str | None] = {}
        with meta_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                sic_by_cik[str(obj.get("cik", "")).zfill(10)] = obj.get("sic")

        mapped: dict[str, str] = {}
        for row in scores.itertuples(index=False):
            cik = normalize_cik(str(row.security_id))
            assert cik is not None
            sec = classify_issuer_sector(sic_by_cik.get(cik), cik=cik, as_of_date=date(2026, 11, 27))
            assert sec in VALID_SECTORS
            mapped[str(row.ticker)] = sec

        assert mapped["CROX"] == "Consumer Discretionary"
        assert mapped["SSRM"] == "Materials"
        assert mapped["VAC"] == "Consumer Discretionary"
        assert mapped["CXW"] == "Industrials"
        assert mapped["BMBL"] == "Communication Services"
        assert mapped["AMN"] == "Health Care"
        assert mapped["PBI"] == "Industrials"
        assert mapped["LNG"] == "Energy"
