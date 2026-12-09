"""Unit, causality, future-poison, and real-data tests for `sec_content_features` (`WP-B2`)."""

from __future__ import annotations

import copy
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from market_predictor.catalysts.sec_filings.content_features import (
    SEC_CONTENT_FEATURE_NAMES,
    SecFilingRecord,
    assemble_sec_content_features,
    compute_causal_fundamental_surprise,
    compute_dilution_and_distress_features,
    compute_insider_cluster_features,
    is_ceo_cfo_title,
    parse_form4_open_market_buys,
    sec_content_feature_contract_sha256,
)

REAL_COMPANY_FACTS_PATH = Path(
    "data/research/research_lane/wider_us_universe/company_facts/0000001750/company_facts.json"
)


def _make_form4_xml(
    *,
    document_type: str = "4",
    owner_cik: str = "0001234567",
    owner_name: str = "JANE DOE",
    is_director: str = "1",
    is_officer: str = "1",
    officer_title: str = "Chief Executive Officer",
    transactions_xml: str = "",
    derivative_xml: str = "",
) -> str:
    return f"""<?xml version="1.0"?>
<ownershipDocument>
    <schemaVersion>X0508</schemaVersion>
    <documentType>{document_type}</documentType>
    <periodOfReport>2024-03-15</periodOfReport>
    <issuer>
        <issuerCik>0000001750</issuerCik>
        <issuerName>AAR CORP</issuerName>
        <issuerTradingSymbol>AIR</issuerTradingSymbol>
    </issuer>
    <reportingOwner>
        <reportingOwnerId>
            <rptOwnerCik>{owner_cik}</rptOwnerCik>
            <rptOwnerName>{owner_name}</rptOwnerName>
        </reportingOwnerId>
        <reportingOwnerRelationship>
            <isDirector>{is_director}</isDirector>
            <isOfficer>{is_officer}</isOfficer>
            <isTenPercentOwner>0</isTenPercentOwner>
            <isOther>0</isOther>
            <officerTitle>{officer_title}</officerTitle>
        </reportingOwnerRelationship>
    </reportingOwner>
    <nonDerivativeTable>
        {transactions_xml}
    </nonDerivativeTable>
    <derivativeTable>
        {derivative_xml}
    </derivativeTable>
</ownershipDocument>
"""


def _tx_xml(
    *,
    code: str,
    acquired_disposed: str,
    shares: str = "1000",
    price: str | None = "50.00",
    tx_date: str = "2024-03-14",
    equity_swap: str = "0",
) -> str:
    price_block = (
        f"<transactionPricePerShare><value>{price}</value></transactionPricePerShare>"
        if price is not None
        else "<transactionPricePerShare><footnoteId id='F1'/></transactionPricePerShare>"
    )
    return f"""
        <nonDerivativeTransaction>
            <securityTitle><value>Common Stock</value></securityTitle>
            <transactionDate><value>{tx_date}</value></transactionDate>
            <transactionCoding>
                <transactionFormType>4</transactionFormType>
                <transactionCode>{code}</transactionCode>
                <equitySwapInvolved>{equity_swap}</equitySwapInvolved>
            </transactionCoding>
            <transactionAmounts>
                <transactionShares><value>{shares}</value></transactionShares>
                {price_block}
                <transactionAcquiredDisposedCode><value>{acquired_disposed}</value></transactionAcquiredDisposedCode>
            </transactionAmounts>
        </nonDerivativeTransaction>
    """


def _build_synthetic_company_facts(
    quarters: list[tuple[date, date, date, float, float, float]],
    *,
    use_cost_of_revenue_only: bool = False,
) -> dict[str, Any]:
    """Build a valid SEC `company_facts` JSON payload from `(start, end, filed, eps, rev, gp)` rows."""
    eps_rows: list[dict[str, Any]] = []
    rev_rows: list[dict[str, Any]] = []
    gp_rows: list[dict[str, Any]] = []
    cor_rows: list[dict[str, Any]] = []
    for idx, (start_d, end_d, filed_d, eps_v, rev_v, gp_v) in enumerate(quarters):
        base = {
            "start": start_d.isoformat(),
            "end": end_d.isoformat(),
            "filed": filed_d.isoformat(),
            "form": "10-Q",
            "accn": f"0000001750-24-{idx:06d}",
        }
        eps_rows.append({**base, "val": eps_v})
        rev_rows.append({**base, "val": rev_v})
        if use_cost_of_revenue_only:
            cor_rows.append({**base, "val": rev_v - gp_v})
        else:
            gp_rows.append({**base, "val": gp_v})

    us_gaap: dict[str, Any] = {
        "EarningsPerShareDiluted": {"units": {"USD/shares": eps_rows}},
        "Revenues": {"units": {"USD": rev_rows}},
    }
    if use_cost_of_revenue_only:
        us_gaap["CostOfRevenue"] = {"units": {"USD": cor_rows}}
    else:
        us_gaap["GrossProfit"] = {"units": {"USD": gp_rows}}

    return {"cik": 1750, "entityName": "SYNTHETIC CORP", "facts": {"us-gaap": us_gaap}}


# ---------------------------------------------------------------------------
# 0. Feature Contract & Assembler Tests
# ---------------------------------------------------------------------------


def test_feature_contract_names_and_deterministic_hash() -> None:
    expected = (
        "insider_unique_buyers_20d",
        "insider_buy_usd_vs_adv",
        "ceo_cfo_buy_flag_20d",
        "dilutive_offering_flag_60d",
        "dilutive_offering_count_60d",
        "accounting_distress_flag_60d",
        "activist_13d_flag_60d",
        "sue_eps_surprise",
        "revenue_acceleration_yoy",
        "gross_margin_delta_yoy",
    )
    assert SEC_CONTENT_FEATURE_NAMES == expected
    assert len(set(SEC_CONTENT_FEATURE_NAMES)) == 10

    digest_a = sec_content_feature_contract_sha256()
    digest_b = sec_content_feature_contract_sha256()
    assert digest_a == digest_b
    assert len(digest_a) == 64
    assert digest_a != sec_content_feature_contract_sha256(tuple(reversed(SEC_CONTENT_FEATURE_NAMES)))


def test_assemble_sec_content_features_preserves_none_when_unqueried() -> None:
    cutoff = datetime(2024, 3, 28, 20, 0, tzinfo=UTC)
    assembled = assemble_sec_content_features(
        decision_cutoff_utc=cutoff,
        as_of_date=date(2024, 3, 28),
        form4_buys=None,
        median_dollar_vol_20d=25_000_000.0,
        form4_queried=False,
        sec_filings=None,
        sec_queried=False,
        company_facts_payload=None,
    )
    assert tuple(assembled.keys()) == SEC_CONTENT_FEATURE_NAMES
    assert all(value is None for value in assembled.values())


# ---------------------------------------------------------------------------
# A. Form 4 Open-Market Purchase Parser & Cluster Features Tests
# ---------------------------------------------------------------------------


def test_parse_form4_only_keeps_open_market_buys_and_rejects_non_p_codes() -> None:
    transactions = "".join(
        [
            _tx_xml(code="P", acquired_disposed="A", shares="2000", price="50.00"),  # valid open-market buy
            _tx_xml(code="P", acquired_disposed="A", shares="500", price="52.00"),  # second valid tranche
            _tx_xml(code="A", acquired_disposed="A", shares="10000", price="0"),  # grant -> reject
            _tx_xml(code="A", acquired_disposed="A", shares="5000", price="50.00"),  # grant with price -> reject
            _tx_xml(code="M", acquired_disposed="A", shares="4000", price="25.00"),  # option exercise -> reject
            _tx_xml(code="F", acquired_disposed="D", shares="1500", price="50.00"),  # tax withholding -> reject
            _tx_xml(code="G", acquired_disposed="D", shares="300", price="50.00"),  # gift -> reject
            _tx_xml(code="G", acquired_disposed="A", shares="300", price="50.00"),  # gift acquired -> reject
            _tx_xml(code="S", acquired_disposed="D", shares="8000", price="55.00"),  # open-market sale -> reject
            _tx_xml(code="P", acquired_disposed="D", shares="1000", price="50.00"),  # P but disposed -> reject
            _tx_xml(code="P", acquired_disposed="A", shares="1000", price="50.00", equity_swap="1"),  # swap -> reject
            _tx_xml(code="P", acquired_disposed="A", shares="1000", price=None),  # missing price -> reject
        ]
    )
    derivative_tx = """
        <derivativeTransaction>
            <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
            <transactionAmounts>
                <transactionShares><value>9999</value></transactionShares>
                <transactionPricePerShare><value>5.00</value></transactionPricePerShare>
                <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
            </transactionAmounts>
        </derivativeTransaction>
    """
    xml_doc = _make_form4_xml(
        owner_cik="1234567",
        owner_name="HOLMES JOHN M",
        is_director="1",
        is_officer="1",
        officer_title="Chairman, President &amp; CEO",
        transactions_xml=transactions,
        derivative_xml=derivative_tx,
    )
    accepted = datetime(2024, 3, 15, 20, 15, tzinfo=UTC)
    buys = parse_form4_open_market_buys(
        xml_doc,
        accepted_at_utc=accepted,
        accession_number="0001234567-24-000010",
    )

    assert len(buys) == 2
    assert buys[0].buyer_id == "cik:0001234567"
    assert buys[0].is_director is True
    assert buys[0].is_officer is True
    assert buys[0].is_ceo_cfo is True
    assert buys[0].transaction_code == "P"
    assert buys[0].acquired_disposed == "A"
    assert buys[0].shares == pytest.approx(2000.0)
    assert buys[0].price_per_share == pytest.approx(50.0)
    assert buys[0].usd_value == pytest.approx(100_000.0)
    assert buys[1].usd_value == pytest.approx(26_000.0)
    assert buys[0].accepted_at_utc == accepted
    assert buys[0].issuer_cik == "0000001750"
    assert buys[0].issuer_symbol == "AIR"


def test_parse_form4_rejects_non_form4_and_unsafe_or_malformed_xml() -> None:
    form3 = _make_form4_xml(
        document_type="3",
        transactions_xml=_tx_xml(code="P", acquired_disposed="A", shares="100", price="20.00"),
    )
    assert parse_form4_open_market_buys(form3) == ()

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        parse_form4_open_market_buys("<!DOCTYPE foo [<!ENTITY xxe 'bad'>]><ownershipDocument/>")

    with pytest.raises(ValueError, match="malformed Form 4 XML"):
        parse_form4_open_market_buys("<ownershipDocument><unclosed>")


def test_ceo_cfo_title_classification() -> None:
    assert is_ceo_cfo_title("Chief Executive Officer") is True
    assert is_ceo_cfo_title("CEO") is True
    assert is_ceo_cfo_title("Co-CEO & Director") is True
    assert is_ceo_cfo_title("EVP and Chief Financial Officer") is True
    assert is_ceo_cfo_title("SVP & CFO") is True
    assert is_ceo_cfo_title("President") is True
    assert is_ceo_cfo_title("Co-President") is True

    assert is_ceo_cfo_title("Vice President, Sales") is False
    assert is_ceo_cfo_title("Executive Vice President") is False
    assert is_ceo_cfo_title("Senior Vice President & General Counsel") is False
    assert is_ceo_cfo_title("Chief Operating Officer") is False
    assert is_ceo_cfo_title("Former President") is False
    assert is_ceo_cfo_title(None) is False


def test_compute_insider_cluster_causality_window_and_missingness() -> None:
    cutoff = datetime(2024, 3, 28, 20, 0, tzinfo=UTC)
    # Construct 25 consecutive weekday sessions ending 2024-03-28
    session_dates = [
        date(2024, 2, 23),
        date(2024, 2, 26),
        date(2024, 2, 27),
        date(2024, 2, 28),
        date(2024, 2, 29),
        # 20-session window starts at 2024-03-01 (index -20)
        date(2024, 3, 1),
        date(2024, 3, 4),
        date(2024, 3, 5),
        date(2024, 3, 6),
        date(2024, 3, 7),
        date(2024, 3, 8),
        date(2024, 3, 11),
        date(2024, 3, 12),
        date(2024, 3, 13),
        date(2024, 3, 14),
        date(2024, 3, 15),
        date(2024, 3, 18),
        date(2024, 3, 19),
        date(2024, 3, 20),
        date(2024, 3, 21),
        date(2024, 3, 22),
        date(2024, 3, 25),
        date(2024, 3, 26),
        date(2024, 3, 27),
        date(2024, 3, 28),
    ]

    # 1. Valid in-window director buy (non-CEO/CFO)
    dir_buys = parse_form4_open_market_buys(
        _make_form4_xml(
            owner_cik="1000001",
            owner_name="DIRECTOR ONE",
            is_director="1",
            is_officer="0",
            officer_title="",
            transactions_xml=_tx_xml(code="P", acquired_disposed="A", shares="1000", price="50.00"),
        ),
        accepted_at_utc=datetime(2024, 3, 10, 18, 0, tzinfo=UTC),
    )
    # 2. Valid in-window CFO buy (2 tranches by same CFO -> still 1 additional unique buyer)
    cfo_buys = parse_form4_open_market_buys(
        _make_form4_xml(
            owner_cik="1000002",
            owner_name="CFO ONE",
            is_director="0",
            is_officer="1",
            officer_title="Chief Financial Officer",
            transactions_xml=(
                _tx_xml(code="P", acquired_disposed="A", shares="2000", price="50.00")
                + _tx_xml(code="P", acquired_disposed="A", shares="1000", price="50.00")
            ),
        ),
        accepted_at_utc=cutoff,  # exact cutoff boundary -> INCLUDED
    )
    # 3. Future buy 1 second AFTER cutoff -> MUST BE EXCLUDED
    future_ceo_buys = parse_form4_open_market_buys(
        _make_form4_xml(
            owner_cik="1000003",
            owner_name="FUTURE CEO",
            is_director="1",
            is_officer="1",
            officer_title="CEO",
            transactions_xml=_tx_xml(code="P", acquired_disposed="A", shares="50000", price="100.00"),
        ),
        accepted_at_utc=cutoff + timedelta(seconds=1),
    )
    # 4. Stale buy BEFORE 20-session window (2024-02-28) -> MUST BE EXCLUDED
    stale_buys = parse_form4_open_market_buys(
        _make_form4_xml(
            owner_cik="1000004",
            owner_name="STALE BUYER",
            is_director="1",
            is_officer="1",
            officer_title="President",
            transactions_xml=_tx_xml(code="P", acquired_disposed="A", shares="20000", price="50.00"),
        ),
        accepted_at_utc=datetime(2024, 2, 28, 18, 0, tzinfo=UTC),
    )

    # Combined: only dir_buys ($50k) + cfo_buys ($150k) = $200k across 2 unique buyers; CFO flag = 1.0
    feats = compute_insider_cluster_features(
        [*dir_buys, *cfo_buys, *future_ceo_buys, *stale_buys],
        decision_cutoff_utc=cutoff,
        median_dollar_vol_20d=20_000_000.0,
        session_dates=session_dates,
        form4_queried=True,
    )
    assert feats["insider_unique_buyers_20d"] == 2.0
    assert feats["insider_buy_usd_vs_adv"] == pytest.approx(200_000.0 / 20_000_000.0)
    assert feats["ceo_cfo_buy_flag_20d"] == 1.0

    # Without CFO buy, only director buy + future CEO buy -> CEO/CFO flag MUST be 0.0 (future excluded!)
    feats_no_cfo = compute_insider_cluster_features(
        [*dir_buys, *future_ceo_buys],
        decision_cutoff_utc=cutoff,
        median_dollar_vol_20d=20_000_000.0,
        session_dates=session_dates,
        form4_queried=True,
    )
    assert feats_no_cfo["insider_unique_buyers_20d"] == 1.0
    assert feats_no_cfo["insider_buy_usd_vs_adv"] == pytest.approx(50_000.0 / 20_000_000.0)
    assert feats_no_cfo["ceo_cfo_buy_flag_20d"] == 0.0

    # Unqueried Form 4 coverage -> strictly None (never 0.0)
    feats_unqueried = compute_insider_cluster_features(
        [],
        decision_cutoff_utc=cutoff,
        median_dollar_vol_20d=20_000_000.0,
        form4_queried=False,
    )
    assert feats_unqueried == {
        "insider_unique_buyers_20d": None,
        "insider_buy_usd_vs_adv": None,
        "ceo_cfo_buy_flag_20d": None,
    }

    # Queried with zero buys -> 0.0 when ADV is valid, None for ratio when ADV is missing/invalid
    feats_zero = compute_insider_cluster_features(
        [],
        decision_cutoff_utc=cutoff,
        median_dollar_vol_20d=20_000_000.0,
        form4_queried=True,
    )
    assert feats_zero == {
        "insider_unique_buyers_20d": 0.0,
        "insider_buy_usd_vs_adv": 0.0,
        "ceo_cfo_buy_flag_20d": 0.0,
    }

    feats_no_adv = compute_insider_cluster_features(
        dir_buys,
        decision_cutoff_utc=cutoff,
        median_dollar_vol_20d=None,
        session_dates=session_dates,
        form4_queried=True,
    )
    assert feats_no_adv["insider_unique_buyers_20d"] == 1.0
    assert feats_no_adv["insider_buy_usd_vs_adv"] is None
    assert feats_no_adv["ceo_cfo_buy_flag_20d"] == 0.0

    # Default XNYS 20-session calendar resolution (without explicit session_dates) matches exactly
    feats_xnys = compute_insider_cluster_features(
        [*dir_buys, *cfo_buys, *future_ceo_buys, *stale_buys],
        decision_cutoff_utc=cutoff,
        median_dollar_vol_20d=20_000_000.0,
        form4_queried=True,
    )
    assert feats_xnys == feats

    with pytest.raises(ValueError, match="timezone-aware"):
        compute_insider_cluster_features(
            [],
            decision_cutoff_utc=datetime(2024, 3, 28, 20, 0),  # naive
            median_dollar_vol_20d=20_000_000.0,
        )


# ---------------------------------------------------------------------------
# B. Dilution, Accounting Distress & Activist 13D Tests
# ---------------------------------------------------------------------------


def test_dilution_distress_and_activist_13d_triggers_and_causality() -> None:
    cutoff = datetime(2024, 5, 28, 20, 0, tzinfo=UTC)

    # Unqueried returns strictly None (NOT 0.0)
    unqueried = compute_dilution_and_distress_features(
        [],
        decision_cutoff_utc=cutoff,
        sec_queried=False,
    )
    assert unqueried == {
        "dilutive_offering_flag_60d": None,
        "dilutive_offering_count_60d": None,
        "accounting_distress_flag_60d": None,
        "activist_13d_flag_60d": None,
    }

    # Missing filings object (None) returns strictly None
    missing_obj = compute_dilution_and_distress_features(
        None,
        decision_cutoff_utc=cutoff,
        sec_queried=True,
    )
    assert all(v is None for v in missing_obj.values())

    # Queried with no filings -> 0.0
    empty_queried = compute_dilution_and_distress_features(
        [],
        decision_cutoff_utc=cutoff,
        sec_queried=True,
    )
    assert empty_queried == {
        "dilutive_offering_flag_60d": 0.0,
        "dilutive_offering_count_60d": 0.0,
        "accounting_distress_flag_60d": 0.0,
        "activist_13d_flag_60d": 0.0,
    }

    # Test 424B5 + S-3ASR (with duplicate accn deduplicated), NT 10-Q, SC 13D, plus out-of-window/future
    filings: list[SecFilingRecord | dict[str, Any]] = [
        SecFilingRecord(
            sec_form="424B5",
            available_at_utc=cutoff - timedelta(days=10),
            accession_number="0001-24-000001",
        ),
        # Duplicate accession number must not double-count
        SecFilingRecord(
            sec_form="424B5",
            available_at_utc=cutoff - timedelta(days=10),
            accession_number="0001-24-000001",
        ),
        {
            "sec_form": "S-3ASR",
            "available_at_utc": (cutoff - timedelta(days=30)).isoformat(),
            "accession_number": "0001-24-000002",
        },
        SecFilingRecord(
            sec_form="NT 10-Q",
            available_at_utc=cutoff - timedelta(days=5),
        ),
        SecFilingRecord(
            sec_form="SC 13D",
            available_at_utc=cutoff - timedelta(days=2),
        ),
        # Future 424B3 (1 second after cutoff) -> EXCLUDED
        SecFilingRecord(
            sec_form="424B3",
            available_at_utc=cutoff + timedelta(seconds=1),
            accession_number="0001-24-000099",
        ),
        # Stale S-1 (61 days before cutoff) -> EXCLUDED
        SecFilingRecord(
            sec_form="S-1",
            available_at_utc=cutoff - timedelta(days=61),
            accession_number="0001-24-000000",
        ),
        # Benign filings (10-Q, S-8, SC 13G, 8-K item 2.02) -> ignored
        SecFilingRecord(sec_form="10-Q", available_at_utc=cutoff - timedelta(days=15)),
        SecFilingRecord(sec_form="S-8", available_at_utc=cutoff - timedelta(days=12)),
        SecFilingRecord(sec_form="SC 13G", available_at_utc=cutoff - timedelta(days=8)),
        SecFilingRecord(sec_form="8-K", item_codes="2.02, 9.01", available_at_utc=cutoff - timedelta(days=4)),
    ]
    res = compute_dilution_and_distress_features(filings, decision_cutoff_utc=cutoff, sec_queried=True)
    assert res == {
        "dilutive_offering_flag_60d": 1.0,
        "dilutive_offering_count_60d": 2.0,
        "accounting_distress_flag_60d": 1.0,
        "activist_13d_flag_60d": 1.0,
    }


def test_8k_item_402_and_sc13da_and_invalid_clock_rejection() -> None:
    cutoff = datetime(2024, 5, 28, 20, 0, tzinfo=UTC)

    # 8-K Item 4.02 triggers accounting_distress_flag_60d; SC 13D/A triggers activist_13d_flag_60d
    res = compute_dilution_and_distress_features(
        [
            SecFilingRecord(
                sec_form="8-K",
                item_codes="2.02, 4.02, 9.01",
                available_at_utc=cutoff - timedelta(days=1),
            ),
            SecFilingRecord(
                sec_form="SC 13D/A",
                available_at_utc=cutoff - timedelta(days=3),
            ),
        ],
        decision_cutoff_utc=cutoff,
        sec_queried=True,
    )
    assert res["dilutive_offering_flag_60d"] == 0.0
    assert res["dilutive_offering_count_60d"] == 0.0
    assert res["accounting_distress_flag_60d"] == 1.0
    assert res["activist_13d_flag_60d"] == 1.0

    # 8-K Item 14.02 or 2.02 must NOT trigger Item 4.02
    res_benign = compute_dilution_and_distress_features(
        [
            SecFilingRecord(
                sec_form="8-K",
                item_codes="2.02, 7.01, 14.02",
                available_at_utc=cutoff - timedelta(days=1),
            )
        ],
        decision_cutoff_utc=cutoff,
        sec_queried=True,
    )
    assert res_benign["accounting_distress_flag_60d"] == 0.0

    # Future 8-K Item 4.02 must NOT trigger
    res_future = compute_dilution_and_distress_features(
        [
            SecFilingRecord(
                sec_form="8-K",
                item_codes=["4.02"],
                available_at_utc=cutoff + timedelta(minutes=1),
            )
        ],
        decision_cutoff_utc=cutoff,
        sec_queried=True,
    )
    assert res_future["accounting_distress_flag_60d"] == 0.0

    # Availability before acceptance is a clock violation -> ValueError
    with pytest.raises(ValueError, match="cannot precede accepted_at_utc"):
        compute_dilution_and_distress_features(
            [
                SecFilingRecord(
                    sec_form="424B5",
                    accepted_at_utc=cutoff - timedelta(hours=1),
                    available_at_utc=cutoff - timedelta(hours=2),
                )
            ],
            decision_cutoff_utc=cutoff,
            sec_queried=True,
        )


# ---------------------------------------------------------------------------
# C. Causal Quarterly Fundamental Surprise, Future-Poison & Real-Data Tests
# ---------------------------------------------------------------------------


def _standard_eight_quarters() -> list[tuple[date, date, date, float, float, float]]:
    """Eight contiguous quarters (2022-Q1..2023-Q4) with known EPS, revenue, and gross profit."""
    return [
        # (start, end, filed, eps, revenue, gross_profit)
        (date(2022, 1, 1), date(2022, 3, 31), date(2022, 5, 5), 1.00, 100.0, 40.0),
        (date(2022, 4, 1), date(2022, 6, 30), date(2022, 8, 4), 1.10, 110.0, 44.0),
        (date(2022, 7, 1), date(2022, 9, 30), date(2022, 11, 3), 1.20, 120.0, 48.0),
        (date(2022, 10, 1), date(2022, 12, 31), date(2023, 2, 20), 1.30, 130.0, 52.0),
        # Year 2: YoY EPS diffs = [+0.10, +0.20, +0.15, +0.35]
        (date(2023, 1, 1), date(2023, 3, 31), date(2023, 5, 4), 1.10, 110.0, 46.2),
        (date(2023, 4, 1), date(2023, 6, 30), date(2023, 8, 3), 1.30, 126.5, 53.13),
        (date(2023, 7, 1), date(2023, 9, 30), date(2023, 11, 2), 1.35, 132.0, 55.44),  # yoy rev = +10%
        (date(2023, 10, 1), date(2023, 12, 31), date(2024, 2, 22), 1.65, 156.0, 70.20),  # yoy rev = +20%, gm = 45% vs 40%
    ]


def test_causal_fundamental_surprise_exact_formulas_and_edge_cases() -> None:
    quarters = _standard_eight_quarters()
    payload = _build_synthetic_company_facts(quarters)
    as_of = date(2024, 3, 1)

    res = compute_causal_fundamental_surprise(payload, as_of_date=as_of)

    expected_diffs = np.asarray([0.10, 0.20, 0.15, 0.35], dtype=np.float64)
    expected_sue = float(0.35 / np.std(expected_diffs, ddof=1))
    # yoy_rev_q0 = (156 - 130)/130 = 0.20; yoy_rev_q1 = (132 - 120)/120 = 0.10 -> accel = +0.10
    expected_rev_accel = 0.20 - 0.10
    # gm_q0 = 70.20 / 156.0 = 0.45; gm_q_minus_4 = 52.0 / 130.0 = 0.40 -> delta = +0.05
    expected_gm_delta = 0.45 - 0.40

    assert res["sue_eps_surprise"] == pytest.approx(expected_sue, rel=1e-12)
    assert res["revenue_acceleration_yoy"] == pytest.approx(expected_rev_accel, rel=1e-12)
    assert res["gross_margin_delta_yoy"] == pytest.approx(expected_gm_delta, rel=1e-12)

    # CostOfRevenue fallback produces identical gross_margin_delta_yoy
    payload_cor = _build_synthetic_company_facts(quarters, use_cost_of_revenue_only=True)
    res_cor = compute_causal_fundamental_surprise(payload_cor, as_of_date=as_of)
    assert res_cor["gross_margin_delta_yoy"] == pytest.approx(expected_gm_delta, rel=1e-12)

    # Fewer than 4 YoY EPS quarters -> sue_eps_surprise is None
    short_payload = _build_synthetic_company_facts(quarters[:-1])  # only 3 YoY EPS diffs
    res_short = compute_causal_fundamental_surprise(short_payload, as_of_date=as_of)
    assert res_short["sue_eps_surprise"] is None

    # Constant YoY EPS changes (std == 0) -> sue_eps_surprise is None
    flat_quarters = [
        (s, e, f, 1.0 + (0.2 if e.year == 2023 else 0.0), r, g)
        for s, e, f, _, r, g in quarters
    ]
    res_flat = compute_causal_fundamental_surprise(
        _build_synthetic_company_facts(flat_quarters),
        as_of_date=as_of,
    )
    assert res_flat["sue_eps_surprise"] is None

    # Non-single-quarter duration (e.g. 365-day FY row) is strictly ignored
    payload_with_fy = copy.deepcopy(payload)
    payload_with_fy["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        {
            "start": "2023-01-01",
            "end": "2023-12-31",
            "filed": "2024-02-22",
            "val": 999_999.0,
            "form": "10-K",
        }
    )
    res_with_fy = compute_causal_fundamental_surprise(payload_with_fy, as_of_date=as_of)
    assert res_with_fy == res

    # None payload returns all None
    assert compute_causal_fundamental_surprise(None, as_of_date=as_of) == {
        "sue_eps_surprise": None,
        "revenue_acceleration_yoy": None,
        "gross_margin_delta_yoy": None,
    }


def test_causal_fundamental_surprise_future_poison_bit_for_bit_invariance() -> None:
    quarters = _standard_eight_quarters()
    # Add a 9th quarter filed AFTER as_of_date
    quarters.append((date(2024, 1, 1), date(2024, 3, 31), date(2024, 5, 2), 9.99, 999.0, 888.0))
    clean_payload = _build_synthetic_company_facts(quarters)

    as_of = date(2024, 3, 1)
    baseline = compute_causal_fundamental_surprise(clean_payload, as_of_date=as_of)
    assert all(v is not None and math.isfinite(v) for v in baseline.values())

    # Poison every fact with filed > as_of_date AND inject future restatements of historical quarters
    poisoned = copy.deepcopy(clean_payload)
    gaap = poisoned["facts"]["us-gaap"]
    for concept, unit in [
        ("EarningsPerShareDiluted", "USD/shares"),
        ("Revenues", "USD"),
        ("GrossProfit", "USD"),
    ]:
        rows = gaap[concept]["units"][unit]
        for row in rows:
            if row["filed"] > as_of.isoformat():
                row["val"] = -123_456.789
        # Inject future restatement of q0 (`2023-12-31`) filed 1 day after as_of_date
        rows.append(
            {
                "start": "2023-10-01",
                "end": "2023-12-31",
                "filed": (as_of + timedelta(days=1)).isoformat(),
                "val": 777_777.0,
                "form": "10-K/A",
            }
        )
        # Inject future quarter ending after as_of_date even if erroneously back-filed
        rows.append(
            {
                "start": "2024-01-01",
                "end": "2024-03-31",
                "filed": as_of.isoformat(),
                "val": 888_888.0,
                "form": "10-Q",
            }
        )

    after_poison = compute_causal_fundamental_surprise(poisoned, as_of_date=as_of)
    # Bit-for-bit identical across all three features
    assert after_poison == baseline


def test_real_data_spot_check_aar_corp_company_facts_and_future_poison() -> None:
    """Spot-check real retained SEC `company_facts.json` (AAR CORP, CIK 0000001750) at 2024-05-28."""
    assert REAL_COMPANY_FACTS_PATH.exists(), f"Missing retained real SEC file: {REAL_COMPANY_FACTS_PATH}"
    raw_payload: dict[str, Any] = json.loads(REAL_COMPANY_FACTS_PATH.read_text(encoding="utf-8"))

    # Strictly respect sealed research boundary (<= 2024-05-28)
    as_of = date(2024, 5, 28)
    result = compute_causal_fundamental_surprise(raw_payload, as_of_date=as_of)

    # All three features must be finite floats on real AAR CORP Q3 FY24 (ended 2024-02-29, filed 2024-03-21)
    assert result["sue_eps_surprise"] is not None and math.isfinite(result["sue_eps_surprise"])
    assert result["revenue_acceleration_yoy"] is not None and math.isfinite(result["revenue_acceleration_yoy"])
    assert result["gross_margin_delta_yoy"] is not None and math.isfinite(result["gross_margin_delta_yoy"])

    # Verify exact real SEC reported figures for AAR CORP Q3 FY24 vs Q3 FY23 & Q2 FY24 vs Q2 FY23:
    # Revenue: Q3 FY24 = $567.3M vs Q3 FY23 = $521.1M (+8.8659%); Q2 FY24 = $545.4M vs Q2 FY23 = $469.8M (+16.0920%)
    expected_rev_accel = (567_300_000.0 - 521_100_000.0) / 521_100_000.0 - (
        (545_400_000.0 - 469_800_000.0) / 469_800_000.0
    )
    # Gross margin: Q3 FY24 = 110.3/567.3 (19.443%) vs Q3 FY23 = 94.3/521.1 (18.096%) -> +134.7 bps
    expected_gm_delta = (110_300_000.0 / 567_300_000.0) - (94_300_000.0 / 521_100_000.0)
    # Q3 FY24 EPS = 0.39 vs Q3 FY23 = 0.62 -> YoY EPS diff = -0.23 -> negative SUE
    assert result["sue_eps_surprise"] < 0.0
    assert result["revenue_acceleration_yoy"] == pytest.approx(expected_rev_accel, rel=1e-12)
    assert result["gross_margin_delta_yoy"] == pytest.approx(expected_gm_delta, rel=1e-12)

    # Real-data future-poison check: inject mutated future filings (> 2024-05-28) and confirm bit-for-bit equality
    poisoned = copy.deepcopy(raw_payload)
    gaap = poisoned["facts"]["us-gaap"]
    gaap["EarningsPerShareDiluted"]["units"]["USD/shares"].append(
        {"start": "2024-03-01", "end": "2024-05-31", "filed": "2024-07-18", "val": 99.99, "form": "10-K"}
    )
    gaap["RevenueFromContractWithCustomerIncludingAssessedTax"]["units"]["USD"].append(
        {"start": "2023-12-01", "end": "2024-02-29", "filed": "2024-05-29", "val": 1.0, "form": "10-Q/A"}
    )
    gaap["GrossProfit"]["units"]["USD"].append(
        {"start": "2024-03-01", "end": "2024-05-31", "filed": "2024-07-18", "val": -500_000_000.0, "form": "10-K"}
    )
    poisoned_result = compute_causal_fundamental_surprise(poisoned, as_of_date=as_of)
    assert poisoned_result == result
