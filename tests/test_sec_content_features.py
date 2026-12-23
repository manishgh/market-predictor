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
    SecFilingRecord,
    compute_causal_fundamental_surprise,
    compute_dilution_and_distress_features,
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


# ---------------------------------------------------------------------------
# A. Form 4 Open-Market Purchase Parser & Cluster Features Tests
# ---------------------------------------------------------------------------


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
        # Future 424B5 (1 second after cutoff) -> EXCLUDED
        SecFilingRecord(
            sec_form="424B5",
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


def test_forms_the_saved_history_never_collected_do_not_count() -> None:
    cutoff = datetime(2026, 12, 21, 21, 0, tzinfo=UTC)
    filings = [
        SecFilingRecord(sec_form=form, item_codes="4.02", available_at_utc=cutoff - timedelta(days=3), accession_number=form)
        for form in ("424B3", "424B2", "S-3/A", "S-1/A", "F-3", "NT 10-K/A", "8-K/A")
    ]
    assert set(compute_dilution_and_distress_features(filings, decision_cutoff_utc=cutoff).values()) == {0.0}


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
    if not REAL_COMPANY_FACTS_PATH.exists():
        pytest.skip("needs the saved SEC data, which is not in Git")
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
