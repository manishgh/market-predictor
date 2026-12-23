"""Compressed Stage 2a company-facts projections must reproduce the full-payload semantics exactly."""

from __future__ import annotations

import copy
import math
from datetime import date
from typing import Any

from market_predictor.catalysts.sec_filings.content_features import compute_causal_fundamental_surprise
from market_predictor.cohorts.training.compressed_issuer_facts import (
    compress_facts,
    compress_slim_facts,
    decompress_facts,
    decompress_slim_facts,
)
from market_predictor.cohorts.training.source_loaders import _slim_company_facts_for_date_queries
from market_predictor.features.fundamentals import keep_filed_by, project_needed_rows
from market_predictor.universe.operating_stocks import (
    classify_us_operating_common_stock,
    latest_causal_common_shares,
)

LAST_FILED = "2024-05-28"
FUTURE_FILED = "2024-08-09"


def _quarter_rows(base: float, step: float, *, form: str = "10-Q") -> list[dict[str, Any]]:
    quarters = [
        ("2021-01-01", "2021-03-31", "2021-05-05"), ("2021-04-01", "2021-06-30", "2021-08-04"),
        ("2021-07-01", "2021-09-30", "2021-11-03"), ("2021-10-01", "2021-12-31", "2022-02-16"),
        ("2022-01-01", "2022-03-31", "2022-05-04"), ("2022-04-01", "2022-06-30", "2022-08-03"),
        ("2022-07-01", "2022-09-30", "2022-11-02"), ("2022-10-01", "2022-12-31", "2023-02-15"),
        ("2023-01-01", "2023-03-31", "2023-05-03"), ("2023-04-01", "2023-06-30", "2023-08-02"),
        ("2023-07-01", "2023-09-30", "2023-11-01"), ("2023-10-01", "2023-12-31", "2024-02-14"),
        ("2024-01-01", "2024-03-31", "2024-05-01"),
    ]
    rows = [
        {"start": s, "end": e, "val": base + step * i + 0.1 + 0.2, "accn": f"0000-{i:02d}", "fy": 2021 + i // 4,
         "fp": f"Q{i % 4 + 1}", "form": form, "filed": f, "frame": None}
        for i, (s, e, f) in enumerate(quarters)
    ]
    # Restated future-dated filing: must stay invisible at every decision date before it was filed.
    rows.append({"start": "2024-01-01", "end": "2024-03-31", "val": -0.0 + 9.99e9, "accn": "future", "fy": 2024,
                 "fp": "Q1", "form": "10-Q/A", "filed": FUTURE_FILED})
    return rows


def _payload() -> dict[str, Any]:
    shares = [
        {"end": "2023-04-20", "val": 1_000_000_000, "accn": "s1", "form": "10-Q", "filed": "2023-05-03"},
        {"end": "2024-04-20", "val": 1_020_000_000, "accn": "s2", "form": "10-Q", "filed": "2024-05-01"},
        {"end": "2024-07-20", "val": 5_000_000_000, "accn": "future", "form": "10-Q", "filed": FUTURE_FILED},
    ]
    assets = [
        {"end": "2023-12-31", "val": 123456789012345678, "accn": "a1", "form": "10-K", "filed": "2024-02-14"},
        {"end": "2024-06-30", "val": 9.0e17, "accn": "future", "form": "10-Q", "filed": FUTURE_FILED},
    ]
    return {
        "cik": 1234,
        "entityName": "Synthetic Operating Co",
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"label": "Shares", "units": {"shares": shares}}},
            "us-gaap": {
                "EarningsPerShareDiluted": {"units": {"USD/shares": _quarter_rows(0.5, 0.03)}},
                "Revenues": {"units": {"USD": _quarter_rows(1.0e9, 2.5e7)}},
                "CostOfRevenue": {"units": {"USD": _quarter_rows(6.0e8, 1.0e7)}},
                "NetIncomeLoss": {"units": {"USD": _quarter_rows(1.0e8, 1.0e6, form="10-K")}},
                "Assets": {"units": {"USD": assets}},
                "UnrelatedConcept": {"units": {"USD": _quarter_rows(1.0, 1.0)}},
            },
        },
    }


def _strip_future(payload: dict[str, Any]) -> dict[str, Any]:
    clean = copy.deepcopy(payload)
    for concepts in clean["facts"].values():
        for concept in concepts.values():
            for unit, rows in concept["units"].items():
                concept["units"][unit] = [row for row in rows if row["filed"] <= LAST_FILED]
    return clean


def test_compressed_slim_facts_round_trip_exactly() -> None:
    slim_classify, slim_numeric = _slim_company_facts_for_date_queries(_payload())
    decoded = decompress_slim_facts(compress_slim_facts(slim_classify, slim_numeric))
    assert decoded == (slim_classify, slim_numeric)
    assert decompress_slim_facts(compress_slim_facts(None, None)) == (None, None)
    eps_rows = decoded[1]["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"]  # type: ignore[index]
    assert all(isinstance(row["val"], float) for row in eps_rows)
    assert decoded[1]["facts"]["us-gaap"].get("UnrelatedConcept") is None  # type: ignore[index]


def test_compressed_slim_facts_give_identical_causal_consumer_outputs() -> None:
    payload = _payload()
    slim_classify, slim_numeric = _slim_company_facts_for_date_queries(payload)
    dec_classify, dec_numeric = decompress_slim_facts(compress_slim_facts(slim_classify, slim_numeric))
    clean_classify, clean_numeric = _slim_company_facts_for_date_queries(_strip_future(payload))
    assert dec_numeric is not None and clean_numeric is not None
    for as_of in (date(2023, 6, 1), date(2024, 5, 2), date(2024, 5, 28)):
        assert latest_causal_common_shares(dec_numeric, as_of_date=as_of) == latest_causal_common_shares(
            slim_numeric, as_of_date=as_of
        )
        # Future-dated filings stay invisible: same answer as a payload that never contained them.
        assert latest_causal_common_shares(dec_numeric, as_of_date=as_of) == latest_causal_common_shares(
            clean_numeric, as_of_date=as_of
        )
        surprise = compute_causal_fundamental_surprise(dec_numeric, as_of_date=as_of)
        assert surprise == compute_causal_fundamental_surprise(slim_numeric, as_of_date=as_of)
        assert surprise == compute_causal_fundamental_surprise(clean_numeric, as_of_date=as_of)
        kwargs: dict[str, Any] = {"entity_name": "Synthetic Operating Co", "sic": 3571, "dated_sec_forms": [],
                                  "as_of_date": as_of}
        assert classify_us_operating_common_stock(company_facts_payload=dec_classify, **kwargs) == (
            classify_us_operating_common_stock(company_facts_payload=slim_classify, **kwargs)
        )
    assert latest_causal_common_shares(dec_numeric, as_of_date=date(2024, 5, 28)) == 1_020_000_000


def test_projected_needed_rows_match_full_payload_rule_two() -> None:
    payload = _payload()
    projected = project_needed_rows(payload)
    assert set(projected["facts"]["us-gaap"]) == {"Revenues", "CostOfRevenue", "NetIncomeLoss", "Assets"}
    assert "EarningsPerShareDiluted" not in projected["facts"]["us-gaap"]
    full_kept, full_counts = keep_filed_by(payload, LAST_FILED)
    decoded_kept, decoded_counts = keep_filed_by(decompress_facts(compress_facts(projected)), LAST_FILED)
    assert decoded_kept == full_kept
    assert decoded_counts == full_counts
    assert all(fact.filed.isoformat() <= LAST_FILED for facts in decoded_kept.values() for fact in facts)
    assert all(fact.accession != "future" for facts in decoded_kept.values() for fact in facts)
    assets = decoded_kept["us-gaap:Assets"]
    assert [fact.value for fact in assets] == [float(123456789012345678)]
    revenue_values = [fact.value for fact in decoded_kept["us-gaap:Revenues"]]
    assert revenue_values == [fact.value for fact in full_kept["us-gaap:Revenues"]]
    assert all(math.isfinite(value) for value in revenue_values)


def test_project_needed_rows_on_empty_or_missing_facts() -> None:
    assert project_needed_rows({}) == {"facts": {}}
    assert keep_filed_by(project_needed_rows({"facts": {"us-gaap": {}}}), LAST_FILED)[0] == {}
