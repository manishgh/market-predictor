"""Dated stock split evidence and cross-tag corroboration in training and live share histories."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from market_predictor.cohorts.training.source_loaders import _slim_company_facts_for_date_queries
from market_predictor.features.fundamentals.sec_company_facts_schema import (
    COMPANY_FACTS_DIRECTORY,
    COMPANY_FACTS_FILE,
    COMPANY_FACTS_SOURCES,
)
from market_predictor.features.live_cohorts.sec_helpers import slim_facts_for_date
from market_predictor.universe.operating_stocks import (
    evaluate_midcap_liquid_eligibility,
    latest_causal_common_shares,
)
from market_predictor.universe.operating_stocks.share_count_guard import SPLIT_RATIO_TAG


def _assert_train_live_raw_shares(cf: dict[str, Any], day: date, expected: float | None) -> None:
    _, train = _slim_company_facts_for_date_queries(cf)
    _, live = slim_facts_for_date(cf, filed_cutoff_iso=day.isoformat())
    for payload in (train, live, cf):
        actual = latest_causal_common_shares(payload, day)
        if expected is None:
            assert actual is None
        else:
            assert actual == pytest.approx(expected)


def test_split_evidence_must_be_filed_and_match_observed_jump() -> None:
    rows = [
        {"val": 27_000_000, "end": "2024-03-31", "filed": "2024-04-15"},
        {"val": 1_350_000_000, "end": "2024-06-30", "filed": "2024-07-12"},
        {"val": 1_345_000_000, "end": "2024-09-30", "filed": "2024-10-12"},
    ]
    cf: dict[str, Any] = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": rows}}}}}
    ratio = {"val": 50, "end": "2024-06-26", "filed": "2024-07-25"}
    cf["facts"]["us-gaap"] = {SPLIT_RATIO_TAG[1]: {"units": {"pure": [ratio, ratio.copy()]}}}
    assert latest_causal_common_shares(cf, date(2024, 7, 23)) is None
    for day, expected in ((date(2024, 7, 25), 1_350_000_000.0), (date(2024, 11, 1), 1_345_000_000.0)):
        _assert_train_live_raw_shares(cf, day, expected)
    rows[1]["val"] = 27_000_000_000
    assert latest_causal_common_shares(cf, date(2024, 7, 25)) is None


def test_reverse_split_reported_as_greater_than_one_and_reciprocal_filings() -> None:
    """1-for-50 reverse splits frequently report SPLIT_RATIO_TAG val=50.0 (and later 0.02)."""
    rows = [
        {"val": 360_000_000, "end": "2020-03-31", "filed": "2020-04-20"},
        {"val": 7_200_000, "end": "2020-06-30", "filed": "2020-07-20"},
        {"val": 7_250_000, "end": "2020-09-30", "filed": "2020-10-20"},
    ]
    split_rows = [
        {"val": 50.0, "end": "2020-04-20", "filed": "2020-05-08"},
        {"val": 0.02, "end": "2020-04-20", "filed": "2021-02-18"},
        {"val": 1.0, "end": "2020-09-30", "filed": "2020-10-20"},
    ]
    cf: dict[str, Any] = {
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": rows}}},
            "us-gaap": {SPLIT_RATIO_TAG[1]: {"units": {"pure": split_rows}}},
        }
    }
    _assert_train_live_raw_shares(cf, date(2020, 7, 25), 7_200_000.0)
    _assert_train_live_raw_shares(cf, date(2021, 3, 1), 7_250_000.0)


def test_untagged_reverse_split_corroboration_and_clean_fallback_isolation() -> None:
    """WeightedAverage within 15% corroborates untagged splits while 1000x typos and unscaled single rows fail closed."""
    dei_reverse_split = [
        {"val": 300_000_000, "end": "2022-09-30", "filed": "2022-11-05"},
        {"val": 300_000_000, "end": "2022-12-31", "filed": "2023-02-20"},
        {"val": 10_000_000, "end": "2023-04-30", "filed": "2023-05-09"},
    ]
    wavg_corroborating = [
        {"val": 298_000_000, "end": "2022-12-31", "filed": "2023-02-20"},
        {"val": 9_850_000, "end": "2023-03-31", "filed": "2023-05-09"},
    ]
    cf_untagged: dict[str, Any] = {
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": dei_reverse_split}}},
            "us-gaap": {"WeightedAverageNumberOfSharesOutstandingBasic": {"units": {"shares": wavg_corroborating}}},
        }
    }
    _assert_train_live_raw_shares(cf_untagged, date(2023, 5, 15), 10_000_000.0)

    # Whole-filing 1,000x XBRL scaling error hitting both dei and WeightedAverage must still fail closed.
    cf_whole_filing_typo: dict[str, Any] = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"val": 90_000_000, "end": "2022-12-31", "filed": "2023-02-20"},
                            {"val": 90_000_000_000, "end": "2023-03-31", "filed": "2023-05-09"},
                        ]
                    }
                }
            },
            "us-gaap": {
                "WeightedAverageNumberOfSharesOutstandingBasic": {
                    "units": {
                        "shares": [
                            {"val": 89_000_000, "end": "2022-12-31", "filed": "2023-02-20"},
                            {"val": 89_000_000_000, "end": "2023-03-31", "filed": "2023-05-09"},
                        ]
                    }
                }
            },
        }
    }
    _assert_train_live_raw_shares(cf_whole_filing_typo, date(2023, 5, 15), None)

    # A first weighted-average observation in the same corrupt filing is not independent validation.
    wavg_rows = cf_whole_filing_typo["facts"]["us-gaap"]["WeightedAverageNumberOfSharesOutstandingBasic"]["units"]["shares"]
    wavg_rows.pop(0)
    _assert_train_live_raw_shares(cf_whole_filing_typo, date(2023, 5, 15), None)

    # Stale pre-merger dei history must NOT poison a multi-period clean CommonStockSharesOutstanding fallback.
    cf_multi_period_fallback: dict[str, Any] = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"val": 5_000_000, "end": "2016-09-30", "filed": "2016-11-10"},
                            {"val": 5_500_000, "end": "2016-12-31", "filed": "2017-03-10"},
                            {"val": 250_000_000, "end": "2021-03-31", "filed": "2021-05-10"},
                        ]
                    }
                }
            },
            "us-gaap": {
                "CommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"val": 235_000_000, "end": "2020-09-30", "filed": "2020-11-10"},
                            {"val": 242_000_000, "end": "2020-12-31", "filed": "2021-03-10"},
                            {"val": 250_000_000, "end": "2021-03-31", "filed": "2021-05-10"},
                        ]
                    }
                }
            },
        }
    }
    _assert_train_live_raw_shares(cf_multi_period_fallback, date(2021, 5, 15), 250_000_000.0)

    # Single-row unscaled-thousands fallback (trail_ref is None) MUST still be guarded by primary_trail_reference.
    cf_single_row_unscaled: dict[str, Any] = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"val": 250_000_000, "end": "2020-12-31", "filed": "2021-03-10"},
                            {"val": 250_000_000_000, "end": "2021-03-31", "filed": "2021-05-10"},
                        ]
                    }
                }
            },
            "us-gaap": {
                "WeightedAverageNumberOfSharesOutstandingBasic": {
                    "units": {"shares": [{"val": 250_000, "end": "2021-03-31", "filed": "2021-05-10"}]}
                }
            },
        }
    }
    _assert_train_live_raw_shares(cf_single_row_unscaled, date(2021, 5, 15), None)


def test_evaluate_midcap_liquid_eligibility_rejects_inverted_market_cap_bounds() -> None:
    with pytest.raises(ValueError, match="max_market_cap_usd"):
        evaluate_midcap_liquid_eligibility(
            unadjusted_close=50.0,
            median_dollar_volume_20d=25_000_000.0,
            company_facts_payload={},
            as_of_date=date(2024, 6, 15),
            min_market_cap_usd=5_000_000_000.0,
            max_market_cap_usd=2_000_000_000.0,
        )


@pytest.mark.parametrize(
    ("tk", "cik", "day", "lo_sh", "hi_sh"),
    (
        ("NBR", "0001163739", date(2020, 6, 15), 7_000_000.0, 10_000_000.0),
        ("NBR", "0001163739", date(2024, 6, 15), 9_000_000.0, 16_000_000.0),
        ("TELL", "0000061398", date(2021, 6, 15), 350_000_000.0, 500_000_000.0),
        ("ML", "0001807846", date(2023, 6, 15), 8_000_000.0, 10_000_000.0),
        ("WISH", "0001822250", date(2023, 6, 15), 22_000_000.0, 26_000_000.0),
        ("CMG", "0001058090", date(2024, 7, 31), 1_300_000_000.0, 1_400_000_000.0),
        ("NVDA", "0001045810", date(2024, 9, 30), 24_000_000_000.0, 25_000_000_000.0),
        ("CYTK", "0001061983", date(2024, 4, 10), 90_000_000.0, 120_000_000.0),
        ("ACAD", "0001070494", date(2024, 4, 10), 150_000_000.0, 175_000_000.0),
        ("EEFT", "0001029199", date(2021, 4, 29), 30_000_000.0, 70_000_000.0),
        ("EIX", "0000827052", date(2020, 2, 28), 300_000_000.0, 400_000_000.0),
        ("AJG", "0000354190", date(2020, 7, 31), 150_000_000.0, 260_000_000.0),
        ("PKG", "0000075677", date(2023, 7, 25), 80_000_000.0, 105_000_000.0),
        ("AA", "0001675149", date(2019, 7, 18), 170_000_000.0, 270_000_000.0),
        ("AA", "0001675149", date(2019, 10, 17), 170_000_000.0, 270_000_000.0),
        ("EEFT", "0001029199", date(2021, 3, 10), 30_000_000.0, 70_000_000.0),
        ("EIX", "0000827052", date(2020, 3, 10), 300_000_000.0, 400_000_000.0),
        ("AJG", "0000354190", date(2020, 8, 10), 150_000_000.0, 260_000_000.0),
        ("PKG", "0000075677", date(2024, 5, 15), 80_000_000.0, 105_000_000.0),
        ("AA", "0001675149", date(2019, 8, 10), 170_000_000.0, 270_000_000.0),
    ),
)
def test_real_company_facts_splits_corporate_actions_and_typos(
    tk: str, cik: str, day: date, lo_sh: float, hi_sh: float,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dirs = (
        repo_root / COMPANY_FACTS_DIRECTORY / COMPANY_FACTS_SOURCES,
        repo_root / "data/raw/investment_company_facts",
        repo_root / "data/research/research_lane/sp500_free_backfill/company_facts",
        repo_root / "data/research/research_lane/wider_us_universe/company_facts",
        repo_root / "data/research/research_lane/live_cohort_authorities/company_facts",
    )
    found: list[Path] = []
    for directory in dirs:
        base = directory / cik
        if (base / COMPANY_FACTS_FILE).is_file():
            found.append(base / COMPANY_FACTS_FILE)
        elif base.is_dir():
            found.extend(sorted(base.glob(f"*/{COMPANY_FACTS_FILE}")))
    if not found:
        pytest.skip(f"Missing retained SEC company facts for {tk} ({cik})")
    cf = json.loads(found[-1].read_text(encoding="utf-8"))
    sh = latest_causal_common_shares(cf, day)
    assert sh is not None and lo_sh <= sh <= hi_sh, f"{tk} ({cik}) unexpected shares={sh} on {day}"
    _assert_train_live_raw_shares(cf, day, sh)
