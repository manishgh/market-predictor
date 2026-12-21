"""Unit, causality, fail-closed, XBRL spike, and real-data tests for `midcap_universe_filter` (`WP-A1`)."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.features.fundamentals.sec_company_facts_schema import (
    COMPANY_FACTS_DIRECTORY,
    COMPANY_FACTS_FILE,
    COMPANY_FACTS_SOURCES,
)
from market_predictor.universe.operating_stocks import (
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
    MAX_PLAUSIBLE_COMMON_SHARES,
    MAX_PLAUSIBLE_MARKET_CAP_USD,
    MIN_PLAUSIBLE_COMMON_SHARES,
    REASON_BELOW_MIN_ADV,
    REASON_BELOW_MIN_MARKET_CAP,
    REASON_BELOW_MIN_PRICE,
    REASON_ETF_OR_COMMODITY_TRUST,
    REASON_FOREIGN_PRIVATE_ISSUER,
    REASON_INVESTMENT_COMPANY,
    REASON_MISSING_OR_INVALID_ADV,
    REASON_MISSING_OR_INVALID_PRICE,
    REASON_MISSING_OR_INVALID_SHARES,
    REASON_MLP_OR_PARTNERSHIP,
    REASON_ROYALTY_TRUST,
    SENSITIVITY_MIN_MARKET_CAP_USD,
    classify_us_operating_common_stock,
    compute_median_dollar_volume_20d,
    evaluate_midcap_liquid_eligibility,
    latest_causal_common_shares,
    latest_causal_common_shares_record,
    summarize_midcap_filter_counts,
)


def _make_company_facts(
    *, entity_name: str = "Acme Operating Corp.",
    dei_rows: list[dict[str, Any]] | None = None, gaap_common_rows: list[dict[str, Any]] | None = None,
    wavg_basic_rows: list[dict[str, Any]] | None = None, wavg_diluted_rows: list[dict[str, Any]] | None = None,
    ifrs_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    if dei_rows is not None:
        facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": dei_rows}}}
    us_gaap: dict[str, Any] = {}
    if gaap_common_rows is not None:
        us_gaap["CommonStockSharesOutstanding"] = {"units": {"shares": gaap_common_rows}}
    if wavg_basic_rows is not None:
        us_gaap["WeightedAverageNumberOfSharesOutstandingBasic"] = {"units": {"shares": wavg_basic_rows}}
    if wavg_diluted_rows is not None:
        us_gaap["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": wavg_diluted_rows}}
    if us_gaap:
        facts["us-gaap"] = us_gaap
    if ifrs_rows is not None:
        facts["ifrs-full"] = {"NumberOfSharesIssued": {"units": {"shares": ifrs_rows}}}
    return {"entityName": entity_name, "facts": facts}


def test_classify_excludes_etf_commodity_trust_investment_company_fpi_mlp_and_royalty_trust() -> None:
    as_of = date(2026, 11, 27)
    assert classify_us_operating_common_stock(
        entity_name="SPDRÂ® GOLD TRUST", sic="6221", dated_sec_forms=[("10-K", "2026-02-20"), ("10-Q", "2026-11-05")], as_of_date=as_of,
    ) == (False, REASON_ETF_OR_COMMODITY_TRUST)
    assert classify_us_operating_common_stock(entity_name="Generic Index Trust", sic="6726", as_of_date=as_of) == (
        False, REASON_ETF_OR_COMMODITY_TRUST,
    )
    for inv_form in ("N-CSR", "N-PORT", "485BPOS", "N-1A"):
        assert classify_us_operating_common_stock(
            entity_name="Alpha Multi-Strategy Corp", sic="6282", dated_sec_forms=[(inv_form, "2026-10-15")], as_of_date=as_of,
        ) == (False, REASON_INVESTMENT_COMPANY)
    for fpi_name, fpi_sic, fpi_forms in (
        ("HDFC BANK LIMITED", "6029", [("20-F", "2025-07-14"), ("6-K", "2026-10-20")]),
        ("Alibaba Group Holding Ltd", "7389", [("20-F", "2026-05-20"), ("6-K", "2026-11-15")]),
        ("Canadian Energy Corp", "1311", [("40-F", "2026-03-01")]),
    ):
        assert classify_us_operating_common_stock(
            entity_name=fpi_name, sic=fpi_sic, dated_sec_forms=fpi_forms, as_of_date=as_of,
        ) == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    for name, sic in (
        ("ENTERPRISE PRODUCTS PARTNERS L.P.", "4922"), ("Energy Transfer LP", "4922"),
        ("PLAINS ALL AMERICAN PIPELINE LP", "4610"), ("Hess Midstream LP", "1311"),
    ):
        assert classify_us_operating_common_stock(
            entity_name=name, sic=sic, dated_sec_forms=[("10-K", "2026-02-28"), ("10-Q", "2026-11-04")], as_of_date=as_of,
        ) == (False, REASON_MLP_OR_PARTNERSHIP)
    assert classify_us_operating_common_stock(
        entity_name="Midstream Holding Entity", sic="4922", is_partnership=True, as_of_date=as_of,
    ) == (False, REASON_MLP_OR_PARTNERSHIP)
    assert classify_us_operating_common_stock(entity_name="Permian Basin Royalty Trust", sic="6792", as_of_date=as_of) == (
        False, REASON_ROYALTY_TRUST,
    )


def test_classify_retains_us_operating_corporations_reits_and_avoids_substring_false_positives() -> None:
    as_of = date(2026, 11, 27)
    for name, sic, forms in (
        ("Urban Outfitters, Inc.", "5651", [("10-K", "2026-03-25"), ("10-Q", "2026-09-05")]),
        ("Vornado Realty Trust", "6798", [("10-K", "2026-02-12"), ("10-Q", "2026-11-02")]),
        ("Trustmark Corporation", "6021", [("10-K", "2026-02-20")]),
        ("Surgery Partners, Inc.", "8062", [("10-K", "2026-03-01")]),
        ("DORIAN LPG LTD.", "4412", [("20-F", "2014-12-03"), ("10-K", "2026-05-22"), ("10-Q", "2026-11-05")]),
        ("Royalty Pharma plc", "2834", [("10-K", "2026-02-15")]),
        ("DT Midstream, Inc.", "4922", [("10-K", "2026-02-20")]),
    ):
        assert classify_us_operating_common_stock(
            entity_name=name, sic=sic, dated_sec_forms=forms, as_of_date=as_of,
        ) == (True, None), f"unexpectedly excluded {name}"


def test_classify_is_strictly_causal_on_future_forms() -> None:
    payload = _make_company_facts(
        entity_name="Operating Corp.",
        dei_rows=[
            {"val": 100_000_000, "filed": "2026-11-01", "end": "2026-10-25", "form": "10-Q"},
            {"val": 100_000_000, "filed": "2026-11-28", "end": "2026-11-27", "form": "N-CSR"},
        ],
    )
    assert classify_us_operating_common_stock(company_facts_payload=payload, as_of_date=date(2026, 11, 27)) == (True, None)
    assert classify_us_operating_common_stock(
        company_facts_payload=payload, as_of_date=date(2026, 11, 28),
    ) == (False, REASON_INVESTMENT_COMPANY)


def test_latest_causal_common_shares_prevents_future_poison_and_fails_closed_on_missing_filed() -> None:
    t, t_plus_1 = date(2026, 11, 27), date(2026, 11, 28)
    base_payload = _make_company_facts(
        dei_rows=[{"val": 50_000_000, "filed": "2026-11-05", "end": "2026-10-31", "form": "10-Q", "accn": "0001-26-000001"}],
    )
    poisoned_payload = _make_company_facts(
        dei_rows=[
            {"val": 50_000_000, "filed": "2026-11-05", "end": "2026-10-31", "form": "10-Q", "accn": "0001-26-000001"},
            {"val": 300_000_000, "filed": "2026-11-28", "end": "2026-11-20", "form": "10-Q", "accn": "0001-26-000002"},
        ],
    )
    assert latest_causal_common_shares(base_payload, t) == 50_000_000.0
    assert latest_causal_common_shares(poisoned_payload, t) == 50_000_000.0
    assert latest_causal_common_shares(poisoned_payload, t_plus_1) == 300_000_000.0

    dec_t_clean = evaluate_midcap_liquid_eligibility(
        unadjusted_close=30.0, median_dollar_volume_20d=25_000_000.0,
        company_facts_payload=base_payload, as_of_date=t, entity_name="Acme Corp.", sic="3571",
    )
    dec_t_poison = evaluate_midcap_liquid_eligibility(
        unadjusted_close=30.0, median_dollar_volume_20d=25_000_000.0,
        company_facts_payload=poisoned_payload, as_of_date=t, entity_name="Acme Corp.", sic="3571",
    )
    assert dec_t_clean == dec_t_poison and dec_t_poison.is_eligible is False
    assert dec_t_poison.exclusion_reason == REASON_BELOW_MIN_MARKET_CAP
    assert dec_t_poison.market_cap_usd == pytest.approx(1_500_000_000.0)
    dec_t1 = evaluate_midcap_liquid_eligibility(
        unadjusted_close=30.0, median_dollar_volume_20d=25_000_000.0,
        company_facts_payload=poisoned_payload, as_of_date=t_plus_1, entity_name="Acme Corp.", sic="3571",
    )
    assert dec_t1.is_eligible is True and dec_t1.market_cap_usd == pytest.approx(9_000_000_000.0)

    missing_filed = _make_company_facts(dei_rows=[{"val": 100_000_000, "end": "2026-10-31"}])
    future_end = _make_company_facts(dei_rows=[{"val": 100_000_000, "filed": "2026-11-20", "end": "2026-12-31"}])
    ambiguous = _make_company_facts(dei_rows=[
        {"val": 100_000_000, "filed": "2026-11-05", "end": "2026-10-31"},
        {"val": 120_000_000, "filed": "2026-11-05", "end": "2026-10-31"},
    ])
    for bad_cf in (missing_filed, future_end, ambiguous):
        assert latest_causal_common_shares(bad_cf, t) is None

    wavg_only = _make_company_facts(wavg_basic_rows=[
        {"val": 82_000_000, "start": "2026-01-01", "filed": "2026-11-01", "end": "2026-09-30", "form": "10-Q"},
        {"val": 80_000_000, "start": "2026-07-01", "filed": "2026-11-01", "end": "2026-09-30", "form": "10-Q"},
    ])
    rec = latest_causal_common_shares_record(wavg_only, t)
    assert rec is not None and rec.shares == 80_000_000.0
    assert rec.tag == "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"
    assert latest_causal_common_shares(wavg_only, t, allow_weighted_average_fallback=False) is None


def test_evaluate_fails_closed_on_missing_nan_nonpositive_inputs_and_supports_2b_vs_5b_sensitivity() -> None:
    as_of = date(2026, 11, 27)
    base_kwargs: dict[str, Any] = {
        "entity_name": "Solid Midcap Inc.", "sic": "3841",
        "dated_sec_forms": [("10-K", "2026-02-20"), ("10-Q", "2026-11-01")], "as_of_date": as_of,
    }
    for bad_price in (None, math.nan, math.inf, 0.0, -10.0):
        d = evaluate_midcap_liquid_eligibility(
            unadjusted_close=bad_price, median_dollar_volume_20d=25_000_000.0,
            causal_common_shares=100_000_000.0, **base_kwargs,
        )
        assert d.is_eligible is False and d.exclusion_reason == REASON_MISSING_OR_INVALID_PRICE
        assert d.unadjusted_close is None and d.market_cap_usd is None

    d_low_p = evaluate_midcap_liquid_eligibility(
        unadjusted_close=4.99, median_dollar_volume_20d=25_000_000.0, causal_common_shares=1_000_000_000.0, **base_kwargs,
    )
    assert d_low_p.is_eligible is False and d_low_p.exclusion_reason == REASON_BELOW_MIN_PRICE

    for bad_adv in (None, math.nan, 0.0, -5.0):
        d = evaluate_midcap_liquid_eligibility(
            unadjusted_close=50.0, median_dollar_volume_20d=bad_adv, causal_common_shares=100_000_000.0, **base_kwargs,
        )
        assert d.is_eligible is False and d.exclusion_reason == REASON_MISSING_OR_INVALID_ADV
        assert d.median_dollar_volume_20d is None

    d_low_adv = evaluate_midcap_liquid_eligibility(
        unadjusted_close=50.0, median_dollar_volume_20d=14_999_999.0, causal_common_shares=100_000_000.0, **base_kwargs,
    )
    assert d_low_adv.is_eligible is False and d_low_adv.exclusion_reason == REASON_BELOW_MIN_ADV

    for bad_shares in (
        None, math.nan, 0.0, -100.0, MIN_PLAUSIBLE_COMMON_SHARES - 1.0, MAX_PLAUSIBLE_COMMON_SHARES * 10.0,
    ):
        d = evaluate_midcap_liquid_eligibility(
            unadjusted_close=50.0, median_dollar_volume_20d=25_000_000.0, causal_common_shares=bad_shares, **base_kwargs,
        )
        assert d.is_eligible is False and d.exclusion_reason == REASON_MISSING_OR_INVALID_SHARES
        assert d.causal_common_shares is None and d.market_cap_usd is None

    # Market-cap ceiling (> $20T) fails closed to REASON_MISSING_OR_INVALID_SHARES / market_cap_usd=None.
    d_huge_cap = evaluate_midcap_liquid_eligibility(
        unadjusted_close=500.0, median_dollar_volume_20d=25_000_000.0,
        causal_common_shares=80_000_000_000.0, **base_kwargs,  # $40T > $20T
    )
    assert d_huge_cap.is_eligible is False and d_huge_cap.exclusion_reason == REASON_MISSING_OR_INVALID_SHARES
    assert d_huge_cap.market_cap_usd is None and MAX_PLAUSIBLE_MARKET_CAP_USD == 20_000_000_000_000.0

    d_2b = evaluate_midcap_liquid_eligibility(
        unadjusted_close=35.0, median_dollar_volume_20d=20_000_000.0, causal_common_shares=100_000_000.0,
        min_market_cap_usd=DEFAULT_MIN_MARKET_CAP_USD, **base_kwargs,
    )
    d_5b = evaluate_midcap_liquid_eligibility(
        unadjusted_close=35.0, median_dollar_volume_20d=20_000_000.0, causal_common_shares=100_000_000.0,
        min_market_cap_usd=SENSITIVITY_MIN_MARKET_CAP_USD, **base_kwargs,
    )
    assert d_2b.is_eligible is True and d_2b.exclusion_reason is None
    assert d_2b.market_cap_usd == pytest.approx(3_500_000_000.0)
    assert d_5b.is_eligible is False and d_5b.exclusion_reason == REASON_BELOW_MIN_MARKET_CAP
    assert d_5b.market_cap_usd == pytest.approx(3_500_000_000.0)


def test_compute_median_dollar_volume_20d_and_audit_summary() -> None:
    closes, volumes = [20.0] * 20, [1_000_000.0] * 20
    assert compute_median_dollar_volume_20d(closes, volumes) == pytest.approx(20_000_000.0)
    assert compute_median_dollar_volume_20d(closes[:19], volumes[:19]) is None
    assert compute_median_dollar_volume_20d(closes, [*volumes[:19], math.nan]) is None

    summary = summarize_midcap_filter_counts([
        (True, None), (True, None), (False, REASON_ETF_OR_COMMODITY_TRUST),
        (False, REASON_BELOW_MIN_MARKET_CAP), (False, REASON_BELOW_MIN_MARKET_CAP),
    ])
    assert summary["total_evaluated"] == 5 and summary["eligible_count"] == 2
    assert summary["eligible_share"] == pytest.approx(0.4) and summary["excluded_count"] == 3
    assert summary["excluded_share"] == pytest.approx(0.6)
    assert summary["exclusion_reason_counts"] == {
        REASON_BELOW_MIN_MARKET_CAP: 2, REASON_ETF_OR_COMMODITY_TRUST: 1,
    }
    assert summary["exclusion_reason_shares"][REASON_BELOW_MIN_MARKET_CAP] == pytest.approx(0.4)
    empty_summary = summarize_midcap_filter_counts([])
    assert empty_summary["total_evaluated"] == 0 and empty_summary["eligible_share"] is None
    with pytest.raises(ValueError, match="explicit non-empty exclusion_reason"):
        summarize_midcap_filter_counts([(False, None)])


def test_xbrl_scaling_spikes_1e9_1e6_1e3_fall_through_causally_or_fail_closed() -> None:
    """1e9x (EEFT-like), 1e6x (EIX/AJG/AA-like), and 1e3x <100B (PKG-like) DEI spikes fall back or fail closed."""
    as_of = date(2024, 5, 15)
    # 1) 1e9x & 1e6x (> 100B) fall back to clean us-gaap:CommonStockSharesOutstanding
    for mult in (1_000_000_000, 1_000_000):
        cf = _make_company_facts(
            dei_rows=[
                {"val": 52_000_000, "end": "2023-10-31", "filed": "2023-11-05", "form": "10-Q"},
                {"val": 52_000_000 * mult, "end": "2024-04-30", "filed": "2024-05-05", "form": "10-Q"},
            ],
            gaap_common_rows=[{"val": 52_100_000, "end": "2024-03-31", "filed": "2024-05-05", "form": "10-Q"}],
        )
        rec = latest_causal_common_shares_record(cf, as_of)
        assert rec is not None and rec.shares == 52_100_000.0
        assert rec.tag == "us-gaap:CommonStockSharesOutstanding"

    # 2) 1e3x PKG-like spike (89.8B < 100B!) rejected via trailing median & wavg; recovers on next clean filing
    pkg_like = _make_company_facts(
        dei_rows=[
            {"val": 90_000_000, "end": "2024-02-23", "filed": "2024-02-29", "form": "10-K"},
            {"val": 89_797_979_000, "end": "2024-05-03", "filed": "2024-05-08", "form": "10-Q"},
            {"val": 89_811_810, "end": "2024-08-02", "filed": "2024-08-08", "form": "10-Q"},
        ],
        wavg_basic_rows=[
            {"val": 89_000_000, "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-08", "form": "10-Q"},
        ],
    )
    rec_may = latest_causal_common_shares_record(pkg_like, as_of)
    assert rec_may is not None and rec_may.shares == 89_000_000.0
    assert rec_may.tag == "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"
    assert latest_causal_common_shares(pkg_like, as_of, allow_weighted_average_fallback=False) is None
    rec_aug = latest_causal_common_shares_record(pkg_like, date(2024, 8, 15))
    assert rec_aug is not None and rec_aug.shares == 89_811_810.0 and rec_aug.tag == "dei:EntityCommonStockSharesOutstanding"

    # 3) Single first-filing 1e3x DEI spike (no prior DEI history) caught via causal WeightedAverage anchor
    first_filing_spike = _make_company_facts(
        dei_rows=[{"val": 60_000_000_000, "end": "2024-04-30", "filed": "2024-05-05", "form": "10-Q"}],
        wavg_diluted_rows=[{"val": 60_000_000, "start": "2024-01-01", "end": "2024-03-31", "filed": "2024-05-05", "form": "10-Q"}],
    )
    rec_first = latest_causal_common_shares_record(first_filing_spike, as_of)
    assert rec_first is not None and rec_first.shares == 60_000_000.0
    assert latest_causal_common_shares(
        _make_company_facts(dei_rows=[
            {"val": 80_000_000, "end": "2024-02-01", "filed": "2024-02-10", "form": "10-K"},
            {"val": 80_000_000_000, "end": "2024-05-01", "filed": "2024-05-08", "form": "10-Q"},
        ]),
        as_of,
    ) is None


def _resolve_company_facts_paths(repo_root: Path, ciks: set[str]) -> dict[str, Path]:
    facts_paths: dict[str, Path] = {}
    primary = repo_root / COMPANY_FACTS_DIRECTORY / COMPANY_FACTS_SOURCES
    extra = repo_root / "data/raw/investment_company_facts"
    backfill = repo_root / "data/research/research_lane/sp500_free_backfill/company_facts"
    for c in sorted(ciks):
        if (p1 := primary / c / COMPANY_FACTS_FILE).is_file():
            facts_paths[c] = p1
            continue
        if (extra / c).is_dir():
            for child in sorted((extra / c).iterdir()):
                if (cand := child / COMPANY_FACTS_FILE).is_file():
                    facts_paths[c] = cand
                    break
            if c in facts_paths:
                continue
        if (p3 := backfill / c / COMPANY_FACTS_FILE).is_file():
            facts_paths[c] = p3
    for directory in (
        repo_root / "data/research/research_lane/wider_us_universe/company_facts",
        repo_root / "data/research/research_lane/live_cohort_authorities/company_facts",
    ):
        if directory.is_dir():
            for c in ciks:
                p = directory / c / COMPANY_FACTS_FILE
                if p.is_file() and (c not in facts_paths or p.stat().st_mtime >= facts_paths[c].stat().st_mtime):
                    facts_paths[c] = p
    return facts_paths


def test_real_2026_11_27_spot_checks_and_corrupted_xbrl_ciks() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    corrupted_specs = (
        ("CMG", "0001058090", date(2024, 4, 30), 27_000_000.0, 28_000_000.0),
        ("CMG", "0001058090", date(2024, 7, 31), 1_300_000_000.0, 1_400_000_000.0),
        ("NVDA", "0001045810", date(2024, 9, 30), 24_000_000_000.0, 25_000_000_000.0),
        ("EEFT", "0001029199", date(2021, 3, 10), 30_000_000.0, 70_000_000.0),
        ("EIX", "0000827052", date(2020, 3, 10), 300_000_000.0, 400_000_000.0),
        ("AJG", "0000354190", date(2020, 8, 10), 150_000_000.0, 260_000_000.0),
        ("PKG", "0000075677", date(2024, 5, 15), 80_000_000.0, 105_000_000.0),
        ("AA", "0001675149", date(2019, 8, 10), 170_000_000.0, 270_000_000.0),
    )
    corrupted_paths = _resolve_company_facts_paths(repo_root, {cik for _, cik, _, _, _ in corrupted_specs})
    for tk, cik, check_d, lo_sh, hi_sh in corrupted_specs:
        if cik in corrupted_paths:
            cf = json.loads(corrupted_paths[cik].read_text(encoding="utf-8"))
            sh = latest_causal_common_shares(cf, check_d)
            assert sh is not None and lo_sh <= sh <= hi_sh, f"{tk} ({cik}) unexpected shares={sh} on {check_d}"

    scores_path = repo_root / "data/research/research_lane/forward_records_prospective/2026-11-27/scores.parquet"
    meta_path = repo_root / "data/research/research_lane/wider_us_universe/submissions_meta.jsonl"
    if not (scores_path.is_file() and meta_path.is_file()):
        pytest.skip("retained 2026-11-27 snapshot or wider_us_universe metadata not present")

    scores = pd.read_parquet(scores_path)
    targets = {"GLD", "HDB", "BABA", "EPD", "ET", "CXW", "VAC", "URBN", "BHC", "BFH", "BMBL"}
    sub = scores.loc[scores["ticker"].isin(targets)].copy()
    ciks = {str(sid).removeprefix("cik:") for sid in sub["security_id"]}
    meta_by_cik: dict[str, dict[str, Any]] = {}
    with meta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if (c := str(rec.get("cik", "")).zfill(10)) in ciks:
                meta_by_cik[c] = rec
    facts_paths = _resolve_company_facts_paths(repo_root, ciks)
    results: dict[str, tuple[bool, str | None]] = {}
    for row in sub.to_dict(orient="records"):
        cik, tk = str(row["security_id"]).removeprefix("cik:"), str(row["ticker"])
        cf = json.loads(facts_paths[cik].read_text(encoding="utf-8"))
        results[tk] = classify_us_operating_common_stock(
            entity_name=meta_by_cik[cik].get("name"), sic=meta_by_cik[cik].get("sic"),
            company_facts_payload=cf, as_of_date=date(2026, 11, 27),
        )
    assert results["GLD"] == (False, REASON_ETF_OR_COMMODITY_TRUST)
    assert results["HDB"] == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    assert results["BABA"] == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    assert results["EPD"] == (False, REASON_MLP_OR_PARTNERSHIP)
    assert results["ET"] == (False, REASON_MLP_OR_PARTNERSHIP)
    for operating_tk in ("CXW", "VAC", "URBN", "BHC", "BFH", "BMBL"):
        assert results[operating_tk] == (True, None)
    assert (DEFAULT_MIN_PRICE_USD, DEFAULT_MIN_ADV_USD, DEFAULT_MIN_MARKET_CAP_USD) == (5.0, 15_000_000.0, 2_000_000_000.0)
