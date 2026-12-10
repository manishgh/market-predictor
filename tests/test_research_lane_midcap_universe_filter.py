"""Unit, causality, fail-closed, and real-data tests for `midcap_universe_filter` (`WP-A1`)."""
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
    *,
    entity_name: str = "Acme Operating Corp.",
    dei_rows: list[dict[str, Any]] | None = None,
    gaap_common_rows: list[dict[str, Any]] | None = None,
    wavg_basic_rows: list[dict[str, Any]] | None = None,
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
    if us_gaap:
        facts["us-gaap"] = us_gaap
    if ifrs_rows is not None:
        facts["ifrs-full"] = {"NumberOfSharesIssued": {"units": {"shares": ifrs_rows}}}
    return {"entityName": entity_name, "facts": facts}


def test_classify_excludes_etf_commodity_trust_investment_company_fpi_mlp_and_royalty_trust() -> None:
    as_of = date(2026, 11, 27)

    # GLD: SPDR Gold Trust (SIC 6221)
    assert classify_us_operating_common_stock(
        entity_name="SPDR® GOLD TRUST",
        sic="6221",
        dated_sec_forms=[("10-K", "2026-02-20"), ("10-Q", "2026-11-05")],
        as_of_date=as_of,
    ) == (False, REASON_ETF_OR_COMMODITY_TRUST)

    # Investment company ETF (SIC 6726 or N-CSR / N-PORT / 485BPOS / N-1A)
    assert classify_us_operating_common_stock(
        entity_name="Generic Index Trust",
        sic="6726",
        as_of_date=as_of,
    ) == (False, REASON_ETF_OR_COMMODITY_TRUST)
    for inv_form in ("N-CSR", "N-PORT", "485BPOS", "N-1A"):
        assert classify_us_operating_common_stock(
            entity_name="Alpha Multi-Strategy Corp",
            sic="6282",
            dated_sec_forms=[(inv_form, "2026-10-15")],
            as_of_date=as_of,
        ) == (False, REASON_INVESTMENT_COMPANY)

    # HDB & BABA: Foreign private issuers (20-F / 6-K)
    assert classify_us_operating_common_stock(
        entity_name="HDFC BANK LIMITED",
        sic="6029",
        dated_sec_forms=[("20-F", "2025-07-14"), ("6-K", "2026-10-20")],
        as_of_date=as_of,
    ) == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    assert classify_us_operating_common_stock(
        entity_name="Alibaba Group Holding Ltd",
        sic="7389",
        dated_sec_forms=[("20-F", "2026-05-20"), ("6-K", "2026-11-15")],
        as_of_date=as_of,
    ) == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    # 40-F active filer
    assert classify_us_operating_common_stock(
        entity_name="Canadian Energy Corp",
        sic="1311",
        dated_sec_forms=[("40-F", "2026-03-01")],
        as_of_date=as_of,
    ) == (False, REASON_FOREIGN_PRIVATE_ISSUER)

    # EPD & ET & PAA & HESM: MLPs / Limited Partnerships
    for name, sic in (
        ("ENTERPRISE PRODUCTS PARTNERS L.P.", "4922"),
        ("Energy Transfer LP", "4922"),
        ("PLAINS ALL AMERICAN PIPELINE LP", "4610"),
        ("Hess Midstream LP", "1311"),
    ):
        assert classify_us_operating_common_stock(
            entity_name=name,
            sic=sic,
            dated_sec_forms=[("10-K", "2026-02-28"), ("10-Q", "2026-11-04")],
            as_of_date=as_of,
        ) == (False, REASON_MLP_OR_PARTNERSHIP)

    # Explicit partnership indicator
    assert classify_us_operating_common_stock(
        entity_name="Midstream Holding Entity",
        sic="4922",
        is_partnership=True,
        as_of_date=as_of,
    ) == (False, REASON_MLP_OR_PARTNERSHIP)

    # Royalty trust
    assert classify_us_operating_common_stock(
        entity_name="Permian Basin Royalty Trust",
        sic="6792",
        as_of_date=as_of,
    ) == (False, REASON_ROYALTY_TRUST)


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
            entity_name=name,
            sic=sic,
            dated_sec_forms=forms,
            as_of_date=as_of,
        ) == (True, None), f"unexpectedly excluded {name}"


def test_classify_is_strictly_causal_on_future_forms() -> None:
    # A future N-CSR or 20-F filed at t+1 must not leak into eligibility at t
    payload = _make_company_facts(
        entity_name="Operating Corp.",
        dei_rows=[
            {"val": 100_000_000, "filed": "2026-11-01", "end": "2026-10-25", "form": "10-Q"},
            {"val": 100_000_000, "filed": "2026-11-28", "end": "2026-11-27", "form": "N-CSR"},
        ],
    )
    assert classify_us_operating_common_stock(
        company_facts_payload=payload,
        as_of_date=date(2026, 11, 27),
    ) == (True, None)
    assert classify_us_operating_common_stock(
        company_facts_payload=payload,
        as_of_date=date(2026, 11, 28),
    ) == (False, REASON_INVESTMENT_COMPANY)


def test_latest_causal_common_shares_prevents_future_poison_and_fails_closed_on_missing_filed() -> None:
    # At t = 2026-11-27, a share-count filing on t+1 (2026-11-28) that triples shares MUST NOT leak!
    t = date(2026, 11, 27)
    t_plus_1 = date(2026, 11, 28)

    base_payload = _make_company_facts(
        dei_rows=[
            {"val": 50_000_000, "filed": "2026-11-05", "end": "2026-10-31", "form": "10-Q", "accn": "0001-26-000001"},
        ],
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

    # Future-poison test via evaluate_midcap_liquid_eligibility:
    # price=$30 * 50M = $1.5B (< $2B ineligible at t), while poisoned t+1 shares give $9.0B (eligible at t+1).
    dec_t_clean = evaluate_midcap_liquid_eligibility(
        unadjusted_close=30.0,
        median_dollar_volume_20d=25_000_000.0,
        company_facts_payload=base_payload,
        as_of_date=t,
        entity_name="Acme Corp.",
        sic="3571",
    )
    dec_t_poison = evaluate_midcap_liquid_eligibility(
        unadjusted_close=30.0,
        median_dollar_volume_20d=25_000_000.0,
        company_facts_payload=poisoned_payload,
        as_of_date=t,
        entity_name="Acme Corp.",
        sic="3571",
    )
    assert dec_t_clean == dec_t_poison
    assert dec_t_poison.is_eligible is False
    assert dec_t_poison.exclusion_reason == REASON_BELOW_MIN_MARKET_CAP
    assert dec_t_poison.market_cap_usd == pytest.approx(1_500_000_000.0)

    # On t+1, the newly filed 300M shares become causally available -> eligible!
    dec_t1 = evaluate_midcap_liquid_eligibility(
        unadjusted_close=30.0,
        median_dollar_volume_20d=25_000_000.0,
        company_facts_payload=poisoned_payload,
        as_of_date=t_plus_1,
        entity_name="Acme Corp.",
        sic="3571",
    )
    assert dec_t1.is_eligible is True
    assert dec_t1.market_cap_usd == pytest.approx(9_000_000_000.0)

    # Missing `filed` or future `end` or ambiguous conflicting values at latest (end, filed) MUST fail closed!
    missing_filed = _make_company_facts(dei_rows=[{"val": 100_000_000, "end": "2026-10-31"}])
    future_end = _make_company_facts(dei_rows=[{"val": 100_000_000, "filed": "2026-11-20", "end": "2026-12-31"}])
    ambiguous = _make_company_facts(
        dei_rows=[
            {"val": 100_000_000, "filed": "2026-11-05", "end": "2026-10-31"},
            {"val": 120_000_000, "filed": "2026-11-05", "end": "2026-10-31"},
        ]
    )
    assert latest_causal_common_shares(missing_filed, t) is None
    assert latest_causal_common_shares(future_end, t) is None
    assert latest_causal_common_shares(ambiguous, t) is None

    # Fallback tag provenance check (weighted average when DEI/GAAP common shares absent):
    # single-quarter (latest start) cleanly disambiguates from same-filing YTD duration!
    wavg_only = _make_company_facts(
        wavg_basic_rows=[
            {"val": 82_000_000, "start": "2026-01-01", "filed": "2026-11-01", "end": "2026-09-30", "form": "10-Q"},
            {"val": 80_000_000, "start": "2026-07-01", "filed": "2026-11-01", "end": "2026-09-30", "form": "10-Q"},
        ]
    )
    rec = latest_causal_common_shares_record(wavg_only, t)
    assert rec is not None
    assert rec.shares == 80_000_000.0
    assert rec.tag == "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic"
    assert latest_causal_common_shares(wavg_only, t, allow_weighted_average_fallback=False) is None


def test_evaluate_fails_closed_on_missing_nan_nonpositive_inputs_and_supports_2b_vs_5b_sensitivity() -> None:
    as_of = date(2026, 11, 27)
    base_kwargs: dict[str, Any] = {
        "entity_name": "Solid Midcap Inc.",
        "sic": "3841",
        "dated_sec_forms": [("10-K", "2026-02-20"), ("10-Q", "2026-11-01")],
        "as_of_date": as_of,
    }

    # Missing / NaN / <= 0 price -> fail closed
    for bad_price in (None, math.nan, math.inf, 0.0, -10.0):
        d = evaluate_midcap_liquid_eligibility(
            unadjusted_close=bad_price,
            median_dollar_volume_20d=25_000_000.0,
            causal_common_shares=100_000_000.0,
            **base_kwargs,
        )
        assert d.is_eligible is False
        assert d.exclusion_reason == REASON_MISSING_OR_INVALID_PRICE
        assert d.unadjusted_close is None
        assert d.market_cap_usd is None

    # Below $5 price
    d_low_p = evaluate_midcap_liquid_eligibility(
        unadjusted_close=4.99,
        median_dollar_volume_20d=25_000_000.0,
        causal_common_shares=1_000_000_000.0,
        **base_kwargs,
    )
    assert d_low_p.is_eligible is False
    assert d_low_p.exclusion_reason == REASON_BELOW_MIN_PRICE

    # Missing / NaN / <= 0 ADV -> fail closed
    for bad_adv in (None, math.nan, 0.0, -5.0):
        d = evaluate_midcap_liquid_eligibility(
            unadjusted_close=50.0,
            median_dollar_volume_20d=bad_adv,
            causal_common_shares=100_000_000.0,
            **base_kwargs,
        )
        assert d.is_eligible is False
        assert d.exclusion_reason == REASON_MISSING_OR_INVALID_ADV
        assert d.median_dollar_volume_20d is None

    # Below $15M ADV
    d_low_adv = evaluate_midcap_liquid_eligibility(
        unadjusted_close=50.0,
        median_dollar_volume_20d=14_999_999.0,
        causal_common_shares=100_000_000.0,
        **base_kwargs,
    )
    assert d_low_adv.is_eligible is False
    assert d_low_adv.exclusion_reason == REASON_BELOW_MIN_ADV

    # Missing / NaN / <= 0 shares -> fail closed (never coerce to 0 or silently pass!)
    for bad_shares in (None, math.nan, 0.0, -100.0):
        d = evaluate_midcap_liquid_eligibility(
            unadjusted_close=50.0,
            median_dollar_volume_20d=25_000_000.0,
            causal_common_shares=bad_shares,
            **base_kwargs,
        )
        assert d.is_eligible is False
        assert d.exclusion_reason == REASON_MISSING_OR_INVALID_SHARES
        assert d.causal_common_shares is None
        assert d.market_cap_usd is None

    # $2B vs $5B sensitivity on a $3.5B issuer ($35 * 100M shares)
    d_2b = evaluate_midcap_liquid_eligibility(
        unadjusted_close=35.0,
        median_dollar_volume_20d=20_000_000.0,
        causal_common_shares=100_000_000.0,
        min_market_cap_usd=DEFAULT_MIN_MARKET_CAP_USD,
        **base_kwargs,
    )
    d_5b = evaluate_midcap_liquid_eligibility(
        unadjusted_close=35.0,
        median_dollar_volume_20d=20_000_000.0,
        causal_common_shares=100_000_000.0,
        min_market_cap_usd=SENSITIVITY_MIN_MARKET_CAP_USD,
        **base_kwargs,
    )
    assert d_2b.is_eligible is True
    assert d_2b.exclusion_reason is None
    assert d_2b.market_cap_usd == pytest.approx(3_500_000_000.0)
    assert d_5b.is_eligible is False
    assert d_5b.exclusion_reason == REASON_BELOW_MIN_MARKET_CAP
    assert d_5b.market_cap_usd == pytest.approx(3_500_000_000.0)


def test_compute_median_dollar_volume_20d_and_audit_summary() -> None:
    closes = [20.0] * 20
    volumes = [1_000_000.0] * 20
    assert compute_median_dollar_volume_20d(closes, volumes) == pytest.approx(20_000_000.0)
    assert compute_median_dollar_volume_20d(closes[:19], volumes[:19]) is None
    bad_vols = [*volumes[:19], math.nan]
    assert compute_median_dollar_volume_20d(closes, bad_vols) is None

    summary = summarize_midcap_filter_counts([
        (True, None),
        (True, None),
        (False, REASON_ETF_OR_COMMODITY_TRUST),
        (False, REASON_BELOW_MIN_MARKET_CAP),
        (False, REASON_BELOW_MIN_MARKET_CAP),
    ])
    assert summary["total_evaluated"] == 5
    assert summary["eligible_count"] == 2
    assert summary["eligible_share"] == pytest.approx(0.4)
    assert summary["excluded_count"] == 3
    assert summary["excluded_share"] == pytest.approx(0.6)
    assert summary["exclusion_reason_counts"] == {
        REASON_BELOW_MIN_MARKET_CAP: 2,
        REASON_ETF_OR_COMMODITY_TRUST: 1,
    }
    assert summary["exclusion_reason_shares"][REASON_BELOW_MIN_MARKET_CAP] == pytest.approx(0.4)

    empty_summary = summarize_midcap_filter_counts([])
    assert empty_summary["total_evaluated"] == 0
    assert empty_summary["eligible_share"] is None
    assert empty_summary["excluded_share"] is None

    with pytest.raises(ValueError, match="explicit non-empty exclusion_reason"):
        summarize_midcap_filter_counts([(False, None)])


def test_real_2026_11_27_spot_checks_exclude_gld_hdb_baba_epd_et() -> None:
    repo_root = Path(__file__).resolve().parents[1]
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
            c = str(rec.get("cik", "")).zfill(10)
            if c in ciks:
                meta_by_cik[c] = rec

    facts_paths: dict[str, Path] = {}
    primary_sources = repo_root / COMPANY_FACTS_DIRECTORY / COMPANY_FACTS_SOURCES
    extra_sources = repo_root / "data/raw/investment_company_facts"
    backfill_sources = repo_root / "data/research/research_lane/sp500_free_backfill/company_facts"
    for c in sorted(ciks):
        p1 = primary_sources / c / COMPANY_FACTS_FILE
        if p1.is_file():
            facts_paths[c] = p1
            continue
        if (extra_sources / c).is_dir():
            for child in sorted((extra_sources / c).iterdir()):
                cand = child / COMPANY_FACTS_FILE
                if cand.is_file():
                    facts_paths[c] = cand
                    break
            if c in facts_paths:
                continue
        p3 = backfill_sources / c / COMPANY_FACTS_FILE
        if p3.is_file():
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

    as_of = date(2026, 11, 27)
    results: dict[str, tuple[bool, str | None]] = {}
    for row in sub.to_dict(orient="records"):
        cik = str(row["security_id"]).removeprefix("cik:")
        tk = str(row["ticker"])
        cf = json.loads(facts_paths[cik].read_text(encoding="utf-8"))
        meta = meta_by_cik[cik]
        results[tk] = classify_us_operating_common_stock(
            entity_name=meta.get("name"),
            sic=meta.get("sic"),
            company_facts_payload=cf,
            as_of_date=as_of,
        )

    assert results["GLD"] == (False, REASON_ETF_OR_COMMODITY_TRUST)
    assert results["HDB"] == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    assert results["BABA"] == (False, REASON_FOREIGN_PRIVATE_ISSUER)
    assert results["EPD"] == (False, REASON_MLP_OR_PARTNERSHIP)
    assert results["ET"] == (False, REASON_MLP_OR_PARTNERSHIP)
    for operating_tk in ("CXW", "VAC", "URBN", "BHC", "BFH", "BMBL"):
        assert results[operating_tk] == (True, None)

    assert DEFAULT_MIN_PRICE_USD == 5.0
    assert DEFAULT_MIN_ADV_USD == 15_000_000.0
    assert DEFAULT_MIN_MARKET_CAP_USD == 2_000_000_000.0
