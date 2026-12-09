"""Unit and regression tests for WP-B3 direct-issuer news catalyst classifier, binary biotech risk tagger, and QA bucketer."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from market_predictor.catalysts.issuer_events.news_classifier import (
    NEWS_CATALYST_CATEGORIES,
    NEWS_CATALYST_FEATURE_NAMES,
    BinaryEventRiskAssessment,
    NewsArticleRecord,
    SecFilingMention,
    assess_binary_event_risk,
    build_news_catalyst_snapshot_features,
    build_qa_sample_buckets,
    classify_news_headline_and_summary,
    is_article_causally_available,
    news_catalyst_feature_contract_sha256,
)


def _utc(year: int, month: int, day: int, hour: int = 14, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


def test_feature_contract_exports_and_hash_stability() -> None:
    expected_categories = (
        "guidance_raise",
        "guidance_cut",
        "earnings_beat",
        "earnings_miss",
        "contract_win",
        "contract_loss",
        "acquisition_ma",
        "analyst_upgrade",
        "analyst_downgrade",
        "product_milestone",
        "lawsuit_regulatory",
        "financing_dilution",
        "buyback_capital_return",
        "management_incident",
        "fda_clinical_event",
        "other_material",
    )
    assert NEWS_CATALYST_CATEGORIES == expected_categories
    assert len(set(NEWS_CATALYST_FEATURE_NAMES)) == len(NEWS_CATALYST_FEATURE_NAMES)
    for required in (
        "positive_catalyst_count_5d",
        "negative_catalyst_count_5d",
        "mixed_sentiment_flag_5d",
        "news_volume_21d",
    ):
        assert required in NEWS_CATALYST_FEATURE_NAMES

    digest_1 = news_catalyst_feature_contract_sha256()
    digest_2 = news_catalyst_feature_contract_sha256()
    assert digest_1 == digest_2
    assert len(digest_1) == 64
    assert all(ch in "0123456789abcdef" for ch in digest_1)


def test_multilabel_and_mixed_sentiment_coexistence() -> None:
    result = classify_news_headline_and_summary(
        headline="Acme Corp raises full-year guidance and announces $200M secondary offering",
        summary="Management boosted FY26 EPS outlook while launching a dilutive equity sale.",
    )
    assert result.categories == ("guidance_raise", "financing_dilution")
    assert result.positive_categories == ("guidance_raise",)
    assert result.negative_categories == ("financing_dilution",)
    assert result.has_positive_signal is True
    assert result.has_negative_signal is True
    assert result.mixed_sentiment is True
    assert result.sentiment_label == "mixed"
    assert result.is_uncertain is False


def test_multilabel_headline_and_summary_combined() -> None:
    result = classify_news_headline_and_summary(
        headline="BioNova reports positive Phase 3 topline data in oncology",
        summary="Separately, the company disclosed an SEC subpoena and priced a $150M ATM equity offering.",
    )
    assert set(result.categories) == {"fda_clinical_event", "lawsuit_regulatory", "financing_dilution"}
    assert result.mixed_sentiment is True
    assert result.sentiment_label == "mixed"


@pytest.mark.parametrize(
    ("headline", "expected_cat", "expected_sentiment"),
    [
        ("Acme raises full-year revenue guidance above consensus", "guidance_raise", "positive"),
        ("Acme cuts FY26 revenue outlook below Wall Street expectations", "guidance_cut", "negative"),
        ("Acme beats Q3 EPS estimates on strong margin expansion", "earnings_beat", "positive"),
        ("Acme misses Q3 revenue estimates and posts wider loss", "earnings_miss", "negative"),
        ("DefenseCo wins $320 million multi-year DoD contract", "contract_win", "positive"),
        ("PartsCo loses major supply contract with automotive OEM", "contract_loss", "negative"),
        ("MegaSoft agrees to acquire DataStart for $1.4 billion", "acquisition_ma", "neutral"),
        ("Morgan Stanley upgrades CloudCorp to Overweight and raises price target to $95", "analyst_upgrade", "positive"),
        ("JPMorgan downgrades RetailCo to Underweight and cuts price target to $18", "analyst_downgrade", "negative"),
        ("ChipCo launches next-generation AI inference processor for general availability", "product_milestone", "positive"),
        ("AutoParts issues safety recall for 200,000 brake modules", "product_milestone", "negative"),
        ("RetailCorp discloses SEC investigation and class-action lawsuit", "lawsuit_regulatory", "negative"),
        ("MedTech announces $250M public offering of common stock", "financing_dilution", "negative"),
        ("BankCo authorizes $500M share repurchase program and raises quarterly dividend", "buyback_capital_return", "positive"),
        ("OldBank suspends quarterly dividend amid liquidity review", "buyback_capital_return", "negative"),
        ("IndustrialCo CFO resigns after material weakness in internal controls", "management_incident", "negative"),
        ("BioPharm receives FDA Complete Response Letter for RP1 BLA", "fda_clinical_event", "negative"),
        ("Company executives to present at investor conference next Tuesday", "other_material", "neutral"),
    ],
)
def test_all_sixteen_categories_and_polarities(
    headline: str,
    expected_cat: str,
    expected_sentiment: str,
) -> None:
    classified = classify_news_headline_and_summary(headline)
    assert expected_cat in classified.categories
    assert classified.sentiment_label == expected_sentiment


def test_non_confusion_between_price_target_dividend_offering_and_guidance() -> None:
    pt_up = classify_news_headline_and_summary("Barclays raises price target on Acme to $110")
    assert pt_up.categories == ("analyst_upgrade",)

    pt_down = classify_news_headline_and_summary("Barclays cuts price target on Acme to $65")
    assert pt_down.categories == ("analyst_downgrade",)

    offering = classify_news_headline_and_summary("Acme launches $200M public offering of common stock")
    assert offering.categories == ("financing_dilution",)
    assert "guidance_raise" not in offering.categories
    assert "product_milestone" not in offering.categories

    dividend = classify_news_headline_and_summary("Acme raises quarterly dividend by 12%")
    assert dividend.categories == ("buyback_capital_return",)
    assert "guidance_raise" not in dividend.categories

    blank = classify_news_headline_and_summary("   ", "")
    assert blank.categories == ("other_material",)
    assert blank.is_uncertain is True


def test_causal_clock_dec3_announcement_for_feb_delivery_vs_dec4_backdated_event() -> None:
    decision_cutoff = _utc(2025, 12, 3, 21, 0, 0)

    dec3_contract_for_feb_delivery = NewsArticleRecord(
        event_id="ev_dec3_contract",
        ticker="ACME",
        headline="Acme awarded $180 million DoD contract with hardware delivery scheduled for February 2026",
        available_at_utc=_utc(2025, 12, 3, 14, 30, 0),
        published_at_utc=_utc(2025, 12, 3, 14, 29, 0),
        first_observed_utc=_utc(2025, 12, 3, 14, 30, 0),
        described_event_date=date(2026, 2, 15),
        source="alpaca_news",
    )
    dec4_article_about_dec2_event = NewsArticleRecord(
        event_id="ev_dec4_retro_incident",
        ticker="ACME",
        headline="Acme discloses Dec 2 plant explosion and CFO resigns after review",
        available_at_utc=_utc(2025, 12, 4, 13, 0, 0),
        published_at_utc=_utc(2025, 12, 4, 12, 55, 0),
        first_observed_utc=_utc(2025, 12, 4, 13, 0, 0),
        described_event_date=date(2025, 12, 2),
        source="alpaca_news",
    )

    assert is_article_causally_available(dec3_contract_for_feb_delivery, decision_cutoff) is True
    assert is_article_causally_available(dec4_article_about_dec2_event, decision_cutoff) is False

    feats_at_dec3 = build_news_catalyst_snapshot_features(
        [dec3_contract_for_feb_delivery, dec4_article_about_dec2_event],
        decision_cutoff_utc=decision_cutoff,
        news_queried=True,
        ticker="ACME",
    )
    feats_without_future = build_news_catalyst_snapshot_features(
        [dec3_contract_for_feb_delivery],
        decision_cutoff_utc=decision_cutoff,
        news_queried=True,
        ticker="ACME",
    )
    # Strict future-poison invariance: the Dec 4 article describing a Dec 2 event is never backdated
    assert feats_at_dec3 == feats_without_future
    assert feats_at_dec3["news_volume_5d"] == 1.0
    assert feats_at_dec3["news_volume_21d"] == 1.0
    assert feats_at_dec3["positive_catalyst_count_5d"] == 1.0
    assert feats_at_dec3["negative_catalyst_count_5d"] == 0.0
    assert feats_at_dec3["mixed_sentiment_flag_5d"] == 0.0
    assert feats_at_dec3["cat_contract_win_count_5d"] == 1.0
    assert feats_at_dec3["cat_management_incident_count_5d"] == 0.0


def test_timestamp_validation_fail_closed() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        NewsArticleRecord(
            event_id="ev_naive",
            ticker="ACME",
            headline="Acme beats Q1 estimates",
            available_at_utc=datetime(2025, 12, 3, 14, 0, 0),
        )

    with pytest.raises(ValueError, match="cannot precede published_at_utc"):
        NewsArticleRecord(
            event_id="ev_bad_order",
            ticker="ACME",
            headline="Acme beats Q1 estimates",
            available_at_utc=_utc(2025, 12, 3, 13, 0, 0),
            published_at_utc=_utc(2025, 12, 3, 14, 0, 0),
        )


def test_missingness_news_queried_false_vs_queried_zero_articles() -> None:
    cutoff = _utc(2025, 12, 3, 21, 0, 0)
    sample_article = NewsArticleRecord(
        event_id="ev_1",
        ticker="ACME",
        headline="Acme beats Q3 EPS estimates",
        available_at_utc=_utc(2025, 12, 2, 15, 0, 0),
    )

    unqueried = build_news_catalyst_snapshot_features(
        [],
        decision_cutoff_utc=cutoff,
        news_queried=False,
        ticker="ACME",
    )
    unqueried_with_buffer = build_news_catalyst_snapshot_features(
        [sample_article],
        decision_cutoff_utc=cutoff,
        news_queried=False,
        ticker="ACME",
    )
    assert tuple(unqueried.keys()) == NEWS_CATALYST_FEATURE_NAMES
    assert all(val is None for val in unqueried.values())
    assert unqueried_with_buffer == unqueried

    queried_empty = build_news_catalyst_snapshot_features(
        [],
        decision_cutoff_utc=cutoff,
        news_queried=True,
        ticker="ACME",
    )
    assert tuple(queried_empty.keys()) == NEWS_CATALYST_FEATURE_NAMES
    assert all(val == 0.0 and isinstance(val, float) for val in queried_empty.values())


def test_snapshot_trailing_windows_dedup_and_direct_issuer_filter() -> None:
    cutoff = _utc(2025, 12, 20, 21, 0, 0)
    articles = [
        # Inside 5d window (positive)
        NewsArticleRecord(
            event_id="ev_short_pos",
            ticker="ACME",
            headline="Acme raises full-year guidance",
            available_at_utc=cutoff - timedelta(days=2),
        ),
        # Inside 5d window (negative, separate article -> snapshot-level mixed sentiment)
        NewsArticleRecord(
            event_id="ev_short_neg",
            ticker="ACME",
            headline="Acme announces $100M secondary offering",
            available_at_utc=cutoff - timedelta(days=1),
        ),
        # Inside 21d window only (10d ago)
        NewsArticleRecord(
            event_id="ev_long_only",
            ticker="ACME",
            headline="Acme wins $50M supply contract",
            available_at_utc=cutoff - timedelta(days=10),
        ),
        # Outside 21d window (30d ago)
        NewsArticleRecord(
            event_id="ev_stale",
            ticker="ACME",
            headline="Acme CFO resigns",
            available_at_utc=cutoff - timedelta(days=30),
        ),
        # Non-direct-issuer overlay must be ignored
        NewsArticleRecord(
            event_id="ev_sector",
            ticker="ACME",
            headline="Sector peer discloses SEC investigation",
            available_at_utc=cutoff - timedelta(days=1),
            relation_channel="sector_overlay",
        ),
        # Duplicate event_id version after cutoff must not overwrite pre-cutoff version
        NewsArticleRecord(
            event_id="ev_short_pos",
            ticker="ACME",
            headline="Correction: Acme cuts full-year guidance",
            available_at_utc=cutoff + timedelta(seconds=1),
        ),
    ]

    feats = build_news_catalyst_snapshot_features(
        articles,
        decision_cutoff_utc=cutoff,
        news_queried=True,
        ticker="acme",
    )
    assert feats["news_volume_5d"] == 2.0
    assert feats["news_volume_21d"] == 3.0
    assert feats["positive_catalyst_count_5d"] == 1.0
    assert feats["negative_catalyst_count_5d"] == 1.0
    assert feats["mixed_sentiment_flag_5d"] == 1.0
    assert feats["net_catalyst_sentiment_5d"] == 0.0
    assert feats["positive_catalyst_count_21d"] == 2.0
    assert feats["negative_catalyst_count_21d"] == 1.0
    assert feats["net_catalyst_sentiment_21d"] == 1.0
    assert feats["cat_guidance_raise_count_5d"] == 1.0
    assert feats["cat_guidance_cut_count_5d"] == 0.0
    assert feats["cat_financing_dilution_count_5d"] == 1.0
    assert feats["cat_contract_win_count_5d"] == 0.0
    assert feats["cat_contract_win_flag_21d"] == 1.0
    assert feats["cat_management_incident_flag_21d"] == 0.0
    assert feats["cat_lawsuit_regulatory_flag_21d"] == 0.0


def test_binary_biotech_risk_replicates_repl_pre_entry_july_28_2026() -> None:
    repl_cutoff = _utc(2026, 7, 28, 20, 0, 0)
    repl_pre_entry_articles = [
        NewsArticleRecord(
            event_id="repl_20260722_crl",
            ticker="REPL",
            headline="Replimune receives FDA Complete Response Letter for RP1 BLA in advanced melanoma",
            summary="The FDA cited trial design issues following the July 22 PDUFA target action date.",
            available_at_utc=_utc(2026, 7, 22, 11, 30, 0),
            published_at_utc=_utc(2026, 7, 22, 11, 29, 0),
            source="alpaca_news",
        ),
        NewsArticleRecord(
            event_id="repl_20260727_fda_review",
            ticker="REPL",
            headline="Replimune requests urgent Type A meeting with FDA regarding RP1 BLA review path",
            available_at_utc=_utc(2026, 7, 27, 13, 0, 0),
            source="finviz_news",
        ),
        # Post-cutoff headline must be ignored
        NewsArticleRecord(
            event_id="repl_20260730_future",
            ticker="REPL",
            headline="Replimune shares plunge after FDA briefing document",
            available_at_utc=_utc(2026, 7, 30, 12, 0, 0),
            source="alpaca_news",
        ),
    ]

    assessment = assess_binary_event_risk(
        sic_code="2836",
        articles=repl_pre_entry_articles,
        decision_cutoff_utc=repl_cutoff,
        ticker="REPL",
    )
    assert isinstance(assessment, BinaryEventRiskAssessment)
    assert assessment.is_binary_clinical_biotech_risk is True
    assert assessment.matched_event_ids == ("repl_20260722_crl", "repl_20260727_fda_review")
    assert "repl_20260730_future" not in assessment.matched_event_ids
    assert "sic_2836_pharma_biotech" in assessment.risk_reasons
    assert "fda_clinical_news_catalyst_pre_cutoff" in assessment.risk_reasons
    assert "signal:fda_review_or_pdufa" in assessment.risk_reasons
    assert "signal:bla_nda_filing" in assessment.risk_reasons
    assert "signal:complete_response_letter_or_clinical_hold" in assessment.risk_reasons


def test_binary_biotech_risk_sec_8k_and_non_biotech_and_causality_controls() -> None:
    cutoff = _utc(2026, 7, 28, 20, 0, 0)

    # 1. Pharma SIC 2834 with pre-cutoff 8-K mentioning ODAC & Phase 3 readout -> True
    sec_8k = SecFilingMention(
        event_id="edgar_0001234567_8k_1",
        ticker="PHRM",
        available_at_utc=_utc(2026, 7, 15, 20, 15, 0),
        text="Item 8.01: Company announces FDA ODAC advisory committee date for Phase 3 NDA clinical trial readout.",
        form_type="8-K",
        items=("8.01",),
    )
    pharma_risk = assess_binary_event_risk(
        sic_code=2834,
        sec_8k_mentions=[sec_8k],
        decision_cutoff_utc=cutoff,
        ticker="PHRM",
    )
    assert pharma_risk.is_binary_clinical_biotech_risk is True
    assert pharma_risk.matched_event_ids == ("edgar_0001234567_8k_1",)
    assert "sic_2834_pharma_biotech" in pharma_risk.risk_reasons
    assert "fda_clinical_sec_8k_mention_pre_cutoff" in pharma_risk.risk_reasons
    assert "signal:advisory_committee_odac" in pharma_risk.risk_reasons
    assert "signal:phase2_phase3_clinical_readout" in pharma_risk.risk_reasons

    # 2. Normal industrial/retail earnings headline -> False
    retail_article = NewsArticleRecord(
        event_id="ret_q2_eps",
        ticker="RETL",
        headline="RetailCo beats Q2 earnings estimates and raises full-year guidance",
        available_at_utc=_utc(2026, 7, 25, 13, 0, 0),
    )
    retail_risk = assess_binary_event_risk(
        sic_code="5311",
        articles=[retail_article],
        decision_cutoff_utc=cutoff,
        ticker="RETL",
    )
    assert retail_risk == BinaryEventRiskAssessment(
        is_binary_clinical_biotech_risk=False,
        risk_reasons=(),
        matched_event_ids=(),
    )

    # 3. Biotech SIC 2836 with ONLY a post-cutoff FDA headline -> False (strictly causal)
    future_only_fda = NewsArticleRecord(
        event_id="bio_future_only",
        ticker="BIOC",
        headline="BioCorp announces FDA PDUFA decision",
        available_at_utc=cutoff + timedelta(minutes=1),
    )
    causal_check = assess_binary_event_risk(
        sic_code=2836,
        articles=[future_only_fda],
        decision_cutoff_utc=cutoff,
        ticker="BIOC",
    )
    assert causal_check.is_binary_clinical_biotech_risk is False
    assert causal_check.matched_event_ids == ()

    # 4. Missing SIC fails closed to False
    missing_sic = assess_binary_event_risk(
        sic_code=None,
        sec_8k_mentions=[sec_8k],
        decision_cutoff_utc=cutoff,
        ticker="PHRM",
    )
    assert missing_sic.is_binary_clinical_biotech_risk is False


def test_qa_sample_bucketer_deterministic_bounded_and_outcome_invariant() -> None:
    base_specs = [
        ("ev_01", "AAA", "alpaca_news", _utc(2023, 3, 10), "AAA raises full-year guidance and announces $200M secondary offering"),
        ("ev_02", "BBB", "finviz_news", _utc(2023, 6, 15), "BBB wins $90M defense contract"),
        ("ev_03", "CCC", "alpaca_news", _utc(2024, 1, 20), "CCC misses Q4 EPS estimates and cuts FY24 guidance"),
        ("ev_04", "DDD", "sec_8k", _utc(2024, 5, 12), "DDD receives FDA Complete Response Letter for BLA"),
        ("ev_05", "EEE", "alpaca_news", _utc(2025, 2, 18), "EEE to present at investor conference next week"),
        ("ev_06", "FFF", "finviz_news", _utc(2025, 4, 22), "FFF announces $400M share repurchase program"),
        ("ev_07", "GGG", "alpaca_news", _utc(2025, 7, 11), "GGG beats Q2 estimates and launches new AI cloud platform"),
        ("ev_08", "HHH", "finviz_news", _utc(2025, 9, 5), "HHH management to attend industry summit"),
        ("ev_09", "III", "alpaca_news", _utc(2025, 11, 2), "III beats Q3 estimates while disclosing SEC subpoena"),
        ("ev_10", "JJJ", "sec_8k", _utc(2025, 11, 14), "JJJ raises full-year outlook and prices $120M equity offering"),
    ]
    returns_original = [0.42, -0.31, 0.15, -0.68, 0.01, 0.22, 0.19, -0.05, 0.88, -0.44]
    returns_shuffled = [-0.68, 0.88, -0.44, 0.42, 0.22, -0.05, 0.01, 0.19, -0.31, 0.15]

    with_returns = [
        NewsArticleRecord(
            event_id=eid,
            ticker=tkr,
            source=src,
            available_at_utc=ts,
            headline=hl,
            metadata={"future_return_21d": ret},
        )
        for (eid, tkr, src, ts, hl), ret in zip(base_specs, returns_original, strict=True)
    ]
    with_shuffled_returns = [
        NewsArticleRecord(
            event_id=eid,
            ticker=tkr,
            source=src,
            available_at_utc=ts,
            headline=hl,
            metadata={"future_return_21d": ret},
        )
        for (eid, tkr, src, ts, hl), ret in zip(base_specs, returns_shuffled, strict=True)
    ]
    without_returns_reversed = [
        NewsArticleRecord(
            event_id=eid,
            ticker=tkr,
            source=src,
            available_at_utc=ts,
            headline=hl,
        )
        for eid, tkr, src, ts, hl in reversed(base_specs)
    ]

    b1 = build_qa_sample_buckets(with_returns, max_per_bucket=2, seed=42)
    b2 = build_qa_sample_buckets(with_shuffled_returns, max_per_bucket=2, seed=42)
    b3 = build_qa_sample_buckets(without_returns_reversed, max_per_bucket=2, seed=42)

    # Strictly invariant to future returns being attached, shuffled, omitted, or input order changed
    assert b1 == b2 == b3
    assert b1.total_input_articles == len(base_specs)
    assert set(b1.by_source.keys()) == {"alpaca_news", "finviz_news", "sec_8k"}
    assert list(b1.by_year.keys()) == [2023, 2024, 2025]

    # Verify boundedness across every bucket dimension
    for items in b1.by_category.values():
        assert len(items) <= 2
    for items in b1.by_source.values():
        assert len(items) <= 2
    for items in b1.by_year.values():
        assert len(items) <= 2
    assert len(b1.mixed_sentiment) == 2
    assert all(item.mixed_sentiment for item in b1.mixed_sentiment)
    assert len(b1.uncertain_or_other_material) == 2
    assert all(item.is_uncertain or "other_material" in item.categories for item in b1.uncertain_or_other_material)
    assert len(b1.multi_category) == 2
    assert all(len(item.categories) >= 2 for item in b1.multi_category)

    # Cutoff filtering in QA bucketer excludes post-cutoff items
    b_cut = build_qa_sample_buckets(with_returns, max_per_bucket=5, seed=42, decision_cutoff_utc=_utc(2024, 12, 31))
    assert b_cut.total_input_articles == 4
    assert list(b_cut.by_year.keys()) == [2023, 2024]

    # Seed changes deterministic selection when bucket overflows max_per_bucket
    b_other_seed = build_qa_sample_buckets(with_returns, max_per_bucket=1, seed=99991)
    b_seed_42_one = build_qa_sample_buckets(with_returns, max_per_bucket=1, seed=42)
    assert b_other_seed.by_source["alpaca_news"][0].selection_hash != b_seed_42_one.by_source["alpaca_news"][0].selection_hash

    with pytest.raises(ValueError, match="max_per_bucket"):
        build_qa_sample_buckets(with_returns, max_per_bucket=0)
