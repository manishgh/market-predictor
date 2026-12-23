"""Unit and regression tests for WP-B3 direct-issuer news catalyst classifier, binary biotech risk tagger, and QA bucketer."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from market_predictor.catalysts.issuer_events.news_classifier import (
    NewsArticleRecord,
    classify_news_headline_and_summary,
)


def _utc(year: int, month: int, day: int, hour: int = 14, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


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
