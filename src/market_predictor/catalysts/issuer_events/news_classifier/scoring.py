"""Multi-label article classification, causal decision-snapshot scoring, and binary risk assessment."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from market_predictor.catalysts.issuer_events.news_classifier import rule_matcher as rm
from market_predictor.catalysts.issuer_events.news_classifier.taxonomy import (
    NEWS_CATALYST_CATEGORIES,
    ClassifiedNewsCatalyst,
    SentimentLabel,
    parse_utc_timestamp,
)


def classify_news_headline_and_summary(
    headline: str,
    summary: str = "",
    *,
    event_id: str | None = None,
    source: str | None = None,
    available_at_utc: datetime | str | None = None,
    published_at_utc: datetime | str | None = None,
    first_observed_utc: datetime | str | None = None,
    described_event_date: date | None = None,
) -> ClassifiedNewsCatalyst:
    """Classify one direct-issuer article into multi-label catalyst categories and mixed sentiment."""
    avail_dt = (
        parse_utc_timestamp(available_at_utc, field_name="available_at_utc") if available_at_utc is not None else None
    )
    pub_dt = (
        parse_utc_timestamp(published_at_utc, field_name="published_at_utc") if published_at_utc is not None else None
    )
    obs_dt = (
        parse_utc_timestamp(first_observed_utc, field_name="first_observed_utc")
        if first_observed_utc is not None
        else None
    )
    if avail_dt is not None and pub_dt is not None and avail_dt < pub_dt:
        raise ValueError(
            f"available_at_utc ({avail_dt.isoformat()}) cannot precede published_at_utc ({pub_dt.isoformat()})"
        )

    combined = f"{headline or ''}\n{summary or ''}".strip()
    is_noise = bool(rm.RETROSPECTIVE_NOISE_RE.search(combined))

    matched_categories: list[str] = []
    positive_cats: list[str] = []
    negative_cats: list[str] = []
    neutral_cats: list[str] = []
    matched_rules: list[str] = []

    def _record(cat: str, polarity: Literal["positive", "negative", "neutral", "mixed"], rule_id: str) -> None:
        matched_categories.append(cat)
        matched_rules.append(rule_id)
        if polarity == "positive":
            positive_cats.append(cat)
        elif polarity == "negative":
            negative_cats.append(cat)
        elif polarity == "mixed":
            positive_cats.append(cat)
            negative_cats.append(cat)
        else:
            neutral_cats.append(cat)

    if combined:
        if rm.GUIDANCE_RAISE_RE.search(combined):
            _record("guidance_raise", "positive", "rule:guidance_raise")
        if rm.GUIDANCE_CUT_RE.search(combined):
            _record("guidance_cut", "negative", "rule:guidance_cut")
        if rm.EARNINGS_BEAT_RE.search(combined):
            _record("earnings_beat", "positive", "rule:earnings_beat")
        if rm.EARNINGS_MISS_RE.search(combined):
            _record("earnings_miss", "negative", "rule:earnings_miss")
        if rm.CONTRACT_WIN_RE.search(combined):
            _record("contract_win", "positive", "rule:contract_win")
        if rm.CONTRACT_LOSS_RE.search(combined):
            _record("contract_loss", "negative", "rule:contract_loss")
        if rm.ACQUISITION_MA_RE.search(combined):
            if rm.ACQUISITION_MA_NEG_RE.search(combined):
                _record("acquisition_ma", "negative", "rule:acquisition_ma_negative")
            else:
                _record("acquisition_ma", "neutral", "rule:acquisition_ma")
        if rm.ANALYST_UPGRADE_RE.search(combined):
            _record("analyst_upgrade", "positive", "rule:analyst_upgrade")
        if rm.ANALYST_DOWNGRADE_RE.search(combined):
            _record("analyst_downgrade", "negative", "rule:analyst_downgrade")
        if rm.PRODUCT_MILESTONE_RE.search(combined):
            has_prod_pos = bool(rm.PRODUCT_MILESTONE_POS_RE.search(combined))
            has_prod_neg = bool(rm.PRODUCT_MILESTONE_NEG_RE.search(combined))
            if has_prod_pos and has_prod_neg:
                _record("product_milestone", "mixed", "rule:product_milestone_mixed")
            elif has_prod_neg:
                _record("product_milestone", "negative", "rule:product_milestone_negative")
            else:
                _record("product_milestone", "positive", "rule:product_milestone_positive")
        if rm.LAWSUIT_REGULATORY_RE.search(combined):
            has_law_pos = bool(rm.LAWSUIT_REGULATORY_POS_RE.search(combined))
            has_law_neg = bool(rm.LAWSUIT_REGULATORY_NEG_RE.search(combined))
            if has_law_pos and has_law_neg:
                _record("lawsuit_regulatory", "mixed", "rule:lawsuit_regulatory_mixed")
            elif has_law_pos:
                _record("lawsuit_regulatory", "positive", "rule:lawsuit_regulatory_positive")
            else:
                _record("lawsuit_regulatory", "negative", "rule:lawsuit_regulatory_negative")
        if rm.FINANCING_DILUTION_RE.search(combined):
            _record("financing_dilution", "negative", "rule:financing_dilution")
        if rm.BUYBACK_CAPITAL_RETURN_RE.search(combined):
            has_cap_pos = bool(rm.BUYBACK_CAPITAL_RETURN_POS_RE.search(combined))
            has_cap_neg = bool(rm.BUYBACK_CAPITAL_RETURN_NEG_RE.search(combined))
            if has_cap_pos and has_cap_neg:
                _record("buyback_capital_return", "mixed", "rule:buyback_capital_return_mixed")
            elif has_cap_neg:
                _record("buyback_capital_return", "negative", "rule:buyback_capital_return_negative")
            else:
                _record("buyback_capital_return", "positive", "rule:buyback_capital_return_positive")
        if rm.MANAGEMENT_INCIDENT_RE.search(combined):
            _record("management_incident", "negative", "rule:management_incident")
        if rm.FDA_CLINICAL_EVENT_RE.search(combined):
            has_fda_pos = bool(rm.FDA_CLINICAL_POS_RE.search(combined))
            has_fda_neg = bool(rm.FDA_CLINICAL_NEG_RE.search(combined))
            if has_fda_pos and has_fda_neg:
                _record("fda_clinical_event", "mixed", "rule:fda_clinical_event_mixed")
            elif has_fda_pos:
                _record("fda_clinical_event", "positive", "rule:fda_clinical_event_positive")
            elif has_fda_neg:
                _record("fda_clinical_event", "negative", "rule:fda_clinical_event_negative")
            else:
                _record("fda_clinical_event", "neutral", "rule:fda_clinical_event_pending")

    if not matched_categories:
        _record("other_material", "neutral", "rule:other_material_fallback")

    cat_order = {cat: idx for idx, cat in enumerate(NEWS_CATALYST_CATEGORIES)}
    categories_tuple = tuple(sorted(set(matched_categories), key=lambda c: cat_order[c]))
    pos_tuple = tuple(sorted(set(positive_cats), key=lambda c: cat_order[c]))
    neg_tuple = tuple(sorted(set(negative_cats), key=lambda c: cat_order[c]))
    neu_tuple = tuple(sorted(set(neutral_cats), key=lambda c: cat_order[c]))

    has_pos = len(pos_tuple) > 0
    has_neg = len(neg_tuple) > 0
    mixed = has_pos and has_neg

    sentiment_label: SentimentLabel
    if mixed:
        sentiment_label = "mixed"
    elif has_pos:
        sentiment_label = "positive"
    elif has_neg:
        sentiment_label = "negative"
    else:
        sentiment_label = "neutral"

    is_uncertain = (categories_tuple == ("other_material",)) or (not has_pos and not has_neg)

    return ClassifiedNewsCatalyst(
        categories=categories_tuple,
        positive_categories=pos_tuple,
        negative_categories=neg_tuple,
        neutral_categories=neu_tuple,
        has_positive_signal=has_pos,
        has_negative_signal=has_neg,
        mixed_sentiment=mixed,
        sentiment_label=sentiment_label,
        is_uncertain=is_uncertain,
        matched_rules=tuple(matched_rules),
        is_retrospective_noise=is_noise,
        event_id=event_id,
        source=source,
        available_at_utc=avail_dt,
        published_at_utc=pub_dt,
        first_observed_utc=obs_dt,
        described_event_date=described_event_date,
    )


__all__ = ["classify_news_headline_and_summary"]
