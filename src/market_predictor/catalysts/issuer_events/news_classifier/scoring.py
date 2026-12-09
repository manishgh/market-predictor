"""Multi-label article classification, causal decision-snapshot scoring, and binary risk assessment."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Literal

from market_predictor.catalysts.issuer_events.news_classifier import rule_matcher as rm
from market_predictor.catalysts.issuer_events.news_classifier.taxonomy import (
    BINARY_BIOTECH_PHARMA_SICS,
    DEFAULT_BINARY_RISK_LOOKBACK_DAYS,
    DEFAULT_LONG_WINDOW_DAYS,
    DEFAULT_SHORT_WINDOW_DAYS,
    NEWS_CATALYST_CATEGORIES,
    NEWS_CATALYST_FEATURE_NAMES,
    BinaryEventRiskAssessment,
    ClassifiedNewsCatalyst,
    NewsArticleRecord,
    SecFilingMention,
    SentimentLabel,
    deduplicate_causal_articles,
    normalize_sic_code,
    normalize_ticker,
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


def build_news_catalyst_snapshot_features(
    articles: Sequence[NewsArticleRecord],
    *,
    decision_cutoff_utc: datetime,
    news_queried: bool,
    ticker: str | None = None,
    short_window_days: int = DEFAULT_SHORT_WINDOW_DAYS,
    long_window_days: int = DEFAULT_LONG_WINDOW_DAYS,
) -> dict[str, float | None]:
    """Build per-issuer decision-snapshot catalyst features over trailing 5d and 21d UTC windows."""
    cutoff = parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
    if short_window_days <= 0 or long_window_days <= 0 or short_window_days > long_window_days:
        raise ValueError(
            f"expected 0 < short_window_days <= long_window_days, got ({short_window_days}, {long_window_days})"
        )

    if not news_queried:
        return {name: None for name in NEWS_CATALYST_FEATURE_NAMES}

    short_start = cutoff - timedelta(days=short_window_days)
    long_start = cutoff - timedelta(days=long_window_days)

    causal_articles = deduplicate_causal_articles(
        articles,
        decision_cutoff_utc=cutoff,
        ticker=ticker,
        direct_issuer_only=True,
    )

    volume_5d = volume_21d = pos_5d = neg_5d = pos_21d = neg_21d = 0
    any_article_mixed_5d = any_article_mixed_21d = False
    multi_cat_5d = other_material_21d = 0
    cat_count_5d: dict[str, int] = {cat: 0 for cat in NEWS_CATALYST_CATEGORIES}
    cat_flag_21d: dict[str, bool] = {cat: False for cat in NEWS_CATALYST_CATEGORIES}

    for article in causal_articles:
        if article.available_at_utc < long_start:
            continue
        classified = classify_news_headline_and_summary(
            article.headline,
            article.summary,
            event_id=article.event_id,
            source=article.source,
            available_at_utc=article.available_at_utc,
            published_at_utc=article.published_at_utc,
            first_observed_utc=article.first_observed_utc,
            described_event_date=article.described_event_date,
        )
        in_short = article.available_at_utc >= short_start

        volume_21d += 1
        if classified.has_positive_signal:
            pos_21d += 1
        if classified.has_negative_signal:
            neg_21d += 1
        if classified.mixed_sentiment:
            any_article_mixed_21d = True
        if "other_material" in classified.categories:
            other_material_21d += 1
        for cat in classified.categories:
            cat_flag_21d[cat] = True

        if in_short:
            volume_5d += 1
            if classified.has_positive_signal:
                pos_5d += 1
            if classified.has_negative_signal:
                neg_5d += 1
            if classified.mixed_sentiment:
                any_article_mixed_5d = True
            if len(classified.categories) >= 2:
                multi_cat_5d += 1
            for cat in classified.categories:
                cat_count_5d[cat] += 1

    mixed_flag_5d = 1.0 if (any_article_mixed_5d or (pos_5d > 0 and neg_5d > 0)) else 0.0
    mixed_flag_21d = 1.0 if (any_article_mixed_21d or (pos_21d > 0 and neg_21d > 0)) else 0.0

    features: dict[str, float | None] = {
        "news_volume_5d": float(volume_5d),
        "news_volume_21d": float(volume_21d),
        "positive_catalyst_count_5d": float(pos_5d),
        "negative_catalyst_count_5d": float(neg_5d),
        "positive_catalyst_count_21d": float(pos_21d),
        "negative_catalyst_count_21d": float(neg_21d),
        "mixed_sentiment_flag_5d": mixed_flag_5d,
        "mixed_sentiment_flag_21d": mixed_flag_21d,
        "net_catalyst_sentiment_5d": float(pos_5d - neg_5d),
        "net_catalyst_sentiment_21d": float(pos_21d - neg_21d),
        "multi_category_article_count_5d": float(multi_cat_5d),
        "other_material_count_21d": float(other_material_21d),
    }
    for cat in NEWS_CATALYST_CATEGORIES:
        features[f"cat_{cat}_count_5d"] = float(cat_count_5d[cat])
    for cat in NEWS_CATALYST_CATEGORIES:
        features[f"cat_{cat}_flag_21d"] = 1.0 if cat_flag_21d[cat] else 0.0

    return features


def assess_binary_event_risk(
    *,
    sic_code: int | str | None,
    decision_cutoff_utc: datetime,
    articles: Sequence[NewsArticleRecord] = (),
    sec_8k_mentions: Sequence[NewsArticleRecord | SecFilingMention] = (),
    lookback_days: int = DEFAULT_BINARY_RISK_LOOKBACK_DAYS,
    ticker: str | None = None,
) -> BinaryEventRiskAssessment:
    """Flag issuers exposed to binary clinical-biotech / FDA regulatory outcomes strictly pre-cutoff."""
    cutoff = parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}")

    parsed_sic = normalize_sic_code(sic_code)
    if parsed_sic not in BINARY_BIOTECH_PHARMA_SICS:
        return BinaryEventRiskAssessment(
            is_binary_clinical_biotech_risk=False,
            risk_reasons=(),
            matched_event_ids=(),
        )

    window_start = cutoff - timedelta(days=lookback_days)
    target_ticker = normalize_ticker(ticker) if ticker is not None else None

    matched_ids: set[str] = set()
    signal_reasons: list[str] = []
    seen_signals: set[str] = set()
    has_news_hit = False
    has_8k_hit = False

    def _record_signals(signals: Sequence[str]) -> None:
        for sig in signals:
            if sig not in seen_signals:
                seen_signals.add(sig)
                signal_reasons.append(sig)

    for article in deduplicate_causal_articles(
        articles,
        decision_cutoff_utc=cutoff,
        ticker=target_ticker,
        direct_issuer_only=True,
    ):
        if article.available_at_utc < window_start:
            continue
        signals = rm.match_binary_fda_signals(f"{article.headline}\n{article.summary}".strip())
        if signals:
            matched_ids.add(article.event_id)
            has_news_hit = True
            _record_signals(signals)

    for mention in sec_8k_mentions:
        if target_ticker is not None and mention.ticker != target_ticker:
            continue
        if isinstance(mention, NewsArticleRecord) and mention.relation_channel != "direct_issuer":
            continue
        if mention.available_at_utc > cutoff or mention.available_at_utc < window_start:
            continue
        text = f"{mention.headline}\n{mention.summary}".strip() if isinstance(mention, NewsArticleRecord) else mention.text
        signals = rm.match_binary_fda_signals(text)
        if signals:
            matched_ids.add(mention.event_id)
            has_8k_hit = True
            _record_signals(signals)

    if not matched_ids:
        return BinaryEventRiskAssessment(
            is_binary_clinical_biotech_risk=False,
            risk_reasons=(),
            matched_event_ids=(),
        )

    reasons: list[str] = [f"sic_{parsed_sic}_pharma_biotech"]
    if has_news_hit:
        reasons.append("fda_clinical_news_catalyst_pre_cutoff")
    if has_8k_hit:
        reasons.append("fda_clinical_sec_8k_mention_pre_cutoff")
    reasons.extend(signal_reasons)

    return BinaryEventRiskAssessment(
        is_binary_clinical_biotech_risk=True,
        risk_reasons=tuple(reasons),
        matched_event_ids=tuple(sorted(matched_ids)),
    )


__all__ = [
    "assess_binary_event_risk",
    "build_news_catalyst_snapshot_features",
    "classify_news_headline_and_summary",
]
