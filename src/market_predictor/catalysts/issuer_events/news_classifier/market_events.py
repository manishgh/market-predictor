"""Separate dated analyst opinions, signed commitments and industry policy reports for shadow research."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from market_predictor.catalysts.issuer_events.catalyst_decay import CatalystEventInput
from market_predictor.catalysts.issuer_events.news_classifier.scoring import classify_news_headline_and_summary
from market_predictor.catalysts.issuer_events.news_classifier.taxonomy import NewsArticleRecord, deduplicate_causal_articles

_TARGET = re.compile(r"\bprice\s+target\b", re.I)
_RATING = re.compile(r"\b(?:downgrad\w*|upgrad\w*|initiat\w*|resum\w*|(?:cuts?|lowers?|raises?) [\w ]{0,30}rating)\b", re.I)
_DEAL = re.compile(
    r"\b(?:expand(?:s|ed)?|extend(?:s|ed)?|sign(?:s|ed)?|enter(?:s|ed)? into|secure[sd]?)\b.{0,55}"
    r"\b(?:partnership|supply agreement|purchase agreement|supply deal|purchase order)\b", re.I,
)
_VALUE = re.compile(r"\$\s*\d[\d,.]*\s*(?:million|billion|mn|bn|m|b)\b.{0,45}\b(?:commitments?|orders?|purchases?)\b", re.I)
_UNCERTAIN = re.compile(
    r"\b(?:may|might|could|seeks?|plans?|possible|potential|rumou?red|non.binding|talks|proposed|denies|not|"
    r"terminat\w+|cancel\w*|reject\w*|delay\w*|withdraw\w*|litigation|lawsuit|loss)\b", re.I,
)
_EXPORT = re.compile(r"\b(?:export\w*|shipment\w*)\b", re.I)
_EASING = re.compile(r"\b(?:eas(?:e|es|ing|ed)|relax\w*|lift(?:s|ed|ing)?)\b.{0,50}\b(?:restrictions?|ban|controls?|curbs?)\b", re.I)
_TIGHTENING = re.compile(r"\b(?:halt\w*|tighten\w*|suspend\w*|block\w*|restricts|bans|banned)\b", re.I)
_EARNINGS_PREVIEW = re.compile(
    r"\b(?:anticipat\w*|brac(?:e|es|ing)\s+for|fears?|warns?\s+of|risk\s+of|could|may|might|"
    r"potential|possible|likely\s+to|preview|ahead\s+of\s+(?:q[1-4]\s+|fy\s*\d{2,4}\s+)?earnings|"
    r"into\s+(?:q[1-4]\s+|fy\s*\d{2,4}\s+)?earnings|countdown\s+to|set\s+to\s+report|"
    r"(?:analysts?|brokerage|street|wall\s+street)\s+(?:expects?|sees|predicts?|forecasts?|projects?|warns?))\b",
    re.I,
)
_REPORTED_RESULTS = re.compile(
    r"(?:"
    r"\b(?:reports?|reported|posts?|posted|delivers?|delivered)\s+"
    r"(?:a\s+|surprise\s+|q[1-4]\s+|fy\s*\d{2,4}\s+|quarterly\s+|annual\s+|first\s+|second\s+|third\s+|fourth\s+|fiscal\s+){0,3}"
    r"(?:eps|earnings|results|revenue|sales|profit|loss)\b"
    r"|\b(?:eps|revenue|sales)\s+of\s+\$?\(?-?\d"
    r"|\b(?<!could\s)(?<!may\s)(?<!might\s)(?<!to\s)(?:beats|beat|missed|misses|tops|topped)\s+"
    r"(?:q[1-4]\s+|fy\s*\d{2,4}\s+|quarterly\s+|wall\s+street\s+|analyst\s+|consensus\s+){0,2}"
    r"(?:eps|earnings|revenue|sales|estimates?|expectations?|consensus)\b"
    r")",
    re.I,
)
_REPORTED_ESTIMATE_MISS = re.compile(
    r"\b(?<!could\s)(?<!may\s)(?<!might\s)(?<!to\s)(?:misses|missed)\s+\$?\(?-?[\d,.]+\)?[KMB]?\s+"
    r"(?:eps\s+|earnings\s+|revenue\s+|sales\s+)?(?:estimates?|consensus)\b",
    re.I,
)
_SPECULATIVE_MISS_PHRASE = re.compile(
    r"\b(?:could|may|might|likely\s+to)\s+(?:miss|beat)\s+(?:q[1-4]\s+|fy\s*\d{2,4}\s+|quarterly\s+)?"
    r"(?:eps|earnings|revenue|sales|estimates?|expectations?|consensus)\b",
    re.I,
)
_EARNINGS_CATS = frozenset({"earnings_beat", "earnings_miss", "guidance_raise", "guidance_cut"})


@dataclass(frozen=True)
class MarketEvents:
    article_count: int
    positives: tuple[str, ...]
    negatives: tuple[str, ...]
    target_only_ids: tuple[str, ...]
    last_downgrade: datetime | None
    policy: tuple[tuple[datetime, str, str], ...]
    positive_count: int
    negative_count: int
    speculative_earnings_ids: tuple[str, ...] = ()
    event_records: tuple[CatalystEventInput, ...] = ()


def market_events(
    articles: Sequence[NewsArticleRecord],
    *,
    ticker: str,
    cutoff: datetime,
    decay_lookback_days: int = 110,
) -> MarketEvents:
    """Refine shadow semantics without changing signed historical feature vectors."""
    eligible = [
        a for a in articles
        if a.first_observed_utc is None or a.first_observed_utc <= cutoff
    ]
    rows = deduplicate_causal_articles(eligible, ticker=ticker, decision_cutoff_utc=cutoff)
    pos: set[str] = set()
    neg: set[str] = set()
    targets: list[str] = []
    speculative_earnings: list[str] = []
    ratings: list[datetime] = []
    policy: list[tuple[datetime, str, str]] = []
    event_records: list[CatalystEventInput] = []
    n = n_pos = n_neg = 0
    five_day_floor = cutoff - timedelta(days=5)
    decay_floor = cutoff - timedelta(days=max(5, int(decay_lookback_days)))
    for article in rows:
        at = max(article.available_at_utc, article.first_observed_utc or article.available_at_utc)
        if article.available_at_utc < decay_floor:
            continue
        in_short_window = article.available_at_utc >= five_day_floor
        headline = article.headline
        text = f"{headline} {article.summary}"
        # Vendor spellings include Equalweight, Equal Weight and Equal-Weight.
        cls = classify_news_headline_and_summary(
            re.sub(r"\bequalweight\b", "equal weight", headline, flags=re.I),
            re.sub(r"\bequalweight\b", "equal weight", article.summary, flags=re.I),
        )
        p, q = set(cls.positive_categories), set(cls.negative_categories)
        if _TARGET.search(text) and not _RATING.search(text):
            if in_short_window:
                targets.append(article.event_id)
            p.discard("analyst_upgrade")
            q.discard("analyst_downgrade")
        is_reported = bool(_REPORTED_RESULTS.search(text) or _REPORTED_ESTIMATE_MISS.search(text))
        if _REPORTED_ESTIMATE_MISS.search(text) and not _EARNINGS_PREVIEW.search(text):
            q.add("earnings_miss")
        if (
            (((p | q) & _EARNINGS_CATS) and _EARNINGS_PREVIEW.search(text) and not is_reported)
            or (_SPECULATIVE_MISS_PHRASE.search(text) and not is_reported)
        ):
            if in_short_window:
                speculative_earnings.append(article.event_id)
            p.difference_update(_EARNINGS_CATS)
            q.difference_update(_EARNINGS_CATS)
        if _DEAL.search(headline) and _VALUE.search(text) and not _UNCERTAIN.search(text) and not q:
            p.add("commercial_commitment")
        for cat in sorted(p):
            event_records.append(CatalystEventInput(article.event_id, cat, 1, at))
        for cat in sorted(q):
            event_records.append(CatalystEventInput(article.event_id, cat, -1, at))
        if not in_short_window:
            continue
        n += 1
        if "analyst_downgrade" in q:
            ratings.append(at)
        if _EXPORT.search(headline):
            # A report about possible easing is a peer risk factor, never a signed order.
            if _TIGHTENING.search(headline) and not re.search(r"\b(?:no|not|denies)\b", headline, re.I):
                policy.append((at, "restriction_report", article.event_id))
            elif _EASING.search(headline) and not re.search(r"\b(?:no|not|denies|rejects|unlikely)\b", headline, re.I):
                policy.append((at, "easing_report", article.event_id))
        pos.update(p)
        neg.update(q)
        n_pos += bool(p)
        n_neg += bool(q)
    return MarketEvents(
        n, tuple(sorted(pos)), tuple(sorted(neg)), tuple(sorted(targets)),
        max(ratings, default=None), tuple(sorted(policy)), n_pos, n_neg,
        tuple(sorted(speculative_earnings)), tuple(event_records),
    )
