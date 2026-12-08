"""Point-in-time multi-label direct-issuer news catalyst classifier, binary biotech risk tagger, and QA bucketer.

Implements WP-B3 for the research lane under AGENTS.md §1 (October 8 news catalyst scope and
QA sampling rules):

1. **Multi-Label Direct-Issuer News Catalyst Classifier** (`classify_news_headline_and_summary`,
   `build_news_catalyst_snapshot_features`):
   - Supports coexistence of multiple categories and mixed sentiment within a single article
     and within a per-issuer decision snapshot. Never forces a single mutually exclusive label
     and never drops unknown/other stories (`other_material`).
   - Enforces strict causal availability on `available_at_utc` (kept separate from
     `published_at_utc`, `first_observed_utc`, `described_event_date`, and `reporting_period`).
     Articles with `available_at_utc > decision_cutoff_utc` are strictly excluded; future or past
     described event/delivery dates never shift availability.
   - Preserves explicit missingness via `news_queried`: when `news_queried=False`, every feature
     in `NEWS_CATALYST_FEATURE_NAMES` is `None` (never coerced to `0.0`); `0.0` is emitted only
     when `news_queried=True` and zero causally available articles match in the trailing window.

2. **Binary Clinical-Biotech / FDA Event Risk Tagger** (`assess_binary_event_risk`):
   - Identifies pharma/biotech issuers (SEC SIC `2834` / `2836`) carrying pre-cutoff
     (`available_at_utc <= decision_cutoff_utc`) FDA, PDUFA, advisory committee / ODAC,
     Phase 2/3 clinical trial readout, BLA/NDA, or clinical hold / CRL news or SEC 8-K mentions,
     enabling downstream portfolio construction to cap or segregate binary biotech lottery risk
     strictly without reading future returns.

3. **Reproducible Unbiased QA Sample Bucketer** (`build_qa_sample_buckets`):
   - Builds deterministic, bounded QA review buckets stratified by category, source, UTC year,
     mixed sentiment, uncertain/other-material, and multi-category cases using SHA-256 hashing of
     `(event_id, seed)` only — strictly invariant to input ordering and to any future price or
     return data.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, Literal

NEWS_CATALYST_SCHEMA_VERSION: Final[str] = "market_predictor.research_lane.news_catalyst_classifier.v1"

SentimentLabel = Literal["positive", "negative", "mixed", "neutral"]

NEWS_CATALYST_CATEGORIES: Final[tuple[str, ...]] = (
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

BINARY_BIOTECH_PHARMA_SICS: Final[frozenset[int]] = frozenset({2834, 2836})

DEFAULT_SHORT_WINDOW_DAYS: Final[int] = 5
DEFAULT_LONG_WINDOW_DAYS: Final[int] = 21
DEFAULT_BINARY_RISK_LOOKBACK_DAYS: Final[int] = 90
DEFAULT_QA_MAX_PER_BUCKET: Final[int] = 25
DEFAULT_QA_SEED: Final[int] = 20261008

_CORE_SNAPSHOT_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "news_volume_5d",
    "news_volume_21d",
    "positive_catalyst_count_5d",
    "negative_catalyst_count_5d",
    "positive_catalyst_count_21d",
    "negative_catalyst_count_21d",
    "mixed_sentiment_flag_5d",
    "mixed_sentiment_flag_21d",
    "net_catalyst_sentiment_5d",
    "net_catalyst_sentiment_21d",
    "multi_category_article_count_5d",
    "other_material_count_21d",
)

NEWS_CATALYST_FEATURE_NAMES: Final[tuple[str, ...]] = (
    *_CORE_SNAPSHOT_FEATURE_NAMES,
    *(f"cat_{cat}_count_5d" for cat in NEWS_CATALYST_CATEGORIES),
    *(f"cat_{cat}_flag_21d" for cat in NEWS_CATALYST_CATEGORIES),
)


def news_catalyst_feature_contract_sha256() -> str:
    """Return deterministic SHA-256 hex digest of the ordered news catalyst feature contract."""
    payload = json.dumps(
        {
            "schema_version": NEWS_CATALYST_SCHEMA_VERSION,
            "categories": list(NEWS_CATALYST_CATEGORIES),
            "feature_names": list(NEWS_CATALYST_FEATURE_NAMES),
        },
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_utc_timestamp(value: datetime | str, *, field_name: str) -> datetime:
    """Parse or normalize a timezone-aware timestamp to UTC, failing closed on naive values."""
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp")
        if raw.endswith("Z") or raw.endswith("z"):
            raw = f"{raw[:-1]}+00:00"
        parsed = datetime.fromisoformat(raw)
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"{field_name} must be datetime or ISO-8601 str, got {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (naive timestamps are rejected fail-closed)")
    return parsed.astimezone(UTC)


def _normalize_sic_code(sic_code: int | str | None) -> int | None:
    """Normalize a 4-digit SEC SIC code; return None fail-closed on missing or malformed values."""
    if sic_code is None or isinstance(sic_code, bool):
        return None
    if isinstance(sic_code, int):
        return sic_code if 100 <= sic_code <= 9999 else None
    cleaned = sic_code.strip()
    if not cleaned or not cleaned.isdigit():
        return None
    parsed = int(cleaned)
    return parsed if 100 <= parsed <= 9999 else None


def _normalize_ticker(ticker: str) -> str:
    cleaned = ticker.strip().upper()
    if not cleaned:
        raise ValueError("ticker must be a non-empty string")
    return cleaned


@dataclass(frozen=True, slots=True)
class NewsArticleRecord:
    """Point-in-time direct-issuer news article with explicit separated timestamps.

    `available_at_utc` is the sole causal availability clock (`published_at_utc` and
    `first_observed_utc` are recorded separately for provenance; `described_event_date`
    and `reporting_period` never alter availability).
    """

    event_id: str
    ticker: str
    headline: str
    available_at_utc: datetime
    summary: str = ""
    source: str = "unknown"
    published_at_utc: datetime | None = None
    first_observed_utc: datetime | None = None
    described_event_date: date | None = None
    reporting_period: str | None = None
    relation_channel: str = "direct_issuer"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("NewsArticleRecord.event_id must be non-empty")
        object.__setattr__(self, "event_id", self.event_id.strip())
        object.__setattr__(self, "ticker", _normalize_ticker(self.ticker))
        avail = parse_utc_timestamp(self.available_at_utc, field_name="available_at_utc")
        object.__setattr__(self, "available_at_utc", avail)
        if self.published_at_utc is not None:
            pub = parse_utc_timestamp(self.published_at_utc, field_name="published_at_utc")
            if avail < pub:
                raise ValueError(
                    f"available_at_utc ({avail.isoformat()}) cannot precede published_at_utc ({pub.isoformat()})"
                )
            object.__setattr__(self, "published_at_utc", pub)
        if self.first_observed_utc is not None:
            obs = parse_utc_timestamp(self.first_observed_utc, field_name="first_observed_utc")
            object.__setattr__(self, "first_observed_utc", obs)
        source_clean = self.source.strip() or "unknown"
        object.__setattr__(self, "source", source_clean)
        channel_clean = self.relation_channel.strip() or "unknown"
        object.__setattr__(self, "relation_channel", channel_clean)


@dataclass(frozen=True, slots=True)
class SecFilingMention:
    """Point-in-time SEC 8-K (or related filing) mention with explicit UTC acceptance timestamp."""

    event_id: str
    ticker: str
    available_at_utc: datetime
    text: str
    form_type: str = "8-K"
    items: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("SecFilingMention.event_id must be non-empty")
        object.__setattr__(self, "event_id", self.event_id.strip())
        object.__setattr__(self, "ticker", _normalize_ticker(self.ticker))
        avail = parse_utc_timestamp(self.available_at_utc, field_name="available_at_utc")
        object.__setattr__(self, "available_at_utc", avail)


@dataclass(frozen=True, slots=True)
class ClassifiedNewsCatalyst:
    """Multi-label catalyst and mixed-sentiment classification result for one article."""

    categories: tuple[str, ...]
    positive_categories: tuple[str, ...]
    negative_categories: tuple[str, ...]
    neutral_categories: tuple[str, ...]
    has_positive_signal: bool
    has_negative_signal: bool
    mixed_sentiment: bool
    sentiment_label: SentimentLabel
    is_uncertain: bool
    matched_rules: tuple[str, ...]
    is_retrospective_noise: bool = False
    event_id: str | None = None
    source: str | None = None
    available_at_utc: datetime | None = None
    published_at_utc: datetime | None = None
    first_observed_utc: datetime | None = None
    described_event_date: date | None = None


@dataclass(frozen=True, slots=True)
class BinaryEventRiskAssessment:
    """Causal assessment of binary clinical-biotech / FDA regulatory event exposure."""

    is_binary_clinical_biotech_risk: bool
    risk_reasons: tuple[str, ...]
    matched_event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QaSampleItem:
    """One deterministic QA review item selected strictly via `(event_id, seed)` hashing."""

    event_id: str
    ticker: str
    source: str
    year: int
    available_at_utc: datetime
    headline: str
    summary: str
    categories: tuple[str, ...]
    sentiment_label: SentimentLabel
    mixed_sentiment: bool
    is_uncertain: bool
    selection_hash: str


@dataclass(frozen=True, slots=True)
class QaSampleBuckets:
    """Bounded, reproducible QA review buckets stratified across categories, sources, years, and edge cases."""

    seed: int
    max_per_bucket: int
    total_input_articles: int
    by_category: dict[str, tuple[QaSampleItem, ...]]
    by_source: dict[str, tuple[QaSampleItem, ...]]
    by_year: dict[int, tuple[QaSampleItem, ...]]
    mixed_sentiment: tuple[QaSampleItem, ...]
    uncertain_or_other_material: tuple[QaSampleItem, ...]
    multi_category: tuple[QaSampleItem, ...]


# ---------------------------------------------------------------------------
# Multi-label catalyst pattern rules (compiled once at import time)
# ---------------------------------------------------------------------------

_RETROSPECTIVE_NOISE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:why\s+.{0,60}\bshares\b|biggest\s+(?:stock\s+)?movers|stocks?\s+to\s+watch|"
    r"trending\s+stocks|market\s+roundup|most\s+active\s+stocks|market\s+clubhouse)\b",
    re.IGNORECASE,
)

_GUIDANCE_MODIFIERS: Final[str] = (
    r"(?:its\s+|full[\s-]year\s+|fy\s*\d{2,4}\s+|q[1-4]\s+|annual\s+|quarterly\s+|"
    r"20\d{2}\s+|revenue\s+|eps\s+|earnings\s+|profit\s+|ebitda\s+|sales\s+|margin\s+|"
    r"operating\s+|financial\s+|adjusted\s+){0,5}"
)

_GUIDANCE_RAISE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:raises?|raised|hikes?|hiked|boosts?|boosted|lifts?|lifted|increases?|increased|"
    rf"revises?\s+up(?:ward)?|ups?|upped)\s+{_GUIDANCE_MODIFIERS}(?:guidance|outlook|forecast|projections?)\b"
    rf"|\b(?:guidance|outlook|forecast)\s+(?:raised|lifted|increased|boosted|hiked|revised\s+up(?:ward)?|"
    rf"above\s+(?:consensus|estimates?|street|views?|expectations?))\b"
    rf"|\b(?:sees|guides?|projects?|forecasts?)\s+(?:fy\s*\d{{2,4}}|q[1-4]|full[\s-]year|annual|20\d{{2}})\s+"
    rf".{{0,45}}\babove\s+(?:consensus|estimates?|street|views?|expectations?)\b"
    rf"|\b(?:upbeat|stronger[\s-]than[\s-]expected)\s+(?:guidance|outlook|forecast)\b"
    rf")",
    re.IGNORECASE,
)

_GUIDANCE_CUT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:cuts?|cut|lowers?|lowered|reduces?|reduced|slashes?|slashed|trims?|trimmed|"
    rf"withdraws?|withdrew|pulls?|pulled|suspends?|suspended|revises?\s+down(?:ward)?)\s+"
    rf"{_GUIDANCE_MODIFIERS}(?:guidance|outlook|forecast|projections?)\b"
    rf"|\b(?:guidance|outlook|forecast)\s+(?:cut|lowered|reduced|slashed|trimmed|withdrawn|"
    rf"pulled|suspended|revised\s+down(?:ward)?|below\s+(?:consensus|estimates?|street|views?|expectations?)|"
    rf"disappoints?|misses?)\b"
    rf"|\b(?:sees|guides?|projects?|forecasts?)\s+(?:fy\s*\d{{2,4}}|q[1-4]|full[\s-]year|annual|20\d{{2}})\s+"
    rf".{{0,45}}\bbelow\s+(?:consensus|estimates?|street|views?|expectations?)\b"
    rf"|\b(?:weak|soft|downbeat|lower[\s-]than[\s-]expected)\s+(?:guidance|outlook|forecast)\b"
    rf")",
    re.IGNORECASE,
)

_EARNINGS_MODIFIERS: Final[str] = (
    r"(?:q[1-4]\s+|fy\s*\d{2,4}\s+|quarterly\s+|annual\s+|wall\s+street\s+|analyst\s+|"
    r"consensus\s+|revenue\s+|sales\s+|eps\s+|earnings\s+|profit\s+|ebitda\s+|adjusted\s+){0,5}"
)

_EARNINGS_BEAT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:beats?|beat|tops?|topped|exceeds?|exceeded|surpasses?|surpassed)\s+"
    rf"{_EARNINGS_MODIFIERS}(?:estimates?|expectations?|consensus|forecasts?|views?|eps|earnings|revenue|sales)\b"
    rf"|\b(?:eps|earnings|revenue|sales)\s+(?:beats?|beat|tops?|topped|exceeds?|exceeded)\b"
    rf"|\b(?:reports?|reported|posts?|posted)\s+(?:q[1-4]\s+|fy\s*\d{{2,4}}\s+|quarterly\s+)?(?:eps|earnings|revenue|sales)"
    rf"\s+above\s+(?:estimates?|consensus|expectations?|views?)\b"
    rf"|\b(?:stronger|better)[\s-]than[\s-]expected\s+(?:q[1-4]\s+|quarterly\s+|annual\s+)?"
    rf"(?:earnings|eps|results|revenue|sales|profit)\b"
    rf"|\b(?:earnings|eps|revenue|sales)\s+beat\b"
    rf"|\btop[\s-]and[\s-]bottom[\s-]line\s+beat\b"
    rf")",
    re.IGNORECASE,
)

_EARNINGS_MISS_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:misses?|missed|falls?\s+short\s+of|fell\s+short\s+of|lags?|lagged|trails?|trailed)\s+"
    rf"{_EARNINGS_MODIFIERS}(?:estimates?|expectations?|consensus|forecasts?|views?|eps|earnings|revenue|sales)\b"
    rf"|\b(?:eps|earnings|revenue|sales)\s+(?:misses?|missed|falls?\s+short)\b"
    rf"|\b(?:reports?|reported|posts?|posted)\s+(?:q[1-4]\s+|fy\s*\d{{2,4}}\s+|quarterly\s+)?(?:eps|earnings|revenue|sales)"
    rf"\s+below\s+(?:estimates?|consensus|expectations?|views?)\b"
    rf"|\b(?:weaker|worse|lower)[\s-]than[\s-]expected\s+(?:q[1-4]\s+|quarterly\s+|annual\s+)?"
    rf"(?:earnings|eps|results|revenue|sales|profit)\b"
    rf"|\b(?:earnings|eps|revenue|sales)\s+miss\b"
    rf"|\b(?:widens?\s+(?:quarterly\s+|net\s+)?loss|posts?\s+(?:wider|surprise)\s+loss)\b"
    rf")",
    re.IGNORECASE,
)

_CONTRACT_WIN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:wins?|won|awarded|secures?|secured|signs?|signed|lands?|landed|inks?|inked|"
    r"receives?|received|selected\s+for)\s+"
    r"(?:a\s+|an\s+|new\s+|multi[\s-]year\s+|major\s+|long[\s-]term\s+|follow[\s-]on\s+|"
    r"\$[\d.,]+\s*(?:million|billion|m|b|k)?\s+|government\s+|dod\s+|defense\s+|federal\s+|"
    r"enterprise\s+|commercial\s+|supply\s+|procurement\s+){0,5}"
    r"(?:contracts?|deals?|agreements?|orders?|awards?|partnerships?)\b"
    r"|\b(?:contract|order|deal|award)\s+(?:win|wins|won|awarded|secured|signed|worth\s+\$)\b"
    r")",
    re.IGNORECASE,
)

_CONTRACT_LOSS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:loses?|lost|terminates?|terminated|cancels?|canceled|cancelled|forfeits?|forfeited|"
    r"fails?\s+to\s+renew|non[\s-]renewal\s+of)\s+"
    r"(?!merger\s+agreement\b)"
    r"(?:a\s+|an\s+|its\s+|major\s+|key\s+|multi[\s-]year\s+|supply\s+|government\s+|"
    r"\$[\d.,]+\s*(?:million|billion|m|b|k)?\s+){0,4}"
    r"(?:contracts?|customers?|clients?|deals?|supply\s+agreements?|agreements?|orders?)\b"
    r"|\b(?:contract|order|deal|supply\s+agreement|customer)\s+"
    r"(?:loss|lost|terminated|termination|canceled|cancelled|cancellation|not\s+renewed|non[\s-]renewal|defection)\b"
    r")",
    re.IGNORECASE,
)

_ACQUISITION_MA_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:acquires?|acquired|acquisition\s+of|to\s+acquire|agrees?\s+to\s+(?:buy|acquire)|"
    r"buyout|merger\s+(?:with|agreement)|merges?\s+with|definitive\s+merger|takeover\s+(?:bid|offer)|"
    r"tender\s+offer|strategic\s+alternatives|spin[\s-]off|divests?|divestiture|"
    r"sells?\s+(?:its\s+)?(?:unit|division|subsidiary|business)|going[\s-]private|m&a)\b",
    re.IGNORECASE,
)

_ACQUISITION_MA_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:terminates?\s+merger|calls?\s+off\s+(?:merger|acquisition|deal)|"
    r"blocks?\s+(?:merger|acquisition)|abandons?\s+(?:bid|acquisition|merger)|"
    r"rejects?\s+(?:takeover|buyout)\s+(?:bid|offer))\b",
    re.IGNORECASE,
)

_ANALYST_UPGRADE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:upgrades?|upgraded)\b.{0,55}\b(?:to\s+(?:buy|outperform|overweight|strong\s+buy|accumulate|add)|"
    r"rating|stock|shares)\b"
    r"|\b(?:raises?|raised|lifts?|lifted|hikes?|hiked|boosts?|boosted|increases?|increased)\b.{0,35}\bprice\s+target\b"
    r"|\b(?:initiates?|initiated|resumes?|resumed)\b.{0,45}\b(?:with\s+(?:a\s+)?|at\s+)"
    r"(?:buy|outperform|overweight|strong\s+buy)\b"
    r"|\bprice\s+target\s+(?:raised|lifted|increased|hiked|boosted)\b"
    r"|\b(?:analyst|brokerage|street)\s+upgrade\b"
    r")",
    re.IGNORECASE,
)

_ANALYST_DOWNGRADE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:downgrades?|downgraded)\b.{0,55}\b(?:to\s+(?:sell|underperform|underweight|hold|neutral|"
    r"reduce|market\s+perform|equal[\s-]weight)|rating|stock|shares)\b"
    r"|\b(?:cuts?|cut|lowers?|lowered|reduces?|reduced|trims?|trimmed|slashes?|slashed)\b.{0,35}\bprice\s+target\b"
    r"|\b(?:initiates?|initiated|resumes?|resumed)\b.{0,45}\b(?:with\s+(?:a\s+)?|at\s+)"
    r"(?:sell|underperform|underweight)\b"
    r"|\bprice\s+target\s+(?:cut|lowered|reduced|trimmed|slashed)\b"
    r"|\b(?:analyst|brokerage|street)\s+downgrade\b"
    r")",
    re.IGNORECASE,
)

_PRODUCT_NOUN_PHRASE: Final[str] = (
    r"(?:a\s+|an\s+|its\s+|the\s+|new\s+|next[\s-]generation\s+|flagship\s+|commercial\s+|"
    r"ai\s+|cloud\s+|enterprise\s+|inference\s+|autonomous\s+|electric\s+){0,5}"
    r"(?:product|products|platform|chip|chips|processor|device|devices|service|services|"
    r"software|system|systems|model|models|tool|tools|solution|solutions|lineup|feature|features|"
    r"version|hardware|vehicle|vehicles|drug|therapy|medicine)"
)

_PRODUCT_MILESTONE_POS_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:launches?|launched|unveils?|unveiled|introduces?|introduced|rolls?\s+out)\s+{_PRODUCT_NOUN_PHRASE}\b"
    rf"|\b(?:commercial\s+launch|general\s+availability|product\s+launch|new\s+product|"
    rf"first\s+commercial|milestone\s+achieved|patent\s+granted|ce\s+mark|"
    rf"commercial\s+deployment|production\s+ramp|tape[\s-]out)\b"
    rf")",
    re.IGNORECASE,
)

_PRODUCT_MILESTONE_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:product\s+recall|safety\s+recall|recalls?\s+[\d,]+\s+|halts?\s+production|"
    r"delays?\s+(?:product\s+)?launch|production\s+halt)\b",
    re.IGNORECASE,
)

_PRODUCT_MILESTONE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_PRODUCT_MILESTONE_POS_RE.pattern})|(?:{_PRODUCT_MILESTONE_NEG_RE.pattern})",
    re.IGNORECASE,
)

_LAWSUIT_REGULATORY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:lawsuits?|class[\s-]action|litigation|sued|sues|subpoena|sec\s+(?:investigation|probe|charges?|inquiry)|"
    r"doj\s+(?:investigation|probe|suit|antitrust)|ftc\s+(?:suit|investigation|blocks?|challenges?|probe)|"
    r"antitrust\s+(?:suit|probe|investigation|action|clearance)|"
    r"regulatory\s+(?:probe|investigation|penalty|fine|action|sanction|enforcement|warning\s+letter)|"
    r"consent\s+decree|indictment|whistleblower|patent\s+infringement\s+(?:suit|lawsuit)|"
    r"data\s+breach\s+investigation)\b",
    re.IGNORECASE,
)

_LAWSUIT_REGULATORY_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:lawsuit\s+dismissed|dismisses?\s+lawsuit|antitrust\s+clearance|"
    r"cleared\s+of\s+(?:wrongdoing|antitrust)|wins?\s+patent\s+(?:suit|lawsuit|dispute))\b",
    re.IGNORECASE,
)

_LAWSUIT_REGULATORY_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:class[\s-]action|sued|sues|subpoena|sec\s+(?:investigation|probe|charges?|inquiry)|"
    r"doj\s+(?:investigation|probe|suit)|ftc\s+(?:suit|investigation|blocks?|challenges?|probe)|"
    r"antitrust\s+(?:suit|probe|investigation|action)|"
    r"regulatory\s+(?:probe|investigation|penalty|fine|action|sanction|enforcement|warning\s+letter)|"
    r"consent\s+decree|indictment|whistleblower|patent\s+infringement\s+(?:suit|lawsuit)|"
    r"data\s+breach\s+investigation)\b",
    re.IGNORECASE,
)

_FINANCING_DILUTION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:secondary\s+offering|public\s+offering\s+of\s+(?:common\s+)?(?:stock|shares)|"
    r"follow[\s-]on\s+(?:equity\s+)?offering|at[\s-]the[\s-]market\s+(?:equity\s+)?offering|"
    r"atm\s+(?:equity\s+)?(?:program|offering)|registered\s+direct\s+offering|"
    r"private\s+placement|equity\s+offering|share\s+offering|stock\s+offering|"
    r"convertible\s+(?:senior\s+)?notes?\s+offering|shelf\s+registration|s[\s-]3\s+filing|"
    r"dilutive\s+financing|"
    r"(?:prices?|announces?|launches?|files?\s+for)\s+\$?[\d.,]+\s*(?:million|billion|m|b)?\s*"
    r"(?:secondary|public|follow[\s-]on|equity|common\s+stock|share|convertible\s+notes?)\s+offering)\b",
    re.IGNORECASE,
)

_BUYBACK_CAPITAL_RETURN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:share\s+repurchase|stock\s+repurchase|buyback\s+program|share\s+buyback|stock\s+buyback|"
    r"repurchase\s+authorization|accelerated\s+share\s+repurchase|"
    r"authorizes?\s+\$?[\d.,]+\s*(?:million|billion|m|b)?\s*(?:buyback|share\s+repurchase|stock\s+repurchase)|"
    r"(?:raises?|raised|increases?|increased|boosts?|boosted|hikes?|hiked|initiates?|initiated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend|"
    r"dividend\s+(?:hike|increase|boost|cut|reduction|suspension|eliminated)|"
    r"special\s+dividend|"
    r"(?:cuts?|cut|lowers?|lowered|suspends?|suspended|eliminates?|eliminated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend)\b",
    re.IGNORECASE,
)

_BUYBACK_CAPITAL_RETURN_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:cuts?|cut|lowers?|lowered|suspends?|suspended|eliminates?|eliminated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend|"
    r"dividend\s+(?:cut|reduction|suspension|eliminated))\b",
    re.IGNORECASE,
)

_BUYBACK_CAPITAL_RETURN_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:share\s+repurchase|stock\s+repurchase|buyback\s+program|share\s+buyback|stock\s+buyback|"
    r"repurchase\s+authorization|accelerated\s+share\s+repurchase|"
    r"authorizes?\s+\$?[\d.,]+\s*(?:million|billion|m|b)?\s*(?:buyback|share\s+repurchase|stock\s+repurchase)|"
    r"(?:raises?|raised|increases?|increased|boosts?|boosted|hikes?|hiked|initiates?|initiated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend|"
    r"dividend\s+(?:hike|increase|boost)|special\s+dividend)\b",
    re.IGNORECASE,
)

_MANAGEMENT_INCIDENT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:ceo|cfo|chief\s+executive|chief\s+financial\s+officer)\s+"
    r"(?:resigns?|resigned|steps?\s+down|stepped\s+down|ousted|fired|departs?|departed|departure|terminated)|"
    r"executive\s+(?:departure|resignation|ouster)|"
    r"accounting\s+(?:restatement|irregularities|errors?)|restates?\s+(?:financial|earnings|results)|"
    r"material\s+weakness|internal\s+control\s+weakness|auditor\s+resigns?|"
    r"cyberattack|ransomware\s+attack|plant\s+explosion|facility\s+shutdown|factory\s+fire|"
    r"mass\s+layoffs?|workforce\s+reduction|strikes?\s+halt|going\s+concern\s+(?:warning|doubt)|"
    r"bankruptcy|chapter\s+11)\b",
    re.IGNORECASE,
)

_FDA_CLINICAL_EVENT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:fda|pdufa|advisory\s+committee|adcom|odac|complete\s+response\s+letter|crl|"
    r"clinical\s+trial|phase\s*(?:1|2|3|i|ii|iii|1\/2|2\/3|2a|2b|3a|3b)|phase\s+(?:one|two|three)|"
    r"pivotal\s+(?:trial|study|data|readout)|topline\s+(?:data|results|readout)|primary\s+endpoint|"
    r"s?bla|s?nda|biologics\s+license\s+application|new\s+drug\s+application|"
    r"ind\s+(?:clearance|application|hold)|clinical\s+hold|fast\s+track\s+designation|"
    r"breakthrough\s+therapy|orphan\s+drug\s+designation|priority\s+review|accelerated\s+approval)\b",
    re.IGNORECASE,
)

_FDA_CLINICAL_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:fda\s+approv(?:es|ed|al)|"
    r"grants?\s+(?:fda\s+)?(?:approval|accelerated\s+approval|breakthrough\s+therapy|"
    r"fast\s+track|priority\s+review|orphan\s+drug)|"
    r"(?:meets?|met|achieves?|achieved)\s+primary\s+endpoint|"
    r"positive\s+(?:topline|phase\s*[123i]+|pivotal|clinical)|"
    r"votes?\s+in\s+favor|favorable\s+vote|ind\s+clearance)\b",
    re.IGNORECASE,
)

_FDA_CLINICAL_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:complete\s+response\s+letter|crl|clinical\s+hold|refusal\s+to\s+file|"
    r"fda\s+(?:rejects?|rejected|declines?|declined|warning\s+letter)|"
    r"(?:fails?\s+to\s+meet|missed|misses?)\s+primary\s+endpoint|"
    r"(?:halts?|halted|terminates?|terminated|discontinues?|discontinued)\s+(?:clinical\s+)?trial|"
    r"serious\s+adverse\s+event|safety\s+concern|negative\s+vote|votes?\s+against|"
    r"unfavorable\s+review|deficiencies\s+identified)\b",
    re.IGNORECASE,
)

# Binary clinical-biotech / FDA risk signal detectors (subset focused on binary regulatory/clinical events)
_BINARY_SIGNAL_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "signal:fda_review_or_pdufa",
        re.compile(r"\b(?:fda|pdufa)\b", re.IGNORECASE),
    ),
    (
        "signal:advisory_committee_odac",
        re.compile(r"\b(?:advisory\s+committee|adcom|odac)\b", re.IGNORECASE),
    ),
    (
        "signal:phase2_phase3_clinical_readout",
        re.compile(
            r"\b(?:phase\s*(?:2|3|ii|iii|2\/3|2a|2b|3a|3b)|phase\s+(?:two|three)|"
            r"clinical\s+trial(?:\s+(?:readout|results|data|update))?|"
            r"pivotal\s+(?:trial|study|readout|data)|topline\s+(?:data|results|readout)|primary\s+endpoint)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "signal:bla_nda_filing",
        re.compile(
            r"\b(?:s?bla|s?nda|biologics\s+license\s+application|new\s+drug\s+application)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "signal:complete_response_letter_or_clinical_hold",
        re.compile(r"\b(?:complete\s+response\s+letter|crl|clinical\s+hold|refusal\s+to\s+file)\b", re.IGNORECASE),
    ),
)


def is_article_causally_available(
    article: NewsArticleRecord | SecFilingMention,
    decision_cutoff_utc: datetime,
) -> bool:
    """Return True iff `article.available_at_utc <= decision_cutoff_utc` (strict UTC causal clock).

    Never inspects `described_event_date` or `reporting_period`.
    """
    cutoff = parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
    return article.available_at_utc <= cutoff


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
    """Classify one direct-issuer article into multi-label catalyst categories and mixed sentiment.

    Multiple categories and mixed sentiment may coexist in the same article. When no specific
    catalyst rule matches, the article is retained as `("other_material",)` with
    `is_uncertain=True` rather than dropped.
    """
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
    is_noise = bool(_RETROSPECTIVE_NOISE_RE.search(combined))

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
        if _GUIDANCE_RAISE_RE.search(combined):
            _record("guidance_raise", "positive", "rule:guidance_raise")
        if _GUIDANCE_CUT_RE.search(combined):
            _record("guidance_cut", "negative", "rule:guidance_cut")
        if _EARNINGS_BEAT_RE.search(combined):
            _record("earnings_beat", "positive", "rule:earnings_beat")
        if _EARNINGS_MISS_RE.search(combined):
            _record("earnings_miss", "negative", "rule:earnings_miss")
        if _CONTRACT_WIN_RE.search(combined):
            _record("contract_win", "positive", "rule:contract_win")
        if _CONTRACT_LOSS_RE.search(combined):
            _record("contract_loss", "negative", "rule:contract_loss")
        if _ACQUISITION_MA_RE.search(combined):
            if _ACQUISITION_MA_NEG_RE.search(combined):
                _record("acquisition_ma", "negative", "rule:acquisition_ma_negative")
            else:
                _record("acquisition_ma", "neutral", "rule:acquisition_ma")
        if _ANALYST_UPGRADE_RE.search(combined):
            _record("analyst_upgrade", "positive", "rule:analyst_upgrade")
        if _ANALYST_DOWNGRADE_RE.search(combined):
            _record("analyst_downgrade", "negative", "rule:analyst_downgrade")
        if _PRODUCT_MILESTONE_RE.search(combined):
            has_prod_pos = bool(_PRODUCT_MILESTONE_POS_RE.search(combined))
            has_prod_neg = bool(_PRODUCT_MILESTONE_NEG_RE.search(combined))
            if has_prod_pos and has_prod_neg:
                _record("product_milestone", "mixed", "rule:product_milestone_mixed")
            elif has_prod_neg:
                _record("product_milestone", "negative", "rule:product_milestone_negative")
            else:
                _record("product_milestone", "positive", "rule:product_milestone_positive")
        if _LAWSUIT_REGULATORY_RE.search(combined):
            has_law_pos = bool(_LAWSUIT_REGULATORY_POS_RE.search(combined))
            has_law_neg = bool(_LAWSUIT_REGULATORY_NEG_RE.search(combined))
            if has_law_pos and has_law_neg:
                _record("lawsuit_regulatory", "mixed", "rule:lawsuit_regulatory_mixed")
            elif has_law_pos:
                _record("lawsuit_regulatory", "positive", "rule:lawsuit_regulatory_positive")
            else:
                _record("lawsuit_regulatory", "negative", "rule:lawsuit_regulatory_negative")
        if _FINANCING_DILUTION_RE.search(combined):
            _record("financing_dilution", "negative", "rule:financing_dilution")
        if _BUYBACK_CAPITAL_RETURN_RE.search(combined):
            has_cap_pos = bool(_BUYBACK_CAPITAL_RETURN_POS_RE.search(combined))
            has_cap_neg = bool(_BUYBACK_CAPITAL_RETURN_NEG_RE.search(combined))
            if has_cap_pos and has_cap_neg:
                _record("buyback_capital_return", "mixed", "rule:buyback_capital_return_mixed")
            elif has_cap_neg:
                _record("buyback_capital_return", "negative", "rule:buyback_capital_return_negative")
            else:
                _record("buyback_capital_return", "positive", "rule:buyback_capital_return_positive")
        if _MANAGEMENT_INCIDENT_RE.search(combined):
            _record("management_incident", "negative", "rule:management_incident")
        if _FDA_CLINICAL_EVENT_RE.search(combined):
            has_fda_pos = bool(_FDA_CLINICAL_POS_RE.search(combined))
            has_fda_neg = bool(_FDA_CLINICAL_NEG_RE.search(combined))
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

    # Preserve canonical category ordering defined in NEWS_CATALYST_CATEGORIES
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


def _deduplicate_causal_articles(
    articles: Sequence[NewsArticleRecord],
    *,
    decision_cutoff_utc: datetime | None,
    ticker: str | None = None,
    direct_issuer_only: bool = True,
) -> list[NewsArticleRecord]:
    """Filter strictly by causal clock (`available_at_utc <= cutoff`) and deduplicate by `event_id`.

    When multiple versions of the same `event_id` are causally available on or before the cutoff,
    keeps the latest causally available version (`available_at_utc` maximal, then deterministic
    tie-break on headline/summary).
    """
    cutoff = (
        parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
        if decision_cutoff_utc is not None
        else None
    )
    target_ticker = _normalize_ticker(ticker) if ticker is not None else None

    by_id: dict[str, NewsArticleRecord] = {}
    for article in articles:
        if direct_issuer_only and article.relation_channel != "direct_issuer":
            continue
        if target_ticker is not None and article.ticker != target_ticker:
            continue
        if cutoff is not None and article.available_at_utc > cutoff:
            continue
        existing = by_id.get(article.event_id)
        if existing is None or (
            article.available_at_utc,
            article.headline,
            article.summary,
        ) > (
            existing.available_at_utc,
            existing.headline,
            existing.summary,
        ):
            by_id[article.event_id] = article

    return sorted(by_id.values(), key=lambda a: (a.available_at_utc, a.event_id))


def build_news_catalyst_snapshot_features(
    articles: Sequence[NewsArticleRecord],
    *,
    decision_cutoff_utc: datetime,
    news_queried: bool,
    ticker: str | None = None,
    short_window_days: int = DEFAULT_SHORT_WINDOW_DAYS,
    long_window_days: int = DEFAULT_LONG_WINDOW_DAYS,
) -> dict[str, float | None]:
    """Build per-issuer decision-snapshot catalyst features over trailing 5d and 21d UTC windows.

    Missingness contract:
    - When `news_queried=False`, returns `None` for every feature in `NEWS_CATALYST_FEATURE_NAMES`
      (never coerces unqueried coverage to `0.0`).
    - When `news_queried=True`, returns finite `float` values (`0.0` when zero matching direct-issuer
      articles fall within the causal window).

    Causal window contract:
    - Only articles with `available_at_utc <= decision_cutoff_utc` are eligible.
    - Short window: `[decision_cutoff_utc - timedelta(days=short_window_days), decision_cutoff_utc]`.
    - Long window: `[decision_cutoff_utc - timedelta(days=long_window_days), decision_cutoff_utc]`.
    """
    cutoff = parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
    if short_window_days <= 0 or long_window_days <= 0 or short_window_days > long_window_days:
        raise ValueError(
            f"expected 0 < short_window_days <= long_window_days, got ({short_window_days}, {long_window_days})"
        )

    if not news_queried:
        return {name: None for name in NEWS_CATALYST_FEATURE_NAMES}

    short_start = cutoff - timedelta(days=short_window_days)
    long_start = cutoff - timedelta(days=long_window_days)

    causal_articles = _deduplicate_causal_articles(
        articles,
        decision_cutoff_utc=cutoff,
        ticker=ticker,
        direct_issuer_only=True,
    )

    volume_5d = 0
    volume_21d = 0
    pos_5d = 0
    neg_5d = 0
    pos_21d = 0
    neg_21d = 0
    any_article_mixed_5d = False
    any_article_mixed_21d = False
    multi_cat_5d = 0
    other_material_21d = 0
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

    # Snapshot-level mixed sentiment is True when any single article has mixed sentiment OR
    # when positive and negative catalyst articles coexist within the snapshot window.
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


def _match_binary_fda_signals(text: str) -> list[str]:
    """Return ordered binary clinical/FDA risk signal tags matched in `text`."""
    if not text.strip():
        return []
    hits: list[str] = []
    for tag, pattern in _BINARY_SIGNAL_PATTERNS:
        if pattern.search(text):
            hits.append(tag)
    return hits


def assess_binary_event_risk(
    *,
    sic_code: int | str | None,
    decision_cutoff_utc: datetime,
    articles: Sequence[NewsArticleRecord] = (),
    sec_8k_mentions: Sequence[NewsArticleRecord | SecFilingMention] = (),
    lookback_days: int = DEFAULT_BINARY_RISK_LOOKBACK_DAYS,
    ticker: str | None = None,
) -> BinaryEventRiskAssessment:
    """Flag issuers exposed to binary clinical-biotech / FDA regulatory outcomes strictly pre-cutoff.

    An issuer is flagged `is_binary_clinical_biotech_risk=True` iff:
      1. Its SEC SIC code is pharma/biotech (`2834` or `2836`), AND
      2. At least one causally available (`cutoff - lookback_days <= available_at_utc <= cutoff`)
         direct-issuer news article or SEC 8-K mention references an FDA review / PDUFA /
         advisory committee (ODAC) / Phase 2 or Phase 3 clinical trial readout / BLA or NDA /
         Complete Response Letter or clinical hold event.
    """
    cutoff = parse_utc_timestamp(decision_cutoff_utc, field_name="decision_cutoff_utc")
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}")

    parsed_sic = _normalize_sic_code(sic_code)
    if parsed_sic not in BINARY_BIOTECH_PHARMA_SICS:
        return BinaryEventRiskAssessment(
            is_binary_clinical_biotech_risk=False,
            risk_reasons=(),
            matched_event_ids=(),
        )

    window_start = cutoff - timedelta(days=lookback_days)
    target_ticker = _normalize_ticker(ticker) if ticker is not None else None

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

    for article in _deduplicate_causal_articles(
        articles,
        decision_cutoff_utc=cutoff,
        ticker=target_ticker,
        direct_issuer_only=True,
    ):
        if article.available_at_utc < window_start:
            continue
        combined = f"{article.headline}\n{article.summary}".strip()
        signals = _match_binary_fda_signals(combined)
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
        signals = _match_binary_fda_signals(text)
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


def _deterministic_qa_hash(event_id: str, seed: int) -> str:
    """Compute SHA-256 selection key strictly from `(event_id, seed)` — never price outcomes."""
    payload = f"{seed}:{event_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_qa_sample_buckets(
    articles: Sequence[NewsArticleRecord],
    *,
    max_per_bucket: int = DEFAULT_QA_MAX_PER_BUCKET,
    seed: int = DEFAULT_QA_SEED,
    decision_cutoff_utc: datetime | None = None,
) -> QaSampleBuckets:
    """Build deterministic, bounded QA review buckets stratified across dimensions.

    Selection order inside every bucket is determined strictly by `SHA-256(f"{seed}:{event_id}")`
    (with `event_id` tie-breaker). The bucketer never inspects `article.metadata`, prices, or
    future returns, and is completely invariant to input ordering and outcome annotations.
    """
    if max_per_bucket < 1:
        raise ValueError(f"max_per_bucket must be >= 1, got {max_per_bucket}")

    eligible = _deduplicate_causal_articles(
        articles,
        decision_cutoff_utc=decision_cutoff_utc,
        ticker=None,
        direct_issuer_only=True,
    )

    items: list[QaSampleItem] = []
    for article in eligible:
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
        items.append(
            QaSampleItem(
                event_id=article.event_id,
                ticker=article.ticker,
                source=article.source,
                year=article.available_at_utc.year,
                available_at_utc=article.available_at_utc,
                headline=article.headline,
                summary=article.summary,
                categories=classified.categories,
                sentiment_label=classified.sentiment_label,
                mixed_sentiment=classified.mixed_sentiment,
                is_uncertain=classified.is_uncertain,
                selection_hash=_deterministic_qa_hash(article.event_id, seed),
            )
        )

    def _bound(bucket_items: Sequence[QaSampleItem]) -> tuple[QaSampleItem, ...]:
        ordered = sorted(bucket_items, key=lambda item: (item.selection_hash, item.event_id))
        return tuple(ordered[:max_per_bucket])

    by_category_raw: dict[str, list[QaSampleItem]] = {cat: [] for cat in NEWS_CATALYST_CATEGORIES}
    by_source_raw: dict[str, list[QaSampleItem]] = {}
    by_year_raw: dict[int, list[QaSampleItem]] = {}
    mixed_raw: list[QaSampleItem] = []
    uncertain_raw: list[QaSampleItem] = []
    multi_cat_raw: list[QaSampleItem] = []

    for item in items:
        for cat in item.categories:
            by_category_raw[cat].append(item)
        by_source_raw.setdefault(item.source, []).append(item)
        by_year_raw.setdefault(item.year, []).append(item)
        if item.mixed_sentiment:
            mixed_raw.append(item)
        if item.is_uncertain or "other_material" in item.categories:
            uncertain_raw.append(item)
        if len(item.categories) >= 2:
            multi_cat_raw.append(item)

    by_category = {cat: _bound(by_category_raw[cat]) for cat in NEWS_CATALYST_CATEGORIES}
    by_source = {src: _bound(by_source_raw[src]) for src in sorted(by_source_raw)}
    by_year = {yr: _bound(by_year_raw[yr]) for yr in sorted(by_year_raw)}

    return QaSampleBuckets(
        seed=seed,
        max_per_bucket=max_per_bucket,
        total_input_articles=len(eligible),
        by_category=by_category,
        by_source=by_source,
        by_year=by_year,
        mixed_sentiment=_bound(mixed_raw),
        uncertain_or_other_material=_bound(uncertain_raw),
        multi_category=_bound(multi_cat_raw),
    )
