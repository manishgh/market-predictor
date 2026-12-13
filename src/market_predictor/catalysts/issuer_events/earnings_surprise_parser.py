"""Strictly causal structured EPS/Revenue surprise and guidance parser for issuer news."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord

BIG_DOUBLE_BEAT_MIN_EPS_SURPRISE_PCT = 8.0
BIG_DOUBLE_BEAT_MIN_REV_SURPRISE_PCT = 1.5

_EPS_RE = re.compile(
    r"\b(?:Adj\.?\s+|Adjusted\s+|Non-GAAP\s+|Diluted\s+)?EPS\s+(?:of\s+)?"
    r"\$?(?P<actual>\(?-?[\d,]+(?:\.\d+)?\)?)\s+"
    r"(?P<verb>Beat(?:s)?|Miss(?:es)?|Meet(?:s)?|In[ -]?Line(?:\s+With)?|Top(?:s)?)\s+"
    r"\$?(?P<estimate>\(?-?[\d,]+(?:\.\d+)?\)?)\s+Estimate\b",
    re.IGNORECASE,
)
_REV_RE = re.compile(
    r"\b(?:Sales|Revenue)\s+(?:of\s+)?"
    r"\$?(?P<actual>\(?-?[\d,]+(?:\.\d+)?\)?)(?P<ascale>[KMB])?\s+"
    r"(?P<verb>Beat(?:s)?|Miss(?:es)?|Meet(?:s)?|In[ -]?Line(?:\s+With)?|Top(?:s)?)\s+"
    r"\$?(?P<estimate>\(?-?[\d,]+(?:\.\d+)?\)?)(?P<escale>[KMB])?\s+Estimate\b",
    re.IGNORECASE,
)
_GUIDANCE_RAISE_RE = re.compile(
    r"\b(raises?\s+(?:full[- ]year\s+|fy\d*\s+|q\d\s+)?(?:guidance|outlook|forecast|view|sales|eps|revenue)|"
    r"lifts?\s+(?:guidance|outlook)|boosts?\s+(?:guidance|outlook)|"
    r"guides?\s+(?:q\d\s+|fy\d*\s+)?above|sees?\s+(?:q\d|fy\d*)\s+.*?\s+above|upbeat\s+(?:guidance|outlook))\b",
    re.IGNORECASE,
)
_GUIDANCE_CUT_RE = re.compile(
    r"\b(cuts?\s+(?:full[- ]year\s+|fy\d*\s+|q\d\s+)?(?:guidance|outlook|forecast|view)|"
    r"lowers?\s+(?:guidance|outlook|forecast)|weak(?:er)?\s+(?:guidance|outlook)|"
    r"guides?\s+(?:q\d\s+|fy\d*\s+)?below|trims?\s+(?:guidance|outlook)|downbeat\s+(?:guidance|outlook))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class StructuredEarningsSurprise:
    """Point-in-time structured EPS/Revenue beat & guidance summary from pre-cutoff headlines."""

    eps_surprise_pct: float | None = None
    revenue_surprise_pct: float | None = None
    eps_beat: bool = False
    revenue_beat: bool = False
    eps_miss: bool = False
    revenue_miss: bool = False
    guidance_raise: bool = False
    guidance_cut: bool = False

    @property
    def double_beat(self) -> bool:
        return bool(self.eps_beat and self.revenue_beat and not self.eps_miss and not self.revenue_miss and not self.guidance_cut)

    @property
    def big_double_beat(self) -> bool:
        return bool(
            self.double_beat
            and self.eps_surprise_pct is not None
            and self.eps_surprise_pct >= BIG_DOUBLE_BEAT_MIN_EPS_SURPRISE_PCT
            and self.revenue_surprise_pct is not None
            and self.revenue_surprise_pct >= BIG_DOUBLE_BEAT_MIN_REV_SURPRISE_PCT
        )


def _parse_accounting_float(raw: str) -> float | None:
    text = raw.strip()
    is_neg = text.startswith("(") and text.endswith(")")
    cleaned = text.strip("()").replace(",", "")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return -abs(val) if is_neg else val


def _scale_revenue_millions(val: float, scale: str | None) -> float:
    code = (scale or "").upper()
    if code == "B":
        return val * 1_000.0
    if code == "K":
        return val / 1_000.0
    return val


def _compute_surprise_pct(actual: float, estimate: float) -> float | None:
    if not (math.isfinite(actual) and math.isfinite(estimate)) or abs(estimate) < 1e-6:
        return None
    pct = (actual - estimate) / abs(estimate) * 100.0
    return pct if math.isfinite(pct) else None


def extract_structured_earnings_surprise(
    articles: Sequence[NewsArticleRecord],
    *,
    decision_cutoff_utc: datetime,
    lookback_days: int = 3,
) -> StructuredEarningsSurprise:
    """Extract structured EPS/Revenue surprises strictly from ``available_at_utc <= decision_cutoff_utc``."""
    window_start = decision_cutoff_utc - timedelta(days=max(1, lookback_days))
    eps_surp: float | None = None
    rev_surp: float | None = None
    eps_beat = False
    rev_beat = False
    eps_miss = False
    rev_miss = False
    guidance_raise = False
    guidance_cut = False

    for art in articles:
        if art.available_at_utc > decision_cutoff_utc or art.available_at_utc < window_start:
            continue
        text = f"{art.headline or ''} {art.summary or ''}".strip()
        if not text:
            continue

        m_eps = _EPS_RE.search(text)
        if m_eps:
            act = _parse_accounting_float(m_eps.group("actual"))
            est = _parse_accounting_float(m_eps.group("estimate"))
            verb = m_eps.group("verb").lower()
            if act is not None and est is not None:
                sp = _compute_surprise_pct(act, est)
                if sp is not None and abs(sp) <= 500.0:
                    eps_surp = sp if eps_surp is None else max(eps_surp, sp)
                if "beat" in verb or "top" in verb or (sp is not None and sp > 0.5):
                    eps_beat = True
                elif "miss" in verb or (sp is not None and sp < -0.5):
                    eps_miss = True

        m_rev = _REV_RE.search(text)
        if m_rev:
            act = _parse_accounting_float(m_rev.group("actual"))
            est = _parse_accounting_float(m_rev.group("estimate"))
            verb = m_rev.group("verb").lower()
            if act is not None and est is not None:
                sp = _compute_surprise_pct(
                    _scale_revenue_millions(act, m_rev.group("ascale")),
                    _scale_revenue_millions(est, m_rev.group("escale")),
                )
                if sp is not None and abs(sp) <= 200.0:
                    rev_surp = sp if rev_surp is None else max(rev_surp, sp)
                if "beat" in verb or "top" in verb or (sp is not None and sp > 0.2):
                    rev_beat = True
                elif "miss" in verb or (sp is not None and sp < -0.2):
                    rev_miss = True

        if _GUIDANCE_RAISE_RE.search(text):
            guidance_raise = True
        if _GUIDANCE_CUT_RE.search(text):
            guidance_cut = True

    return StructuredEarningsSurprise(
        eps_surprise_pct=eps_surp,
        revenue_surprise_pct=rev_surp,
        eps_beat=eps_beat,
        revenue_beat=rev_beat,
        eps_miss=eps_miss,
        revenue_miss=rev_miss,
        guidance_raise=guidance_raise,
        guidance_cut=guidance_cut,
    )


__all__ = [
    "BIG_DOUBLE_BEAT_MIN_EPS_SURPRISE_PCT",
    "BIG_DOUBLE_BEAT_MIN_REV_SURPRISE_PCT",
    "StructuredEarningsSurprise",
    "extract_structured_earnings_surprise",
]
