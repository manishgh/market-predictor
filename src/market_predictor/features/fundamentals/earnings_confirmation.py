"""Positive precursor confirmation boost and post-earnings drift / pullback confirmation signals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from market_predictor.features.fundamentals.quality_scorer import (
    FundamentalSignal,
    finite_or_none,
)

DEFAULT_POSITIVE_PRECURSOR_BOOST: Final[float] = 0.05
DEFAULT_POST_EARNINGS_MIN_GAP: Final[float] = 0.02
DEFAULT_POST_EARNINGS_MIN_MOMENTUM: Final[float] = 0.65
DEFAULT_POST_EARNINGS_MIN_GROWTH: Final[float] = 0.50
DEFAULT_PULLBACK_REBOUND_THRESHOLD: Final[float] = -0.10
DEFAULT_PULLBACK_MIN_QUALITY: Final[float] = 0.70
DEFAULT_DAY1_MIN_CLOSE_LOCATION: Final[float] = 0.60

PRECURSOR_HIGH_CONVICTION_CATEGORIES: Final[frozenset[str]] = frozenset(
    {
        "analyst_upgrade",
        "contract_win",
        "guidance_raise",
    }
)
PRECURSOR_SUPPORTING_CATEGORIES: Final[frozenset[str]] = frozenset(
    {
        "product_milestone",
        "buyback_capital_return",
        "earnings_beat",
    }
)

EarningsMomentumAction = Literal[
    "BUY_POST_EARNINGS_DRIFT",
    "BUY_PULLBACK_EARNINGS_CONFIRMATION",
    "WATCH",
    "VETO_NEGATIVE_CATALYST",
    "AVOID_OVERNIGHT_BINARY",
    "UNAVAILABLE",
]


@dataclass(frozen=True, slots=True)
class PositivePrecursorSignal:
    """Confirmation booster from causal positive upgrades, contracts, and guidance raises."""

    precursor_event_score: float | None
    rank_boost: float
    matched_categories: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "precursor_event_score": self.precursor_event_score,
            "rank_boost": self.rank_boost,
            "matched_categories": list(self.matched_categories),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class EarningsMomentumDecision:
    """Structured decision for post-earnings drift, pullback confirmation, and overnight avoidance."""

    action: EarningsMomentumAction
    signed_gap: float | None
    momentum_rank_pct: float | None
    fundamental_growth_rank: float | None
    fundamental_quality_rank: float | None
    hygiene_ok: bool | None
    precursor_boost: float
    day1_gap_held: bool | None
    day1_close_location: float | None
    guidance_cut: bool
    guidance_raise: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "signed_gap": self.signed_gap,
            "momentum_rank_pct": self.momentum_rank_pct,
            "fundamental_growth_rank": self.fundamental_growth_rank,
            "fundamental_quality_rank": self.fundamental_quality_rank,
            "hygiene_ok": self.hygiene_ok,
            "precursor_boost": self.precursor_boost,
            "day1_gap_held": self.day1_gap_held,
            "day1_close_location": self.day1_close_location,
            "guidance_cut": self.guidance_cut,
            "guidance_raise": self.guidance_raise,
            "reason": self.reason,
        }


def evaluate_positive_precursor_boost(
    *,
    category_counts_21d: Mapping[str, int | float] | None,
    news_queried: bool = True,
    max_boost: float = DEFAULT_POSITIVE_PRECURSOR_BOOST,
    saturation_score: float = 2.0,
) -> PositivePrecursorSignal:
    """Compute a bounded confirmation boost from positive upgrades, contracts, and guidance raises."""
    if max_boost < 0.0 or not math.isfinite(max_boost):
        raise ValueError("max_boost must be finite and >= 0.0")
    if saturation_score <= 0.0 or not math.isfinite(saturation_score):
        raise ValueError("saturation_score must be finite and > 0.0")
    if not news_queried or category_counts_21d is None:
        return PositivePrecursorSignal(
            precursor_event_score=None,
            rank_boost=0.0,
            matched_categories=(),
            reason="News feed not queried; positive precursor boost unavailable (0.0 applied).",
        )

    score = 0.0
    matched: list[str] = []
    for cat in sorted(PRECURSOR_HIGH_CONVICTION_CATEGORIES):
        cnt = float(category_counts_21d.get(cat, 0.0) or 0.0)
        if cnt > 0.0:
            score += 1.5 * cnt
            matched.append(cat)
    for cat in sorted(PRECURSOR_SUPPORTING_CATEGORIES):
        cnt = float(category_counts_21d.get(cat, 0.0) or 0.0)
        if cnt > 0.0:
            score += 1.0 * cnt
            matched.append(cat)

    if score <= 0.0:
        return PositivePrecursorSignal(
            precursor_event_score=0.0,
            rank_boost=0.0,
            matched_categories=(),
            reason="No positive upgrade, contract, or guidance-raise precursor in trailing 21 sessions.",
        )

    boost = float(max_boost) * min(1.0, score / float(saturation_score))
    return PositivePrecursorSignal(
        precursor_event_score=round(score, 4),
        rank_boost=round(boost, 6),
        matched_categories=tuple(matched),
        reason=(
            f"Positive 21d precursor confirmation ({', '.join(matched)}) adds "
            f"+{boost:.3f} conviction boost on top of momentum rank."
        ),
    )


def evaluate_earnings_momentum_signal(
    *,
    phase: Literal["post_earnings", "pre_earnings_overnight"],
    signed_gap: float | None = None,
    momentum_rank_pct: float | None = None,
    fundamental_signal: FundamentalSignal | None = None,
    negative_catalyst_veto: bool = False,
    precursor_boost: float = 0.0,
    guidance_cut: bool = False,
    guidance_raise: bool = False,
    earnings_beat: bool | None = None,
    day1_gap_held: bool | None = None,
    day1_close_location: float | None = None,
    pullback_from_3m_high: float | None = None,
    min_gap: float = DEFAULT_POST_EARNINGS_MIN_GAP,
    min_momentum_rank: float = DEFAULT_POST_EARNINGS_MIN_MOMENTUM,
    min_growth_rank: float = DEFAULT_POST_EARNINGS_MIN_GROWTH,
    pullback_threshold: float = DEFAULT_PULLBACK_REBOUND_THRESHOLD,
    min_pullback_quality_rank: float = DEFAULT_PULLBACK_MIN_QUALITY,
    min_day1_close_location: float = DEFAULT_DAY1_MIN_CLOSE_LOCATION,
) -> EarningsMomentumDecision:
    """Evaluate post-earnings drift, pullback Day-1 confirmation, and guidance safety."""
    clean_gap = finite_or_none(signed_gap)
    clean_mom = finite_or_none(momentum_rank_pct)
    clean_close_loc = finite_or_none(day1_close_location)
    clean_pullback = finite_or_none(pullback_from_3m_high)
    g_rank = None if fundamental_signal is None else fundamental_signal.fundamental_growth_rank
    q_rank = None if fundamental_signal is None else fundamental_signal.fundamental_quality_rank
    hygiene = None if fundamental_signal is None else fundamental_signal.hygiene_ok

    def _decision(action: EarningsMomentumAction, reason: str) -> EarningsMomentumDecision:
        return EarningsMomentumDecision(
            action=action,
            signed_gap=clean_gap,
            momentum_rank_pct=clean_mom,
            fundamental_growth_rank=g_rank,
            fundamental_quality_rank=q_rank,
            hygiene_ok=hygiene,
            precursor_boost=float(precursor_boost),
            day1_gap_held=day1_gap_held,
            day1_close_location=clean_close_loc,
            guidance_cut=bool(guidance_cut),
            guidance_raise=bool(guidance_raise),
            reason=reason,
        )

    if phase == "pre_earnings_overnight":
        return _decision(
            "AVOID_OVERNIGHT_BINARY",
            (
                "Holding through an unannounced overnight earnings print is blocked: "
                "2024-2026 held-out S&P 500 testing showed -0.46% vs SPY (44.1% win rate)."
            ),
        )

    if negative_catalyst_veto or guidance_cut:
        why = (
            "Blocked by earnings guidance cut in real-time headline/filing."
            if guidance_cut
            else "Blocked by active negative news, SEC dilution, or accounting distress veto."
        )
        return _decision("VETO_NEGATIVE_CATALYST", why)

    if clean_gap is None or clean_mom is None:
        return _decision("UNAVAILABLE", "Post-earnings gap or prior momentum rank unavailable; abstaining.")

    if hygiene is False:
        return _decision(
            "WATCH",
            "Post-earnings buy skipped: failed fundamental operating-profit or dilution hygiene.",
        )

    if earnings_beat is False:
        return _decision(
            "WATCH",
            "Post-earnings buy skipped: headline/filing indicated an earnings miss rather than a beat.",
        )

    if (
        clean_gap >= min_gap
        and clean_mom >= min_momentum_rank
        and (g_rank is not None and g_rank >= min_growth_rank)
    ):
        if day1_gap_held is False:
            return _decision(
                "WATCH",
                "Uptrend earnings gap faded intraday (day1_gap_held=False); waiting rather than chasing fade.",
            )
        extra = " with guidance raise" if guidance_raise else ""
        return _decision(
            "BUY_POST_EARNINGS_DRIFT",
            (
                f"Post-earnings drift qualified{extra}: gap {clean_gap:+.1%} >= {min_gap:+.1%}, "
                f"momentum {clean_mom:.0%} >= {min_momentum_rank:.0%}, "
                f"fundamental growth {g_rank:.0%} >= {min_growth_rank:.0%}."
            ),
        )

    is_pulled_back = clean_pullback is not None and clean_pullback <= pullback_threshold
    day1_confirmed = (
        day1_gap_held is True
        and clean_close_loc is not None
        and clean_close_loc >= min_day1_close_location
    )
    if (
        is_pulled_back
        and clean_gap >= min_gap
        and (q_rank is not None and q_rank >= min_pullback_quality_rank)
        and day1_confirmed
    ):
        assert clean_pullback is not None and clean_close_loc is not None
        return _decision(
            "BUY_PULLBACK_EARNINGS_CONFIRMATION",
            (
                f"Pulled-back quality rebound confirmed intraday: 3m pullback {clean_pullback:.1%}, "
                f"quality {q_rank:.0%} >= {min_pullback_quality_rank:.0%}, gap {clean_gap:+.1%}, "
                f"Day-1 gap held with close location {clean_close_loc:.0%} >= {min_day1_close_location:.0%}."
            ),
        )

    return _decision(
        "WATCH",
        (
            f"Does not meet post-earnings drift or Day-1 pullback confirmation thresholds "
            f"(gap={clean_gap:+.1%}, mom={clean_mom:.0%}, growth={g_rank if g_rank is not None else 'n/a'}, "
            f"day1_held={day1_gap_held})."
        ),
    )


def summarize_precursor_categories(categories_seen: Sequence[str]) -> dict[str, int]:
    """Count positive precursor categories from classified news labels."""
    counts: dict[str, int] = {}
    allowed = PRECURSOR_HIGH_CONVICTION_CATEGORIES | PRECURSOR_SUPPORTING_CATEGORIES
    for cat in categories_seen:
        if cat in allowed:
            counts[cat] = counts.get(cat, 0) + 1
    return counts


__all__ = [
    "DEFAULT_DAY1_MIN_CLOSE_LOCATION",
    "DEFAULT_POSITIVE_PRECURSOR_BOOST",
    "DEFAULT_POST_EARNINGS_MIN_GAP",
    "DEFAULT_POST_EARNINGS_MIN_GROWTH",
    "DEFAULT_POST_EARNINGS_MIN_MOMENTUM",
    "DEFAULT_PULLBACK_MIN_QUALITY",
    "DEFAULT_PULLBACK_REBOUND_THRESHOLD",
    "EarningsMomentumAction",
    "EarningsMomentumDecision",
    "PRECURSOR_HIGH_CONVICTION_CATEGORIES",
    "PRECURSOR_SUPPORTING_CATEGORIES",
    "PositivePrecursorSignal",
    "evaluate_earnings_momentum_signal",
    "evaluate_positive_precursor_boost",
    "summarize_precursor_categories",
]
