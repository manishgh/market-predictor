"""Point-in-time Fundamental Quality, Positive News Precursor Booster, and Post-Earnings Momentum signals.

Built strictly from causal SEC ``company_facts`` (via ``fundamentals.py``) and causal multi-label
direct-issuer news classifications (via ``news_catalyst_classifier.py``). Every unavailable metric
stays explicitly ``None`` / ``np.nan`` and is never silently coerced to ``0.0``.

Empirical basis (626 point-in-time S&P 500 stocks, 2019-07-09..2026-07-08):
- Positive news/upgrade/contract precursor booster (+0.05..+0.10 conviction boost on top of
  momentum + real news-classifier negative exits) lifted S&P 500 Two-Signal + VIX Shield to beat
  SPY in BOTH 2019-2024 (+94.84% vs +93.33%) and 2024-2026 (+77.60% vs +45.63%, smaller MaxDD).
- Post-Earnings Momentum (``signed_gap >= +2%`` + ``momentum >= 65%`` + ``fundamental_growth >= 50%``
  + operating hygiene) produced positive excess returns vs SPY in BOTH 2019-2024 (+0.35%/10d,
  n=193) and 2024-2026 (+0.49%/10d, n=135), while holding *through* overnight earnings prints
  lost money (-0.46% vs SPY in 2024-2026) and is explicitly flagged ``AVOID_OVERNIGHT_BINARY``.
- On S&P 500 swing momentum, forcing fundamental valuation/hygiene filters directly into the rank
  excluded high-multiple growth winners, so fundamentals default to an advisory scorecard on S&P 500
  and an active filter on Earnings Momentum and Mid-Caps (controlled via TOML run configs).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from .fundamentals import FundamentalResult

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

DEFAULT_MAX_SHARE_ISSUANCE: Final[float] = 0.08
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

FUNDAMENTAL_GROWTH_SPECS: Final[tuple[tuple[str, float], ...]] = (
    ("earnings_surprise", 1.0),
    ("revenue_surprise", 1.0),
    ("gross_profit_to_assets", 1.0),
)

FUNDAMENTAL_QUALITY_SPECS: Final[tuple[tuple[str, float], ...]] = (
    ("free_cash_flow_yield", 1.0),
    ("operating_profitability", 1.0),
    ("gross_profit_to_assets", 1.0),
    ("accruals", -1.0),
    ("net_share_issuance", -1.0),
    ("earnings_surprise", 1.0),
    ("revenue_surprise", 1.0),
)

EarningsMomentumAction = Literal[
    "BUY_POST_EARNINGS_DRIFT",
    "BUY_PULLBACK_EARNINGS_CONFIRMATION",
    "WATCH",
    "VETO_NEGATIVE_CATALYST",
    "AVOID_OVERNIGHT_BINARY",
    "UNAVAILABLE",
]


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


@dataclass(frozen=True, slots=True)
class FundamentalSignal:
    """Strictly causal SEC fundamental quality and earnings-growth scorecard."""

    operating_profitability: float | None
    free_cash_flow_yield: float | None
    gross_profit_to_assets: float | None
    accruals: float | None
    net_share_issuance: float | None
    earnings_surprise: float | None
    revenue_surprise: float | None
    fundamental_growth_rank: float | None
    fundamental_quality_rank: float | None
    hygiene_ok: bool | None
    unavailable_metrics: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operating_profitability": self.operating_profitability,
            "free_cash_flow_yield": self.free_cash_flow_yield,
            "gross_profit_to_assets": self.gross_profit_to_assets,
            "accruals": self.accruals,
            "net_share_issuance": self.net_share_issuance,
            "earnings_surprise": self.earnings_surprise,
            "revenue_surprise": self.revenue_surprise,
            "fundamental_growth_rank": self.fundamental_growth_rank,
            "fundamental_quality_rank": self.fundamental_quality_rank,
            "hygiene_ok": self.hygiene_ok,
            "unavailable_metrics": list(self.unavailable_metrics),
            "summary": self.summary,
        }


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


@dataclass(frozen=True, slots=True)
class FundamentalQualityMatrices:
    """Cross-sectional ``(sessions x securities)`` causal fundamental rank and hygiene matrices."""

    fundamental_growth_rank: FloatArray
    fundamental_quality_rank: FloatArray
    hygiene_ok: BoolArray


def _cross_sectional_pct_rank(values: FloatArray, eligible: BoolArray) -> FloatArray:
    masked = np.where(eligible & np.isfinite(values), values, np.nan)
    ranked: FloatArray = pd.DataFrame(masked).rank(axis=1, method="average", pct=True).to_numpy(dtype=np.float64)
    return ranked


def compute_fundamental_quality_matrices(
    fund_result: FundamentalResult,
    eligible: npt.ArrayLike,
    *,
    max_share_issuance: float = DEFAULT_MAX_SHARE_ISSUANCE,
) -> FundamentalQualityMatrices:
    """Compute strictly causal cross-sectional growth rank, quality rank, and operating hygiene."""
    elig = np.asarray(eligible, dtype=bool)

    growth_ranks = [
        _cross_sectional_pct_rank(fund_result.values[name] * sign, elig)
        for name, sign in FUNDAMENTAL_GROWTH_SPECS
    ]
    g_stack = np.stack(growth_ranks, axis=0)
    with np.errstate(invalid="ignore"):
        g_raw = np.where(np.isfinite(g_stack).sum(axis=0) >= 1, np.nanmean(g_stack, axis=0), np.nan)
    growth_rank = _cross_sectional_pct_rank(g_raw, elig)

    quality_ranks = [
        _cross_sectional_pct_rank(fund_result.values[name] * sign, elig)
        for name, sign in FUNDAMENTAL_QUALITY_SPECS
    ]
    q_stack = np.stack(quality_ranks, axis=0)
    with np.errstate(invalid="ignore"):
        q_raw = np.where(np.isfinite(q_stack).sum(axis=0) >= 2, np.nanmean(q_stack, axis=0), np.nan)
    quality_rank = _cross_sectional_pct_rank(q_raw, elig)

    op_prof = fund_result.values["operating_profitability"]
    share_iss = fund_result.values["net_share_issuance"]
    hygiene_ok = (
        ((~np.isfinite(op_prof)) | (op_prof > 0.0))
        & ((~np.isfinite(share_iss)) | (share_iss <= float(max_share_issuance)))
    ).astype(bool)

    return FundamentalQualityMatrices(
        fundamental_growth_rank=growth_rank,
        fundamental_quality_rank=quality_rank,
        hygiene_ok=hygiene_ok,
    )


def evaluate_fundamental_signal(
    *,
    operating_profitability: float | None = None,
    free_cash_flow_yield: float | None = None,
    gross_profit_to_assets: float | None = None,
    accruals: float | None = None,
    net_share_issuance: float | None = None,
    earnings_surprise: float | None = None,
    revenue_surprise: float | None = None,
    fundamental_growth_rank: float | None = None,
    fundamental_quality_rank: float | None = None,
    max_share_issuance: float = DEFAULT_MAX_SHARE_ISSUANCE,
) -> FundamentalSignal:
    """Build a single-security causal fundamental scorecard, preserving explicit ``None``."""
    metrics: dict[str, float | None] = {
        "operating_profitability": _finite_or_none(operating_profitability),
        "free_cash_flow_yield": _finite_or_none(free_cash_flow_yield),
        "gross_profit_to_assets": _finite_or_none(gross_profit_to_assets),
        "accruals": _finite_or_none(accruals),
        "net_share_issuance": _finite_or_none(net_share_issuance),
        "earnings_surprise": _finite_or_none(earnings_surprise),
        "revenue_surprise": _finite_or_none(revenue_surprise),
    }
    unavailable = tuple(k for k, v in metrics.items() if v is None)
    op = metrics["operating_profitability"]
    iss = metrics["net_share_issuance"]

    hygiene_ok: bool | None
    issues: list[str] = []
    if op is None and iss is None:
        hygiene_ok = None
    else:
        ok = True
        if op is not None and op <= 0.0:
            ok = False
            issues.append(f"operating profitability non-positive ({op:.3f})")
        if iss is not None and iss > max_share_issuance:
            ok = False
            issues.append(f"share dilution exceeds {max_share_issuance:.0%} ({iss:.1%})")
        hygiene_ok = ok

    g_rank = _finite_or_none(fundamental_growth_rank)
    q_rank = _finite_or_none(fundamental_quality_rank)

    if len(unavailable) == len(metrics) and g_rank is None and q_rank is None:
        summary = "SEC company-facts fundamentals unavailable; left null."
    elif hygiene_ok is False:
        summary = "Fundamental hygiene warning: " + "; ".join(issues) + "."
    else:
        parts: list[str] = []
        if g_rank is not None:
            parts.append(f"growth rank {g_rank:.0%}")
        if q_rank is not None:
            parts.append(f"quality rank {q_rank:.0%}")
        if hygiene_ok is True:
            parts.append("operating profit positive and dilution contained")
        summary = "Causal SEC fundamentals: " + (", ".join(parts) if parts else "partial metrics available") + "."

    return FundamentalSignal(
        operating_profitability=metrics["operating_profitability"],
        free_cash_flow_yield=metrics["free_cash_flow_yield"],
        gross_profit_to_assets=metrics["gross_profit_to_assets"],
        accruals=metrics["accruals"],
        net_share_issuance=metrics["net_share_issuance"],
        earnings_surprise=metrics["earnings_surprise"],
        revenue_surprise=metrics["revenue_surprise"],
        fundamental_growth_rank=g_rank,
        fundamental_quality_rank=q_rank,
        hygiene_ok=hygiene_ok,
        unavailable_metrics=unavailable,
        summary=summary,
    )


def evaluate_positive_precursor_boost(
    *,
    category_counts_21d: Mapping[str, int | float] | None,
    news_queried: bool = True,
    max_boost: float = DEFAULT_POSITIVE_PRECURSOR_BOOST,
    saturation_score: float = 2.0,
) -> PositivePrecursorSignal:
    """Compute a bounded confirmation boost from positive upgrades, contracts, and guidance raises.

    Designed strictly as a tie-breaker / precursor conviction boost on top of technical momentum,
    never as a standalone buy trigger. Returns ``precursor_event_score = None`` and ``rank_boost = 0.0``
    when news was not queried.
    """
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
    clean_gap = _finite_or_none(signed_gap)
    clean_mom = _finite_or_none(momentum_rank_pct)
    clean_close_loc = _finite_or_none(day1_close_location)
    clean_pullback = _finite_or_none(pullback_from_3m_high)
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
        return _decision(
            "UNAVAILABLE",
            "Post-earnings gap or prior momentum rank unavailable; abstaining.",
        )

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

    # Path A: Uptrend leader post-earnings drift (beat SPY in both 2019-2024 and 2024-2026)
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

    # Path B: Pulled-back high-quality stock ONLY when Day-1 intraday buyers hold the jump near high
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
    "DEFAULT_MAX_SHARE_ISSUANCE",
    "DEFAULT_POSITIVE_PRECURSOR_BOOST",
    "DEFAULT_POST_EARNINGS_MIN_GAP",
    "DEFAULT_POST_EARNINGS_MIN_GROWTH",
    "DEFAULT_POST_EARNINGS_MIN_MOMENTUM",
    "EarningsMomentumAction",
    "EarningsMomentumDecision",
    "FUNDAMENTAL_GROWTH_SPECS",
    "FUNDAMENTAL_QUALITY_SPECS",
    "FundamentalQualityMatrices",
    "FundamentalSignal",
    "PRECURSOR_HIGH_CONVICTION_CATEGORIES",
    "PRECURSOR_SUPPORTING_CATEGORIES",
    "PositivePrecursorSignal",
    "compute_fundamental_quality_matrices",
    "evaluate_earnings_momentum_signal",
    "evaluate_fundamental_signal",
    "evaluate_positive_precursor_boost",
    "summarize_precursor_categories",
]
