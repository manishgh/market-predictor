"""Strictly causal event-type decay and post-event price-absorption scoring for issuer catalysts."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any, Final, Literal

import pandas as pd

from market_predictor.core.calendar import get_xnys_calendar, resolve_xnys_session_clock

CatalystTier = Literal["fast", "medium", "slow", "structural"]
AbsorptionStatus = Literal[
    "fresh",
    "active",
    "decayed",
    "absorbed_relative_recovery",
    "absorbed_price_move",
    "rejected_by_price",
    "structural_no_waiver",
    "unavailable",
]


@dataclass(frozen=True, slots=True)
class EventDecayPolicy:
    """Half-life, active horizon, and absorption rules for one catalyst category."""

    tier: CatalystTier
    half_life_sessions: float
    max_age_sessions: int
    allow_absorption_waiver: bool


_FAST_POLICY: Final[EventDecayPolicy] = EventDecayPolicy("fast", 1.5, 5, True)
_MEDIUM_POLICY: Final[EventDecayPolicy] = EventDecayPolicy("medium", 5.0, 15, True)
_SLOW_POLICY: Final[EventDecayPolicy] = EventDecayPolicy("slow", 10.0, 21, False)
_STRUCTURAL_POLICY: Final[EventDecayPolicy] = EventDecayPolicy("structural", 40.0, 60, False)

DEFAULT_DECAY_POLICIES: Final[dict[str, EventDecayPolicy]] = {
    "analyst_downgrade": _FAST_POLICY,
    "analyst_upgrade": _FAST_POLICY,
    "other_material": _FAST_POLICY,
    "commercial_commitment": _MEDIUM_POLICY,
    "contract_win": _MEDIUM_POLICY,
    "contract_loss": _MEDIUM_POLICY,
    "acquisition_ma": _MEDIUM_POLICY,
    "product_milestone": _MEDIUM_POLICY,
    "buyback_capital_return": _MEDIUM_POLICY,
    "earnings_beat": _SLOW_POLICY,
    "earnings_miss": _SLOW_POLICY,
    "guidance_raise": _SLOW_POLICY,
    "guidance_cut": _SLOW_POLICY,
    "financing_dilution": _STRUCTURAL_POLICY,
    "dilutive_offering": _STRUCTURAL_POLICY,
    "accounting_distress": _STRUCTURAL_POLICY,
    "management_incident": _STRUCTURAL_POLICY,
    "lawsuit_regulatory": _STRUCTURAL_POLICY,
    "fda_clinical_event": _STRUCTURAL_POLICY,
}

HARD_NEGATIVE_SLOW_MIN_WEIGHT: Final[float] = 0.30
HARD_NEGATIVE_MEDIUM_MIN_WEIGHT: Final[float] = 0.50
SOFT_NEGATIVE_SELL_THRESHOLD: Final[float] = 0.50
MAX_NEWS_HARD_SELL_AGE_SESSIONS: Final[int] = 5


@dataclass(frozen=True, slots=True)
class CatalystEventInput:
    """One dated, signed issuer catalyst event prior to decay and absorption scoring."""

    event_id: str
    category: str
    sign: int
    available_at_utc: datetime


@dataclass(frozen=True, slots=True)
class ScoredCatalystEvent:
    """Audit record for one clustered catalyst episode evaluated strictly at ``cutoff_utc``."""

    event_id: str
    category: str
    tier: CatalystTier
    sign: int
    available_at_utc: datetime
    episode_article_count: int
    event_session_date: date | None
    anchor_date: date | None
    age_sessions: int
    post_event_return: float | None
    post_event_excess_return: float | None
    benchmark_used: str | None
    pre_event_atr_14_pct: float | None
    absorption_in_atr: float | None
    dipped_below_anchor: bool | None
    relative_recovery: bool | None
    time_weight: float
    absorption_weight: float
    effective_weight: float
    status: AbsorptionStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id, "category": self.category, "tier": self.tier, "sign": self.sign,
            "available_at_utc": self.available_at_utc.isoformat(),
            "episode_article_count": self.episode_article_count,
            "event_session_date": self.event_session_date.isoformat() if self.event_session_date else None,
            "anchor_date": self.anchor_date.isoformat() if self.anchor_date else None,
            "age_sessions": self.age_sessions, "post_event_return": self.post_event_return,
            "post_event_excess_return": self.post_event_excess_return,
            "benchmark_used": self.benchmark_used, "pre_event_atr_14_pct": self.pre_event_atr_14_pct,
            "absorption_in_atr": self.absorption_in_atr, "dipped_below_anchor": self.dipped_below_anchor,
            "relative_recovery": self.relative_recovery, "time_weight": self.time_weight,
            "absorption_weight": self.absorption_weight, "effective_weight": self.effective_weight,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class CatalystDecaySummary:
    """Ticker-level causal catalyst decay and absorption aggregate."""

    decision_date: date
    cutoff_utc: datetime
    decayed_positive_weight: float
    decayed_negative_weight: float
    net_decayed_catalyst_score: float
    hard_negative_catalyst_active: bool
    soft_negative_weight: float
    scored_events: tuple[ScoredCatalystEvent, ...]
    absorbed_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_date": self.decision_date.isoformat(),
            "cutoff_utc": self.cutoff_utc.isoformat(),
            "decayed_positive_weight": self.decayed_positive_weight,
            "decayed_negative_weight": self.decayed_negative_weight,
            "net_decayed_catalyst_score": self.net_decayed_catalyst_score,
            "hard_negative_catalyst_active": self.hard_negative_catalyst_active,
            "soft_negative_weight": self.soft_negative_weight,
            "absorbed_reasons": list(self.absorbed_reasons),
            "events": [ev.to_dict() for ev in self.scored_events],
        }


@lru_cache(maxsize=256)
def _xnys_session_closes_ending(end_date: date, lookback_calendar_days: int = 150) -> tuple[tuple[date, datetime], ...]:
    cal = get_xnys_calendar()
    start_date = end_date - timedelta(days=lookback_calendar_days)
    raw_sessions = cal.sessions_in_range(pd.Timestamp(start_date), pd.Timestamp(end_date))
    out: list[tuple[date, datetime]] = []
    for ts in raw_sessions:
        d = pd.Timestamp(ts).date()
        clk = resolve_xnys_session_clock(d)
        out.append((d, clk.session_close_utc.astimezone(UTC)))
    return tuple(out)


def _locate_event_session(
    avail_utc: datetime,
    session_closes: Sequence[tuple[date, datetime]],
) -> tuple[int | None, date | None, date | None]:
    """Return ``(event_session_idx, event_session_date, anchor_date)`` strictly causally."""
    if not session_closes:
        return None, None, None
    for idx, (sess_date, close_utc) in enumerate(session_closes):
        if close_utc >= avail_utc:
            return idx, sess_date, (session_closes[idx - 1][0] if idx > 0 else None)
    return None, None, session_closes[-1][0]


def _cluster_episodes(
    events: Sequence[CatalystEventInput],
    *,
    cutoff_utc: datetime,
    session_closes: Sequence[tuple[date, datetime]],
    policies: Mapping[str, EventDecayPolicy],
) -> list[tuple[CatalystEventInput, int, int | None, date | None, date | None, int]]:
    """Collapse syndication bursts of the same ``(category, sign)`` separated by <=1 session."""
    n_sess = len(session_closes)
    last_idx = n_sess - 1
    valid: list[tuple[CatalystEventInput, int | None, date | None, date | None, int]] = []
    for ev in events:
        avail_utc = ev.available_at_utc.astimezone(UTC)
        if avail_utc > cutoff_utc:
            continue
        policy = policies.get(ev.category, _FAST_POLICY)
        ev_idx, ev_date, anchor = _locate_event_session(avail_utc, session_closes)
        age = 0 if ev_idx is None else max(0, last_idx - ev_idx)
        if age > policy.max_age_sessions:
            continue
        valid.append((ev, ev_idx, ev_date, anchor, age))

    valid.sort(key=lambda row: (row[0].category, row[0].sign, row[0].available_at_utc, row[0].event_id))
    episodes: list[tuple[CatalystEventInput, int, int | None, date | None, date | None, int]] = []
    for ev, ev_idx, ev_date, anchor, age in valid:
        if episodes:
            prev_ev, prev_cnt, prev_idx, prev_date, prev_anchor, prev_age = episodes[-1]
            same_key = prev_ev.category == ev.category and prev_ev.sign == ev.sign
            idx_gap = (
                abs((ev_idx if ev_idx is not None else n_sess) - (prev_idx if prev_idx is not None else n_sess))
                if same_key
                else 999
            )
            if same_key and idx_gap <= 1:
                episodes[-1] = (prev_ev, prev_cnt + 1, prev_idx, prev_date, prev_anchor, prev_age)
                continue
        episodes.append((ev, 1, ev_idx, ev_date, anchor, age))
    return episodes


def _compute_absorption_weight(
    *,
    policy: EventDecayPolicy,
    sign: int,
    age_sessions: int,
    z_atr: float | None,
    relative_recovery: bool | None,
) -> tuple[float, AbsorptionStatus]:
    if policy.tier == "structural":
        return 1.0, "structural_no_waiver"
    if policy.tier == "fast":
        if sign < 0 and relative_recovery is True:
            return 0.15, "absorbed_relative_recovery"
        if z_atr is None:
            return 1.0, ("fresh" if age_sessions == 0 else "unavailable")
        aligned = float(sign) * z_atr
        if age_sessions >= 1 and aligned >= 1.0:
            return max(0.20, math.exp(-0.7 * aligned)), "absorbed_price_move"
        return 1.0, ("fresh" if age_sessions == 0 else "active")
    if policy.tier == "medium":
        if z_atr is None:
            return 1.0, ("fresh" if age_sessions == 0 else "unavailable")
        aligned = float(sign) * z_atr
        if aligned >= 1.5:
            return max(0.35, math.exp(-0.35 * (aligned - 1.0))), "absorbed_price_move"
        return 1.0, ("fresh" if age_sessions == 0 else "active")
    # Slow (PEAD: earnings/guidance) — never invert continuation; attenuate only if market rejected headline.
    if z_atr is None:
        return 1.0, ("fresh" if age_sessions == 0 else "unavailable")
    aligned = float(sign) * z_atr
    if aligned <= -0.75:
        return 0.35, "rejected_by_price"
    return 1.0, ("fresh" if age_sessions == 0 else "active")


def _finite_pos(val: float | None) -> float | None:
    return float(val) if (val is not None and math.isfinite(val) and val > 0.0) else None


def compute_catalyst_decay_summary(
    events: Sequence[CatalystEventInput],
    *,
    decision_date: date,
    cutoff_utc: datetime,
    stock_closes: Mapping[date, float] | None = None,
    benchmark_closes: Mapping[date, float] | None = None,
    peer_return_fn: Callable[[date, date], float | None] | None = None,
    atr_by_date: Mapping[date, float] | None = None,
    fallback_atr_14_pct: float | None = None,
    intraday_reaction_by_category: Mapping[str, Mapping[str, Any]] | None = None,
    policies: Mapping[str, EventDecayPolicy] = DEFAULT_DECAY_POLICIES,
) -> CatalystDecaySummary:
    """Score causal catalyst episodes with event-type time decay and post-event price absorption."""
    cutoff = cutoff_utc.astimezone(UTC)
    session_closes = _xnys_session_closes_ending(decision_date)
    episodes = _cluster_episodes(events, cutoff_utc=cutoff, session_closes=session_closes, policies=policies)

    clean_stock = {d: float(p) for d, p in (stock_closes or {}).items() if d <= decision_date and math.isfinite(p) and p > 0.0}
    clean_bench = {d: float(p) for d, p in (benchmark_closes or {}).items() if d <= decision_date and math.isfinite(p) and p > 0.0}
    clean_atr = {d: float(v) for d, v in (atr_by_date or {}).items() if d <= decision_date and math.isfinite(v) and v > 0.0}
    fb_atr = _finite_pos(fallback_atr_14_pct)

    scored: list[ScoredCatalystEvent] = []
    pos_w = neg_w = soft_neg_w = 0.0
    hard_neg_active = False
    absorbed_reasons: list[str] = []

    for ev, ep_cnt, ev_idx, ev_date, anchor, age in episodes:
        policy = policies.get(ev.category, _FAST_POLICY)
        w_time = 2.0 ** (-float(age) / policy.half_life_sessions)

        post_ret: float | None = None
        post_excess: float | None = None
        bench_used: str | None = None
        dipped: bool | None = None
        rel_rec: bool | None = None
        pre_atr: float | None = None

        override = (intraday_reaction_by_category or {}).get(ev.category)
        if override is not None and override.get("return") is not None and override.get("excess") is not None:
            raw_ret = float(override["return"])
            raw_exc = float(override["excess"])
            if math.isfinite(raw_ret) and math.isfinite(raw_exc):
                post_ret = raw_ret
                post_excess = raw_exc
                bench_used = str(override.get("benchmark") or "intraday_benchmark")
                dipped = bool(override.get("recovered") or override.get("dipped", False))
                rel_rec = bool(override.get("relative_recovery", False))
                pre_atr = clean_atr.get(anchor) if anchor is not None else None
                if pre_atr is None:
                    pre_atr = fb_atr
        elif anchor is not None and ev_idx is not None and anchor in clean_stock and decision_date in clean_stock:
            p_anchor = clean_stock[anchor]
            p_last = clean_stock[decision_date]
            post_ret = p_last / p_anchor - 1.0
            peer_ret = peer_return_fn(anchor, decision_date) if peer_return_fn is not None else None
            if peer_ret is not None and math.isfinite(peer_ret):
                post_excess = post_ret - peer_ret
                bench_used = "industry_peers"
            elif anchor in clean_bench and decision_date in clean_bench:
                bench_ret = clean_bench[decision_date] / clean_bench[anchor] - 1.0
                post_excess = post_ret - bench_ret
                bench_used = "SPY"

            after_dates = [
                d for d, _ in session_closes[ev_idx:] if d in clean_stock
            ]
            if len(after_dates) >= 2:
                low_p = min(clean_stock[d] for d in after_dates)
                dipped = low_p < p_anchor
                rel_rec = bool(dipped and post_ret >= 0.0 and post_excess is not None and post_excess >= 0.0)
            pre_atr = clean_atr.get(anchor)
            if pre_atr is None:
                pre_atr = fb_atr

        z_atr = (post_excess / pre_atr) if (post_excess is not None and pre_atr is not None and pre_atr > 0.0) else None
        w_abs, status = _compute_absorption_weight(
            policy=policy,
            sign=ev.sign,
            age_sessions=age,
            z_atr=z_atr,
            relative_recovery=rel_rec,
        )
        eff_mag = w_time * w_abs
        if status == "active" and eff_mag < SOFT_NEGATIVE_SELL_THRESHOLD and policy.tier == "fast":
            status = "decayed"
        w_eff = float(ev.sign) * eff_mag

        scored.append(ScoredCatalystEvent(
            event_id=ev.event_id, category=ev.category, tier=policy.tier, sign=ev.sign,
            available_at_utc=ev.available_at_utc.astimezone(UTC), episode_article_count=ep_cnt,
            event_session_date=ev_date, anchor_date=anchor, age_sessions=age,
            post_event_return=post_ret, post_event_excess_return=post_excess, benchmark_used=bench_used,
            pre_event_atr_14_pct=pre_atr, absorption_in_atr=z_atr, dipped_below_anchor=dipped,
            relative_recovery=rel_rec, time_weight=w_time, absorption_weight=w_abs,
            effective_weight=w_eff, status=status,
        ))
        if ev.sign > 0:
            pos_w += eff_mag
        elif ev.sign < 0:
            neg_w += eff_mag
            within_hard_window = age <= MAX_NEWS_HARD_SELL_AGE_SESSIONS
            if policy.tier == "structural":
                if within_hard_window:
                    hard_neg_active = True
                else:
                    absorbed_reasons.append(
                        f"Stale news {ev.category} ({age}d > {MAX_NEWS_HARD_SELL_AGE_SESSIONS}d news window)."
                    )
            elif policy.tier == "slow":
                if within_hard_window and eff_mag >= HARD_NEGATIVE_SLOW_MIN_WEIGHT:
                    hard_neg_active = True
                else:
                    absorbed_reasons.append(f"Decayed/rejected {ev.category} ({age}d, weight {eff_mag:.2f}).")
            elif policy.tier == "medium":
                if within_hard_window and eff_mag >= HARD_NEGATIVE_MEDIUM_MIN_WEIGHT:
                    hard_neg_active = True
                else:
                    absorbed_reasons.append(f"Absorbed/decayed {ev.category} ({age}d, weight {eff_mag:.2f}).")
            else:
                soft_neg_w += eff_mag
                if status in {"absorbed_relative_recovery", "absorbed_price_move", "decayed"}:
                    absorbed_reasons.append(f"{ev.category} {status.replace('_', ' ')} ({age}d, weight {eff_mag:.2f}).")

    return CatalystDecaySummary(
        decision_date=decision_date, cutoff_utc=cutoff,
        decayed_positive_weight=pos_w, decayed_negative_weight=neg_w,
        net_decayed_catalyst_score=pos_w - neg_w,
        hard_negative_catalyst_active=hard_neg_active, soft_negative_weight=soft_neg_w,
        scored_events=tuple(scored), absorbed_reasons=tuple(absorbed_reasons),
    )


__all__ = [
    "AbsorptionStatus", "CatalystDecaySummary", "CatalystEventInput", "CatalystTier",
    "DEFAULT_DECAY_POLICIES", "EventDecayPolicy", "HARD_NEGATIVE_MEDIUM_MIN_WEIGHT",
    "HARD_NEGATIVE_SLOW_MIN_WEIGHT", "MAX_NEWS_HARD_SELL_AGE_SESSIONS",
    "SOFT_NEGATIVE_SELL_THRESHOLD", "ScoredCatalystEvent", "compute_catalyst_decay_summary",
]
