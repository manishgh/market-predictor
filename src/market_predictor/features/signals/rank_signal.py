"""Buy, hold or sell from a stock's rank, then let bad news or filings override it. Good news never adds a buy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from market_predictor.features.signals.catalyst_signal import CatalystNewsSignal

RankAction = Literal["BUY", "HOLD", "SELL", "UNAVAILABLE"]


@dataclass(frozen=True, slots=True)
class RankSignal:
    score: float | None
    momentum_rank_pct: float | None  # name kept for API readers: the share of stocks ranked at or below this one
    above_sma50: bool | None
    above_sma200: bool | None
    action: RankAction
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def rank_signal(
    *, score: float | None, rank: int | None, rank_pct: float | None = None, buy_rank: int = 15, hold_rank: int = 50,
    above_sma50: bool | None = None, above_sma200: bool | None = None,
) -> RankSignal:
    action: RankAction
    if score is None or rank is None:
        action, reason = "UNAVAILABLE", "No finite model score."
    elif rank <= buy_rank:
        action, reason = "BUY", f"Rank #{rank} is within the top {buy_rank}."
    elif rank <= hold_rank:
        action, reason = "HOLD", f"Rank #{rank} is within the hold range of {hold_rank}."
    else:
        action, reason = "SELL", f"Rank #{rank} is outside the hold range of {hold_rank}."
    return RankSignal(score, rank_pct, above_sma50, above_sma200, action, reason)


def combine_signals(rank: RankSignal, risk: CatalystNewsSignal) -> tuple[str, str]:
    """Return ``(action, explanation)``. Risk always comes first."""
    if risk.macro_vix_panic_trigger is True:
        return "SELL_MACRO_PANIC", " ".join(risk.reasons)
    if risk.state == "NEGATIVE_SELL":
        return "SELL_NEGATIVE_NEWS", " ".join(risk.reasons)
    if risk.state == "NEGATIVE_VETO":
        return "VETO_NEGATIVE_CATALYST", " ".join(risk.reasons)
    return ("SELL_TECHNICAL" if rank.action == "SELL" else rank.action), rank.reason


__all__ = ["RankSignal", "combine_signals", "rank_signal"]
