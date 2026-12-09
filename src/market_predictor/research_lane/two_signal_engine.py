"""Pure, fail-closed Two-Signal Engine separating technical and catalyst/news signals.

Evaluates a technical signal (momentum rank / score / moving-average trend) and a
catalyst/news signal (SEC filings, earnings reactions, news flags, single-day
negative shock footprints, macro VIX backwardation, and binary biotech veto) as
independent typed objects before combining them into a research decision.

Missing or non-finite inputs remain explicitly ``None`` and are never silently
coerced to ``0.0`` or ``False``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

TechnicalAction = Literal["BUY", "HOLD", "SELL", "UNAVAILABLE"]
CatalystState = Literal["POSITIVE", "NEUTRAL", "NEGATIVE_VETO", "NEGATIVE_SELL", "UNAVAILABLE"]
CombinedAction = Literal[
    "BUY",
    "HOLD",
    "SELL_TECHNICAL",
    "SELL_NEGATIVE_NEWS",
    "SELL_MACRO_PANIC",
    "VETO_NEGATIVE_CATALYST",
    "UNAVAILABLE",
]

DEFAULT_BUY_RANK_THRESHOLD = 0.85
DEFAULT_HOLD_RANK_THRESHOLD = 0.65
DEFAULT_SHOCK_DROP_THRESHOLD = -0.07
DEFAULT_SHOCK_VOLUME_RATIO = 2.0
NEGATIVE_EARNINGS_REACTION_THRESHOLD = -0.05
POSITIVE_EARNINGS_REACTION_THRESHOLD = 0.02


def _finite_float_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fv = float(value)
    return fv if math.isfinite(fv) else None


@dataclass(frozen=True, slots=True)
class TechnicalSignal:
    """Technical momentum and trend signal with explicit missingness."""

    score: float | None
    momentum_rank_pct: float | None
    above_sma50: bool | None
    above_sma200: bool | None
    action: TechnicalAction
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "momentum_rank_pct": self.momentum_rank_pct,
            "above_sma50": self.above_sma50,
            "above_sma200": self.above_sma200,
            "action": self.action,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class CatalystNewsSignal:
    """Catalyst, filing, news, shock, and macro VIX panic signal with explicit missingness."""

    state: CatalystState
    positive_catalyst_score: float | None
    negative_news_or_filing_trigger: bool | None
    negative_shock_trigger: bool | None
    macro_vix_panic_trigger: bool | None
    binary_biotech: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "positive_catalyst_score": self.positive_catalyst_score,
            "negative_news_or_filing_trigger": self.negative_news_or_filing_trigger,
            "negative_shock_trigger": self.negative_shock_trigger,
            "macro_vix_panic_trigger": self.macro_vix_panic_trigger,
            "binary_biotech": self.binary_biotech,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class TwoSignalDecision:
    """Combined research decision preserving both underlying signals separately."""

    technical_signal: TechnicalSignal
    catalyst_news_signal: CatalystNewsSignal
    combined_action: CombinedAction
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "technical_signal": self.technical_signal.to_dict(),
            "catalyst_news_signal": self.catalyst_news_signal.to_dict(),
            "combined_action": self.combined_action,
            "explanation": self.explanation,
        }


def evaluate_technical_signal(
    *,
    score: float | None,
    momentum_rank_pct: float | None = None,
    above_sma50: bool | None = None,
    above_sma200: bool | None = None,
    currently_held: bool = False,
    buy_rank_threshold: float = DEFAULT_BUY_RANK_THRESHOLD,
    hold_rank_threshold: float = DEFAULT_HOLD_RANK_THRESHOLD,
) -> TechnicalSignal:
    """Evaluate technical momentum and moving-average trend without coercing missing inputs."""
    if not (
        math.isfinite(buy_rank_threshold)
        and math.isfinite(hold_rank_threshold)
        and 0.0 <= hold_rank_threshold <= buy_rank_threshold <= 1.0
    ):
        raise ValueError(
            "buy_rank_threshold and hold_rank_threshold must be finite with "
            "0.0 <= hold_rank_threshold <= buy_rank_threshold <= 1.0"
        )

    clean_score = _finite_float_or_none(score)
    clean_rank = _finite_float_or_none(momentum_rank_pct)
    if clean_rank is not None and not (0.0 <= clean_rank <= 1.0):
        raise ValueError("momentum_rank_pct must be within [0.0, 1.0]")

    if clean_rank is None and clean_score is None:
        return TechnicalSignal(
            score=None,
            momentum_rank_pct=None,
            above_sma50=above_sma50,
            above_sma200=above_sma200,
            action="UNAVAILABLE",
            reason="Technical score and momentum rank percentile are both unavailable.",
        )

    if clean_rank is not None:
        if currently_held:
            if clean_rank >= hold_rank_threshold:
                return TechnicalSignal(
                    score=clean_score,
                    momentum_rank_pct=clean_rank,
                    above_sma50=above_sma50,
                    above_sma200=above_sma200,
                    action="HOLD",
                    reason=(
                        f"Held position momentum rank percentile {clean_rank:.1%} meets or exceeds "
                        f"the {hold_rank_threshold:.0%} hold threshold."
                    ),
                )
            return TechnicalSignal(
                score=clean_score,
                momentum_rank_pct=clean_rank,
                above_sma50=above_sma50,
                above_sma200=above_sma200,
                action="SELL",
                reason=(
                    f"Held position momentum rank percentile {clean_rank:.1%} fell below "
                    f"the {hold_rank_threshold:.0%} hold threshold."
                ),
            )

        if clean_rank >= buy_rank_threshold and above_sma50 is not False and above_sma200 is not False:
            sma_notes: list[str] = []
            if above_sma50 is True:
                sma_notes.append("above SMA50")
            elif above_sma50 is None:
                sma_notes.append("SMA50 unavailable")
            if above_sma200 is True:
                sma_notes.append("above SMA200")
            elif above_sma200 is None:
                sma_notes.append("SMA200 unavailable")
            return TechnicalSignal(
                score=clean_score,
                momentum_rank_pct=clean_rank,
                above_sma50=above_sma50,
                above_sma200=above_sma200,
                action="BUY",
                reason=(
                    f"Momentum rank percentile {clean_rank:.1%} meets or exceeds the "
                    f"{buy_rank_threshold:.0%} buy threshold ({', '.join(sma_notes)})."
                ),
            )

        if clean_rank >= hold_rank_threshold:
            if clean_rank >= buy_rank_threshold:
                failed_filters: list[str] = []
                if above_sma50 is False:
                    failed_filters.append("below SMA50")
                if above_sma200 is False:
                    failed_filters.append("below SMA200")
                return TechnicalSignal(
                    score=clean_score,
                    momentum_rank_pct=clean_rank,
                    above_sma50=above_sma50,
                    above_sma200=above_sma200,
                    action="HOLD",
                    reason=(
                        f"Momentum rank percentile {clean_rank:.1%} meets the {buy_rank_threshold:.0%} "
                        f"buy threshold, but buy is deferred because price is {' and '.join(failed_filters)}."
                    ),
                )
            return TechnicalSignal(
                score=clean_score,
                momentum_rank_pct=clean_rank,
                above_sma50=above_sma50,
                above_sma200=above_sma200,
                action="HOLD",
                reason=(
                    f"Momentum rank percentile {clean_rank:.1%} is in the hold band "
                    f"[{hold_rank_threshold:.0%}, {buy_rank_threshold:.0%})."
                ),
            )

        return TechnicalSignal(
            score=clean_score,
            momentum_rank_pct=clean_rank,
            above_sma50=above_sma50,
            above_sma200=above_sma200,
            action="SELL",
            reason=(
                f"Momentum rank percentile {clean_rank:.1%} is below "
                f"the {hold_rank_threshold:.0%} hold threshold."
            ),
        )

    assert clean_score is not None
    if clean_score > 0.0:
        return TechnicalSignal(
            score=clean_score,
            momentum_rank_pct=None,
            above_sma50=above_sma50,
            above_sma200=above_sma200,
            action="BUY",
            reason=(
                f"Momentum rank percentile was not supplied; technical score {clean_score:.4f} is positive."
            ),
        )
    return TechnicalSignal(
        score=clean_score,
        momentum_rank_pct=None,
        above_sma50=above_sma50,
        above_sma200=above_sma200,
        action="SELL",
        reason=(
            f"Momentum rank percentile was not supplied; technical score {clean_score:.4f} is non-positive."
        ),
    )


def evaluate_catalyst_news_signal(
    *,
    dilutive_offering: bool | None = None,
    accounting_distress: bool | None = None,
    activist_13d: bool | None = None,
    sec_8k_202_reaction: float | None = None,
    negative_news_flag: bool | None = None,
    positive_news_flag: bool | None = None,
    single_day_excess_return: float | None = None,
    volume_ratio_20d: float | None = None,
    vix_backwardation: bool | None = None,
    binary_biotech: bool = False,
    shock_drop_threshold: float = DEFAULT_SHOCK_DROP_THRESHOLD,
    shock_volume_ratio: float = DEFAULT_SHOCK_VOLUME_RATIO,
) -> CatalystNewsSignal:
    """Evaluate catalyst, SEC filing, news, negative-shock, and macro VIX signals."""
    if not math.isfinite(shock_drop_threshold):
        raise ValueError("shock_drop_threshold must be finite")
    if not math.isfinite(shock_volume_ratio) or shock_volume_ratio < 0.0:
        raise ValueError("shock_volume_ratio must be finite and non-negative")

    clean_8k_reaction = _finite_float_or_none(sec_8k_202_reaction)
    clean_1d_excess = _finite_float_or_none(single_day_excess_return)
    clean_vol_ratio = _finite_float_or_none(volume_ratio_20d)

    all_inputs_absent = (
        dilutive_offering is None
        and accounting_distress is None
        and activist_13d is None
        and clean_8k_reaction is None
        and negative_news_flag is None
        and positive_news_flag is None
        and clean_1d_excess is None
        and clean_vol_ratio is None
        and vix_backwardation is None
        and not binary_biotech
    )
    if all_inputs_absent:
        return CatalystNewsSignal(
            state="UNAVAILABLE",
            positive_catalyst_score=None,
            negative_news_or_filing_trigger=None,
            negative_shock_trigger=None,
            macro_vix_panic_trigger=None,
            binary_biotech=False,
            reasons=("No catalyst, filing, news, shock, or macro VIX inputs were supplied.",),
        )

    negative_shock_trigger: bool | None
    if clean_1d_excess is None:
        negative_shock_trigger = None
    else:
        negative_shock_trigger = bool(
            clean_1d_excess <= shock_drop_threshold
            and (clean_vol_ratio is None or clean_vol_ratio >= shock_volume_ratio)
        )

    negative_filing_inputs_present = (
        accounting_distress is not None
        or dilutive_offering is not None
        or negative_news_flag is not None
        or clean_8k_reaction is not None
    )
    negative_news_or_filing_trigger: bool | None
    if not negative_filing_inputs_present:
        negative_news_or_filing_trigger = None
    else:
        negative_news_or_filing_trigger = bool(
            accounting_distress is True
            or dilutive_offering is True
            or negative_news_flag is True
            or (clean_8k_reaction is not None and clean_8k_reaction <= NEGATIVE_EARNINGS_REACTION_THRESHOLD)
        )

    macro_vix_panic_trigger = vix_backwardation

    positive_inputs_present = (
        activist_13d is not None or positive_news_flag is not None or clean_8k_reaction is not None
    )
    positive_catalyst_score: float | None
    if not positive_inputs_present:
        positive_catalyst_score = None
    else:
        pos_score = 0.0
        if activist_13d is True:
            pos_score += 1.0
        if positive_news_flag is True:
            pos_score += 1.0
        if clean_8k_reaction is not None and clean_8k_reaction >= POSITIVE_EARNINGS_REACTION_THRESHOLD:
            pos_score += clean_8k_reaction
        positive_catalyst_score = pos_score

    reasons: list[str] = []
    if macro_vix_panic_trigger is True:
        reasons.append("Macro VIX panic triggered (closing VIX > VIX3M backwardation).")
    if negative_shock_trigger is True and clean_1d_excess is not None:
        if clean_vol_ratio is None:
            reasons.append(
                f"Negative single-day shock triggered ({clean_1d_excess:.1%} excess return "
                f"<= {shock_drop_threshold:.0%}; 20d volume ratio unavailable)."
            )
        else:
            reasons.append(
                f"Negative single-day shock triggered ({clean_1d_excess:.1%} excess return "
                f"<= {shock_drop_threshold:.0%} on {clean_vol_ratio:.2f}x 20d average volume)."
            )
    if accounting_distress is True:
        reasons.append("Accounting distress filing detected (NT 10-K/10-Q or 8-K Item 4.02).")
    if dilutive_offering is True:
        reasons.append("Dilutive offering filing detected (S-1/S-3/424B5).")
    if negative_news_flag is True:
        reasons.append("Negative news catalyst flag is active.")
    if clean_8k_reaction is not None and clean_8k_reaction <= NEGATIVE_EARNINGS_REACTION_THRESHOLD:
        reasons.append(
            f"Negative 8-K Item 2.02 earnings reaction ({clean_8k_reaction:.1%} <= "
            f"{NEGATIVE_EARNINGS_REACTION_THRESHOLD:.0%})."
        )
    if binary_biotech:
        reasons.append("Binary biotech event risk veto is active.")
    if activist_13d is True:
        reasons.append("Activist Schedule 13D filing detected.")
    if positive_news_flag is True:
        reasons.append("Positive news catalyst flag is active.")
    if clean_8k_reaction is not None and clean_8k_reaction >= POSITIVE_EARNINGS_REACTION_THRESHOLD:
        reasons.append(
            f"Positive 8-K Item 2.02 earnings reaction ({clean_8k_reaction:.1%} >= "
            f"{POSITIVE_EARNINGS_REACTION_THRESHOLD:.0%})."
        )

    state: CatalystState
    if (
        negative_shock_trigger is True
        or negative_news_or_filing_trigger is True
        or macro_vix_panic_trigger is True
    ):
        state = "NEGATIVE_SELL"
    elif binary_biotech:
        state = "NEGATIVE_VETO"
    elif (
        activist_13d is True
        or positive_news_flag is True
        or (clean_8k_reaction is not None and clean_8k_reaction >= POSITIVE_EARNINGS_REACTION_THRESHOLD)
    ):
        state = "POSITIVE"
    else:
        state = "NEUTRAL"

    if not reasons:
        reasons.append("Supplied catalyst and news inputs show no positive or negative triggers.")

    return CatalystNewsSignal(
        state=state,
        positive_catalyst_score=positive_catalyst_score,
        negative_news_or_filing_trigger=negative_news_or_filing_trigger,
        negative_shock_trigger=negative_shock_trigger,
        macro_vix_panic_trigger=macro_vix_panic_trigger,
        binary_biotech=binary_biotech,
        reasons=tuple(reasons),
    )


def combine_two_signals(
    technical: TechnicalSignal,
    catalyst: CatalystNewsSignal,
) -> TwoSignalDecision:
    """Combine independent technical and catalyst/news signals with explicit priority."""
    combined_action: CombinedAction
    explanation: str

    if catalyst.macro_vix_panic_trigger is True:
        combined_action = "SELL_MACRO_PANIC"
        explanation = f"Macro VIX panic override: {' '.join(catalyst.reasons)}"
    elif catalyst.state == "NEGATIVE_SELL":
        combined_action = "SELL_NEGATIVE_NEWS"
        explanation = f"Negative catalyst/news sell override: {' '.join(catalyst.reasons)}"
    elif catalyst.state == "NEGATIVE_VETO":
        combined_action = "VETO_NEGATIVE_CATALYST"
        explanation = f"Catalyst veto blocks entry: {' '.join(catalyst.reasons)}"
    elif technical.action == "UNAVAILABLE":
        combined_action = "UNAVAILABLE"
        explanation = (
            f"Technical signal unavailable ({technical.reason}); "
            f"catalyst state is {catalyst.state}."
        )
    elif technical.action == "SELL":
        combined_action = "SELL_TECHNICAL"
        explanation = (
            f"Technical sell ({technical.reason}); catalyst state is {catalyst.state}."
        )
    elif technical.action == "BUY":
        combined_action = "BUY"
        explanation = (
            f"Technical buy ({technical.reason}); catalyst state is {catalyst.state}."
        )
    else:
        combined_action = "HOLD"
        explanation = (
            f"Technical hold ({technical.reason}); catalyst state is {catalyst.state}."
        )

    return TwoSignalDecision(
        technical_signal=technical,
        catalyst_news_signal=catalyst,
        combined_action=combined_action,
        explanation=explanation,
    )
