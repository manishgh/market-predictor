"""Independent causal catalyst, SEC filing, news, negative shock, and macro VIX signal evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

CatalystState = Literal["POSITIVE", "NEUTRAL", "NEGATIVE_VETO", "NEGATIVE_SELL", "UNAVAILABLE"]

DEFAULT_SHOCK_DROP_THRESHOLD = -0.07
DEFAULT_SHOCK_VOLUME_RATIO = 2.0
NEGATIVE_EARNINGS_REACTION_THRESHOLD = -0.05
POSITIVE_EARNINGS_REACTION_THRESHOLD = 0.02
DEFAULT_SOFT_NEGATIVE_SELL_THRESHOLD = 0.50


def finite_float_or_none(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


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


def evaluate_catalyst_news_signal(
    *,
    dilutive_offering: bool | None = None,
    accounting_distress: bool | None = None,
    activist_13d: bool | None = None,
    sec_8k_202_reaction: float | None = None,
    negative_news_flag: bool | None = None,
    positive_news_flag: bool | None = None,
    hard_negative_news_flag: bool | None = None,
    soft_negative_news_weight: float | None = None,
    soft_negative_sell_threshold: float = DEFAULT_SOFT_NEGATIVE_SELL_THRESHOLD,
    absorbed_catalyst_reasons: Sequence[str] = (),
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
    if not math.isfinite(soft_negative_sell_threshold) or soft_negative_sell_threshold < 0.0:
        raise ValueError("soft_negative_sell_threshold must be finite and non-negative")

    clean_8k_reaction = finite_float_or_none(sec_8k_202_reaction)
    clean_1d_excess = finite_float_or_none(single_day_excess_return)
    clean_vol_ratio = finite_float_or_none(volume_ratio_20d)
    clean_soft_neg = finite_float_or_none(soft_negative_news_weight)
    use_decayed_news = hard_negative_news_flag is not None or clean_soft_neg is not None

    all_inputs_absent = (
        dilutive_offering is None
        and accounting_distress is None
        and activist_13d is None
        and clean_8k_reaction is None
        and negative_news_flag is None
        and positive_news_flag is None
        and hard_negative_news_flag is None
        and clean_soft_neg is None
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

    soft_neg_active = bool(clean_soft_neg is not None and clean_soft_neg >= soft_negative_sell_threshold)
    news_neg_trigger = (
        bool(hard_negative_news_flag is True or soft_neg_active)
        if use_decayed_news
        else (negative_news_flag is True)
    )
    negative_filing_inputs_present = (
        accounting_distress is not None
        or dilutive_offering is not None
        or negative_news_flag is not None
        or use_decayed_news
        or clean_8k_reaction is not None
    )
    negative_news_or_filing_trigger: bool | None
    if not negative_filing_inputs_present:
        negative_news_or_filing_trigger = None
    else:
        negative_news_or_filing_trigger = bool(
            accounting_distress is True
            or dilutive_offering is True
            or news_neg_trigger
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
    if use_decayed_news:
        if hard_negative_news_flag is True:
            reasons.append("Hard negative news catalyst is active (structural, earnings/guidance, or major contract loss).")
        if soft_neg_active and clean_soft_neg is not None:
            reasons.append(
                f"Unabsorbed fast negative news catalyst is active (weight {clean_soft_neg:.2f} "
                f">= {soft_negative_sell_threshold:.2f})."
            )
        for absorbed_note in absorbed_catalyst_reasons:
            if absorbed_note:
                reasons.append(f"Absorbed/decayed catalyst (no hard sell override): {absorbed_note}")
    elif negative_news_flag is True:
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


__all__ = [
    "CatalystNewsSignal", "CatalystState", "DEFAULT_SHOCK_DROP_THRESHOLD", "DEFAULT_SHOCK_VOLUME_RATIO",
    "DEFAULT_SOFT_NEGATIVE_SELL_THRESHOLD", "NEGATIVE_EARNINGS_REACTION_THRESHOLD",
    "POSITIVE_EARNINGS_REACTION_THRESHOLD", "evaluate_catalyst_news_signal",
]
