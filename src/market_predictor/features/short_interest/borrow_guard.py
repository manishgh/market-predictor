"""Fail-closed short-borrow fee, locate availability, and short-squeeze crowding guard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ShortBorrowGuardConfig:
    """Risk thresholds for admitting a short leg without excessive borrow cost or squeeze crowding."""

    max_annual_borrow_fee_pct: float = 3.5
    max_short_interest_pct_float: float = 15.0
    min_available_shares: int = 50_000


@dataclass(frozen=True, slots=True)
class ShortEligibilityDecision:
    """Fail-closed eligibility result for shorting one security on a decision date."""

    eligible: bool
    reasons: tuple[str, ...]
    fee_rate_pct: float | None
    available_shares: int | None
    short_interest_pct_float: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reasons": list(self.reasons),
            "fee_rate_pct": self.fee_rate_pct,
            "available_shares": self.available_shares,
            "short_interest_pct_float": self.short_interest_pct_float,
        }


def _finite_non_negative(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def evaluate_short_borrow_eligibility(
    *,
    fee_rate_pct: float | None,
    available_shares: int | float | None,
    short_interest_pct_float: float | None,
    config: ShortBorrowGuardConfig = ShortBorrowGuardConfig(),
) -> ShortEligibilityDecision:
    """Evaluate short-borrow eligibility; fails closed (``eligible=False``) when any required input is missing or breached."""
    reasons: list[str] = []

    clean_fee = _finite_non_negative(fee_rate_pct)
    if clean_fee is None:
        reasons.append("missing_or_invalid_borrow_fee")
    elif clean_fee > config.max_annual_borrow_fee_pct:
        reasons.append(
            f"borrow_fee_exceeds_limit:{clean_fee:.2f}>{config.max_annual_borrow_fee_pct:.2f}"
        )

    clean_shares_val = _finite_non_negative(available_shares)
    clean_shares: int | None = None
    if clean_shares_val is None:
        reasons.append("missing_or_invalid_available_shares")
    else:
        clean_shares = int(clean_shares_val)
        if clean_shares < config.min_available_shares:
            reasons.append(
                f"available_shares_below_minimum:{clean_shares}<{config.min_available_shares}"
            )

    clean_si = _finite_non_negative(short_interest_pct_float)
    if clean_si is None:
        reasons.append("missing_or_invalid_short_interest_pct_float")
    elif clean_si > config.max_short_interest_pct_float:
        reasons.append(
            f"short_interest_crowded:{clean_si:.2f}>{config.max_short_interest_pct_float:.2f}"
        )

    return ShortEligibilityDecision(
        eligible=len(reasons) == 0,
        reasons=tuple(reasons),
        fee_rate_pct=clean_fee,
        available_shares=clean_shares,
        short_interest_pct_float=clean_si,
    )


__all__ = [
    "ShortBorrowGuardConfig",
    "ShortEligibilityDecision",
    "evaluate_short_borrow_eligibility",
]
