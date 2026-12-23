"""Point-in-time common share count extraction and mid-cap liquidity eligibility screening.

Combines causal SEC ``company_facts`` common share extraction (``filed <= as_of_date`` and
``end <= as_of_date`` with XBRL scaling-spike guards), trailing 20-session median dollar volume,
and configurable price, liquidity, and market-capitalization floors/ceilings, failing closed on
missing or invalid inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, Final

from market_predictor.universe.operating_stocks.share_count_guard import (
    FALLBACK_SHARE_TAGS,
    MAX_PLAUSIBLE_COMMON_SHARES,
    MAX_PLAUSIBLE_MARKET_CAP_USD,
    MAX_SHARE_COUNT_SPIKE_RATIO,
    MIN_PLAUSIBLE_COMMON_SHARES,
    PRIMARY_SHARE_TAGS,
    CausalShareCount,
    is_plausible_share_count,
    latest_causal_common_shares_record,
)

DEFAULT_MIN_PRICE_USD: Final[float] = 5.0
DEFAULT_MIN_ADV_USD: Final[float] = 15_000_000.0
DEFAULT_MIN_MARKET_CAP_USD: Final[float] = 2_000_000_000.0
ADV_WINDOW_SESSIONS: Final[int] = 20


def latest_causal_common_shares(
    company_facts_payload: Mapping[str, Any] | None,
    as_of_date: date,
    *,
    allow_weighted_average_fallback: bool = True,
) -> float | None:
    """Return the latest causal common share count filed on or before ``as_of_date``, or ``None``."""
    record = latest_causal_common_shares_record(
        company_facts_payload,
        as_of_date,
        allow_weighted_average_fallback=allow_weighted_average_fallback,
    )
    return record.shares if record is not None else None


__all__ = [
    "ADV_WINDOW_SESSIONS", "CausalShareCount", "DEFAULT_MIN_ADV_USD", "DEFAULT_MIN_MARKET_CAP_USD",
    "DEFAULT_MIN_PRICE_USD", "FALLBACK_SHARE_TAGS", "MAX_PLAUSIBLE_COMMON_SHARES", "MAX_PLAUSIBLE_MARKET_CAP_USD",
    "MAX_SHARE_COUNT_SPIKE_RATIO", "MIN_PLAUSIBLE_COMMON_SHARES", "PRIMARY_SHARE_TAGS", "is_plausible_share_count",
    "latest_causal_common_shares", "latest_causal_common_shares_record",
]
