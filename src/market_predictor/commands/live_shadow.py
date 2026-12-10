"""Canonical command entrypoint wiring Alpaca SIP bar fetching into nightly live shadow scoring."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from datetime import date

from market_predictor.cohorts.shadow.cli import main as shadow_cli_main
from market_predictor.collection.free_feeds.alpaca_bars_fetcher import (
    AlpacaBarsFetchResult,
    fetch_alpaca_trailing_daily_bars,
)


def _alpaca_bars_fetcher(symbols: Sequence[str], decision_date: date) -> AlpacaBarsFetchResult:
    return fetch_alpaca_trailing_daily_bars(symbols, decision_date=decision_date)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the three-cohort shadow CLI with the canonical Alpaca SIP trailing-bar fetcher wired."""
    return shadow_cli_main(argv, default_bars_fetcher=_alpaca_bars_fetcher)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = ["main"]
