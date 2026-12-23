"""``python -m market_predictor.commands.live_shadow``: the nightly live score with Alpaca prices and news."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from market_predictor.cohorts.shadow.cli import main as shadow_main
from market_predictor.collection.free_feeds.alpaca_bars_fetcher import fetch_alpaca_trailing_daily_bars
from market_predictor.collection.free_feeds.alpaca_news_fetcher import fetch_alpaca_trailing_news
from market_predictor.core.errors import DataReadinessError


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return shadow_main(
            argv,
            bars_fetcher=lambda symbols, day: fetch_alpaca_trailing_daily_bars(symbols, decision_date=day),
            news_fetcher=lambda symbols, day: fetch_alpaca_trailing_news(symbols, decision_date=day),
        )
    except DataReadinessError as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
