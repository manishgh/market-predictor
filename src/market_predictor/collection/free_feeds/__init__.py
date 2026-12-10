"""Atomic, SHA-256-manifested collectors for $0/month free market and alternative data feeds."""

from __future__ import annotations

from market_predictor.collection.free_feeds.cboe_vix_collector import collect_cboe_vix
from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    FeedCollectionResult,
    FeedStatus,
    FreeFeedsRunSummary,
)
from market_predictor.collection.free_feeds.finra_short_collector import (
    collect_finra_daily_short_volume,
    collect_finra_short_interest,
)
from market_predictor.collection.free_feeds.finviz_screener_collector import (
    collect_finviz_screener_snapshot,
)
from market_predictor.collection.free_feeds.fred_macro_collector import (
    collect_fred_macro_series,
    collect_macro_etf_bars,
)
from market_predictor.collection.free_feeds.ibkr_collector import (
    collect_ibkr_short_borrow,
    collect_ibkr_wsh_events,
)
from market_predictor.collection.free_feeds.opra_snapshot_collector import (
    collect_alpaca_opra_snapshots,
)
from market_predictor.collection.free_feeds.runner import run_free_data_collectors

__all__ = [
    "FREE_FEED_MANIFEST_SCHEMA",
    "FeedCollectionResult",
    "FeedStatus",
    "FreeFeedsRunSummary",
    "collect_alpaca_opra_snapshots",
    "collect_cboe_vix",
    "collect_finra_daily_short_volume",
    "collect_finra_short_interest",
    "collect_finviz_screener_snapshot",
    "collect_fred_macro_series",
    "collect_ibkr_short_borrow",
    "collect_ibkr_wsh_events",
    "collect_macro_etf_bars",
    "run_free_data_collectors",
]
