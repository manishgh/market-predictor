"""Config-driven orchestrator for $0/month free data collectors with lease and RAM guard."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from datetime import UTC, date, datetime
from pathlib import Path

from market_predictor.collection.free_feeds.cboe_vix_collector import collect_cboe_vix
from market_predictor.collection.free_feeds.contracts import (
    FeedCollectionResult,
    FreeFeedsRunSummary,
    write_manifest_atomic,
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
from market_predictor.collection.free_feeds.opra_snapshot_collector import (
    collect_alpaca_opra_snapshots,
)
from market_predictor.collection.free_feeds.sec_live_collector import SecClient, collect_sec_live
from market_predictor.collection.free_feeds.sp500_members_collector import collect_sp500_members
from market_predictor.core.calendar import latest_settled_xnys_session
from market_predictor.core.run_config import FreeDataCollectorsRunConfig
from market_predictor.core.runtime_memory import guard as default_memory_guard
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.heavy_jobs import heavy_job_lease
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.alpaca_opra_snapshots import AlpacaOpraSnapshotSource
from market_predictor.sources.cboe_vix import CboeVixSource
from market_predictor.sources.finra_short import FinraShortSource
from market_predictor.sources.finviz_screener import FinvizScreenerSource
from market_predictor.sources.fred_macro import FredMacroSource
from market_predictor.sources.spy_holdings import SpyHoldingsSource


def _isolated(feed_name: str, collect: Callable[[], FeedCollectionResult]) -> FeedCollectionResult:
    """One broken provider must not stop the others; the live scorer refuses to run on what is missing."""
    try:
        return collect()
    except Exception as exc:
        return FeedCollectionResult(
            feed_name=feed_name, status="failed", output_dir=None, manifest_path=None, manifest_sha256=None,
            observed_at_utc=datetime.now(UTC), row_count=0, reason=f"{type(exc).__name__}: {exc}",
        )


def run_free_data_collectors(
    config: FreeDataCollectorsRunConfig,
    *,
    session_date: date | None = None,
    opra_tickers: Sequence[str] | None = None,
    config_path: Path | None = None,
    fred_source: FredMacroSource | None = None,
    alpaca_source: AlpacaSource | None = None,
    cboe_vix_source: CboeVixSource | None = None,
    finra_source: FinraShortSource | None = None,
    finviz_source: FinvizScreenerSource | None = None,
    opra_source: AlpacaOpraSnapshotSource | None = None,
    members_source: SpyHoldingsSource | None = None,
    sec_source: SecClient | None = None,
    memory_guard: Callable[[str], None] = default_memory_guard,
) -> FreeFeedsRunSummary:
    """Run every enabled collector under the shared lease and the 90% RAM ceiling."""
    started_at = datetime.now(UTC)
    session = session_date if session_date is not None else latest_settled_xnys_session(started_at).as_of_date
    root = Path(".").resolve()
    out = config.output_root if config.output_root.is_absolute() else resolve_relocatable_path(root, config.output_root)
    since = config.macro_history_start
    feeds: tuple[tuple[str, bool, Callable[[], FeedCollectionResult]], ...] = (
        ("fred_macro", config.enable_fred_macro, lambda: collect_fred_macro_series(
            output_root=out, series_ids=config.fred_series, start_date=since, end_date=session, source=fred_source)),
        ("macro_etfs", config.enable_macro_etfs, lambda: collect_macro_etf_bars(
            output_root=out, tickers=config.macro_etf_tickers, start_date=since, end_date=session, alpaca_source=alpaca_source)),
        ("cboe_vix", config.enable_cboe_vix, lambda: collect_cboe_vix(
            output_root=out, start_date=since, end_date=session, source=cboe_vix_source)),
        ("finra_short_volume", config.enable_finra_short_volume, lambda: collect_finra_daily_short_volume(
            output_root=out, session_date=session, source=finra_source)),
        ("finra_short_interest", config.enable_finra_short_interest, lambda: collect_finra_short_interest(
            output_root=out, session_date=session, source=finra_source)),
        ("finviz_screener", config.enable_finviz_screener, lambda: collect_finviz_screener_snapshot(
            output_root=out, session_date=session, view=config.finviz_screener_view, source=finviz_source)),
        ("alpaca_opra_snapshots", config.enable_alpaca_opra_snapshots, lambda: collect_alpaca_opra_snapshots(
            output_root=out, session_date=session, max_tickers=config.opra_max_tickers, source=opra_source,
            tickers=tuple(opra_tickers) if opra_tickers is not None else config.macro_etf_tickers)),
        ("sp500_members", config.enable_sp500_members, lambda: collect_sp500_members(
            output_root=out, session_date=session, source=members_source)),
        # Last: it needs tonight's screener for the company list.
        ("sec_live", config.enable_sec_live, lambda: collect_sec_live(
            root=root, output_root=out, session_date=session, source=sec_source)),
    )
    results: list[FeedCollectionResult] = []
    with heavy_job_lease("collect-free-data-feeds", config_path=config_path) if config.use_heavy_job_lease else nullcontext():
        for name, enabled, collect in feeds:
            if enabled:
                memory_guard(f"free_feeds:{name}")
                results.append(_isolated(name, collect))
            else:
                results.append(FeedCollectionResult(
                    feed_name=name, status="skipped", output_dir=None, manifest_path=None, manifest_sha256=None,
                    observed_at_utc=datetime.now(UTC), row_count=0, reason="Disabled in FreeDataCollectorsRunConfig.",
                ))
    summary = FreeFeedsRunSummary(
        session_date=session, config_sha256=config.config_sha256(), output_root=out,
        started_at_utc=started_at, completed_at_utc=datetime.now(UTC), results=tuple(results),
    )
    write_manifest_atomic(out / "_runs" / f"{session.isoformat()}_summary.json", summary.to_dict())
    return summary


__all__ = ["run_free_data_collectors"]
