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
from market_predictor.collection.free_feeds.ibkr_collector import (
    collect_ibkr_short_borrow,
    collect_ibkr_wsh_events,
)
from market_predictor.collection.free_feeds.opra_snapshot_collector import (
    collect_alpaca_opra_snapshots,
)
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
from market_predictor.sources.ibkr_short_and_events import (
    IbkrShortBorrowSource,
    IbkrWshEventsSource,
)


def _skipped(feed_name: str, now_utc: datetime) -> FeedCollectionResult:
    return FeedCollectionResult(
        feed_name=feed_name,
        status="skipped",
        output_dir=None,
        manifest_path=None,
        manifest_sha256=None,
        observed_at_utc=now_utc,
        row_count=0,
        reason="Disabled in FreeDataCollectorsRunConfig.",
    )


def _run_isolated(
    feed_name: str,
    collector_fn: Callable[[], FeedCollectionResult],
) -> FeedCollectionResult:
    try:
        return collector_fn()
    except Exception as exc:
        return FeedCollectionResult(
            feed_name=feed_name,
            status="failed",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=datetime.now(UTC),
            row_count=0,
            reason=f"{type(exc).__name__}: {exc}",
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
    ibkr_borrow_source: IbkrShortBorrowSource | None = None,
    ibkr_wsh_source: IbkrWshEventsSource | None = None,
    opra_source: AlpacaOpraSnapshotSource | None = None,
    memory_guard: Callable[[str], None] = default_memory_guard,
) -> FreeFeedsRunSummary:
    """Execute all configured free-data collectors under the shared lease and 90% RAM ceiling."""
    started_at = datetime.now(UTC)
    resolved_session = (
        session_date
        if session_date is not None
        else latest_settled_xnys_session(started_at).as_of_date
    )
    resolved_opra_tickers = (
        tuple(opra_tickers) if opra_tickers is not None else config.macro_etf_tickers
    )
    eff_output_root = (
        config.output_root
        if config.output_root.is_absolute()
        else resolve_relocatable_path(Path(".").resolve(), config.output_root)
    )

    lease_ctx = (
        heavy_job_lease("collect-free-data-feeds", config_path=config_path)
        if config.use_heavy_job_lease
        else nullcontext()
    )

    results: list[FeedCollectionResult] = []
    with lease_ctx:
        if config.enable_fred_macro:
            memory_guard("free_feeds:fred_macro")
            results.append(
                _run_isolated(
                    "fred_macro",
                    lambda: collect_fred_macro_series(
                        output_root=eff_output_root,
                        series_ids=config.fred_series,
                        start_date=config.macro_history_start,
                        end_date=resolved_session,
                        source=fred_source,
                    ),
                )
            )
        else:
            results.append(_skipped("fred_macro", datetime.now(UTC)))

        if config.enable_macro_etfs:
            memory_guard("free_feeds:macro_etfs")
            results.append(
                _run_isolated(
                    "macro_etfs",
                    lambda: collect_macro_etf_bars(
                        output_root=eff_output_root,
                        tickers=config.macro_etf_tickers,
                        start_date=config.macro_history_start,
                        end_date=resolved_session,
                        alpaca_source=alpaca_source,
                    ),
                )
            )
        else:
            results.append(_skipped("macro_etfs", datetime.now(UTC)))

        if config.enable_cboe_vix:
            memory_guard("free_feeds:cboe_vix")
            results.append(
                _run_isolated(
                    "cboe_vix",
                    lambda: collect_cboe_vix(
                        output_root=eff_output_root,
                        start_date=config.macro_history_start,
                        end_date=resolved_session,
                        source=cboe_vix_source,
                    ),
                )
            )
        else:
            results.append(_skipped("cboe_vix", datetime.now(UTC)))

        if config.enable_finra_short_volume:
            memory_guard("free_feeds:finra_short_volume")
            results.append(
                _run_isolated(
                    "finra_short_volume",
                    lambda: collect_finra_daily_short_volume(
                        output_root=eff_output_root,
                        session_date=resolved_session,
                        source=finra_source,
                    ),
                )
            )
        else:
            results.append(_skipped("finra_short_volume", datetime.now(UTC)))

        if config.enable_finra_short_interest:
            memory_guard("free_feeds:finra_short_interest")
            results.append(
                _run_isolated(
                    "finra_short_interest",
                    lambda: collect_finra_short_interest(
                        output_root=eff_output_root,
                        session_date=resolved_session,
                        source=finra_source,
                    ),
                )
            )
        else:
            results.append(_skipped("finra_short_interest", datetime.now(UTC)))

        if config.enable_finviz_screener:
            memory_guard("free_feeds:finviz_screener")
            results.append(
                _run_isolated(
                    "finviz_screener",
                    lambda: collect_finviz_screener_snapshot(
                        output_root=eff_output_root,
                        session_date=resolved_session,
                        view=config.finviz_screener_view,
                        source=finviz_source,
                    ),
                )
            )
        else:
            results.append(_skipped("finviz_screener", datetime.now(UTC)))

        if config.enable_ibkr_short_borrow:
            memory_guard("free_feeds:ibkr_short_borrow")
            results.append(
                _run_isolated(
                    "ibkr_short_borrow",
                    lambda: collect_ibkr_short_borrow(
                        output_root=eff_output_root,
                        session_date=resolved_session,
                        source=ibkr_borrow_source,
                    ),
                )
            )
        else:
            results.append(_skipped("ibkr_short_borrow", datetime.now(UTC)))

        if config.enable_ibkr_wsh_events:
            memory_guard("free_feeds:ibkr_wsh_events")
            results.append(
                _run_isolated(
                    "ibkr_wsh_events",
                    lambda: collect_ibkr_wsh_events(
                        output_root=eff_output_root,
                        session_date=resolved_session,
                        source=ibkr_wsh_source,
                    ),
                )
            )
        else:
            results.append(_skipped("ibkr_wsh_events", datetime.now(UTC)))

        if config.enable_alpaca_opra_snapshots:
            memory_guard("free_feeds:alpaca_opra_snapshots")
            results.append(
                _run_isolated(
                    "alpaca_opra_snapshots",
                    lambda: collect_alpaca_opra_snapshots(
                        output_root=eff_output_root,
                        session_date=resolved_session,
                        tickers=resolved_opra_tickers,
                        max_tickers=config.opra_max_tickers,
                        source=opra_source,
                    ),
                )
            )
        else:
            results.append(_skipped("alpaca_opra_snapshots", datetime.now(UTC)))

    completed_at = datetime.now(UTC)
    summary = FreeFeedsRunSummary(
        session_date=resolved_session,
        config_sha256=config.config_sha256(),
        output_root=eff_output_root,
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        results=tuple(results),
    )
    run_manifest_path = eff_output_root / "_runs" / f"{resolved_session.isoformat()}_summary.json"
    write_manifest_atomic(run_manifest_path, summary.to_dict())
    return summary


__all__ = ["run_free_data_collectors"]
