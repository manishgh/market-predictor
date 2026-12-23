"""Strictly causal free-feed, membership, exclusion, and live-input orchestrator for shadow scoring."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.live_catalyst_decay import available_daily_bars, enrich_news_summaries_with_decay
from market_predictor.cohorts.shadow.live_market_metrics import (
    LiveNewsSummary,
    LiveTickerMetrics,
    compute_ticker_technical_metrics,
    summarize_causal_news_by_ticker,
)
from market_predictor.cohorts.shadow.live_risk_guards_loader import (
    LiveMacroState,
    load_live_finra_dtc,
    load_live_macro_state,
)
from market_predictor.core.calendar import get_xnys_calendar, resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.sec_live_store import (
    LiveSecCorpus,
    SecStoreStatus,
    load_live_sec_corpus,
    read_sec_store_status,
)
from market_predictor.universe.exclusions import SecurityExclusionRegistry
from market_predictor.universe.index_members import IndexMembers, load_index_members

FREE_FEEDS_DIR: Final[Path] = Path("data/raw/free_feeds")
FREE_FEEDS_FINVIZ_DIR: Final[Path] = FREE_FEEDS_DIR / "finviz_screener"
FINVIZ_FILENAMES: Final[tuple[str, ...]] = ("screener_snapshot.parquet", "finviz_screener.parquet")

LiveBarsFetcher = Callable[[Sequence[str], date], Any]
LiveNewsFetcher = Callable[[Sequence[str], date], Any]


@dataclass(frozen=True, slots=True)
class LiveSnapshotInputs:
    """Everything the live score may use, all known by the ``decision_date`` close."""

    decision_date: date
    intended_entry_date: date
    session_after_entry_date: date
    screener_df: pd.DataFrame
    screener_day: date | None
    industries: dict[str, str]
    sp500: IndexMembers
    excluded_tickers: frozenset[str]
    exclusions_sha256: str | None
    macro_state: LiveMacroState
    finra_dtc_by_symbol: dict[str, float]
    finra_dtc_veto_symbols: frozenset[str]
    metrics_by_ticker: dict[str, LiveTickerMetrics]
    news_by_ticker: dict[str, LiveNewsSummary]
    symbols_requested: int
    bars_df: pd.DataFrame
    bars_audit: dict[str, Any]
    news_audit: dict[str, Any]
    sec_corpus: LiveSecCorpus
    sec_problems: tuple[str, ...]
    sec_audit: dict[str, Any]


def _find_latest_finviz_parquet(root: Path, decision_date: date) -> Path | None:
    base = resolve_relocatable_path(root, FREE_FEEDS_FINVIZ_DIR)
    if not base.is_dir():
        return None
    cutoff_iso = decision_date.isoformat()
    hits = [
        sub / fname
        for sub in sorted(base.iterdir())
        if sub.is_dir() and len(sub.name) == 10 and sub.name <= cutoff_iso
        for fname in FINVIZ_FILENAMES
        if (sub / fname).is_file()
    ]
    return hits[-1] if hits else None


def load_finviz_screener(
    root: Path,
    decision_date: date,
    *,
    next_entry_open_utc: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and normalize the Finviz Elite screener frame strictly pre-entry for ``decision_date``."""
    source_path = _find_latest_finviz_parquet(root, decision_date)
    if source_path is None:
        return pd.DataFrame(columns=["ticker"]), {"available": False, "source_path": None, "sha256": None, "rows": 0}
    raw_df: pd.DataFrame = cast(Any, pq).read_table(source_path, use_threads=False).to_pandas()
    source_sha = file_sha256(source_path)

    if raw_df.empty:
        return pd.DataFrame(columns=["ticker"]), {
            "available": False,
            "source_path": source_path.as_posix(),
            "sha256": source_sha,
            "rows": 0,
        }
    df = raw_df.copy()
    if "ticker" not in df.columns and "symbol" in df.columns:
        df["ticker"] = df["symbol"]
    if "ticker" not in df.columns:
        raise DataReadinessError("Finviz screener frame missing required ticker/symbol column")
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df.loc[df["ticker"].ne("") & df["ticker"].ne("NAN")].copy()

    if next_entry_open_utc is not None and "observed_at_utc" in df.columns:
        obs = pd.to_datetime(df["observed_at_utc"], utc=True, errors="coerce")
        if bool(obs.isna().any()):
            raise DataReadinessError("Finviz screener contains rows with missing or invalid observed_at_utc")
        if bool((obs >= pd.Timestamp(next_entry_open_utc)).any()):
            raise DataReadinessError(
                f"Finviz screener contains rows observed at/after intended_entry_open_utc ({next_entry_open_utc.isoformat()})"
            )

    if "market_cap_usd" not in df.columns and "market_cap" in df.columns:
        df["market_cap_usd"] = df["market_cap"]
    scaled_from_millions = False
    if "market_cap_usd" in df.columns:
        mc = pd.to_numeric(df["market_cap_usd"], errors="coerce")
        pos_mc = mc.loc[mc.notna() & (mc > 0.0)]
        if not pos_mc.empty and float(pos_mc.max()) <= 10_000_000.0 and float(pos_mc.median()) <= 100_000.0:
            mc, scaled_from_millions = mc * 1_000_000.0, True
        df["market_cap_usd"] = mc

    df = df.drop_duplicates(subset=["ticker"], keep="first").reset_index(drop=True)
    return df, {
        "available": True,
        "source_path": source_path.as_posix(),
        "sha256": source_sha,
        "rows": int(len(df)),
        "market_cap_unit_scaled_from_millions": scaled_from_millions,
    }


def load_active_exclusions(
    root: Path, decision_date: date, *, exclusions_path: Path | None = None
) -> tuple[frozenset[str], str | None]:
    """Load strictly causal forward security exclusions (``excluded_from_date <= decision_date``)."""
    registry = SecurityExclusionRegistry.from_path(root, exclusions_path)
    return frozenset(registry.active_tickers(decision_date)), registry.config_sha256


def _news_records(items: Sequence[Any]) -> tuple[NewsArticleRecord, ...]:
    return tuple(
        item if isinstance(item, NewsArticleRecord) else NewsArticleRecord(
            event_id=str(item.event_id), ticker=str(item.ticker), headline=str(item.headline), summary=str(item.summary),
            available_at_utc=item.available_at_utc, source=str(item.source),
            first_observed_utc=getattr(item, "first_observed_utc", None),
            relation_channel=str(getattr(item, "relation_channel", "direct_issuer")),
        )
        for item in items
    )


def _fetch_bars(fetcher: LiveBarsFetcher | None, symbols: Sequence[str], day: date) -> tuple[pd.DataFrame, dict[str, Any]]:
    if fetcher is None:
        raise DataReadinessError("no price source is configured")
    fetched = fetcher(symbols, day)  # a few symbols fail every night; the share of stocks with a bar decides
    return cast(pd.DataFrame, fetched.bars_df), dict(fetched.to_audit_dict())


def _fetch_news(fetcher: LiveNewsFetcher | None, symbols: Sequence[str], day: date) -> tuple[tuple[NewsArticleRecord, ...], dict[str, Any]]:
    if fetcher is None:
        raise DataReadinessError("no news source is configured")
    fetched = fetcher(symbols, day)
    audit = dict(fetched.to_audit_dict())
    if audit.get("batches_failed") or audit.get("news_source") in {"alpaca_news_failed", "alpaca_credentials_missing"}:
        raise DataReadinessError(f"news is incomplete ({audit.get('news_source')})")
    return _news_records(fetched.articles), audit


def _sec_inputs(root: Path, day: date, symbols: Collection[str]) -> tuple[LiveSecCorpus, tuple[str, ...], dict[str, Any]]:
    status: SecStoreStatus = read_sec_store_status(root)
    audit = {
        "checked_for": status.session_date.isoformat(), "completed_at_utc": status.completed_at_utc.isoformat(),
        "companies_requested": status.issuers_requested, "companies_checked": status.issuers_checked,
        "companies_awaiting_facts": status.issuers_awaiting_facts,
        "companies_without_latest_numbers": status.issuers_without_latest_numbers,
    }
    return load_live_sec_corpus(root, day, symbols=symbols), tuple(status.problems(day)), audit


def load_live_snapshot_inputs(
    root: Path,
    *,
    decision_date: date,
    max_finra_days_to_cover: float | None = 10.0,
    exclusions_path: Path | None = None,
    bars_fetcher: LiveBarsFetcher | None = None,
    news_fetcher: LiveNewsFetcher | None = None,
    bars_df: pd.DataFrame | None = None,
    news_articles: Sequence[NewsArticleRecord] | None = None,
) -> LiveSnapshotInputs:
    """Load every live input. The caller decides, from the dates and counts returned, whether it is fresh enough."""
    clock = resolve_xnys_session_clock(decision_date)
    after_entry = pd.Timestamp(get_xnys_calendar().next_session(pd.Timestamp(clock.next_tradable_session))).date()
    cutoff = clock.session_close_utc.astimezone(UTC)
    entry_open = clock.next_tradable_open_utc.astimezone(UTC)
    screener, screener_audit = load_finviz_screener(root, decision_date, next_entry_open_utc=entry_open)
    source = screener_audit.get("source_path")
    excluded, exclusions_sha = load_active_exclusions(root, decision_date, exclusions_path=exclusions_path)
    sp500 = load_index_members(resolve_relocatable_path(root, FREE_FEEDS_DIR), decision_date, known_before=entry_open)
    macro = load_live_macro_state(root, decision_date)
    borrow_days, borrow_vetoes, _ = load_live_finra_dtc(root, decision_date, max_days_to_cover=max_finra_days_to_cover)

    symbols = set(sp500.tickers - excluded)
    if "market_cap_usd" in screener.columns:
        large = pd.to_numeric(screener["market_cap_usd"], errors="coerce") >= 1_500_000_000.0
        symbols |= set(screener.loc[large, "ticker"].astype(str))
    requested = sorted(symbols)
    corpus, sec_problems, sec_audit = _sec_inputs(root, decision_date, requested)
    bars, bars_audit = (bars_df, {}) if bars_df is not None else _fetch_bars(bars_fetcher, requested, decision_date)
    if "available_at_utc" in bars.columns:
        bars = available_daily_bars(bars, cutoff)
    articles, news_audit = (
        (tuple(news_articles), {}) if news_articles is not None else _fetch_news(news_fetcher, requested, decision_date)
    )
    industries = {
        str(t).upper(): str(i).strip() for t, i in zip(screener.get("ticker", ()), screener.get("industry", ()), strict=False)
        if isinstance(i, str) and i.strip()
    }
    news = enrich_news_summaries_with_decay(
        summarize_causal_news_by_ticker(articles, decision_cutoff_utc=cutoff), bars_df=bars, industries=industries,
        decision_date=decision_date, cutoff_utc=cutoff,
    )
    return LiveSnapshotInputs(
        decision_date=decision_date, intended_entry_date=clock.next_tradable_session, session_after_entry_date=after_entry,
        screener_df=screener, screener_day=date.fromisoformat(Path(str(source)).parent.name) if source else None,
        industries=industries, sp500=sp500, excluded_tickers=excluded, exclusions_sha256=exclusions_sha,
        macro_state=macro, finra_dtc_by_symbol=borrow_days, finra_dtc_veto_symbols=borrow_vetoes,
        metrics_by_ticker=compute_ticker_technical_metrics(bars, decision_date=decision_date), news_by_ticker=news,
        symbols_requested=len(requested), bars_df=bars, bars_audit=bars_audit, news_audit=news_audit,
        sec_corpus=corpus, sec_problems=sec_problems, sec_audit=sec_audit,
    )


__all__ = [
    "LiveBarsFetcher", "LiveNewsFetcher", "LiveSnapshotInputs", "load_active_exclusions", "load_finviz_screener",
    "load_live_snapshot_inputs",
]
