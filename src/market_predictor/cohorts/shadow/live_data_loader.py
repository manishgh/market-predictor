"""Strictly causal free-feed, membership, exclusion, and live-input orchestrator for shadow scoring."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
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
    _clean_text,
    classify_overnight_earnings_binary,
    compute_ticker_technical_metrics,
    is_binary_biotech_stock,
    summarize_causal_news_by_ticker,
)
from market_predictor.cohorts.shadow.live_risk_guards_loader import (
    MAX_FINRA_SI_STALENESS_DAYS,
    MAX_MACRO_STALENESS_DAYS,
    LiveMacroState,
    load_live_finra_dtc,
    load_live_macro_state,
)
from market_predictor.cohorts.shadow.market_context import nightly_context, observed_industries
from market_predictor.core.calendar import get_xnys_calendar, resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.live_cohorts import LiveSecCorpus, load_local_causal_sec_corpus
from market_predictor.universe.exclusions import SecurityExclusionRegistry
from market_predictor.universe.sectors import UNKNOWN_SECTOR

FREE_FEEDS_FINVIZ_DIR: Final[Path] = Path("data/raw/free_feeds/finviz_screener")
FINVIZ_FILENAMES: Final[tuple[str, ...]] = ("screener_snapshot.parquet", "finviz_screener.parquet")
DEFAULT_SP500_SPANS_PATH: Final[Path] = Path("data/universe/sp500_membership_spans.parquet")
CANONICAL_SP500_ROOT: Final[Path] = Path("data/canonical/index_membership")
UNIVERSE_DIR: Final[Path] = Path("data/universe")

LiveBarsFetcher = Callable[[Sequence[str], date], Any]
LiveNewsFetcher = Callable[[Sequence[str], date], Any]


@dataclass(frozen=True, slots=True)
class LiveSnapshotInputs:
    """Complete bundle of causal live inputs for scoring all three cohorts on ``decision_date``."""

    decision_date: date
    intended_entry_date: date
    prior_session_date: date
    session_after_entry_date: date
    screener_df: pd.DataFrame
    screener_audit: dict[str, Any]
    sp500_tickers: frozenset[str]
    sp500_meta: dict[str, dict[str, str]]
    excluded_tickers: frozenset[str]
    exclusions_sha256: str | None
    macro_state: LiveMacroState
    finra_dtc_by_symbol: dict[str, float]
    finra_dtc_veto_symbols: frozenset[str]
    finra_audit: dict[str, Any]
    metrics_by_ticker: dict[str, LiveTickerMetrics]
    news_by_ticker: dict[str, LiveNewsSummary]
    bars_source: str
    bars_audit: dict[str, Any]
    news_source: str = "injected_or_empty"
    news_audit: dict[str, Any] | None = None
    bars_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    sec_corpus: LiveSecCorpus | None = None
    market_by_ticker: dict[str, dict[str, Any]] = field(default_factory=dict)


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
    finviz_parquet: Path | None = None,
    finviz_df: pd.DataFrame | None = None,
    next_entry_open_utc: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and normalize the Finviz Elite screener frame strictly pre-entry for ``decision_date``."""
    source_path: Path | None = None
    source_sha: str | None = None
    if finviz_df is not None:
        raw_df = finviz_df.copy()
    else:
        if finviz_parquet is not None:
            source_path = (
                finviz_parquet if finviz_parquet.is_absolute() else resolve_relocatable_path(root, finviz_parquet)
            )
            if not source_path.is_file():
                raise DataReadinessError(f"Finviz screener parquet not found: {source_path}")
        else:
            source_path = _find_latest_finviz_parquet(root, decision_date)
        if source_path is None:
            return pd.DataFrame(columns=["ticker"]), {"available": False, "source_path": None, "sha256": None, "rows": 0}
        raw_df = cast(Any, pq).read_table(source_path, use_threads=False).to_pandas()
        source_sha = file_sha256(source_path)

    if raw_df.empty:
        return pd.DataFrame(columns=["ticker"]), {
            "available": False,
            "source_path": source_path.as_posix() if source_path else None,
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
        "source_path": source_path.as_posix() if source_path else "injected",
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


def _resolve_sp500_membership_path(root: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        resolved = explicit if explicit.is_absolute() else resolve_relocatable_path(root, explicit)
        if not resolved.is_file():
            raise DataReadinessError(f"S&P 500 membership parquet not found: {resolved}")
        return resolved
    if (root / DEFAULT_SP500_SPANS_PATH).is_file():
        return root / DEFAULT_SP500_SPANS_PATH
    for base, pat in (
        (resolve_relocatable_path(root, CANONICAL_SP500_ROOT), "sp500_memberships_*/memberships.parquet"),
        (root / UNIVERSE_DIR, "sp500_point_in_time_*.parquet"),
    ):
        if base.is_dir() and (hits := sorted(base.glob(pat))):
            return hits[-1]
    return None


def load_sp500_membership(
    root: Path,
    decision_date: date,
    *,
    membership_parquet: Path | None = None,
    sp500_tickers: Collection[str] | None = None,
) -> tuple[frozenset[str], dict[str, dict[str, str]]]:
    """Load point-in-time active S&P 500 constituents on ``decision_date``."""
    if sp500_tickers is not None:
        cleaned = frozenset(str(tk).strip().upper() for tk in sp500_tickers if str(tk).strip())
        return cleaned, {
            tk: {"security_id": f"ticker:{tk}", "sector": UNKNOWN_SECTOR, "industry": UNKNOWN_SECTOR}
            for tk in cleaned
        }
    path = _resolve_sp500_membership_path(root, membership_parquet)
    if path is None:
        return frozenset(), {}
    df = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    if df.empty:
        return frozenset(), {}
    tk_col = "ticker" if "ticker" in df.columns else ("symbol" if "symbol" in df.columns else None)
    if tk_col is None:
        raise DataReadinessError(f"S&P 500 membership file missing ticker/symbol column: {path}")

    cutoff_utc = resolve_xnys_session_clock(decision_date).session_close_utc.astimezone(UTC)
    mask = pd.Series(True, index=df.index)
    if "available_at_utc" in df.columns:
        avail = pd.to_datetime(df["available_at_utc"], utc=True, errors="coerce")
        mask &= avail.notna() & (avail <= pd.Timestamp(cutoff_utc))
    if "effective_from_utc" in df.columns:
        ef_from = pd.to_datetime(df["effective_from_utc"], utc=True, errors="coerce")
        mask &= ef_from.notna() & (ef_from <= pd.Timestamp(cutoff_utc))
    elif "start_date" in df.columns or "valid_from" in df.columns:
        col = "start_date" if "start_date" in df.columns else "valid_from"
        d_from = pd.to_datetime(df[col], errors="coerce").dt.date
        mask &= d_from.notna() & (d_from <= decision_date)
    if "effective_to_utc" in df.columns:
        ef_to = pd.to_datetime(df["effective_to_utc"], utc=True, errors="coerce")
        mask &= ef_to.isna() | (ef_to > pd.Timestamp(cutoff_utc))
    elif "end_date" in df.columns or "valid_to" in df.columns:
        col = "end_date" if "end_date" in df.columns else "valid_to"
        d_to = pd.to_datetime(df[col], errors="coerce").dt.date
        mask &= d_to.isna() | (d_to >= decision_date)

    meta: dict[str, dict[str, str]] = {}
    for row in df.loc[mask].to_dict(orient="records"):
        if not (tk := _clean_text(row.get(tk_col))):
            continue
        tk_up = tk.upper()
        meta[tk_up] = {
            "security_id": _clean_text(row.get("security_id")) or f"ticker:{tk_up}",
            "sector": _clean_text(row.get("sector")) or UNKNOWN_SECTOR,
            "industry": _clean_text(row.get("industry")) or UNKNOWN_SECTOR,
        }
    return frozenset(meta.keys()), meta


def _resolve_bars_input(
    *,
    decision_date: date,
    bars_df: pd.DataFrame | None,
    fetch_live_bars: bool,
    bars_fetcher: LiveBarsFetcher | None,
    req_syms: Sequence[str],
) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    if bars_df is not None:
        return bars_df, "injected", {"bars_source": "injected", "batches_attempted": 0, "batches_failed": 0}
    if not fetch_live_bars or bars_fetcher is None:
        status = "disabled_offline" if not fetch_live_bars else "bars_fetcher_not_configured"
        return pd.DataFrame(), status, {"bars_source": status, "batches_attempted": 0, "batches_failed": 0}
    fetched = bars_fetcher(req_syms, decision_date)
    if isinstance(fetched, pd.DataFrame):
        src = "alpaca_sip" if not fetched.empty else "alpaca_sip_empty"
        return fetched, src, {"bars_source": src, "batches_attempted": 1, "batches_failed": 0}
    if hasattr(fetched, "bars_df") and hasattr(fetched, "to_audit_dict"):
        audit_dict = dict(fetched.to_audit_dict())
        return cast(pd.DataFrame, fetched.bars_df), str(audit_dict.get("bars_source", "alpaca_sip")), audit_dict
    if isinstance(fetched, tuple) and len(fetched) == 2 and isinstance(fetched[0], pd.DataFrame) and isinstance(fetched[1], Mapping):
        return fetched[0], str(fetched[1].get("bars_source", "alpaca_sip")), dict(fetched[1])
    raise TypeError(f"Unsupported bars_fetcher return type: {type(fetched).__name__}")


def _coerce_news_records(items: Sequence[Any]) -> tuple[NewsArticleRecord, ...]:
    out: list[NewsArticleRecord] = []
    for item in items:
        if isinstance(item, NewsArticleRecord):
            out.append(item)
        else:
            out.append(NewsArticleRecord(
                event_id=str(item.event_id), ticker=str(item.ticker), headline=str(item.headline),
                summary=str(item.summary), available_at_utc=item.available_at_utc, source=str(item.source),
                first_observed_utc=getattr(item, "first_observed_utc", None),
                relation_channel=str(getattr(item, "relation_channel", "direct_issuer")),
            ))
    return tuple(out)


def _resolve_news_input(
    *,
    decision_date: date,
    news_articles: Sequence[NewsArticleRecord],
    fetch_live_news: bool,
    news_fetcher: LiveNewsFetcher | None,
    req_syms: Sequence[str],
) -> tuple[Sequence[NewsArticleRecord], str, dict[str, Any]]:
    if news_articles:
        return news_articles, "injected", {"news_source": "injected", "articles_returned": len(news_articles)}
    if not fetch_live_news:
        return (), "disabled_offline", {"news_source": "disabled_offline", "articles_returned": 0}
    if news_fetcher is None:
        raise DataReadinessError("Requested live news source is not configured.")
    fetched = news_fetcher(req_syms, decision_date)
    if hasattr(fetched, "articles") and hasattr(fetched, "to_audit_dict"):
        audit_dict = dict(fetched.to_audit_dict())
        if audit_dict.get("batches_failed") or audit_dict.get("news_source") in {"alpaca_news_failed", "alpaca_credentials_missing"}:
            raise DataReadinessError(f"Incomplete Alpaca news coverage ({audit_dict.get('news_source')}).")
        return _coerce_news_records(fetched.articles), str(audit_dict.get("news_source", "alpaca_news")), audit_dict
    if isinstance(fetched, Sequence):
        coerced = _coerce_news_records(fetched)
        src = "alpaca_news" if coerced else "alpaca_news_empty"
        return coerced, src, {"news_source": src, "articles_returned": len(coerced)}
    raise TypeError(f"Unsupported news_fetcher return type: {type(fetched).__name__}")


def load_live_snapshot_inputs(
    root: Path,
    *,
    decision_date: date,
    max_finra_days_to_cover: float | None = 10.0,
    exclusions_path: Path | None = None,
    fetch_live_bars: bool = False,
    bars_fetcher: LiveBarsFetcher | None = None,
    fetch_live_news: bool = False,
    news_fetcher: LiveNewsFetcher | None = None,
    finviz_parquet: Path | None = None,
    finviz_df: pd.DataFrame | None = None,
    bars_df: pd.DataFrame | None = None,
    sp500_membership_parquet: Path | None = None,
    sp500_tickers: Collection[str] | None = None,
    short_interest_parquet: Path | None = None,
    short_interest_df: pd.DataFrame | None = None,
    vix_parquet: Path | None = None,
    macro_override: LiveMacroState | None = None,
    news_articles: Sequence[NewsArticleRecord] = (),
    sec_corpus: LiveSecCorpus | None = None,
) -> LiveSnapshotInputs:
    """Load all causal live data sources needed to score all 3 cohorts on ``decision_date``."""
    clock = resolve_xnys_session_clock(decision_date)
    cal = get_xnys_calendar()
    prior_session = pd.Timestamp(cal.previous_session(pd.Timestamp(decision_date))).date()
    session_after_entry = pd.Timestamp(cal.next_session(pd.Timestamp(clock.next_tradable_session))).date()

    screener_df, screener_audit = load_finviz_screener(
        root, decision_date, finviz_parquet=finviz_parquet, finviz_df=finviz_df,
        next_entry_open_utc=clock.next_tradable_open_utc.astimezone(UTC),
    )
    excluded_tickers, exclusions_sha = load_active_exclusions(root, decision_date, exclusions_path=exclusions_path)
    sp500_set, sp500_meta = load_sp500_membership(
        root, decision_date, membership_parquet=sp500_membership_parquet, sp500_tickers=sp500_tickers
    )
    macro_state = load_live_macro_state(root, decision_date, vix_parquet=vix_parquet, macro_override=macro_override)
    finra_dtc, finra_vetoes, finra_audit = load_live_finra_dtc(
        root, decision_date, max_days_to_cover=max_finra_days_to_cover,
        short_interest_parquet=short_interest_parquet, short_interest_df=short_interest_df,
    )

    req_syms = sorted(sp500_set - excluded_tickers)
    if not screener_df.empty and "market_cap_usd" in screener_df.columns:
        mc_mask = pd.to_numeric(screener_df["market_cap_usd"], errors="coerce") >= 1_500_000_000.0
        req_syms.extend(screener_df.loc[mc_mask, "ticker"].astype(str).tolist())
    resolved_bars, bars_source, bars_audit = _resolve_bars_input(
        decision_date=decision_date, bars_df=bars_df, fetch_live_bars=fetch_live_bars, bars_fetcher=bars_fetcher, req_syms=req_syms)
    cutoff = clock.session_close_utc.astimezone(UTC)
    if "available_at_utc" in resolved_bars.columns:
        resolved_bars = available_daily_bars(resolved_bars, cutoff)
    resolved_news, news_source, news_audit = _resolve_news_input(
        decision_date=decision_date, news_articles=news_articles, fetch_live_news=fetch_live_news,
        news_fetcher=news_fetcher, req_syms=req_syms)
    resolved_corpus = sec_corpus
    if resolved_corpus is None and not resolved_bars.empty:
        sym_col = "symbol" if "symbol" in resolved_bars.columns else ("ticker" if "ticker" in resolved_bars.columns else None)
        bar_syms = set(resolved_bars[sym_col].astype(str).tolist()) if sym_col is not None else set()
        resolved_corpus = load_local_causal_sec_corpus(root, decision_date, symbols=set(req_syms) | bar_syms)
    raw_news = summarize_causal_news_by_ticker(resolved_news, decision_cutoff_utc=cutoff)
    industries = observed_industries(screener_df, cutoff)
    if not industries and finviz_df is None and finviz_parquet is None:
        previous, _ = load_finviz_screener(root, prior_session)
        industries = observed_industries(previous, cutoff)
    news = enrich_news_summaries_with_decay(
        raw_news, bars_df=resolved_bars, industries=industries, decision_date=decision_date, cutoff_utc=cutoff,
    )
    context = nightly_context(resolved_bars, industries, news, prior=prior_session, session=decision_date)
    return LiveSnapshotInputs(
        decision_date, clock.next_tradable_session, prior_session, session_after_entry,
        screener_df, screener_audit, sp500_set, sp500_meta, excluded_tickers, exclusions_sha,
        macro_state, finra_dtc, finra_vetoes, finra_audit,
        compute_ticker_technical_metrics(resolved_bars, decision_date=decision_date), news,
        bars_source, bars_audit, news_source, news_audit, resolved_bars, resolved_corpus, context,
    )


__all__ = [
    "FREE_FEEDS_FINVIZ_DIR", "MAX_FINRA_SI_STALENESS_DAYS", "MAX_MACRO_STALENESS_DAYS",
    "LiveBarsFetcher", "LiveMacroState", "LiveNewsFetcher", "LiveNewsSummary", "LiveSnapshotInputs",
    "LiveTickerMetrics", "classify_overnight_earnings_binary", "compute_ticker_technical_metrics",
    "is_binary_biotech_stock", "load_active_exclusions", "load_finviz_screener",
    "load_live_finra_dtc", "load_live_macro_state", "load_live_snapshot_inputs",
    "load_sp500_membership", "summarize_causal_news_by_ticker",
]
