"""Atomic collectors for FRED macro series and macro-regime Alpaca SIP daily ETF bars."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import pandas as pd

from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    FeedCollectionResult,
    file_artifact_record,
    write_bytes_atomic,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured
from market_predictor.sources.fred_macro import FredMacroSource


def collect_fred_macro_series(
    *,
    output_root: Path,
    series_ids: Sequence[str],
    start_date: date,
    end_date: date | None = None,
    publication_lag_sessions: int = 1,
    source: FredMacroSource | None = None,
) -> FeedCollectionResult:
    """Collect FRED macro series raw bytes, causal parquet tables, and SHA-256 manifest."""
    macro_dir = output_root / "macro_regime" / "fred"
    raw_dir = macro_dir / "raw"
    fred = source or FredMacroSource.from_settings()
    observed_at = datetime.now(UTC)

    all_rows: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    series_meta: dict[str, Any] = {}

    for series_id in series_ids:
        result = fred.fetch_series(
            series_id,
            start_date=start_date,
            end_date=end_date,
            publication_lag_sessions=publication_lag_sessions,
        )
        observed_at = max(observed_at, result.observed_at_utc)
        ext = "json" if result.source_mode == "fred_api" else "csv"
        raw_path = raw_dir / f"{result.series_id}.{ext}"
        write_bytes_atomic(raw_path, result.raw_body)
        files.append(file_artifact_record(raw_path, macro_dir))

        series_rows = [obs.to_dict() for obs in result.observations]
        all_rows.extend(series_rows)
        series_frame = pd.DataFrame(
            series_rows,
            columns=["series_id", "observation_date", "available_date", "value", "realtime_start"],
        )
        parquet_path = macro_dir / f"{result.series_id.lower()}.parquet"
        write_parquet_atomic(parquet_path, series_frame)
        files.append(file_artifact_record(parquet_path, macro_dir, row_count=len(series_frame)))
        series_meta[result.series_id] = {
            "source_mode": result.source_mode,
            "requested_url": result.requested_url,
            "raw_sha256": result.sha256,
            "publication_lag_sessions": result.publication_lag_sessions,
            "row_count": len(series_frame),
            "min_observation_date": str(series_frame["observation_date"].min()) if len(series_frame) else None,
            "max_observation_date": str(series_frame["observation_date"].max()) if len(series_frame) else None,
            "max_available_date": str(series_frame["available_date"].max()) if len(series_frame) else None,
        }

    combined = pd.DataFrame(
        all_rows,
        columns=["series_id", "observation_date", "available_date", "value", "realtime_start"],
    )
    if len(combined):
        combined = combined.sort_values(["series_id", "observation_date"]).reset_index(drop=True)
    combined_path = macro_dir / "fred_macro_observations.parquet"
    write_parquet_atomic(combined_path, combined)
    files.append(file_artifact_record(combined_path, macro_dir, row_count=len(combined)))

    manifest_path = macro_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "fred_macro",
        "observed_at_utc": observed_at.astimezone(UTC).isoformat(),
        "history_start": start_date.isoformat(),
        "history_end": end_date.isoformat() if end_date is not None else None,
        "publication_lag_sessions": publication_lag_sessions,
        "row_count": len(combined),
        "series": series_meta,
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="fred_macro",
        status="complete",
        output_dir=macro_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=observed_at,
        row_count=len(combined),
        details={"series_count": len(series_meta)},
    )


def collect_macro_etf_bars(
    *,
    output_root: Path,
    tickers: Sequence[str],
    start_date: date,
    end_date: date | None = None,
    alpaca_source: AlpacaSource | None = None,
) -> FeedCollectionResult:
    """Collect daily SIP bars for macro ETFs (HYG, IEF, RSP, SPY, SGOV) into ``output_root/macro_regime/etfs``."""
    observed_at = datetime.now(UTC)
    resolved_alpaca = alpaca_source if alpaca_source is not None else build_alpaca_source_if_configured()
    if resolved_alpaca is None:
        return FeedCollectionResult(
            feed_name="macro_etfs",
            status="environment_pending",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=observed_at,
            row_count=0,
            reason="ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not configured; macro ETF bars skipped honestly.",
        )

    etf_dir = output_root / "macro_regime" / "etfs"
    start_utc = datetime.combine(start_date, time(0, 0), tzinfo=UTC)
    end_utc = (
        datetime.combine(end_date, time(23, 59, 59), tzinfo=UTC)
        if end_date is not None
        else observed_at
    )

    frames: list[pd.DataFrame] = []
    files: list[dict[str, Any]] = []
    ticker_meta: dict[str, Any] = {}

    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        bars = resolved_alpaca.fetch_daily_bars(ticker, start_utc, end_utc)
        if bars.empty:
            norm = pd.DataFrame(
                columns=["symbol", "session_date", "available_date", "open", "high", "low", "close", "volume"]
            )
        else:
            norm = bars.copy()
            norm["symbol"] = ticker
            norm["session_date"] = pd.to_datetime(norm["date"]).dt.strftime("%Y-%m-%d")
            norm["available_date"] = norm["session_date"]
            norm = norm[
                ["symbol", "session_date", "available_date", "open", "high", "low", "close", "volume"]
            ].sort_values("session_date").reset_index(drop=True)
        ticker_path = etf_dir / f"{ticker.lower()}_daily.parquet"
        write_parquet_atomic(ticker_path, norm)
        files.append(file_artifact_record(ticker_path, etf_dir, row_count=len(norm)))
        frames.append(norm)
        ticker_meta[ticker] = {
            "row_count": len(norm),
            "first_session_date": str(norm["session_date"].iloc[0]) if len(norm) else None,
            "last_session_date": str(norm["session_date"].iloc[-1]) if len(norm) else None,
        }

    combined = (
        pd.concat(frames, ignore_index=True).sort_values(["symbol", "session_date"]).reset_index(drop=True)
        if frames
        else pd.DataFrame(
            columns=["symbol", "session_date", "available_date", "open", "high", "low", "close", "volume"]
        )
    )
    combined_path = etf_dir / "macro_etf_daily_bars.parquet"
    write_parquet_atomic(combined_path, combined)
    files.append(file_artifact_record(combined_path, etf_dir, row_count=len(combined)))

    manifest_path = etf_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "macro_etfs",
        "observed_at_utc": observed_at.astimezone(UTC).isoformat(),
        "history_start": start_date.isoformat(),
        "history_end": end_date.isoformat() if end_date is not None else None,
        "row_count": len(combined),
        "tickers": ticker_meta,
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="macro_etfs",
        status="complete",
        output_dir=etf_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=observed_at,
        row_count=len(combined),
        details={"ticker_count": len(ticker_meta)},
    )


__all__ = [
    "collect_fred_macro_series",
    "collect_macro_etf_bars",
]
