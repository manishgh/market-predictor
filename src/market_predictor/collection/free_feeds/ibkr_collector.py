"""Atomic collectors for IBKR SLB short-borrow availability and optional WSH earnings events."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    FeedCollectionResult,
    file_artifact_record,
    write_gzip_bytes_atomic,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.sources.ibkr_short_and_events import (
    IbkrShortBorrowSource,
    IbkrWshEventsSource,
)

_BORROW_COLUMNS = [
    "symbol",
    "currency",
    "name",
    "conid",
    "isin",
    "rebate_rate_pct",
    "fee_rate_pct",
    "available_shares",
    "available_shares_is_lower_bound",
    "file_timestamp_utc",
    "observed_at_utc",
    "available_date",
]

_WSH_COLUMNS = [
    "symbol",
    "conid",
    "earnings_date",
    "timing",
    "confirmation_status",
    "event_type",
    "observed_at_utc",
    "available_date",
]


def collect_ibkr_short_borrow(
    *,
    output_root: Path,
    session_date: date,
    source: IbkrShortBorrowSource | None = None,
) -> FeedCollectionResult:
    """Collect IBKR public short-stock borrow rates (``usa.txt``) into ``output_root/ibkr_short_borrow/YYYY-MM-DD``."""
    resolved = source if source is not None else IbkrShortBorrowSource.from_settings()
    fetched = resolved.fetch_usa_shortstock()
    out_dir = output_root / "ibkr_short_borrow" / session_date.isoformat()

    raw_gz_path = out_dir / "usa.txt.gz"
    write_gzip_bytes_atomic(raw_gz_path, fetched.raw_body)

    rows = [record.to_dict() for record in fetched.records]
    frame = pd.DataFrame(rows, columns=_BORROW_COLUMNS)
    parquet_path = out_dir / "short_borrow.parquet"
    write_parquet_atomic(parquet_path, frame)

    files = [
        file_artifact_record(raw_gz_path, out_dir),
        file_artifact_record(parquet_path, out_dir, row_count=len(frame)),
    ]
    manifest_path = out_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "ibkr_short_borrow",
        "session_date": session_date.isoformat(),
        "available_date": fetched.available_date.isoformat(),
        "ftp_host": fetched.ftp_host,
        "filename": fetched.filename,
        "file_timestamp_utc": fetched.file_timestamp_utc.isoformat() if fetched.file_timestamp_utc else None,
        "observed_at_utc": fetched.observed_at_utc.astimezone(UTC).isoformat(),
        "raw_sha256": fetched.sha256,
        "row_count": len(frame),
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="ibkr_short_borrow",
        status="complete",
        output_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=fetched.observed_at_utc,
        row_count=len(frame),
        details={"ftp_host": fetched.ftp_host},
    )


def collect_ibkr_wsh_events(
    *,
    output_root: Path,
    session_date: date,
    conids: Sequence[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    source: IbkrWshEventsSource | None = None,
) -> FeedCollectionResult:
    """Collect optional IBKR WSH confirmed earnings calendar; return ``environment_pending`` if Gateway unset."""
    resolved = source if source is not None else IbkrWshEventsSource.from_settings()
    now_utc = datetime.now(UTC)
    if not resolved.is_configured:
        return FeedCollectionResult(
            feed_name="ibkr_wsh_events",
            status="environment_pending",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=now_utc,
            row_count=0,
            reason="IBKR_GATEWAY_URL is not configured; WSH earnings event collection is environment_pending.",
        )

    fetched = resolved.fetch_earnings_events(
        conids=conids,
        start_date=start_date,
        end_date=end_date,
    )
    out_dir = output_root / "ibkr_wsh_events" / session_date.isoformat()

    raw_gz_path = out_dir / "wsh_events.json.gz"
    write_gzip_bytes_atomic(raw_gz_path, fetched.raw_body)

    rows = [event.to_dict() for event in fetched.events]
    frame = pd.DataFrame(rows, columns=_WSH_COLUMNS)
    parquet_path = out_dir / "wsh_earnings_events.parquet"
    write_parquet_atomic(parquet_path, frame)

    confirmed_count = sum(1 for event in fetched.events if event.confirmation_status == "CONFIRMED")
    files = [
        file_artifact_record(raw_gz_path, out_dir),
        file_artifact_record(parquet_path, out_dir, row_count=len(frame)),
    ]
    manifest_path = out_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "ibkr_wsh_events",
        "session_date": session_date.isoformat(),
        "available_date": fetched.available_date.isoformat(),
        "requested_url": fetched.requested_url,
        "observed_at_utc": fetched.observed_at_utc.astimezone(UTC).isoformat(),
        "raw_sha256": fetched.sha256,
        "row_count": len(frame),
        "confirmed_events": confirmed_count,
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="ibkr_wsh_events",
        status="complete",
        output_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=fetched.observed_at_utc,
        row_count=len(frame),
        details={"confirmed_events": confirmed_count},
    )


__all__ = [
    "collect_ibkr_short_borrow",
    "collect_ibkr_wsh_events",
]
