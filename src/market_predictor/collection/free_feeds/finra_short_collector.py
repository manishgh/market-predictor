"""Atomic collectors for FINRA Reg SHO daily short-sale volume and bi-weekly short interest."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date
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
from market_predictor.sources.finra_short import (
    DEFAULT_REGSHO_PUBLICATION_DELAY_MINUTES,
    FinraShortSource,
)


def collect_finra_daily_short_volume(
    *,
    output_root: Path,
    session_date: date,
    publication_delay_minutes: int = DEFAULT_REGSHO_PUBLICATION_DELAY_MINUTES,
    source: FinraShortSource | None = None,
) -> FeedCollectionResult:
    """Collect one session of FINRA Reg SHO short-sale volume into ``output_root/finra_short/daily_volume/YYYY-MM-DD``."""
    finra = source or FinraShortSource()
    fetched = finra.fetch_daily_short_volume(
        session_date,
        publication_delay_minutes=publication_delay_minutes,
    )
    out_dir = output_root / "finra_short" / "daily_volume" / session_date.isoformat()

    raw_path = out_dir / f"CNMSshvol{session_date.strftime('%Y%m%d')}.txt.gz"
    write_gzip_bytes_atomic(raw_path, fetched.raw_body)

    rows = [record.to_dict() for record in fetched.records]
    frame = pd.DataFrame(
        rows,
        columns=[
            "session_date",
            "symbol",
            "short_volume",
            "short_exempt_volume",
            "total_volume",
            "short_volume_ratio",
            "markets",
            "available_at_utc",
        ],
    )
    parquet_path = out_dir / "daily_short_volume.parquet"
    write_parquet_atomic(parquet_path, frame)

    files = [
        file_artifact_record(raw_path, out_dir),
        file_artifact_record(parquet_path, out_dir, row_count=len(frame)),
    ]
    manifest_path = out_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "finra_short_volume",
        "session_date": session_date.isoformat(),
        "requested_url": fetched.requested_url,
        "observed_at_utc": fetched.observed_at_utc.astimezone(UTC).isoformat(),
        "available_at_utc": fetched.available_at_utc.astimezone(UTC).isoformat(),
        "raw_sha256": fetched.sha256,
        "row_count": len(frame),
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="finra_short_volume",
        status="complete",
        output_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=fetched.observed_at_utc,
        row_count=len(frame),
        details={"available_at_utc": fetched.available_at_utc.isoformat()},
    )


def collect_finra_short_interest(
    *,
    output_root: Path,
    session_date: date,
    symbols: Sequence[str] | None = None,
    settlement_date: date | None = None,
    limit: int = 5000,
    source: FinraShortSource | None = None,
) -> FeedCollectionResult:
    """Collect FINRA bi-weekly equity short interest with dissemination-date provenance."""
    finra = source or FinraShortSource()
    fetched = finra.fetch_short_interest(
        symbols=symbols,
        settlement_date=settlement_date,
        as_of_date=session_date,
        limit=limit,
    )
    out_dir = output_root / "finra_short" / "short_interest" / session_date.isoformat()

    raw_path = out_dir / "equity_short_interest.json.gz"
    write_gzip_bytes_atomic(raw_path, fetched.raw_body)

    rows = [record.to_dict() for record in fetched.records]
    frame = pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "settlement_date",
            "dissemination_date",
            "available_date",
            "current_short_position_quantity",
            "previous_short_position_quantity",
            "average_daily_volume_quantity",
            "days_to_cover_quantity",
            "change_percent",
            "market_class_code",
        ],
    )
    parquet_path = out_dir / "equity_short_interest.parquet"
    write_parquet_atomic(parquet_path, frame)

    settlement_dates = sorted({r.settlement_date.isoformat() for r in fetched.records})
    dissemination_dates = sorted({r.dissemination_date.isoformat() for r in fetched.records})
    files = [
        file_artifact_record(raw_path, out_dir),
        file_artifact_record(parquet_path, out_dir, row_count=len(frame)),
    ]
    manifest_path = out_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "finra_short_interest",
        "snapshot_session_date": session_date.isoformat(),
        "requested_url": fetched.requested_url,
        "observed_at_utc": fetched.observed_at_utc.astimezone(UTC).isoformat(),
        "availability_rule": "available_date == dissemination_date >= settlement_date",
        "settlement_dates": settlement_dates,
        "dissemination_dates": dissemination_dates,
        "raw_sha256": fetched.sha256,
        "row_count": len(frame),
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="finra_short_interest",
        status="complete",
        output_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=fetched.observed_at_utc,
        row_count=len(frame),
        details={
            "settlement_dates": settlement_dates,
            "dissemination_dates": dissemination_dates,
        },
    )


__all__ = [
    "collect_finra_daily_short_volume",
    "collect_finra_short_interest",
]
