"""Immutable daily Finviz Elite screener snapshot collector with strict secret redaction."""

from __future__ import annotations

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
from market_predictor.evidence.hashing import file_sha256
from market_predictor.sources.finviz_screener import FinvizScreenerSource

_SCREENER_COLUMNS = [
    "ticker",
    "company",
    "sector",
    "industry",
    "market_cap_usd",
    "pe_ratio",
    "forward_pe",
    "eps_next_q",
    "eps_surprise_pct",
    "earnings_date",
    "earnings_session",
    "short_float_pct",
    "analyst_recom",
    "target_price",
    "price",
    "volume",
    "observed_at_utc",
    "available_date",
]


def collect_finviz_screener_snapshot(
    *,
    output_root: Path,
    session_date: date,
    view: int = 152,
    filters: str | None = None,
    source: FinvizScreenerSource | None = None,
) -> FeedCollectionResult:
    """Archive one immutable daily Finviz Elite screener snapshot under ``output_root/finviz_screener/YYYY-MM-DD``."""
    resolved = source if source is not None else FinvizScreenerSource.from_settings()
    now_utc = datetime.now(UTC)
    if not resolved.is_configured:
        return FeedCollectionResult(
            feed_name="finviz_screener",
            status="environment_pending",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=now_utc,
            row_count=0,
            reason="FINVIZ_ELITE_AUTH is not configured; Finviz screener archive is environment_pending.",
        )

    out_dir = output_root / "finviz_screener" / session_date.isoformat()
    manifest_path = out_dir / "_manifest.json"
    if manifest_path.is_file():
        return FeedCollectionResult(
            feed_name="finviz_screener",
            status="skipped",
            output_dir=out_dir,
            manifest_path=manifest_path,
            manifest_sha256=file_sha256(manifest_path),
            observed_at_utc=now_utc,
            row_count=0,
            reason=f"Immutable Finviz screener snapshot already archived for {session_date.isoformat()}.",
        )

    fetched = resolved.fetch_screener(view=view, filters=filters)
    raw_gz_path = out_dir / "screener.csv.gz"
    write_gzip_bytes_atomic(raw_gz_path, fetched.raw_body)

    rows = [row.to_dict() for row in fetched.rows]
    frame = pd.DataFrame(rows, columns=_SCREENER_COLUMNS)
    parquet_path = out_dir / "screener_snapshot.parquet"
    write_parquet_atomic(parquet_path, frame)

    earnings_calendar_rows = sum(1 for row in fetched.rows if row.earnings_date is not None)
    files = [
        file_artifact_record(raw_gz_path, out_dir),
        file_artifact_record(parquet_path, out_dir, row_count=len(frame)),
    ]
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "finviz_screener",
        "session_date": session_date.isoformat(),
        "available_date": fetched.available_date.isoformat(),
        "view": fetched.view,
        "requested_url": fetched.redacted_url,
        "observed_at_utc": fetched.observed_at_utc.astimezone(UTC).isoformat(),
        "sha256": fetched.sha256,
        "row_count": len(frame),
        "earnings_calendar_rows": earnings_calendar_rows,
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="finviz_screener",
        status="complete",
        output_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=fetched.observed_at_utc,
        row_count=len(frame),
        details={
            "earnings_calendar_rows": earnings_calendar_rows,
            "raw_sha256": fetched.sha256,
        },
    )


__all__ = ["collect_finviz_screener_snapshot"]
