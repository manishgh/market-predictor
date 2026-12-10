"""Atomic SHA-256-manifested collector for daily CBOE VIX and VIX3M histories."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    FeedCollectionResult,
    file_artifact_record,
    write_bytes_atomic,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.sources.cboe_vix import CboeVixSource

CBOE_FEED_NAME: Final[str] = "cboe_vix"
CBOE_SUBDIR: Final[Path] = Path("macro_regime/cboe")
CBOE_PARQUET_FILENAME: Final[str] = "cboe_daily.parquet"
CBOE_MANIFEST_FILENAME: Final[str] = "_manifest.json"


def collect_cboe_vix(
    *,
    output_root: Path,
    start_date: date | None = None,
    end_date: date | None = None,
    source: CboeVixSource | None = None,
) -> FeedCollectionResult:
    """Collect and merge CBOE VIX + VIX3M daily histories into ``output_root/macro_regime/cboe``.

    Fails closed with ``status="failed"`` on any HTTP or parse error before touching disk so
    any prior ``cboe_daily.parquet`` remains intact.
    """
    resolved_source = source or CboeVixSource()
    try:
        fetched = resolved_source.fetch_daily(start_date=start_date, end_date=end_date)
    except Exception as exc:
        return FeedCollectionResult(
            feed_name=CBOE_FEED_NAME,
            status="failed",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=datetime.now(UTC),
            row_count=0,
            reason=f"{type(exc).__name__}: {exc}",
        )

    frame = fetched.frame
    if frame.empty:
        return FeedCollectionResult(
            feed_name=CBOE_FEED_NAME,
            status="failed",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=fetched.observed_at_utc,
            row_count=0,
            reason="CBOE VIX/VIX3M fetch produced zero rows in requested date range.",
        )

    cboe_dir = output_root / CBOE_SUBDIR
    raw_dir = cboe_dir / "raw"
    vix_raw_path = raw_dir / "VIX_History.csv"
    vix3m_raw_path = raw_dir / "VIX3M_History.csv"
    parquet_path = cboe_dir / CBOE_PARQUET_FILENAME
    manifest_path = cboe_dir / CBOE_MANIFEST_FILENAME

    files: list[dict[str, Any]] = []
    write_bytes_atomic(vix_raw_path, fetched.vix_raw_body)
    files.append(file_artifact_record(vix_raw_path, cboe_dir))

    write_bytes_atomic(vix3m_raw_path, fetched.vix3m_raw_body)
    files.append(file_artifact_record(vix3m_raw_path, cboe_dir))

    write_parquet_atomic(parquet_path, frame)
    files.append(file_artifact_record(parquet_path, cboe_dir, row_count=len(frame)))

    first_session = str(frame["session_date"].iloc[0])
    last_session = str(frame["session_date"].iloc[-1])
    vix_valid_rows = int(frame["vix_close"].notna().sum())
    vix3m_valid_rows = int(frame["vix3m_close"].notna().sum())
    both_valid_rows = int(frame["vix_backwardation"].notna().sum())

    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": CBOE_FEED_NAME,
        "observed_at_utc": fetched.observed_at_utc.astimezone(UTC).isoformat(),
        "history_start": start_date.isoformat() if start_date is not None else None,
        "history_end": end_date.isoformat() if end_date is not None else None,
        "row_count": len(frame),
        "first_session_date": first_session,
        "last_session_date": last_session,
        "vix_valid_rows": vix_valid_rows,
        "vix3m_valid_rows": vix3m_valid_rows,
        "both_valid_rows": both_valid_rows,
        "sources": {
            "VIX": {"url": fetched.vix_url, "raw_sha256": fetched.vix_sha256},
            "VIX3M": {"url": fetched.vix3m_url, "raw_sha256": fetched.vix3m_sha256},
        },
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name=CBOE_FEED_NAME,
        status="complete",
        output_dir=cboe_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=fetched.observed_at_utc,
        row_count=len(frame),
        details={
            "first_session_date": first_session,
            "last_session_date": last_session,
            "both_valid_rows": both_valid_rows,
        },
    )


__all__ = [
    "CBOE_FEED_NAME",
    "CBOE_MANIFEST_FILENAME",
    "CBOE_PARQUET_FILENAME",
    "CBOE_SUBDIR",
    "collect_cboe_vix",
]
