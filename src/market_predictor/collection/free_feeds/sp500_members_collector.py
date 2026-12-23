"""Save tonight's S&P 500 list. A list that is already out of date is refused, so a later run tries again."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final

from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    FeedCollectionResult,
    file_artifact_record,
    write_bytes_atomic,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.spy_holdings import SPY_HOLDINGS_URL, SpyHoldingsSource
from market_predictor.universe.index_members import INDEX_MEMBERS_FILE, INDEX_MEMBERS_FOLDER, oldest_usable_day

FEED_NAME: Final = "sp500_members"


def collect_sp500_members(
    *, output_root: Path, session_date: date, source: SpyHoldingsSource | None = None,
) -> FeedCollectionResult:
    fetched = (source or SpyHoldingsSource()).fetch()
    if not oldest_usable_day(session_date) <= fetched.as_of <= session_date:
        raise DataReadinessError(f"the SPY holdings file describes {fetched.as_of}, which does not fit {session_date}")
    folder = output_root / INDEX_MEMBERS_FOLDER / session_date.isoformat()
    raw, table = folder / "spy_holdings.xlsx", folder / INDEX_MEMBERS_FILE
    write_bytes_atomic(raw, fetched.raw_body)
    write_parquet_atomic(table, fetched.members.assign(
        as_of_date=fetched.as_of.isoformat(), observed_at_utc=fetched.observed_at_utc.isoformat(),
    ))
    manifest = folder / "_manifest.json"
    manifest_sha256 = write_manifest_atomic(manifest, {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA, "feed_name": FEED_NAME, "session_date": session_date.isoformat(),
        "as_of_date": fetched.as_of.isoformat(), "observed_at_utc": fetched.observed_at_utc.isoformat(),
        "requested_url": SPY_HOLDINGS_URL, "row_count": len(fetched.members),
        "files": [file_artifact_record(table, folder, row_count=len(fetched.members)), file_artifact_record(raw, folder)],
    })
    return FeedCollectionResult(
        feed_name=FEED_NAME, status="complete", output_dir=folder, manifest_path=manifest, manifest_sha256=manifest_sha256,
        observed_at_utc=fetched.observed_at_utc, row_count=len(fetched.members),
        details={"as_of_date": fetched.as_of.isoformat()},
    )


__all__ = ["collect_sp500_members"]
