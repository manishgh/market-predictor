"""Nightly SEC check for every live company: recent filings always, company facts only after a new report."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Protocol, cast
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.collection.free_feeds.contracts import (
    FeedCollectionResult,
    write_bytes_atomic,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.config import get_settings
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.sec_live_store import (
    FACTS_FILE,
    FILINGS_FILE,
    ISSUERS_FILE,
    MANIFEST_FILE,
    MINIMUM_ISSUER_COVERAGE,
    SEC_LIVE_DIR,
    find_saved_facts,
    newest_filed_day,
)
from market_predictor.sources.sec import SecSource

NEW_YORK: Final = ZoneInfo("America/New_York")
KEEP_FILING_DAYS: Final = 400
REPORT_FORMS: Final = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"})
# SEC publishes most numbers the same day, and for about 3% of companies never. After a week, stop calling them late.
LATE_FACTS_DAYS: Final = 7
MINIMUM_MARKET_CAP_USD: Final = 1_500_000_000.0
ISSUER_COLUMNS: Final = ("cik", "ticker", "name", "sic", "facts_path", "facts_through", "latest_report")


class SecClient(Protocol):
    def identity_for_ticker(self, ticker: str) -> tuple[str, str]: ...
    def fetch_cik_submissions(self, cik: str) -> Mapping[str, object]: ...
    def fetch_cik_company_facts(self, cik: str) -> tuple[Mapping[str, object], Any]: ...


def safe_available_at(label: str, retrieved_at: datetime) -> datetime:
    """Never earlier than the true acceptance time.

    EDGAR's label is New York time for some companies and UTC for others. Reading every label as New York time can
    only be late (by up to five hours), and a filing already in hand was available when it was retrieved.
    """
    naive = datetime.fromisoformat(label.replace("Z", "+00:00")).replace(tzinfo=None)
    return min(naive.replace(tzinfo=NEW_YORK).astimezone(UTC), retrieved_at)


def _recent_filings(cik: str, payload: Mapping[str, object], retrieved_at: datetime) -> list[dict[str, Any]]:
    filings = cast(Mapping[str, Any], payload["filings"])["recent"]
    columns = ("form", "accessionNumber", "acceptanceDateTime", "filingDate", "items")
    oldest = (retrieved_at.date() - timedelta(days=KEEP_FILING_DAYS)).isoformat()
    rows: list[dict[str, Any]] = []
    for form, accession, accepted, filed, items in zip(*(filings[name] for name in columns), strict=True):
        if str(filed) >= oldest:
            rows.append({
                "cik": cik, "form": str(form).strip().upper(), "accession_number": str(accession),
                "available_at_utc": safe_available_at(str(accepted), retrieved_at), "filed": str(filed), "items": str(items or ""),
            })
    return rows


def live_company_tickers(output_root: Path, session_date: date) -> list[str]:
    """Tickers of at least $1.5B in the same night's screener snapshot."""
    path = output_root / "finviz_screener" / session_date.isoformat() / "screener_snapshot.parquet"
    if not path.is_file():
        raise DataReadinessError(f"the {session_date} screener snapshot is missing, so the live company list is unknown")
    frame = cast(Any, pq).read_table(path, columns=["ticker", "market_cap_usd"], use_threads=False).to_pandas()
    caps = pd.to_numeric(frame["market_cap_usd"], errors="coerce")
    if caps.max() <= 10_000_000.0:  # the screener reports millions
        caps = caps * 1_000_000.0
    return sorted({str(t).strip().upper() for t in frame.loc[caps >= MINIMUM_MARKET_CAP_USD, "ticker"]})


def _known_issuers(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    frame = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    return {str(row["cik"]): row for row in frame.to_dict(orient="records")}


def collect_sec_live(
    *, root: Path, output_root: Path, session_date: date, tickers: Sequence[str] | None = None, source: SecClient | None = None,
) -> FeedCollectionResult:
    """Refresh the live SEC store. The old store stays in place, and stale, if too many companies fail."""
    client = source or SecSource(get_settings())
    store = output_root / SEC_LIVE_DIR.name
    previous = _known_issuers(store / ISSUERS_FILE)
    companies: dict[str, str] = {}
    unlisted: list[str] = []
    for ticker in tickers if tickers is not None else live_company_tickers(output_root, session_date):
        try:
            companies.setdefault(client.identity_for_ticker(ticker)[0], ticker)
        except ValueError:
            unlisted.append(ticker)  # no SEC registrant uses this symbol
    issuers: list[dict[str, Any]] = []
    filings: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    refreshed = waiting = unpublished = 0
    late_since = (session_date - timedelta(days=LATE_FACTS_DAYS)).isoformat()
    for cik, ticker in companies.items():
        try:
            payload = client.fetch_cik_submissions(cik)
            recent = _recent_filings(cik, payload, datetime.now(UTC))
            report = max((row["filed"] for row in recent if row["form"] in REPORT_FORMS), default="")
            old = previous.get(cik, {})
            facts_path, through = str(old.get("facts_path") or ""), str(old.get("facts_through") or "")
            if not facts_path and (saved := find_saved_facts(root, cik)) is not None:
                facts_path = saved.as_posix()
                through = newest_filed_day(json.loads(resolve_relocatable_path(root, saved).read_text(encoding="utf-8")))
            if report > through:
                document, response = client.fetch_cik_company_facts(cik)
                target = store / "company_facts" / cik / FACTS_FILE
                write_bytes_atomic(target, json.dumps(document, separators=(",", ":")).encode("utf-8"))
                del response
                facts_path, through = (SEC_LIVE_DIR / "company_facts" / cik / FACTS_FILE).as_posix(), newest_filed_day(document)
                refreshed += 1
                waiting += report > through and report >= late_since
                unpublished += report > through and report < late_since
            filings.extend(recent)
            issuers.append(dict(zip(ISSUER_COLUMNS, (
                cik, ticker, str(payload.get("name") or ""), str(payload.get("sic") or ""), facts_path, through, report,
            ), strict=True)))
        except Exception as exc:  # one company must not end the night; the count below decides
            failed[ticker] = f"{type(exc).__name__}: {exc}"[:200]
    details = {
        "issuers_requested": len(companies), "issuers_checked": len(issuers), "issuers_awaiting_facts": waiting,
        "issuers_without_latest_numbers": unpublished, "facts_refreshed": refreshed,
        "symbols_without_sec_company": len(unlisted), "failed": dict(sorted(failed.items())[:50]),
    }
    now = datetime.now(UTC)
    if not companies or len(issuers) < MINIMUM_ISSUER_COVERAGE * len(companies):
        return FeedCollectionResult(
            feed_name="sec_live", status="failed", output_dir=store, manifest_path=None, manifest_sha256=None,
            observed_at_utc=now, reason=f"only {len(issuers)} of {len(companies)} companies could be checked", details=details,
        )
    write_parquet_atomic(store / FILINGS_FILE, pd.DataFrame(filings))
    write_parquet_atomic(store / ISSUERS_FILE, pd.DataFrame(issuers, columns=list(ISSUER_COLUMNS)))
    manifest = store / MANIFEST_FILE  # written last: it vouches for the two files above
    digest = write_manifest_atomic(manifest, {
        "schema_version": "market_predictor.sec_live_store.v1", "session_date": session_date.isoformat(),
        "completed_at_utc": now.isoformat(), **details,
    })
    return FeedCollectionResult(
        feed_name="sec_live", status="complete", output_dir=store, manifest_path=manifest, manifest_sha256=digest,
        observed_at_utc=now, row_count=len(filings), details=details,
    )


__all__ = ["collect_sec_live", "live_company_tickers", "safe_available_at"]
