"""The nightly SEC store: which filings and company facts the live run may use, and how fresh they are.

``collection.free_feeds.sec_live_collector`` writes it; the live scorer reads it and stops when it is not fresh.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.paths import resolve_relocatable_path

SEC_LIVE_DIR: Final = Path("data/raw/free_feeds/sec_live")
FRED_DIR: Final = Path("data/raw/free_feeds/macro_regime/fred")
FACTS_FILE: Final = "company_facts.json"
MANIFEST_FILE: Final = "_manifest.json"
ISSUERS_FILE: Final = "issuers.parquet"
FILINGS_FILE: Final = "filings.parquet"
# Older copies the nightly collector may reuse until a newer report is filed. Newest first.
SAVED_FACTS_DIRS: Final[tuple[Path, ...]] = (
    SEC_LIVE_DIR / "company_facts",
    Path("data/research/research_lane/live_cohort_authorities/company_facts"),
    Path("data/research/research_lane/wider_us_universe/company_facts"),
    Path("data/research/investment_financial_coverage_20261107/sources"),
    Path("data/research/research_lane/sp500_free_backfill/company_facts"),
)
MINIMUM_ISSUER_COVERAGE: Final = 0.98
MAXIMUM_LATE_REPORT_SHARE: Final = 0.05


@dataclass(frozen=True)
class LiveSecCorpus:
    """SEC facts known by one decision-day close."""

    submissions_meta: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]] = field(default_factory=dict)
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]] = field(default_factory=dict)
    company_facts_loader: Callable[[str], Mapping[str, Any] | None] = lambda _cik: None
    ticker_to_cik: Mapping[str, str] = field(default_factory=dict)
    sec_queried_sids: frozenset[str] = field(default_factory=frozenset)
    fred_dir: Path | None = None


@dataclass(frozen=True)
class SecStoreStatus:
    session_date: date
    completed_at_utc: datetime
    issuers_requested: int
    issuers_checked: int
    issuers_awaiting_facts: int
    issuers_without_latest_numbers: int = 0  # SEC has not published them for over a week; older numbers are used

    def problems(self, decision_date: date) -> list[str]:
        """Plain-language reasons this store must not be used for ``decision_date``."""
        found: list[str] = []
        close = resolve_xnys_session_clock(decision_date).session_close_utc
        if self.session_date < decision_date or self.completed_at_utc < close:
            found.append(f"SEC filings were last checked for {self.session_date}, before the {decision_date} close")
        if self.issuers_requested == 0 or self.issuers_checked < MINIMUM_ISSUER_COVERAGE * self.issuers_requested:
            found.append(f"SEC filings were checked for only {self.issuers_checked} of {self.issuers_requested} companies")
        if self.issuers_awaiting_facts > MAXIMUM_LATE_REPORT_SHARE * max(self.issuers_checked, 1):
            found.append(f"{self.issuers_awaiting_facts} companies filed a report whose numbers are not downloaded yet")
        return found


def read_sec_store_status(root: Path) -> SecStoreStatus:
    path = resolve_relocatable_path(root, SEC_LIVE_DIR) / MANIFEST_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return SecStoreStatus(
            date.fromisoformat(raw["session_date"]),
            datetime.fromisoformat(raw["completed_at_utc"]).astimezone(UTC),
            int(raw["issuers_requested"]), int(raw["issuers_checked"]), int(raw["issuers_awaiting_facts"]),
            int(raw.get("issuers_without_latest_numbers", 0)),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataReadinessError(
            f"No usable SEC filings store at {path}. Run the nightly collector (market_predictor.collection.free_feeds) first."
        ) from exc


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DataReadinessError(f"SEC store file is missing: {path}")
    frame: pd.DataFrame = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    return cast(list[dict[str, Any]], frame.to_dict(orient="records"))


def load_live_sec_corpus(root: Path, decision_date: date, *, symbols: Collection[str] | None = None) -> LiveSecCorpus:
    """Everything the SEC store knew by the ``decision_date`` close. A company never checked stays unknown, not zero."""
    store = resolve_relocatable_path(root, SEC_LIVE_DIR)
    cutoff = resolve_xnys_session_clock(decision_date).session_close_utc
    wanted = {s.strip().upper() for s in symbols} if symbols is not None else None
    meta: dict[str, dict[str, Any]] = {}
    ticker_to_cik: dict[str, str] = {}
    facts: dict[str, Path] = {}
    for row in _read(store / ISSUERS_FILE):
        cik, ticker = str(row["cik"]), str(row["ticker"])
        ticker_to_cik[ticker] = cik
        if wanted is not None and ticker not in wanted:
            continue
        meta[cik] = {"cik": cik, "ticker": ticker, "name": row["name"] or None, "sic": row["sic"] or None}
        if row["facts_path"]:
            facts[cik] = resolve_relocatable_path(root, Path(str(row["facts_path"])))
    filings: dict[str, list[SecFilingRecord]] = {}
    events: dict[str, list[tuple[datetime, str]]] = {}
    for row in _read(store / FILINGS_FILE):
        available = cast(datetime, pd.Timestamp(row["available_at_utc"]).tz_convert("UTC").to_pydatetime())
        if str(row["cik"]) not in meta or available > cutoff:
            continue
        sid, form, items = f"cik:{row['cik']}", str(row["form"]), str(row["items"] or "")
        filings.setdefault(sid, []).append(SecFilingRecord(
            sec_form=form, available_at_utc=available, item_codes=items, accession_number=str(row["accession_number"]),
        ))
        if form == "8-K":
            events.setdefault(sid, []).append((available, items))

    def load_facts(cik: str) -> Mapping[str, Any] | None:
        path = facts.get(cik)
        if path is None:
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, Mapping) else None

    fred = resolve_relocatable_path(root, FRED_DIR)
    return LiveSecCorpus(
        submissions_meta=meta, sec_filings_by_sid=filings, sec_8k_events_by_sid=events, company_facts_loader=load_facts,
        ticker_to_cik=ticker_to_cik, sec_queried_sids=frozenset(f"cik:{cik}" for cik in meta),
        fred_dir=fred if fred.is_dir() else None,
    )


def newest_filed_day(document: Mapping[str, Any]) -> str:
    """Latest ``filed`` date in one company-facts document (empty when it holds none)."""
    newest = ""
    facts = document.get("facts")
    for concepts in (facts.values() if isinstance(facts, Mapping) else ()):
        for concept in concepts.values():
            for rows in concept.get("units", {}).values():
                newest = max(newest, max((str(row.get("filed", "")) for row in rows), default=""))
    return newest


def find_saved_facts(root: Path, cik: str, folders: Iterable[Path] = SAVED_FACTS_DIRS) -> Path | None:
    """Repository-relative path of the newest saved company-facts copy, by folder priority."""
    for folder in folders:
        if (resolve_relocatable_path(root, folder) / cik / FACTS_FILE).is_file():
            return folder / cik / FACTS_FILE
    return None


__all__ = [
    "FACTS_FILE", "FILINGS_FILE", "ISSUERS_FILE", "MANIFEST_FILE", "SEC_LIVE_DIR", "LiveSecCorpus",
    "SecStoreStatus",
    "find_saved_facts", "load_live_sec_corpus", "newest_filed_day", "read_sec_store_status",
]
