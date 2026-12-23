"""The nightly SEC store: what it saves, when a filing counts as known, and when the store is refused."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from market_predictor.collection.free_feeds.sec_live_collector import collect_sec_live, safe_available_at
from market_predictor.core.errors import DataReadinessError
from market_predictor.features.sec_live_store import (
    SEC_LIVE_DIR,
    SecStoreStatus,
    load_live_sec_corpus,
    read_sec_store_status,
)

DAY = date(2026, 12, 9)


class FakeSec:
    """Serves one filing table per CIK and counts the slow company-facts downloads."""

    def __init__(self, filings: Mapping[str, list[tuple[str, str, str]]], *, broken: frozenset[str] = frozenset()) -> None:
        self.filings, self.broken, self.facts_downloads = filings, broken, 0

    def identity_for_ticker(self, ticker: str) -> tuple[str, str]:
        if not ticker.startswith("T"):
            raise ValueError("no SEC registrant")
        return f"{int(ticker[1:]):010d}", ticker

    def fetch_cik_submissions(self, cik: str) -> Mapping[str, object]:
        if cik in self.broken:
            raise RuntimeError("SEC said no")
        rows = self.filings.get(cik, [])
        return {"name": f"Company {cik}", "sic": "3560", "filings": {"recent": {
            "form": [form for form, _, _ in rows], "acceptanceDateTime": [label for _, label, _ in rows],
            "filingDate": [label[:10] for _, label, _ in rows], "items": [items for _, _, items in rows],
            "accessionNumber": [f"{cik}-{i}" for i in range(len(rows))],
        }}}

    def fetch_cik_company_facts(self, cik: str) -> tuple[Mapping[str, object], Any]:
        self.facts_downloads += 1
        filed = max(label[:10] for form, label, _ in self.filings[cik] if form == "10-Q")
        return {"cik": int(cik), "facts": {"us-gaap": {"Assets": {"units": {"USD": [
            {"end": "2026-09-30", "val": 1.0, "filed": filed},
        ]}}}}}, None


def _collect(root: Path, source: FakeSec, tickers: list[str]) -> Any:
    return collect_sec_live(root=root, output_root=root / SEC_LIVE_DIR.parent, session_date=DAY, tickers=tickers, source=source)


def test_edgar_label_is_never_read_as_earlier_than_the_true_time() -> None:
    fetched = datetime(2026, 12, 10, 3, 0, tzinfo=UTC)
    # Read as New York time: 16:05 there is 21:05 UTC.
    assert safe_available_at("2026-12-09T16:05:00.000Z", fetched) == datetime(2026, 12, 9, 21, 5, tzinfo=UTC)
    # A label that would land in the future was still in hand when it was fetched.
    assert safe_available_at("2026-12-09T23:30:00.000Z", fetched) == fetched


def test_store_keeps_only_what_was_known_at_the_close_and_leaves_unknown_companies_unknown(tmp_path: Path) -> None:
    source = FakeSec({
        "0000000001": [
            ("8-K", "2026-12-09T17:30:00.000Z", "4.02"),  # after the close
            ("8-K", "2026-12-08T09:00:00.000Z", "2.02,9.01"),
            ("10-Q", "2026-11-05T08:00:00.000Z", ""),
            ("10-K", "2024-02-01T08:00:00.000Z", ""),  # too old to keep
        ],
        "0000000002": [],
    })
    result = _collect(tmp_path, source, ["T1", "T2", "ZZZ"])
    assert result.status == "complete" and result.details["symbols_without_sec_company"] == 1
    corpus = load_live_sec_corpus(tmp_path, DAY)
    assert [r.sec_form for r in corpus.sec_filings_by_sid["cik:0000000001"]] == ["8-K", "10-Q"]
    assert [items for _, items in corpus.sec_8k_events_by_sid["cik:0000000001"]] == ["2.02,9.01"]
    assert corpus.company_facts_loader("0000000001") is not None
    assert corpus.company_facts_loader("0000000002") is None  # no report on file: unknown, not zero
    assert corpus.sec_queried_sids == {"cik:0000000001", "cik:0000000002"}
    assert "ZZZ" not in corpus.ticker_to_cik
    assert set(load_live_sec_corpus(tmp_path, DAY, symbols=["t2"]).submissions_meta) == {"0000000002"}


def test_company_facts_are_downloaded_again_only_after_a_new_report(tmp_path: Path) -> None:
    source = FakeSec({"0000000001": [("10-Q", "2026-08-05T08:00:00.000Z", "")]})
    _collect(tmp_path, source, ["T1"])
    _collect(tmp_path, source, ["T1"])
    assert source.facts_downloads == 1
    source.filings = {"0000000001": [("10-Q", "2026-11-05T08:00:00.000Z", "")]}
    _collect(tmp_path, source, ["T1"])
    assert source.facts_downloads == 2


def test_numbers_sec_never_publishes_are_counted_apart_from_numbers_still_arriving(tmp_path: Path) -> None:
    class LateFacts(FakeSec):
        def fetch_cik_company_facts(self, cik: str) -> tuple[Mapping[str, object], Any]:
            return {"cik": int(cik), "facts": {"us-gaap": {"Assets": {"units": {"USD": [{"filed": "2026-08-01"}]}}}}}, None

    source = LateFacts({
        "0000000001": [("10-Q", "2026-12-08T08:00:00.000Z", "")], "0000000002": [("10-Q", "2026-10-28T08:00:00.000Z", "")],
    })
    result = _collect(tmp_path, source, ["T1", "T2"])
    assert (result.details["issuers_awaiting_facts"], result.details["issuers_without_latest_numbers"]) == (1, 1)
    assert read_sec_store_status(tmp_path).issuers_without_latest_numbers == 1


def test_a_night_with_too_many_failures_does_not_replace_the_old_store(tmp_path: Path) -> None:
    tickers = [f"T{i}" for i in range(1, 21)]
    _collect(tmp_path, FakeSec({}), tickers)
    before = (tmp_path / SEC_LIVE_DIR / "_manifest.json").read_bytes()
    failed = _collect(tmp_path, FakeSec({}, broken=frozenset({"0000000003"})), tickers)
    assert failed.status == "failed" and "19 of 20" in str(failed.reason)
    assert (tmp_path / SEC_LIVE_DIR / "_manifest.json").read_bytes() == before


def test_stale_or_incomplete_store_is_refused_in_plain_words(tmp_path: Path) -> None:
    with pytest.raises(DataReadinessError, match="Run the nightly collector"):
        read_sec_store_status(tmp_path)
    after_close = datetime(2026, 12, 9, 22, 0, tzinfo=UTC)
    assert SecStoreStatus(DAY, after_close, 100, 99, 1).problems(DAY) == []
    assert "before the 2026-12-09 close" in SecStoreStatus(DAY - timedelta(days=1), after_close, 100, 100, 0).problems(DAY)[0]
    assert "before the 2026-12-09 close" in SecStoreStatus(DAY, after_close - timedelta(hours=3), 100, 100, 0).problems(DAY)[0]
    assert "90 of 100" in SecStoreStatus(DAY, after_close, 100, 90, 0).problems(DAY)[0]
    assert "numbers are not downloaded" in SecStoreStatus(DAY, after_close, 100, 100, 6).problems(DAY)[0]
