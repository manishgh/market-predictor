"""The historical universe: prices outside index membership, companies left out, and merger payouts."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from market_predictor.collection.index_companies import FOLDER, Gap, collect, filing_rows, fill_gap, price_gaps
from market_predictor.collection.merger_payouts import collect_merger_payouts

DAYS = [date(2020, 1, 1) + timedelta(days=i) for i in range(30)]


def _bars(first: date, last: date, close: float) -> list[Mapping[str, Any]]:
    count = (last - first).days + 1
    return [
        {"t": f"{first + timedelta(days=i)}T05:00:00Z", "o": close, "h": close, "l": close, "c": close, "v": 100.0} for i in range(count)
    ]


def test_gaps_are_found_before_and_after_membership_and_for_companies_left_out() -> None:
    close = np.full((30, 2), np.nan)
    close[10:20, 0] = 50.0  # in the index for ten sessions only
    close[:, 1] = 9.0
    roster = pd.DataFrame({
        "cik": ["A", "B", "C"], "ticker": ["AAA", "BBB", "CCC"], "valid_from": [DAYS[0]] * 3, "valid_to": [DAYS[27]] * 3,
    })
    gaps = price_gaps(close, DAYS, ["A", "B"], {"A", "B", "C"}, roster)
    assert [(g.ticker, g.first, g.last, g.known) for g in gaps] == [
        ("AAA", DAYS[0], DAYS[9], DAYS[10]), ("AAA", DAYS[20], DAYS[27], DAYS[19]), ("CCC", DAYS[0], DAYS[27], None),
    ]


def test_filled_prices_join_the_saved_scale_and_never_replace_saved_files(tmp_path: Path) -> None:
    asked: list[tuple[str, date, str]] = []

    def fetch(ticker: str, first: date, last: date, named_on: date, adjustment: str) -> list[Mapping[str, Any]]:
        asked.append((ticker, named_on, adjustment))
        return _bars(first, last, 40.0 if adjustment == "all" else 100.0)

    gap = Gap("A", "AAA", DAYS[0], DAYS[9], DAYS[10], 50.0)
    adjusted, raw = fill_gap(gap, fetch)
    assert {named_on for _, named_on, _ in asked} == {DAYS[10]}  # the owner of the ticker while it was in the index
    assert adjusted["session_date"].tolist() == [day.isoformat() for day in DAYS[:10]]
    assert adjusted["close"].tolist() == [50.0] * 10 and adjusted["volume"].tolist() == [80.0] * 10
    assert raw["close"].tolist() == [100.0] * 10
    other_company = Gap("A", "AAA", DAYS[0], DAYS[9], DAYS[10], 500.0)
    assert fill_gap(other_company, fetch)[0].empty
    collect([gap], tmp_path, fetch)
    assert (tmp_path / FOLDER / "raw_close.parquet").is_file()
    with pytest.raises(FileExistsError):
        collect([gap], tmp_path, fetch)


def test_filings_after_the_test_period_are_never_saved() -> None:
    block = {
        "form": ["8-K", "10-K", "SC 13D", "8-K"], "accessionNumber": ["1", "2", "3", "4"],
        "acceptanceDateTime": [f"{day}T10:00:00.000Z" for day in ("2024-05-28", "2024-05-01", "2020-05-01", "2024-05-29")],
        "items": ["2.02", "", "", "5.02"],
    }
    rows = filing_rows("0000000001", [block], datetime(2026, 1, 1, tzinfo=UTC), date(2024, 5, 28))
    assert [(r["accession_number"], r["catalyst_family"]) for r in rows] == [("1", ""), ("3", "rx_activist_13d")]


def test_merger_payouts_follow_every_page_and_keep_the_record_as_it_was(tmp_path: Path) -> None:
    pages = {
        None: {"corporate_actions": {"cash_mergers": [{"id": "1", "rate": 10}]}, "next_page_token": "more"},
        "more": {"corporate_actions": {"stock_mergers": [{"id": "2"}]}, "next_page_token": None},
    }
    saved = collect_merger_payouts(
        tmp_path / "out" / "payouts.json", first=date(2020, 1, 1), last=date(2020, 5, 1), fetch=lambda _a, _b, token: pages[token]
    )
    assert saved == [{"kind": "cash_mergers", "id": "1", "rate": 10}, {"kind": "stock_mergers", "id": "2"}]
