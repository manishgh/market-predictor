"""The nightly S&P 500 list: read from the fund's file, refused when old, and never read before it was known."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape

import pytest

from market_predictor.collection.free_feeds.sp500_members_collector import collect_sp500_members
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.spy_holdings import SpyHoldingsSource, parse_spy_holdings
from market_predictor.universe.index_members import load_index_members, oldest_usable_day

XML = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
SESSION = date(2026, 12, 22)


def _workbook(as_of: str = "21-Dec-2026", *, count: int = 500, fund: str = "SPY") -> bytes:
    names = ["BRK.B", *(f"{a}{b}{c}" for a in "ABCDEFGH" for b in "ABCDEFGH" for c in "ABCDEFGH")][:count]
    shares = [[f"{n} INC", n, {"AAB": "ISSAAA"}.get(n, f"ISS{n[:3]}") + "104", "id", "0.2", "-", "10", "USD"] for n in names]
    extra = [["US DOLLAR", "-", "-", "-", "0.05", "-", "10", "USD"],
             ["OLD RIGHTS", "2602335D", "id", "id", "0", "-", "1", "USD"], ["A note"]]
    head = [["Fund Name:", "SPY fund"], ["Ticker Symbol:", fund], ["Holdings:", f"As of {as_of}"], [],
            ["Name", "Ticker", "Identifier", "SEDOL", "Weight", "Sector", "Shares Held", "Local Currency"]]
    texts: list[str] = []
    rows = []
    for number, row in enumerate([*head, *shares, *extra], start=1):
        cells = ""
        for letter, value in zip("ABCDEFGH", row, strict=False):
            texts.append(value)
            cells += f'<c r="{letter}{number}" t="s"><v>{len(texts) - 1}</v></c>'
        rows.append(f'<row r="{number}">{cells}</row>')
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as book:
        book.writestr("xl/sharedStrings.xml", f'<sst xmlns="{XML}">' + "".join(f"<si><t>{escape(t)}</t></si>" for t in texts) + "</sst>")
        book.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{XML}"><sheetData>{"".join(rows)}</sheetData></worksheet>')
    return out.getvalue()


def _source(body: bytes) -> SpyHoldingsSource:
    return SpyHoldingsSource(client=SimpleNamespace(get_bytes_with_metadata=lambda url: SimpleNamespace(body=body)))


def test_the_file_gives_the_day_and_only_company_shares() -> None:
    as_of, members = parse_spy_holdings(_workbook())
    assert as_of == date(2026, 12, 21) and len(members) == 500
    assert "BRK-B" in set(members["ticker"]) and not {"-", "2602335D"} & set(members["ticker"])


@pytest.mark.parametrize(
    "body", [_workbook(count=300), _workbook(fund="QQQ"), _workbook(as_of="soon"), b"<html>blocked</html>"],
    ids=["short", "fund", "day", "html"],
)
def test_a_wrong_or_partial_file_is_refused(body: bytes) -> None:
    with pytest.raises(DataReadinessError):
        parse_spy_holdings(body)


def test_an_old_file_is_not_saved(tmp_path: Path) -> None:
    for as_of in ("18-Dec-2026", "23-Dec-2026"):
        with pytest.raises(DataReadinessError, match="does not fit"):
            collect_sp500_members(output_root=tmp_path, session_date=SESSION, source=_source(_workbook(as_of)))
    assert not list(tmp_path.iterdir())
    assert oldest_usable_day(date(2026, 12, 28)) == date(2026, 12, 24)  # over Christmas


def test_the_newest_list_known_before_the_open_is_used_and_its_age_is_judged(tmp_path: Path) -> None:
    assert collect_sp500_members(output_root=tmp_path, session_date=SESSION, source=_source(_workbook())).row_count == 500
    now = datetime(2100, 1, 1, tzinfo=UTC)
    members = load_index_members(tmp_path, SESSION, known_before=now)
    assert len(members.tickers) == 500 and members.problem(SESSION) is None
    assert len(members.companies) == 499 and ("AAA", "AAB") in members.companies
    assert "older than 2026-12-22" in str(load_index_members(tmp_path, date(2026, 12, 23), known_before=now).problem(date(2026, 12, 23)))
    assert not load_index_members(tmp_path, date(2026, 12, 21), known_before=now).tickers
    assert not load_index_members(tmp_path, SESSION, known_before=datetime(2020, 1, 1, tzinfo=UTC)).tickers
