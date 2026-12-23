"""Today's S&P 500 companies, from the daily holdings file of SPY, the fund that must own exactly those companies."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any, Final
from xml.etree import ElementTree

import pandas as pd

from market_predictor.core.errors import DataReadinessError
from market_predictor.core.symbols import canonical_symbol
from market_predictor.sources.http import HttpClient

SPY_HOLDINGS_URL: Final = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx"
MEMBER_COUNT: Final = (495, 510)
_USER_AGENT: Final = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) market-predictor/1.0"
_MAXIMUM_UNPACKED_BYTES: Final = 32 * 1024 * 1024
_XML: Final = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_TICKER: Final = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")


@dataclass(frozen=True, slots=True)
class SpyHoldings:
    as_of: date
    observed_at_utc: datetime
    raw_body: bytes
    sha256: str
    members: pd.DataFrame


def _sheet_rows(body: bytes) -> list[dict[str, str]]:
    """The first sheet as ``{column letter: text}`` rows."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as book:
            names = ("xl/sharedStrings.xml", "xl/worksheets/sheet1.xml")
            if sum(book.getinfo(name).file_size for name in names) > _MAXIMUM_UNPACKED_BYTES:
                raise DataReadinessError("the SPY holdings file is unexpectedly large")
            parts = [book.read(name) for name in names]
        if any(b"<!DOCTYPE" in part or b"<!ENTITY" in part for part in parts):
            raise DataReadinessError("the SPY holdings file has unexpected content")
        strings, sheet = (ElementTree.fromstring(part) for part in parts)
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise DataReadinessError(f"the SPY holdings file cannot be read: {type(exc).__name__}") from exc
    shared = ["".join(t.text or "" for t in item.iter(f"{_XML}t")) for item in strings.iter(f"{_XML}si")]
    rows: list[dict[str, str]] = []
    for row in sheet.iter(f"{_XML}row"):
        cells: dict[str, str] = {}
        for cell in row.iter(f"{_XML}c"):
            value = cell.find(f"{_XML}v")
            if value is not None and value.text:
                text = shared[int(value.text)] if cell.get("t") == "s" else value.text
                cells[re.sub(r"\d", "", str(cell.get("r")))] = text.strip()
        rows.append(cells)
    return rows


def parse_spy_holdings(body: bytes) -> tuple[date, pd.DataFrame]:
    """The day the file describes, and one row per company share. Cash and leftover rights are not members.

    ``issuer`` is the first six characters of the CUSIP: the same for every share class of one company.
    """
    rows = _sheet_rows(body)
    labels = {row["A"]: row.get("B", "") for row in rows[:6] if "A" in row}
    start = next((i for i, row in enumerate(rows) if row.get("B") == "Ticker" and row.get("E") == "Weight"), None)
    if labels.get("Ticker Symbol:") != "SPY" or start is None:
        raise DataReadinessError("the SPY holdings file no longer has the expected layout")
    try:
        as_of = datetime.strptime(labels.get("Holdings:", ""), "As of %d-%b-%Y").date()
    except ValueError as exc:
        raise DataReadinessError("the SPY holdings file does not say which day it describes") from exc
    members = pd.DataFrame(
        [
            {
                "ticker": canonical_symbol(row["B"]), "issuer": row.get("C", "")[:6], "company": row.get("A", ""),
                "weight_pct": float(row["E"]),
            }
            for row in rows[start + 1:]
            if _TICKER.match(row.get("B", "")) and row.get("H") == "USD" and "E" in row
        ],
        columns=["ticker", "issuer", "company", "weight_pct"],
    )
    low, high = MEMBER_COUNT
    if not low <= len(members) <= high or members["ticker"].duplicated().any() or (members["issuer"].str.len() != 6).any():
        raise DataReadinessError(f"the SPY holdings file lists {len(members)} shares, expected {low} to {high} different ones")
    return as_of, members.sort_values("ticker", ignore_index=True)


class SpyHoldingsSource:
    def __init__(self, client: Any | None = None) -> None:
        self._client = client if client is not None else HttpClient(user_agent=_USER_AGENT, timeout=30)

    def fetch(self) -> SpyHoldings:
        body = bytes(self._client.get_bytes_with_metadata(SPY_HOLDINGS_URL).body)
        as_of, members = parse_spy_holdings(body)
        return SpyHoldings(as_of, datetime.now(UTC), body, sha256(body).hexdigest(), members)


__all__ = ["SPY_HOLDINGS_URL", "SpyHoldings", "SpyHoldingsSource", "parse_spy_holdings"]
