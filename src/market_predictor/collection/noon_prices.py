"""Download what each stock traded at from 12:00 New York time, so the judge can fill orders at noon.

``python -m market_predictor.collection.noon_prices``. The price is the volume-weighted price of the first five-minute
bar that starts from 12:00 to 12:20, unadjusted. It covers every company of the historical universe, delisted ones
too, plus SPY, and keeps the bar's time and traded volume. A stock without a trade in that window keeps an empty price.
It can be stopped and restarted: each year is one file.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Final, cast
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.collection.free_feeds.contracts import write_parquet_atomic
from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured
from market_predictor.universe.operating_stocks import apply_dated_roster_cik_overrides

BARS_URL: Final = "https://data.alpaca.markets/v2/stocks/bars"
UNIVERSE: Final = Path("data/research/research_lane/wider_us_universe")
FIRST_DAY: Final = date(2018, 5, 29)
LAST_DAY: Final = date(2024, 5, 28)
NOON: Final = time(12, 0)
LAST_BAR: Final = timedelta(minutes=20)
SYMBOLS_PER_REQUEST: Final = 400
PARALLEL_REQUESTS: Final = 12
MARKET: Final = "SPY"
COLUMNS: Final = (
    "session_date", "cik", "ticker", "price", "volume", "trades", "bar_start_utc", "bar_start_new_york", "delay_minutes", "adjustment",
)
Bars = Mapping[str, Sequence[Mapping[str, Any]]]
_CONNECTION = threading.local()


def fetch_noon_bars(symbols: Sequence[str], day: date) -> dict[str, list[Mapping[str, Any]]]:
    source = getattr(_CONNECTION, "source", None)
    if source is None:
        source = _CONNECTION.source = build_alpaca_source_if_configured()
    if source is None:
        raise DataReadinessError("Alpaca keys are missing from .env")
    start = datetime.combine(day, NOON, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)
    params: dict[str, Any] = {
        "symbols": ",".join(symbols), "timeframe": "5Min", "start": start.isoformat(), "end": (start + LAST_BAR).isoformat(),
        "adjustment": "raw", "feed": "sip", "limit": 10_000, "asof": day.isoformat(),
    }
    out: dict[str, list[Mapping[str, Any]]] = {}
    while True:
        payload, _ = source.client.get_json_with_headers(BARS_URL, headers=source.headers, params=params, retries=5)
        page = cast(Mapping[str, Any], payload)
        for symbol, bars in (page.get("bars") or {}).items():
            out.setdefault(symbol, []).extend(bars)
        if not page.get("next_page_token"):
            return out
        params["page_token"] = page["next_page_token"]


def noon_prices_for_day(tickers: Mapping[str, str], day: date, fetch: Callable[[Sequence[str], date], Bars]) -> list[dict[str, Any]]:
    """One row per company number. ``tickers`` maps the company number to its ticker on that day."""
    symbol_of = {cik: ticker.replace("-", ".") for cik, ticker in tickers.items()}
    symbols = sorted(set(symbol_of.values()))
    bars: dict[str, Sequence[Mapping[str, Any]]] = {}
    for first in range(0, len(symbols), SYMBOLS_PER_REQUEST):
        bars.update(fetch(symbols[first : first + SYMBOLS_PER_REQUEST], day))
    rows = []
    for cik, symbol in symbol_of.items():
        traded = sorted((b for b in bars.get(symbol, ()) if float(b.get("vw") or 0.0) > 0.0), key=lambda b: str(b["t"]))
        row: dict[str, Any] = dict.fromkeys(COLUMNS)
        row |= {"session_date": day.isoformat(), "cik": cik, "ticker": symbol, "price": float("nan"), "adjustment": "raw"}
        if traded:
            bar = traded[0]
            utc = datetime.fromisoformat(str(bar["t"]).replace("Z", "+00:00"))
            local = utc.astimezone(ZoneInfo("America/New_York"))
            row |= {
                "price": float(bar["vw"]), "volume": float(bar.get("v") or 0.0), "trades": int(bar.get("n") or 0),
                "bar_start_utc": utc.isoformat(), "bar_start_new_york": local.isoformat(),
                "delay_minutes": (local.hour - NOON.hour) * 60 + local.minute,
            }
        rows.append(row)
    return rows


def collect_noon_prices(
    roster: pd.DataFrame, output: Path, *, first: date = FIRST_DAY, last: date = LAST_DAY,
    fetch: Callable[[Sequence[str], date], Bars] = fetch_noon_bars,
) -> None:
    sessions = [date(s.year, s.month, s.day) for s in get_xnys_calendar().sessions_in_range(pd.Timestamp(first), pd.Timestamp(last))]
    spans = roster.drop_duplicates(["cik", "valid_from"])

    def one(day: date) -> list[dict[str, Any]]:
        live = spans[(spans["valid_from"] <= day) & (spans["valid_to"] >= day)].drop_duplicates("cik")
        tickers = dict(zip(live["cik"].astype(str), live["ticker"].astype(str), strict=True))
        return noon_prices_for_day({**tickers, MARKET: MARKET}, day, fetch)

    for year in sorted({day.year for day in sessions}):
        path = output / f"{year}.parquet"
        if path.is_file():
            continue
        days = [day for day in sessions if day.year == year]
        with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
            rows = [row for part in pool.map(one, days) for row in part]
        write_parquet_atomic(path, pd.DataFrame(rows, columns=list(COLUMNS)))
        priced = sum(row["volume"] is not None for row in rows)
        print(f"{year}: {len(days)} sessions, {priced} of {len(rows)} priced", file=sys.stderr, flush=True)


def fetch_unadjusted_closes(first: date, last: date) -> pd.DataFrame:
    """SPY's unadjusted daily closes, needed to put its noon price on the adjusted scale of the saved history."""
    source = build_alpaca_source_if_configured()
    if source is None:
        raise DataReadinessError("Alpaca keys are missing from .env")
    payload, _ = source.client.get_json_with_headers(BARS_URL, headers=source.headers, retries=5, params={
        "symbols": MARKET, "timeframe": "1Day", "start": first.isoformat(), "end": last.isoformat(), "adjustment": "raw",
        "feed": "sip", "limit": 10_000,
    })
    bars = cast(Bars, cast(Mapping[str, Any], payload)["bars"])[MARKET]
    return pd.DataFrame({"session_date": [str(b["t"])[:10] for b in bars], "close": [float(b["c"]) for b in bars]})


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    selected = json.loads((UNIVERSE / "selected_ciks.json").read_text(encoding="utf-8"))["selected_ciks"]
    raw = cast(Any, pq).read_table(UNIVERSE / "roster_spans.parquet").to_pandas()
    roster, ciks, _ = apply_dated_roster_cik_overrides(raw, tuple(sorted(selected)))
    collect_noon_prices(roster[roster["cik"].isin(ciks)], UNIVERSE / "noon_prices")
    write_parquet_atomic(UNIVERSE / "noon_prices" / "spy_unadjusted_close.parquet", fetch_unadjusted_closes(FIRST_DAY, LAST_DAY))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
