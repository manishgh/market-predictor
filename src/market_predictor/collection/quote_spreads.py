"""Download the real bid and ask at the time of every simulated order, so costs need no estimate.

Run after ``python -m market_predictor.evaluation`` and then run the evaluation again:
``python -m market_predictor.collection.quote_spreads``. It can be stopped and restarted.
"""

from __future__ import annotations

import argparse
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Final, cast
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.collection.free_feeds.contracts import write_parquet_atomic
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured

QUOTES_URL: Final = "https://data.alpaca.markets/v2/stocks/{symbol}/quotes"
FIRST_QUOTE: Final = {"open": time(9, 31), "noon": time(12, 0)}  # the opening auction has no two-sided market
OUTPUTS: Final = {"open": "opening_quote_spreads.parquet", "noon": "noon_quote_spreads.parquet"}
WINDOW: Final = timedelta(minutes=5)
SAVE_EVERY: Final = 1_000
PARALLEL_REQUESTS: Final = 16  # about 1,300 requests a minute; the account allows 10,000
COLUMNS: Final = (
    "session_date", "security_id", "ticker", "half_spread", "half_spread_p25", "half_spread_p75", "quotes", "quotes_ignored",
    "first_quote_utc", "last_quote_utc", "complete",
)
MAXIMUM_PAGES: Final = 5
_CONNECTION = threading.local()  # one open connection per thread; opening one per request kept eight cores busy


def summarize_quotes(quotes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Median and quartiles of ``(ask - bid) / 2 / mid``; crossed, locked or one-sided quotes are counted but ignored."""
    halves = [
        (ask - bid) / (ask + bid)
        for quote in quotes
        if (bid := float(quote.get("bp") or 0.0)) > 0.0 and (ask := float(quote.get("ap") or 0.0)) > bid
    ]
    low, middle, high = pd.Series(halves, dtype=float).quantile([0.25, 0.5, 0.75]).tolist() if halves else (None, None, None)
    times = sorted(str(quote["t"]) for quote in quotes if quote.get("t"))
    return {
        "half_spread": middle, "half_spread_p25": low, "half_spread_p75": high, "quotes": len(halves),
        "quotes_ignored": len(quotes) - len(halves), "first_quote_utc": times[0] if times else None,
        "last_quote_utc": times[-1] if times else None,
        "complete": not quotes or not quotes[-1].get("more_follow"),
    }


def fetch_quotes(symbol: str, day: date, first_quote: time) -> list[Mapping[str, Any]]:
    source = getattr(_CONNECTION, "source", None)
    if source is None:
        source = _CONNECTION.source = build_alpaca_source_if_configured()
    if source is None:
        raise DataReadinessError("Alpaca keys are missing from .env")
    start = datetime.combine(day, first_quote, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)
    params: dict[str, Any] = {
        "start": start.isoformat(), "end": (start + WINDOW).isoformat(), "feed": "sip", "limit": 10_000, "asof": day.isoformat(),
    }
    quotes: list[Mapping[str, Any]] = []
    for _ in range(MAXIMUM_PAGES):
        payload, _headers = source.client.get_json_with_headers(
            QUOTES_URL.format(symbol=symbol), headers=source.headers, retries=5, params=params,
        )
        page = cast(Mapping[str, Any], payload)
        quotes.extend(page.get("quotes") or [])
        if not page.get("next_page_token"):
            return quotes
        params["page_token"] = page["next_page_token"]
    return [*quotes[:-1], {**quotes[-1], "more_follow": True}]


def collect_quote_spreads(
    orders: pd.DataFrame, output: Path, *, fetch: Callable[[str, date], Sequence[Mapping[str, Any]]],
) -> pd.DataFrame:
    saved = cast(Any, pq).read_table(output).to_pandas() if output.is_file() else pd.DataFrame(columns=list(COLUMNS))
    rows = cast(list[dict[str, Any]], saved.to_dict(orient="records"))
    done = {(row["session_date"], row["security_id"]) for row in rows}
    waiting = [o for o in orders.to_dict(orient="records") if (o["session_date"], o["security_id"]) not in done]

    def measure(order: dict[str, Any]) -> dict[str, Any]:
        return {**order, **summarize_quotes(fetch(str(order["ticker"]), date.fromisoformat(order["session_date"])))}

    with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        for first in range(0, len(waiting), SAVE_EVERY):
            rows.extend(pool.map(measure, waiting[first : first + SAVE_EVERY]))
            write_parquet_atomic(output, pd.DataFrame(rows, columns=list(COLUMNS)))
            print(f"{min(first + SAVE_EVERY, len(waiting))} of {len(waiting)} order days done", file=sys.stderr, flush=True)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports/strategy_judging"))
    folder = parser.parse_args(argv).report_dir
    orders = cast(Any, pq).read_table(folder / "simulated_orders.parquet").to_pandas()
    for at, first_quote in FIRST_QUOTE.items():
        collect_quote_spreads(
            orders.loc[orders["time"] == at, ["session_date", "security_id", "ticker"]], folder / OUTPUTS[at],
            fetch=partial(fetch_quotes, first_quote=first_quote),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
