"""Continue the historical universe after 2024-05-28, the last session used to choose strategies.

``python -m market_predictor.commands.later_years``. For every company that was still trading on that day it downloads the
later daily prices, put on the scale of the saved history, the dated ticker changes and the SEC filings. A company whose
prices cannot be joined to the saved history is left out and counted. No company listed later is added.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Mapping, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from market_predictor.collection.free_feeds.contracts import write_parquet_atomic
from market_predictor.collection.index_companies import (
    PARALLEL_REQUESTS,
    Fetch,
    Gap,
    fetch_daily_bars,
    fetch_filing_blocks,
    filing_rows,
    fill_gap,
)
from market_predictor.collection.merger_payouts import fetch_page
from market_predictor.collection.noon_prices import UNIVERSE
from market_predictor.config import get_settings
from market_predictor.sources.sec import SecSource

FOLDER: Final = UNIVERSE / "later_years"
LAST_SAVED: Final = date(2024, 5, 28)
FIRST_DAY: Final = date(2024, 5, 29)
LAST_DAY: Final = date(2026, 7, 8)
LARGEST_DAILY_MULTIPLE: Final = 4.0
# Fiserv's prices are saved under Expro's number, and those of a later owner of the ticker under Cornerstone Building Brands'.
WRONG_COMPANY_NUMBERS: Final = frozenset({"0001575828", "0000883902"})
SESSIONS_WITHOUT_AN_8K: Final = 126  # a listed US company reports its results at least once in that time
Change = tuple[str, str, date]  # old ticker, new ticker, first day of the new one
_CONNECTION = threading.local()


def fetch_ticker_changes(first: date, last: date) -> list[Change]:
    out: list[Change] = []
    token: str | None = None
    while True:
        page = fetch_page(first, last, token, "name_change")
        rows = cast(Mapping[str, Sequence[Mapping[str, Any]]], page.get("corporate_actions") or {}).get("name_changes", ())
        out.extend(
            (str(r["old_symbol"]), str(r["new_symbol"]), date.fromisoformat(str(r["process_date"])))
            for r in rows if r["old_symbol"] != r["new_symbol"]
        )
        token = page.get("next_page_token")
        if not token:
            return sorted(out, key=lambda change: change[2])


def dated_tickers(ticker: str, changes: Sequence[Change], first: date, last: date) -> list[tuple[str, date, date]]:
    """The tickers one company used from ``first`` to ``last``."""
    out: list[tuple[str, date, date]] = []
    for old, new, day in changes:
        if old == ticker.replace("-", ".") and first < day <= last:
            out.append((ticker, first, day - timedelta(days=1)))
            ticker, first = new, day
    return [*out, (ticker, first, last)]


def last_day_of_the_same_shares(closes: pd.Series, days: pd.Series, changes: Sequence[tuple[str, date, date]]) -> date:
    """A ticker ending in Q marks a bankruptcy, and a price that quadruples overnight belongs to new shares.

    Both end the old shares, which the holder keeps at their last price until a payout is known.
    """
    ended = date.fromisoformat(str(days.iloc[-1]))
    jumped = np.flatnonzero((closes / closes.shift(1)).to_numpy(dtype=np.float64) > LARGEST_DAILY_MULTIPLE)
    if jumped.size:
        ended = date.fromisoformat(str(days.iloc[max(int(jumped[0]) - 1, 0)]))
    bankrupt = [start for name, start, _ in changes if len(name) == 5 and name.endswith("Q")]
    return min([ended, *(start - timedelta(days=1) for start in bankrupt)])


def continue_prices(
    live: pd.DataFrame, saved_close: Mapping[str, float], saved_unadjusted: Mapping[str, float], changes: Sequence[Change], *,
    first: date = FIRST_DAY,
    last: date = LAST_DAY, fetch: Fetch = fetch_daily_bars,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Adjusted bars, unadjusted closes, the new roster spans, and why each company was left out.

    ``live`` holds one row (cik, ticker) for each company trading on the last saved session.
    """
    left_out = {str(c): "no saved price on the last day" for c, t in zip(live["cik"], live["ticker"], strict=True) if t not in saved_close}
    companies = [(str(c), str(t)) for c, t in zip(live["cik"], live["ticker"], strict=True) if t in saved_close]
    with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        parts = list(pool.map(
            lambda one: fill_gap(
                Gap(one[0], one[1], first, last, LAST_SAVED, saved_close[one[1]], saved_unadjusted.get(one[1], float("nan"))), fetch
            ), companies,
        ))
    adjusted, raw, spans = [], [], []
    for (cik, ticker), (bars, closes) in zip(companies, parts, strict=True):
        if bars.empty:
            left_out[cik] = "later prices do not join the saved history"
            continue
        ended = last_day_of_the_same_shares(bars["close"], bars["session_date"], dated_tickers(ticker, changes, first, last))
        used = dated_tickers(ticker, changes, first, ended)
        spans += [{"cik": cik, "ticker": name, "valid_from": start, "valid_to": end} for name, start, end in used]
        for name, start, end in used:
            days = (start.isoformat(), end.isoformat())
            adjusted.append(bars[bars["session_date"].between(*days)].assign(ticker=name, cik=cik))
            raw.append(closes[closes["session_date"].between(*days)].assign(ticker=name, cik=cik))
    # Prices are stored by ticker, so two companies with one ticker on one day cannot be told apart.
    bars, closes = pd.concat(adjusted, ignore_index=True), pd.concat(raw, ignore_index=True)
    shared = bars[bars.duplicated(["ticker", "session_date"], keep=False)]
    for cik in shared["cik"].unique():
        left_out[str(cik)] = "shares its ticker with another company"
    roster = pd.DataFrame(spans)
    bars, closes, roster = (f[~f["cik"].isin(left_out)].reset_index(drop=True) for f in (bars, closes, roster))
    return bars, closes, roster, left_out


def continue_filings(
    ciks: Sequence[str], *, first: date = FIRST_DAY, last: date = LAST_DAY,
    fetch: Callable[[str, date], list[Mapping[str, Any]]] | None = None,
) -> pd.DataFrame:
    """The 8-Ks and warning filings of each company from ``first`` to ``last``, New York dates."""

    def from_sec(cik: str, since: date) -> list[Mapping[str, Any]]:
        source = getattr(_CONNECTION, "source", None)
        if source is None:
            source = _CONNECTION.source = SecSource(get_settings())
        return fetch_filing_blocks(source, source.fetch_cik_submissions(cik), since)

    def one(cik: str) -> list[dict[str, Any]]:
        return filing_rows(cik, (fetch or from_sec)(cik, first), datetime.now(UTC), last, first)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        for done, part in enumerate(pool.map(one, ciks), 1):
            rows += part
            if done % 200 == 0:
                print(f"filings of {done} of {len(ciks)} companies", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def doubtful_companies(sessions: Mapping[str, int], reporting: Set[str]) -> dict[str, str]:
    """Prices saved under a wrong company number, or of a company that does not report as a US company does.

    ``sessions`` counts the later sessions with a price, ``reporting`` holds the numbers of companies with an 8-K. Today's
    tickers are not compared: that would drop companies because they went bankrupt or were renamed afterwards.
    """
    silent = {cik for cik, days in sessions.items() if days >= SESSIONS_WITHOUT_AN_8K and cik not in reporting}
    return {
        **dict.fromkeys(sorted(silent), "traded for months without one 8-K"),
        **dict.fromkeys(sorted(WRONG_COMPANY_NUMBERS & set(sessions)), "another company's prices under this number"),
    }


def save_filings(frame: pd.DataFrame, folder: Path) -> None:
    is_8k = frame["sec_form"].eq("8-K")
    write_parquet_atomic(folder / "8k_events.parquet", frame[is_8k].drop(columns="catalyst_family"))
    write_parquet_atomic(folder / "non8k_catalysts.parquet", frame[~is_8k].drop(columns=["item_codes", "accepted_at_utc"]))
