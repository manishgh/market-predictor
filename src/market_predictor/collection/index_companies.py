"""Collect what the historical universe misses about companies that were in the S&P 500 only part of the time.

``python -m market_predictor.commands.index_companies``. The index price files hold only the sessions of membership,
so Enphase had no price, and could not be chosen as a mid-cap, until it joined in 2021. Companies that joined after the
test period, such as Williams-Sonoma, were left out completely. This writes the missing prices, and for the companies
left out also their SEC filings and facts, to ``index_companies/``. No existing file changes.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.collection.free_feeds.contracts import write_bytes_atomic, write_parquet_atomic
from market_predictor.collection.free_feeds.sec_live_collector import safe_available_at
from market_predictor.collection.noon_prices import BARS_URL, UNIVERSE
from market_predictor.config import get_settings
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.io import write_json_atomic
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured
from market_predictor.sources.sec import SecSource

FOLDER: Final = UNIVERSE / "index_companies"
NEW_YORK: Final = ZoneInfo("America/New_York")
FIRST_FILING: Final = date(2017, 12, 30)
CATALYST_FAMILY: Final = {
    "NT 10-Q": "rx_accounting_distress", "NT 10-K": "rx_accounting_distress",
    "SC 13D": "rx_activist_13d", "SC 13D/A": "rx_activist_13d", "SCHEDULE 13D": "rx_activist_13d",
    **dict.fromkeys(("424B2", "424B4", "424B5", "S-1", "S-3", "S-3ASR"), "rx_dilutive_offering"),
}
# Sectors of the companies left out of the first collection, by company number.
LEFT_OUT: Final = {
    "0001858681": "Financials", "0001176948": "Financials", "0001144519": "Consumer Staples", "0000726958": "Consumer Staples",
    "0000936395": "Information Technology", "0000021510": "Information Technology", "0000858339": "Consumer Discretionary",
    "0000105634": "Industrials", "0000895126": "Energy", "0001035983": "Industrials", "0000866374": "Information Technology",
    "0001404912": "Financials", "0001069202": "Industrials", "0001058057": "Information Technology",
    "0001835632": "Information Technology", "0001811074": "Energy", "0001393052": "Health Care",
    "0001327811": "Information Technology", "0000719955": "Consumer Discretionary",
}
PRICES: Final = ("open", "high", "low", "close")
PARALLEL_REQUESTS: Final = 8
SMALLEST_GAP_SESSIONS: Final = 5
# Two downloads of one adjusted history differ by the dividends paid in between, never by this much.
SCALE_LIMITS: Final = (0.5, 2.0)
Fetch = Callable[[str, date, date, date, str], list[Mapping[str, Any]]]
_CONNECTION = threading.local()


@dataclass(frozen=True)
class Gap:
    """Sessions of one company without a saved price. ``known`` is the nearest session that has one."""

    cik: str
    ticker: str
    first: date
    last: date
    known: date | None
    known_close: float
    known_unadjusted: float = float("nan")


def price_gaps(
    close: npt.NDArray[Any], sessions: Sequence[date], ciks: Sequence[str], index_ciks: set[str], roster: pd.DataFrame,
) -> list[Gap]:
    """Runs of missing closes inside each dated ticker span of a company that was in the index at some time."""
    out: list[Gap] = []
    days = np.asarray(sessions, dtype="datetime64[D]")
    column = {cik: i for i, cik in enumerate(ciks)}
    for span in roster[roster["cik"].isin(index_ciks)].drop_duplicates(["cik", "valid_from"]).itertuples(index=False):
        saved = close[:, column[span.cik]] if span.cik in column else np.full(days.size, np.nan)
        have = np.isfinite(saved)
        inside = (days >= np.datetime64(span.valid_from, "D")) & (days <= np.datetime64(span.valid_to, "D"))
        missing = np.flatnonzero(inside & ~have)
        for run in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
            if run.size < SMALLEST_GAP_SESSIONS:
                continue
            after, before = int(run[-1]) + 1, int(run[0]) - 1
            known = next((r for r in (after, before) if 0 <= r < have.size and have[r] and inside[r]), None)
            out.append(Gap(
                span.cik, span.ticker, sessions[run[0]], sessions[run[-1]], None if known is None else sessions[known],
                float("nan") if known is None else float(saved[known]),
            ))
    return out


def fetch_daily_bars(ticker: str, first: date, last: date, named_on: date, adjustment: str) -> list[Mapping[str, Any]]:
    """Daily bars of the company that used ``ticker`` on ``named_on``, also under its other names."""
    source = getattr(_CONNECTION, "source", None)
    if source is None:
        source = _CONNECTION.source = build_alpaca_source_if_configured()
    if source is None:
        raise DataReadinessError("Alpaca keys are missing from .env")
    symbol = ticker.replace("-", ".")
    params: dict[str, Any] = {
        "symbols": symbol, "timeframe": "1Day", "start": first.isoformat(), "end": last.isoformat(), "adjustment": adjustment,
        "feed": "sip", "limit": 10_000, "asof": named_on.isoformat(),
    }
    out: list[Mapping[str, Any]] = []
    while True:
        payload, _ = source.client.get_json_with_headers(BARS_URL, headers=source.headers, params=params, retries=5)
        page = cast(Mapping[str, Any], payload)
        out.extend((page.get("bars") or {}).get(symbol, []))
        if not page.get("next_page_token"):
            return out
        params["page_token"] = page["next_page_token"]


def fill_gap(gap: Gap, fetch: Fetch = fetch_daily_bars) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted bars, put on the scale of the saved history, and unadjusted closes."""
    named_on = gap.known or gap.last
    first, last = min(gap.first, named_on), max(gap.last, named_on)
    frames = {}
    for kind in ("all", "raw"):
        frame = pd.DataFrame([
            {"session_date": str(b["t"])[:10], "bar_start_utc": pd.Timestamp(str(b["t"])),
             "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"], "volume": b["v"]}
            for b in fetch(gap.ticker, first, last, named_on, kind)
        ])
        if frame.empty:
            return pd.DataFrame(), pd.DataFrame()
        frames[kind] = frame.assign(ticker=gap.ticker)
    adjusted, raw = frames["all"], frames["raw"]
    if gap.known is not None:
        same_day = adjusted.loc[adjusted["session_date"] == gap.known.isoformat(), "close"]
        if same_day.empty:
            return pd.DataFrame(), pd.DataFrame()
        scale = gap.known_close / float(same_day.iloc[0])
        paid = raw.loc[raw["session_date"] == gap.known.isoformat(), "close"]
        same_company = len(paid) > 0 and abs(float(paid.iloc[0]) / gap.known_unadjusted - 1.0) < 0.01  # a later split, then
        if not same_company and not SCALE_LIMITS[0] < scale < SCALE_LIMITS[1]:
            print(f"{gap.ticker}: prices differ {scale:.2f}x on {gap.known}, skipped", file=sys.stderr)
            return pd.DataFrame(), pd.DataFrame()
        adjusted[list(PRICES)] = adjusted[list(PRICES)].astype(float) * scale
        adjusted["volume"] = adjusted["volume"].astype(float) / scale
    wanted = (gap.first.isoformat(), gap.last.isoformat())
    return tuple(f[f["session_date"].between(*wanted)].reset_index(drop=True) for f in (adjusted, raw))


def collect(gaps: Sequence[Gap], root: Path, fetch: Fetch = fetch_daily_bars) -> pd.DataFrame:
    if (root / FOLDER / "adjusted.parquet").exists():
        raise FileExistsError(f"already collected: {FOLDER}")
    with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        parts = list(pool.map(lambda gap: fill_gap(gap, fetch), gaps))
    adjusted = pd.concat([a for a, _ in parts if not a.empty], ignore_index=True)
    raw = pd.concat([r for _, r in parts if not r.empty], ignore_index=True)
    adjusted = adjusted.assign(source="alpaca", timeframe="1Day", price_feed="sip", adjustment="all")
    write_parquet_atomic(root / FOLDER / "adjusted.parquet", adjusted)
    write_parquet_atomic(root / FOLDER / "raw_close.parquet", raw[["ticker", "session_date", "close"]])
    print(f"{len(gaps)} gaps, {sum(not a.empty for a, _ in parts)} filled, {len(adjusted)} sessions", file=sys.stderr)
    return adjusted


def fetch_filing_blocks(source: SecSource, payload: Mapping[str, Any], since: date) -> list[Mapping[str, Any]]:
    """The recent filings in ``payload`` and the older SEC pages that reach back to ``since``."""
    filings = payload["filings"]
    older = [
        source.client.get_json(source.historical_submission_url.format(name=part["name"]))
        for part in filings.get("files", []) if part["filingTo"] >= since.isoformat()
    ]
    return [filings["recent"], *cast(list[Mapping[str, Any]], older)]


def filing_rows(
    cik: str, blocks: Sequence[Mapping[str, Any]], retrieved: datetime, last: date, first: date = FIRST_FILING,
) -> list[dict[str, Any]]:
    """The company's 8-Ks and the filings that warn of dilution, late accounts or an activist, from ``first`` to ``last``."""
    rows: dict[str, dict[str, Any]] = {}
    for block in blocks:
        names = ("form", "accessionNumber", "acceptanceDateTime", "items")
        for form, accession, accepted, items in zip(*(block[name] for name in names), strict=True):
            available = safe_available_at(str(accepted), retrieved)
            if first <= available.astimezone(NEW_YORK).date() <= last and form in {"8-K", *CATALYST_FAMILY}:
                rows[str(accession)] = {
                    "security_id": f"cik:{cik}", "sec_cik": cik, "accession_number": str(accession), "sec_form": form,
                    "item_codes": str(items or ""), "catalyst_family": CATALYST_FAMILY.get(form, ""),
                    "accepted_at_utc": available, "available_at_utc": available,
                }
    return list(rows.values())


def collect_records(ciks: Sequence[str], root: Path, last: date) -> None:
    """SEC identity, filings and company facts of the companies that the first collection left out."""
    source, events, meta = SecSource(get_settings()), [], []
    for cik in ciks:
        payload = cast(Mapping[str, Any], source.fetch_cik_submissions(cik))
        rows = filing_rows(cik, fetch_filing_blocks(source, payload, FIRST_FILING), datetime.now(UTC), last)
        events.extend(rows)
        meta.append({"cik": cik, "name": payload.get("name"), "sic": payload.get("sic"), "ticker": next(iter(payload["tickers"]), None)})
        facts, _ = source.fetch_cik_company_facts(cik)
        write_bytes_atomic(root / FOLDER / "company_facts" / cik / "company_facts.json", json.dumps(facts, separators=(",", ":")).encode())
        print(f"{cik} {payload.get('name')}: {len(rows)} filings", file=sys.stderr, flush=True)
    frame = pd.DataFrame(events)
    is_8k = frame["sec_form"].eq("8-K")
    write_parquet_atomic(root / FOLDER / "8k_events.parquet", frame[is_8k].drop(columns="catalyst_family"))
    write_parquet_atomic(root / FOLDER / "non8k_catalysts.parquet", frame[~is_8k].drop(columns=["item_codes", "accepted_at_utc"]))
    write_bytes_atomic(root / FOLDER / "submissions_meta.jsonl", "".join(json.dumps(row) + "\n" for row in meta).encode())
    write_json_atomic(root / FOLDER / "cik_sectors.json", {cik: LEFT_OUT[cik] for cik in ciks})
