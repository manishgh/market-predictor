"""What a holder receives when a company's prices end, and the first session on which that money can be used.

Every payout carries the row from which its evidence was public, so a later filing can never release cash earlier.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from market_predictor.cohorts.training.contracts import FloatArray
from market_predictor.modeling.portfolio.settlement_ledger import DocumentarySettlement

TAKEOVER_FILING_DAYS: Final = 12
SUCCESSOR_GAP_DAYS: Final = 5
BROKER_RECORD_DAYS: Final = (-5, 40)  # the broker processes a payout at most this many days around the last trade
MARKET_OPEN: Final = time(9, 30)
NEW_YORK: Final = ZoneInfo("America/New_York")
SUCCESSOR_PRICE_RANGE: Final = (0.75, 1.25)


@dataclass(frozen=True, slots=True)
class Settlement:
    row: int  # first session at whose open the money can be used
    ratio: float  # payout per old share divided by the last traded price
    documented: bool  # the amount itself comes from a record, not from the last price
    source: str


@dataclass(frozen=True)
class PriceHistory:
    """Price tables with the calendar and the names of their rows and columns."""

    close: FloatArray
    unadjusted: FloatArray
    unadjusted_open: FloatArray
    days: tuple[date, ...]
    security_ids: tuple[str, ...]

    def last_prices(self) -> dict[int, int]:
        """Stocks whose prices end before the history does -> row of the last price."""
        priced = np.isfinite(self.close) & (self.close > 0.0)
        ended = np.flatnonzero(priced.any(axis=0) & ~priced[-1])
        return {int(stock): int(np.flatnonzero(priced[:, stock])[-1]) for stock in ended}

    def first_row_after(self, day: date) -> int:
        return int(np.searchsorted(np.asarray(self.days, dtype="datetime64[D]"), np.datetime64(day, "D"), side="right"))

    def first_open_after(self, moment: datetime) -> int:
        """First session that opens after a filing became public."""
        local = moment.astimezone(NEW_YORK)
        row = int(np.searchsorted(np.asarray(self.days, dtype="datetime64[D]"), np.datetime64(local.date(), "D"), side="left"))
        opens_later = row < len(self.days) and (self.days[row] > local.date() or local.time() < MARKET_OPEN)
        return row if opens_later else row + 1


def load_merger_payouts(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Records by the ticker that stopped trading."""
    out: dict[str, list[dict[str, Any]]] = {}
    if path.is_file():
        for record in json.loads(path.read_text(encoding="utf-8"))["records"]:
            out.setdefault(str(record.get("acquiree_symbol") or record.get("symbol")), []).append(record)
    return out


def documented_payouts(
    history: PriceHistory, records: Sequence[DocumentarySettlement], stock_of: Mapping[str, int],
) -> dict[int, Settlement]:
    """Payouts read from SEC documents. Cash is usable on the first session after the payment date."""
    out: dict[int, Settlement] = {}
    ended = history.last_prices()
    for record in records:
        stock = stock_of.get(record.security_id)
        if stock is None or stock not in ended:
            continue
        paid = date.fromisoformat(max(record.effective_date, record.payable_date or record.effective_date))
        row = max(history.first_row_after(paid), ended[stock] + 1)
        acquirer = stock_of.get(record.acquirer_security_id or "")
        price = None if acquirer is None or row >= len(history.days) else float(history.unadjusted[row - 1, acquirer])
        value = record.resolve_per_share_value_usd(observed_acquirer_unadjusted_price_usd=price)
        last = float(history.unadjusted[ended[stock], stock])
        if value is not None and row < len(history.days) and np.isfinite(last) and last > 0.0:
            out[stock] = Settlement(row, value[0] / last, True, record.source_reference)
    return out


def broker_payouts(
    history: PriceHistory, records: Mapping[str, Sequence[Mapping[str, Any]]], ticker_of: Callable[[str, date], str],
    stock_with_ticker: Callable[[str, date], int | None],
) -> dict[int, Settlement]:
    """Payouts the broker recorded. New shares are valued at the acquirer's close before the cash can be used."""
    out: dict[int, Settlement] = {}
    for stock, last in history.last_prices().items():
        day = history.days[last]
        ticker = ticker_of(history.security_ids[stock], day).replace("-", ".")
        for record in records.get(ticker, ()):
            processed = date.fromisoformat(str(record["process_date"]))
            if not BROKER_RECORD_DAYS[0] <= (processed - day).days <= BROKER_RECORD_DAYS[1]:
                continue
            dates = [record.get(key) for key in ("process_date", "payable_date", "effective_date")]
            known = max(date.fromisoformat(str(day)) for day in dates if day)
            row = max(history.first_row_after(known), last + 1)
            cash = float(record.get("cash_rate") or (0.0 if record["kind"] == "stock_mergers" else record.get("rate") or 0.0))
            shares = float(record.get("acquirer_rate") or 0.0) / float(record.get("acquiree_rate") or 1.0)
            value = cash
            if shares > 0.0:
                acquirer = stock_with_ticker(str(record["acquirer_symbol"]), processed)
                price = float(history.unadjusted[row - 1, acquirer]) if acquirer is not None and row < len(history.days) else np.nan
                value = cash + shares * price
            before = float(history.unadjusted[last, stock])
            if row >= len(history.days) or not np.isfinite(value) or not (np.isfinite(before) and before > 0.0):
                continue  # without the last real price the payout cannot be compared with the holding
            if value > 0.0 or record["kind"] == "worthless_removals":
                out[stock] = Settlement(row, value / before, True, f"alpaca:{record['id']}")
    return out


def completed_takeovers(history: PriceHistory, events: Mapping[str, Sequence[tuple[datetime, str]]]) -> dict[int, Settlement]:
    """Takeovers proven by the company's own 8-K whose amount is not on record: provisional, at the last traded price.

    Proof is delisting (3.01) together with a completed deal (2.01) or a change of control (5.01), and no bankruptcy
    (1.03). The money is usable only on the first session that opens after the last filing needed for that proof.
    """
    out: dict[int, Settlement] = {}
    for stock, last in history.last_prices().items():
        items: set[str] = set()
        for filed, listed in sorted(events.get(history.security_ids[stock], ())):
            if abs((filed.date() - history.days[last]).days) > TAKEOVER_FILING_DAYS:
                continue
            items |= {item.strip() for item in listed.split(",")}
            if "1.03" in items:
                break
            if "3.01" in items and items & {"2.01", "5.01"}:
                row = max(history.first_open_after(filed), last + 1)
                if row < len(history.days):
                    out[stock] = Settlement(row, 1.0, False, f"8-K of {filed.isoformat()}, amount assumed from the last price")
                break
    return out


def continued_companies(history: PriceHistory, stock_of: Mapping[str, int], roster: pd.DataFrame) -> dict[int, Settlement]:
    """Companies that changed only their SEC number: the same ticker goes on trading under another number within days.

    The holder keeps the shares, so they are sold at the ticker's real opening price on its next session. A price far
    from the last one, or no price at all, means the ticker may have gone to a different company; that is not settled here.
    """
    spans = roster.assign(
        first=pd.to_datetime(roster["valid_from"]), last=pd.to_datetime(roster["valid_to"]), stock=("cik:" + roster["cik"].astype(str)),
    )
    final = spans.sort_values("last").groupby("stock").tail(1)
    pairs = final.merge(spans[["ticker", "stock", "first"]], on="ticker", suffixes=("", "_next"))
    gap = (pairs["first_next"] - pairs["last"]).dt.days
    pairs = pairs.loc[(pairs["stock"] != pairs["stock_next"]) & gap.between(0, SUCCESSOR_GAP_DAYS)]
    ended = history.last_prices()
    out: dict[int, Settlement] = {}
    for old, new in zip(pairs["stock"], pairs["stock_next"], strict=True):
        stock, successor = stock_of.get(str(old)), stock_of.get(str(new))
        if stock is None or successor is None or stock not in ended or ended[stock] + 1 >= len(history.days):
            continue
        row = ended[stock] + 1
        ratio = float(history.unadjusted_open[row, successor]) / float(history.unadjusted[ended[stock], stock])
        if SUCCESSOR_PRICE_RANGE[0] <= ratio <= SUCCESSOR_PRICE_RANGE[1]:
            out[stock] = Settlement(row, ratio, True, f"the ticker trades on as {new}")
    return out


__all__ = [
    "PriceHistory", "Settlement", "broker_payouts", "completed_takeovers", "continued_companies", "documented_payouts",
    "load_merger_payouts",
]
