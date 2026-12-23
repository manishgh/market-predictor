"""Canonical Alpaca SIP trailing daily bar fetcher for live shadow scoring.

Lives under ``collection/free_feeds`` (which is permitted to import ``sources``) so
``cohorts/`` stays strictly isolated from broker/vendor HTTP clients and settings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, Literal, cast

import pandas as pd

from market_predictor.core.calendar import is_xnys_session, parse_optional_utc_timestamp, resolve_xnys_session_clock
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured
from market_predictor.sources.provider_symbols import PROVIDER_ALPACA, provider_symbol

BarsFetchSource = Literal[
    "alpaca_sip",
    "alpaca_credentials_missing",
    "alpaca_sip_failed",
    "alpaca_sip_empty",
]

_BAR_COLUMNS: Final[tuple[str, ...]] = ("symbol", "date", "open", "high", "low", "close", "volume", "available_at_utc")


@dataclass(frozen=True, slots=True)
class AlpacaBarsFetchResult:
    """Fetched trailing OHLCV bars plus explicit failure and coverage audit metadata."""

    bars_df: pd.DataFrame
    bars_source: BarsFetchSource
    batches_attempted: int
    batches_failed: int
    symbols_requested: int
    symbols_returned: int

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "bars_source": self.bars_source,
            "batches_attempted": self.batches_attempted,
            "batches_failed": self.batches_failed,
            "symbols_requested": self.symbols_requested,
            "symbols_returned": self.symbols_returned,
        }


def _opt_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def fetch_alpaca_trailing_daily_bars(
    symbols: Sequence[str],
    *,
    decision_date: date,
    lookback_calendar_days: int = 410,
    alpaca_source: AlpacaSource | None = None,
) -> AlpacaBarsFetchResult:
    """Fetch trailing Alpaca SIP daily bars ending ``decision_date``; never fabricates missing prices."""
    cleaned = list(dict.fromkeys([*(s.strip().upper() for s in symbols if s.strip()), "SPY"]))
    empty_df = pd.DataFrame(columns=list(_BAR_COLUMNS))
    own_name = {provider_symbol(s, PROVIDER_ALPACA): s for s in cleaned}  # Alpaca writes BRK.B, we write BRK-B
    source = alpaca_source if alpaca_source is not None else build_alpaca_source_if_configured()
    if source is None:
        return AlpacaBarsFetchResult(
            bars_df=empty_df,
            bars_source="alpaca_credentials_missing",
            batches_attempted=0,
            batches_failed=0,
            symbols_requested=len(cleaned),
            symbols_returned=0,
        )
    if not cleaned:
        return AlpacaBarsFetchResult(
            bars_df=empty_df,
            bars_source="alpaca_sip_empty",
            batches_attempted=0,
            batches_failed=0,
            symbols_requested=0,
            symbols_returned=0,
        )

    end_utc = resolve_xnys_session_clock(decision_date).session_close_utc.astimezone(UTC)
    start_utc = datetime.combine(
        decision_date - timedelta(days=lookback_calendar_days),
        datetime.min.time(),
        tzinfo=UTC,
    )
    # Alpaca daily bar timestamps denote the start of the day. The complete
    # daily OHLCV is only usable at the actual exchange close (including half days).
    closes: dict[date, datetime] = {}
    rows: list[dict[str, Any]] = []
    returned_syms: set[str] = set()
    batches_attempted = 0
    batches_failed = 0

    def _fetch_batch_rows(batch_syms: tuple[str, ...]) -> list[dict[str, Any]]:
        batch_rows: list[dict[str, Any]] = []
        page_token: str | None = None
        seen_tokens: set[str] = set()
        while True:
            page = source.fetch_bars_page(
                batch_syms,
                start_utc,
                end_utc,
                timeframe="1Day",
                page_token=page_token,
                asof=decision_date,
                adjustment="all",
            )
            for sym, bar_list in page.bars.items():
                sym_u = own_name.get(sym.upper(), sym.upper())
                for item in bar_list:
                    ts = parse_optional_utc_timestamp(item.get("t"))
                    if ts is None or ts > end_utc:
                        continue
                    day = ts.date()
                    if day not in closes:
                        if not is_xnys_session(day):
                            continue
                        closes[day] = resolve_xnys_session_clock(day).session_close_utc
                    batch_rows.append(
                        {
                            "symbol": sym_u,
                            "date": day,
                            "available_at_utc": closes[day],
                            "open": _opt_float(item.get("o")),
                            "high": _opt_float(item.get("h")),
                            "low": _opt_float(item.get("l")),
                            "close": _opt_float(item.get("c")),
                            "volume": _opt_float(item.get("v")),
                        }
                    )
            page_token = page.next_page_token
            if not page_token:
                break
            if page_token in seen_tokens:
                raise RuntimeError("Incomplete Alpaca daily bar pagination")
            seen_tokens.add(page_token)
        return batch_rows

    def _is_provider_wide_error(exc: Exception) -> bool:
        if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
            return True
        msg = str(exc).lower()
        return any(tok in msg for tok in ("network", "timeout", "429", "500", "502", "503", "504", "connection", "rate limit"))

    def _fetch_with_bisect(batch_syms: tuple[str, ...]) -> None:
        nonlocal batches_attempted, batches_failed
        batches_attempted += 1
        try:
            fetched = _fetch_batch_rows(batch_syms)
            rows.extend(fetched)
            for r in fetched:
                returned_syms.add(str(r["symbol"]))
        except Exception as exc:
            if len(batch_syms) <= 1 or _is_provider_wide_error(exc):
                batches_failed += 1
                return
            mid = len(batch_syms) // 2
            _fetch_with_bisect(batch_syms[:mid])
            _fetch_with_bisect(batch_syms[mid:])

    asked = list(own_name)
    for i in range(0, len(asked), 50):
        _fetch_with_bisect(tuple(asked[i : i + 50]))

    bars_df = pd.DataFrame(rows, columns=list(_BAR_COLUMNS))
    if bars_df.empty and batches_failed > 0:
        status: BarsFetchSource = "alpaca_sip_failed"
    elif bars_df.empty:
        status = "alpaca_sip_empty"
    else:
        status = "alpaca_sip"

    return AlpacaBarsFetchResult(
        bars_df=bars_df,
        bars_source=status,
        batches_attempted=batches_attempted,
        batches_failed=batches_failed,
        symbols_requested=len(cleaned),
        symbols_returned=len(returned_syms),
    )


__all__ = ["AlpacaBarsFetchResult", "BarsFetchSource", "fetch_alpaca_trailing_daily_bars"]
