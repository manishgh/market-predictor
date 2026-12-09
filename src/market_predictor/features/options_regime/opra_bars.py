"""Alpaca OPRA option-contract / closing 5Min bar fetchers and synchronized pairing helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Final

import pandas as pd
import requests

from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.core.errors import SealedPeriodError
from market_predictor.features.options_regime.opra_pricing import (
    CLOSE_OBSERVATION_WINDOW_MINUTES,
    FIVE_MIN_BAR_SECONDS,
    HISTORICAL_SEALED_END,
    MAX_CLOSE_STALENESS_SECONDS,
    MAX_SPOT_SKEW_SECONDS,
    OccContract,
    SynchronizedContractObservation,
    parse_occ_option_symbol,
)

ALPACA_OPTIONS_BARS_URL: Final = "https://data.alpaca.markets/v1beta1/options/bars"
ALPACA_STOCKS_BARS_URL: Final = "https://data.alpaca.markets/v2/stocks/bars"


def fetch_contracts_for_symbol(
    base_trading_url: str,
    headers: dict[str, str],
    symbol: str,
    spot: float,
    as_of_date: date,
    *,
    max_dte: int,
    http_get: Callable[..., Any] = requests.get,
) -> list[OccContract]:
    """Fetch targeted front-ATM, 1M ATM+25d-skew, and 3M ATM OCC contracts."""
    contracts_url = f"{base_trading_url.rstrip('/')}/v2/options/contracts"
    is_index = symbol in ("SPY", "QQQ")
    windows: list[tuple[int, int, float, float]] = [
        (2, min(20, max_dte), 0.04 if is_index else 0.08, 1.50),
        (21, min(55, max_dte), 0.10 if is_index else 0.22, 2.50),
    ]
    if max_dte >= 85:
        windows.append((72, min(max_dte, 125), 0.04 if is_index else 0.08, 1.50))

    found: dict[str, OccContract] = {}
    for d_lo, d_hi, pct_w, d_pad in windows:
        if d_hi < d_lo:
            continue
        exp_gte = (as_of_date + timedelta(days=d_lo)).isoformat()
        exp_lte = (as_of_date + timedelta(days=d_hi)).isoformat()
        pad = max(spot * pct_w, d_pad)
        s_lo = f"{max(0.5, spot - pad):.2f}"
        s_hi = f"{spot + pad:.2f}"
        win_added = 0
        for status_val in ("active", "inactive"):
            resp = http_get(
                contracts_url,
                params={
                    "underlying_symbols": symbol,
                    "status": status_val,
                    "expiration_date_gte": exp_gte,
                    "expiration_date_lte": exp_lte,
                    "strike_price_gte": s_lo,
                    "strike_price_lte": s_hi,
                    "limit": 1000,
                },
                headers=headers,
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
            raw_list = payload.get("option_contracts", []) if isinstance(payload, dict) else []
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                occ = parse_occ_option_symbol(str(item.get("symbol") or ""))
                if occ is not None and occ.underlying == symbol:
                    found[occ.symbol] = occ
                    win_added += 1
            if status_val == "active" and win_added >= 4:
                break

    selected: list[OccContract] = []
    seen: set[str] = set()

    def _take(cands: list[OccContract], limit_n: int) -> None:
        for c in cands:
            if c.symbol not in seen:
                selected.append(c)
                seen.add(c.symbol)
                if len(selected) >= 40:
                    return
                limit_n -= 1
                if limit_n <= 0:
                    return

    front = sorted(
        [c for c in found.values() if 2 <= (c.expiration - as_of_date).days <= 20],
        key=lambda c: (abs(c.strike - spot), c.expiration),
    )
    _take(front, 10)

    mid_all = [c for c in found.values() if 21 <= (c.expiration - as_of_date).days <= 65]
    mid_atm = sorted(mid_all, key=lambda c: (abs(c.strike - spot), abs((c.expiration - as_of_date).days - 31)))
    _take(mid_atm, 6)

    put_target = spot * (0.955 if is_index else 0.90)
    mid_puts = sorted(
        [c for c in mid_all if c.option_type == "put" and c.strike <= spot],
        key=lambda c: (abs(c.strike - put_target), abs((c.expiration - as_of_date).days - 31)),
    )
    _take(mid_puts, 6)

    call_target = spot * (1.045 if is_index else 1.10)
    mid_calls = sorted(
        [c for c in mid_all if c.option_type == "call" and c.strike >= spot],
        key=lambda c: (abs(c.strike - call_target), abs((c.expiration - as_of_date).days - 31)),
    )
    _take(mid_calls, 6)

    back = sorted(
        [c for c in found.values() if 66 <= (c.expiration - as_of_date).days <= 130],
        key=lambda c: (abs(c.strike - spot), abs((c.expiration - as_of_date).days - 91)),
    )
    _take(back, 8)
    return selected


def fetch_closing_option_5min_bars(
    headers: dict[str, str],
    contracts: list[OccContract],
    as_of_date: date,
    *,
    session_close_utc: datetime,
    unseal_final_test_period: bool = False,
    http_get: Callable[..., Any] = requests.get,
) -> dict[str, tuple[float, int, datetime]]:
    """Fetch latest closing-window ``5Min`` option ``close`` (``[close - 15m, close]``, zero post-close trades)."""
    if as_of_date <= HISTORICAL_SEALED_END and not unseal_final_test_period:
        raise SealedPeriodError(f"OPRA bars refused on or before {HISTORICAL_SEALED_END.isoformat()}")
    if not contracts:
        return {}

    win_start_utc = session_close_utc - timedelta(minutes=CLOSE_OBSERVATION_WINDOW_MINUTES)
    query_end_utc = session_close_utc - timedelta(seconds=1)
    out: dict[str, tuple[float, int, datetime]] = {}
    syms = [c.symbol for c in contracts]

    for off in range(0, len(syms), 80):
        chunk = syms[off : off + 80]
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(chunk),
                "timeframe": "5Min",
                "start": win_start_utc.isoformat(),
                "end": query_end_utc.isoformat(),
                "limit": 1000,
            }
            if page_token:
                params["page_token"] = page_token
            resp = http_get(ALPACA_OPTIONS_BARS_URL, params=params, headers=headers, timeout=25)
            if resp.status_code != 200:
                break
            js = resp.json()
            bars_map = js.get("bars", {}) if isinstance(js, dict) else {}
            for sym_k, b_list in bars_map.items():
                if not isinstance(b_list, list) or not b_list:
                    continue
                sym_up = str(sym_k).upper()
                for b in b_list:
                    b_ts = pd.Timestamp(str(b["t"])).tz_convert("UTC").to_pydatetime()
                    b_day = pd.Timestamp(b_ts).tz_convert(MARKET_TIMEZONE).date()
                    if b_day > as_of_date:
                        raise SealedPeriodError(f"OPRA 5Min bar after as_of_date ({b_day} > {as_of_date})")
                    if b_day != as_of_date:
                        continue
                    if b_ts < win_start_utc or (b_ts + timedelta(seconds=FIVE_MIN_BAR_SECONDS)) > session_close_utc:
                        continue
                    px = float(b.get("c") or 0.0)
                    n_tr = int(b.get("n") or b.get("v") or 0)
                    if px <= 0.0 or n_tr < 1:
                        continue
                    prev = out.get(sym_up)
                    if prev is None or b_ts >= prev[2]:
                        out[sym_up] = (px, n_tr, b_ts)
            page_token = js.get("next_page_token") if isinstance(js, dict) else None
            if not page_token:
                break
    return out


def fetch_closing_underlying_5min_bars(
    headers: dict[str, str],
    symbols: list[str],
    as_of_date: date,
    *,
    session_close_utc: datetime,
    stock_feed: str = "sip",
    unseal_final_test_period: bool = False,
    http_get: Callable[..., Any] = requests.get,
) -> dict[str, dict[datetime, float]]:
    """Fetch closing-window ``5Min`` unadjusted underlying ``close`` bars (``[close - 15m, close]``)."""
    if as_of_date <= HISTORICAL_SEALED_END and not unseal_final_test_period:
        raise SealedPeriodError(f"underlying 5Min bars refused on or before {HISTORICAL_SEALED_END.isoformat()}")
    uniq = sorted({s.upper().strip() for s in symbols if s.strip()})
    if not uniq:
        return {}

    win_start_utc = session_close_utc - timedelta(minutes=CLOSE_OBSERVATION_WINDOW_MINUTES)
    query_end_utc = session_close_utc - timedelta(seconds=1)
    out: dict[str, dict[datetime, float]] = {}

    for off in range(0, len(uniq), 50):
        chunk = uniq[off : off + 50]
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(chunk),
                "timeframe": "5Min",
                "start": win_start_utc.isoformat(),
                "end": query_end_utc.isoformat(),
                "feed": stock_feed,
                "adjustment": "raw",
                "limit": 10000,
            }
            if page_token:
                params["page_token"] = page_token
            resp = http_get(ALPACA_STOCKS_BARS_URL, params=params, headers=headers, timeout=25)
            if resp.status_code != 200:
                break
            js = resp.json()
            bars_map = js.get("bars", {}) if isinstance(js, dict) else {}
            for sym_k, b_list in bars_map.items():
                if not isinstance(b_list, list) or not b_list:
                    continue
                sym_up = str(sym_k).upper()
                for b in b_list:
                    b_ts = pd.Timestamp(str(b["t"])).tz_convert("UTC").to_pydatetime()
                    b_day = pd.Timestamp(b_ts).tz_convert(MARKET_TIMEZONE).date()
                    if b_day > as_of_date:
                        raise SealedPeriodError(f"underlying 5Min bar after as_of_date ({b_day} > {as_of_date})")
                    if b_day != as_of_date:
                        continue
                    if b_ts < win_start_utc or (b_ts + timedelta(seconds=FIVE_MIN_BAR_SECONDS)) > session_close_utc:
                        continue
                    px = float(b.get("c") or 0.0)
                    if px > 0.0:
                        out.setdefault(sym_up, {})[b_ts] = px
            page_token = js.get("next_page_token") if isinstance(js, dict) else None
            if not page_token:
                break
    return out


def fetch_session_option_bars(
    headers: dict[str, str],
    contracts: list[OccContract],
    as_of_date: date,
    *,
    unseal_final_test_period: bool = False,
    http_get: Callable[..., Any] = requests.get,
) -> dict[str, tuple[float, int]]:
    """Fetch ``as_of_date`` ``1Day`` OPRA daily-VWAP proxy bars (diagnostic ``vwap_proxy_*`` columns only)."""
    if as_of_date <= HISTORICAL_SEALED_END and not unseal_final_test_period:
        raise SealedPeriodError(f"OPRA bars refused on or before {HISTORICAL_SEALED_END.isoformat()}")
    if not contracts:
        return {}

    start_iso = datetime.combine(as_of_date, time(0, 0), tzinfo=UTC).isoformat()
    end_iso = datetime.combine(as_of_date, time(23, 59, 59), tzinfo=UTC).isoformat()
    out: dict[str, tuple[float, int]] = {}
    syms = [c.symbol for c in contracts]

    for off in range(0, len(syms), 80):
        chunk = syms[off : off + 80]
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(chunk),
                "timeframe": "1Day",
                "start": start_iso,
                "end": end_iso,
                "limit": 1000,
            }
            if page_token:
                params["page_token"] = page_token
            resp = http_get(ALPACA_OPTIONS_BARS_URL, params=params, headers=headers, timeout=25)
            if resp.status_code != 200:
                break
            js = resp.json()
            bars_map = js.get("bars", {}) if isinstance(js, dict) else {}
            for sym_k, b_list in bars_map.items():
                if not isinstance(b_list, list) or not b_list:
                    continue
                for b in b_list:
                    b_day = pd.Timestamp(str(b["t"])).tz_convert(MARKET_TIMEZONE).date()
                    if b_day > as_of_date:
                        raise SealedPeriodError(f"OPRA bar after as_of_date ({b_day} > {as_of_date})")
                    if b_day == as_of_date:
                        px = float(b.get("vw") or b.get("c") or 0.0)
                        n_tr = int(b.get("n") or b.get("v") or 1)
                        if px > 0.0:
                            out[str(sym_k).upper()] = (px, max(n_tr, 1))
            page_token = js.get("next_page_token") if isinstance(js, dict) else None
            if not page_token:
                break
    return out


def pair_synchronized_close_contracts(
    contracts: list[OccContract],
    option_5m_map: Mapping[str, tuple[float, int, datetime]],
    underlying_5m_map: Mapping[str, Mapping[datetime, float]],
    *,
    session_close_utc: datetime,
) -> list[SynchronizedContractObservation]:
    """Pair each contract's closing-window ``5Min`` option close with timestamp-matched ``5Min`` underlying spot."""
    paired: list[SynchronizedContractObservation] = []
    for c in contracts:
        opt_hit = option_5m_map.get(c.symbol)
        if opt_hit is None:
            continue
        opt_px, n_tr, opt_ts = opt_hit
        und_bars = underlying_5m_map.get(c.underlying)
        if not und_bars:
            continue
        best_u_ts = min(und_bars.keys(), key=lambda u_ts: abs((u_ts - opt_ts).total_seconds()))
        skew_sec = abs((best_u_ts - opt_ts).total_seconds())
        staleness_sec = (session_close_utc - (opt_ts + timedelta(seconds=FIVE_MIN_BAR_SECONDS))).total_seconds()
        if skew_sec > MAX_SPOT_SKEW_SECONDS or staleness_sec < 0.0 or staleness_sec > MAX_CLOSE_STALENESS_SECONDS:
            continue
        u_spot = float(und_bars[best_u_ts])
        if u_spot <= 0.0 or opt_px <= 0.0 or n_tr < 1:
            continue
        paired.append(
            SynchronizedContractObservation(
                contract=c,
                option_price=opt_px,
                trade_count=n_tr,
                underlying_spot=u_spot,
                option_bar_start_utc=opt_ts,
                underlying_bar_start_utc=best_u_ts,
                spot_skew_seconds=float(skew_sec),
                close_staleness_seconds=float(staleness_sec),
            )
        )
    return paired


__all__ = [
    "ALPACA_OPTIONS_BARS_URL",
    "ALPACA_STOCKS_BARS_URL",
    "fetch_closing_option_5min_bars",
    "fetch_closing_underlying_5min_bars",
    "fetch_contracts_for_symbol",
    "fetch_session_option_bars",
    "pair_synchronized_close_contracts",
]
