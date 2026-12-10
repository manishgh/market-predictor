"""Alpaca OPRA option-chain snapshot adapter and settings-backed Alpaca factory."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

from market_predictor.config import Settings, get_settings
from market_predictor.core.calendar import MARKET_TIMEZONE, ensure_utc
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.http import HttpClient

ALPACA_OPRA_SNAPSHOTS_URL_TEMPLATE: Final[str] = (
    "https://data.alpaca.markets/v1beta1/options/snapshots/{underlying}"
)
_OCC_RE: Final[re.Pattern[str]] = re.compile(r"^([A-Z][A-Z0-9.]{0,5})\s*(\d{6})([CP])(\d{8})$")


@dataclass(frozen=True, slots=True)
class OpraSnapshotContractRow:
    """One normalized live Alpaca OPRA option-chain snapshot quote and Greeks record."""

    underlying: str
    contract_symbol: str
    expiration_date: date
    option_type: Literal["call", "put"]
    strike: float
    bid_price: float | None
    ask_price: float | None
    mid_price: float | None
    last_trade_price: float | None
    implied_volatility: float | None
    delta: float | None
    gamma: float | None
    theta: float | None
    vega: float | None
    quote_timestamp_utc: str | None
    trade_timestamp_utc: str | None
    observed_at_utc: datetime
    available_date: date

    def to_dict(self) -> dict[str, Any]:
        return {
            "underlying": self.underlying,
            "contract_symbol": self.contract_symbol,
            "expiration_date": self.expiration_date.isoformat(),
            "option_type": self.option_type,
            "strike": self.strike,
            "bid_price": self.bid_price,
            "ask_price": self.ask_price,
            "mid_price": self.mid_price,
            "last_trade_price": self.last_trade_price,
            "implied_volatility": self.implied_volatility,
            "delta": self.delta,
            "gamma": self.gamma,
            "theta": self.theta,
            "vega": self.vega,
            "quote_timestamp_utc": self.quote_timestamp_utc,
            "trade_timestamp_utc": self.trade_timestamp_utc,
            "observed_at_utc": self.observed_at_utc.isoformat(),
            "available_date": self.available_date.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class OpraChainSnapshotFetchResult:
    """Raw JSON pages and normalized contracts for one underlying's OPRA chain snapshot."""

    underlying: str
    requested_url: str
    observed_at_utc: datetime
    available_date: date
    raw_body: bytes
    sha256: str
    contracts: tuple[OpraSnapshotContractRow, ...]


def build_alpaca_source_if_configured(settings: Settings | None = None) -> AlpacaSource | None:
    """Return an ``AlpacaSource`` when Alpaca credentials exist, otherwise ``None``."""
    resolved = settings or get_settings()
    if not resolved.has_alpaca:
        return None
    return AlpacaSource(resolved)


def _opt_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        parsed = float(str(raw))
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_occ_fields(symbol: str) -> tuple[str, date, Literal["call", "put"], float] | None:
    match = _OCC_RE.match(symbol.strip().upper())
    if match is None:
        return None
    und, yymmdd, cp, strike_raw = match.groups()
    try:
        exp = datetime.strptime(yymmdd, "%y%m%d").date()
    except ValueError:
        return None
    strike = int(strike_raw) / 1000.0
    if strike <= 0.0:
        return None
    opt_type: Literal["call", "put"] = "call" if cp == "C" else "put"
    return und, exp, opt_type, strike


def parse_alpaca_opra_snapshot_payload(
    payload: Mapping[str, Any],
    *,
    underlying: str,
    observed_at_utc: datetime,
) -> list[OpraSnapshotContractRow]:
    """Normalize an Alpaca ``/v1beta1/options/snapshots/{underlying}`` response payload."""
    obs_utc = ensure_utc(observed_at_utc)
    available_date = obs_utc.astimezone(ZoneInfo(MARKET_TIMEZONE)).date()
    snapshots = payload.get("snapshots")
    if not isinstance(snapshots, Mapping):
        raise DataReadinessError(f"Alpaca OPRA snapshot payload for {underlying} is missing snapshots map")

    target_und = underlying.strip().upper()
    rows: list[OpraSnapshotContractRow] = []
    for raw_symbol, entry in snapshots.items():
        if not isinstance(entry, Mapping):
            continue
        parsed_occ = _parse_occ_fields(str(raw_symbol))
        if parsed_occ is None:
            continue
        occ_und, exp_date, opt_type, strike = parsed_occ
        raw_quote = entry.get("latestQuote")
        raw_trade = entry.get("latestTrade")
        raw_greeks = entry.get("greeks")
        quote: Mapping[str, Any] = raw_quote if isinstance(raw_quote, Mapping) else {}
        trade: Mapping[str, Any] = raw_trade if isinstance(raw_trade, Mapping) else {}
        greeks: Mapping[str, Any] = raw_greeks if isinstance(raw_greeks, Mapping) else {}

        bid = _opt_float(quote.get("bp"))
        ask = _opt_float(quote.get("ap"))
        last_px = _opt_float(trade.get("p"))
        mid: float | None = None
        if bid is not None and ask is not None and bid > 0.0 and ask > 0.0 and ask >= bid:
            mid = 0.5 * (bid + ask)
        elif last_px is not None and last_px > 0.0:
            mid = last_px

        rows.append(
            OpraSnapshotContractRow(
                underlying=target_und or occ_und,
                contract_symbol=str(raw_symbol).strip().upper(),
                expiration_date=exp_date,
                option_type=opt_type,
                strike=strike,
                bid_price=bid,
                ask_price=ask,
                mid_price=mid,
                last_trade_price=last_px,
                implied_volatility=_opt_float(entry.get("impliedVolatility")),
                delta=_opt_float(greeks.get("delta")),
                gamma=_opt_float(greeks.get("gamma")),
                theta=_opt_float(greeks.get("theta")),
                vega=_opt_float(greeks.get("vega")),
                quote_timestamp_utc=str(quote.get("t")).strip() if quote.get("t") else None,
                trade_timestamp_utc=str(trade.get("t")).strip() if trade.get("t") else None,
                observed_at_utc=obs_utc,
                available_date=available_date,
            )
        )
    rows.sort(key=lambda r: (r.expiration_date, r.option_type, r.strike, r.contract_symbol))
    return rows


class AlpacaOpraSnapshotSource:
    """Fetch live Alpaca OPRA option-chain snapshots using existing Alpaca credentials."""

    def __init__(
        self,
        *,
        alpaca_source: AlpacaSource | None,
        client: HttpClient | None = None,
        feed: str = "opra",
    ) -> None:
        self._alpaca_source = alpaca_source
        self.client = client or (alpaca_source.client if alpaca_source is not None else HttpClient())
        self.feed = feed

    @classmethod
    def from_settings(cls, settings: Settings | None = None, *, feed: str = "opra") -> AlpacaOpraSnapshotSource:
        return cls(alpaca_source=build_alpaca_source_if_configured(settings), feed=feed)

    @property
    def is_configured(self) -> bool:
        return self._alpaca_source is not None and self._alpaca_source.settings.has_alpaca

    def fetch_chain_snapshot(
        self,
        underlying: str,
        *,
        limit: int = 1000,
    ) -> OpraChainSnapshotFetchResult:
        """Fetch live option-chain snapshot for ``underlying`` (paginating up to all active contracts)."""
        if not self.is_configured or self._alpaca_source is None:
            raise DataReadinessError("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required for OPRA snapshots.")
        symbol = underlying.strip().upper()
        if not symbol:
            raise ValueError("underlying symbol must be non-empty")

        url = ALPACA_OPRA_SNAPSHOTS_URL_TEMPLATE.format(underlying=symbol)
        headers = self._alpaca_source.headers
        merged_snapshots: dict[str, Any] = {}
        page_token: str | None = None
        seen_tokens: set[str] = set()
        first_requested_url = url
        observed_at = datetime.now(UTC)

        while True:
            params: dict[str, Any] = {"feed": self.feed, "limit": limit}
            if page_token is not None:
                params["page_token"] = page_token
            try:
                response = self.client.get_bytes_with_metadata(url, params=params, headers=headers)
            except Exception as exc:
                raise DataReadinessError(f"Alpaca OPRA snapshot fetch failed for {symbol}: {exc}") from exc
            if not merged_snapshots:
                first_requested_url = response.requested_url
                observed_at = response.retrieved_at_utc.astimezone(UTC)
            try:
                payload = json.loads(response.body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DataReadinessError(f"Alpaca OPRA snapshot response for {symbol} is not valid JSON") from exc
            if not isinstance(payload, Mapping):
                raise DataReadinessError(f"Alpaca OPRA snapshot response for {symbol} must be a JSON object")
            snaps = payload.get("snapshots")
            if isinstance(snaps, Mapping):
                for contract_key, contract_val in snaps.items():
                    merged_snapshots[str(contract_key)] = contract_val
            next_token_raw = payload.get("next_page_token")
            next_token = str(next_token_raw).strip() if next_token_raw else None
            if not next_token:
                break
            if next_token in seen_tokens:
                raise DataReadinessError(f"Alpaca OPRA snapshot pagination repeated page_token for {symbol}")
            seen_tokens.add(next_token)
            page_token = next_token

        canonical_payload = {"underlying": symbol, "snapshots": merged_snapshots}
        raw_bytes = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

        contracts = parse_alpaca_opra_snapshot_payload(
            canonical_payload,
            underlying=symbol,
            observed_at_utc=observed_at,
        )
        available_date = observed_at.astimezone(ZoneInfo(MARKET_TIMEZONE)).date()
        return OpraChainSnapshotFetchResult(
            underlying=symbol,
            requested_url=first_requested_url,
            observed_at_utc=observed_at,
            available_date=available_date,
            raw_body=raw_bytes,
            sha256=sha256(raw_bytes).hexdigest(),
            contracts=tuple(contracts),
        )


__all__ = [
    "ALPACA_OPRA_SNAPSHOTS_URL_TEMPLATE",
    "AlpacaOpraSnapshotSource",
    "OpraChainSnapshotFetchResult",
    "OpraSnapshotContractRow",
    "build_alpaca_source_if_configured",
    "parse_alpaca_opra_snapshot_payload",
]
