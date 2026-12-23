from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit

import pandas as pd

from market_predictor.config import Settings
from market_predictor.core.json_integrity import parse_strict_json_object
from market_predictor.sources.http import HttpByteResponse, HttpClient


@dataclass(frozen=True, slots=True)
class AlpacaNewsPage:
    request_page_token: str | None
    next_page_token: str | None
    news: tuple[dict[str, Any], ...]
    response_headers: dict[str, str] = field(default_factory=dict)
    raw_payload: dict[str, Any] | None = None
    raw_body: bytes | None = None
    requested_url: str | None = None
    status_code: int | None = None
    retrieved_at_utc: datetime | None = None
    final_url: str | None = None
    redirect_chain: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AlpacaBarsPage:
    request_page_token: str | None
    next_page_token: str | None
    bars: dict[str, tuple[dict[str, Any], ...]]
    response_headers: dict[str, str]
    raw_payload: dict[str, Any] | None = None
    raw_body: bytes | None = None
    requested_url: str | None = None
    status_code: int | None = None
    retrieved_at_utc: datetime | None = None
    final_url: str | None = None
    redirect_chain: tuple[str, ...] = ()
    transport_response: HttpByteResponse | None = None


def _verify_bars_page_request_url(
    requested_url: str,
    *,
    params: dict[str, Any],
) -> None:
    parsed = urlsplit(requested_url)
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    expected = {str(key): str(value) for key, value in params.items()}
    if (
        parsed.scheme.lower() != "https"
        or parsed.hostname != "data.alpaca.markets"
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != "/v2/stocks/bars"
        or parsed.fragment
        or len(pairs) != len(expected)
        or {key: value for key, value in pairs} != expected
    ):
        raise RuntimeError("Alpaca bars page request URL does not match the frozen query")


class AlpacaSource:
    news_url = "https://data.alpaca.markets/v1beta1/news"
    bars_url = "https://data.alpaca.markets/v2/stocks/bars"
    trades_url = "https://data.alpaca.markets/v2/stocks/trades"
    quotes_url = "https://data.alpaca.markets/v2/stocks/quotes"
    corporate_actions_url = "https://data.alpaca.markets/v1/corporate-actions"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = HttpClient()

    @property
    def headers(self) -> dict[str, str]:
        if not self.settings.has_alpaca:
            raise ValueError("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required.")
        return {
            "APCA-API-KEY-ID": self.settings.alpaca_api_key_id or "",
            "APCA-API-SECRET-KEY": self.settings.alpaca_api_secret_value or "",
        }

    def fetch_news_page(
        self,
        ticker: str,
        start: datetime,
        end: datetime,
        *,
        page_token: str | None = None,
        include_content: bool = True,
        limit: int = 50,
    ) -> AlpacaNewsPage:
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Alpaca news bounds must be timezone-aware")
        if start >= end:
            raise ValueError("Alpaca news start must precede end")
        if limit < 1 or limit > 50:
            raise ValueError("Alpaca news page limit must be between 1 and 50")
        params: dict[str, Any] = {
            "symbols": ticker.upper(),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "sort": "asc",
            "limit": limit,
            "include_content": str(include_content).lower(),
        }
        if page_token:
            params["page_token"] = page_token
        payload = self.client.get_json(
            self.news_url,
            params=params,
            headers=self.headers,
        )
        if not isinstance(payload, dict):
            raise RuntimeError("Alpaca news response must be an object")
        raw_news = payload.get("news", [])
        if not isinstance(raw_news, list) or any(
            not isinstance(item, dict) for item in raw_news
        ):
            raise RuntimeError("Alpaca news response has invalid news rows")
        next_token_value = payload.get("next_page_token")
        next_token = (
            str(next_token_value).strip()
            if next_token_value is not None and str(next_token_value).strip()
            else None
        )
        return AlpacaNewsPage(
            request_page_token=page_token,
            next_page_token=next_token,
            news=tuple({str(key): value for key, value in item.items()} for item in raw_news),
            response_headers={},
            raw_payload={str(key): value for key, value in payload.items()},
        )

    def fetch_news_page_observed(
        self,
        ticker: str,
        start: datetime,
        end: datetime,
        *,
        page_token: str | None = None,
        include_content: bool = True,
        limit: int = 50,
        maximum_body_bytes: int = 16 * 1024 * 1024,
        allow_redirects: bool = True,
    ) -> AlpacaNewsPage:
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Alpaca news bounds must be timezone-aware")
        if start >= end:
            raise ValueError("Alpaca news start must precede end")
        if limit < 1 or limit > 50:
            raise ValueError("Alpaca news page limit must be between 1 and 50")
        params: dict[str, Any] = {
            "symbols": ticker.upper(),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "sort": "asc",
            "limit": limit,
            "include_content": str(include_content).lower(),
        }
        if page_token:
            params["page_token"] = page_token
        response = self.client.get_bytes_with_metadata(
            self.news_url,
            params=params,
            headers=self.headers,
            maximum_body_bytes=maximum_body_bytes,
            allow_redirects=allow_redirects,
        )
        try:
            payload = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Alpaca news response is not valid UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Alpaca news response must be an object")
        raw_news = payload.get("news", [])
        if not isinstance(raw_news, list) or any(
            not isinstance(item, dict) for item in raw_news
        ):
            raise RuntimeError("Alpaca news response has invalid news rows")
        next_token_value = payload.get("next_page_token")
        next_token = (
            str(next_token_value).strip()
            if next_token_value is not None and str(next_token_value).strip()
            else None
        )
        return AlpacaNewsPage(
            request_page_token=page_token,
            next_page_token=next_token,
            news=tuple(
                {str(key): value for key, value in item.items()}
                for item in raw_news
            ),
            response_headers=dict(response.safe_headers),
            raw_payload={str(key): value for key, value in payload.items()},
            raw_body=response.body,
            requested_url=response.requested_url,
            status_code=response.status_code,
            retrieved_at_utc=response.retrieved_at_utc,
            final_url=response.final_url,
            redirect_chain=response.redirect_chain,
        )

    def fetch_daily_bars(self, ticker: str, start: datetime, end: datetime | None = None) -> pd.DataFrame:
        end = end or datetime.now(UTC)
        params = {
            "symbols": ticker.upper(),
            "timeframe": "1Day",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "feed": self.settings.alpaca_stock_feed,
            "limit": 10000,
            "adjustment": "all",
        }
        rows = self._fetch_bar_rows(ticker, params)
        if not rows:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        frame = pd.DataFrame(rows).rename(columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        frame["date"] = pd.to_datetime(frame["timestamp"], utc=True).dt.date
        return frame[["date", "open", "high", "low", "close", "volume"]].sort_values("date")

    def fetch_bars_page(
        self,
        symbols: tuple[str, ...],
        start: datetime,
        end: datetime,
        *,
        timeframe: str,
        page_token: str | None = None,
        asof: date | Literal["-"] | None = None,
        limit: int = 10_000,
        retries: int = 5,
        adjustment: str = "all",
    ) -> AlpacaBarsPage:
        """Fetch one auditable multi-symbol historical-bars page."""

        if adjustment not in {"raw", "all"}:
            raise ValueError("Alpaca bars adjustment must be raw or all")

        normalized = tuple(
            dict.fromkeys(
                symbol.upper().strip()
                for symbol in symbols
                if symbol.strip()
            )
        )
        if not normalized:
            raise ValueError("Alpaca bars page requires at least one symbol")
        if len(normalized) > 50:
            raise ValueError("Alpaca bars page supports at most 50 symbols")
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Alpaca bars page bounds must be timezone-aware")
        if start >= end:
            raise ValueError("Alpaca bars page start must precede end")
        if limit < 1 or limit > 10_000:
            raise ValueError("Alpaca bars page limit must be 1..10000")
        if asof is None:
            raise ValueError("Alpaca bars page requires an explicit point-in-time asof date")
        if self.settings.alpaca_stock_feed.lower().strip() != "sip":
            raise ValueError("Alpaca bars page requires the consolidated SIP feed")
        params: dict[str, Any] = {
            "symbols": ",".join(normalized),
            "timeframe": timeframe,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "feed": self.settings.alpaca_stock_feed,
            "limit": limit,
            "adjustment": adjustment,
            "sort": "asc",
        }
        if page_token:
            params["page_token"] = page_token
        params["asof"] = "-" if asof == "-" else asof.isoformat()
        response = self.client.get_bytes_with_metadata(
            self.bars_url,
            params=params,
            headers=self.headers,
            retries=retries,
            maximum_body_bytes=32 * 1024 * 1024,
            allow_redirects=False,
        )
        return decode_bars_page_response(response, expected_params=params)

    def _fetch_bar_rows(self, ticker: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        request_params = dict(params)
        rows: list[dict[str, Any]] = []
        while True:
            payload = self.client.get_json(self.bars_url, params=request_params, headers=self.headers)
            rows.extend(payload.get("bars", {}).get(ticker.upper(), []))
            token = payload.get("next_page_token")
            if not token:
                break
            request_params["page_token"] = token
        return rows


def decode_bars_page_response(
    response: HttpByteResponse, *, expected_params: dict[str, Any],
) -> AlpacaBarsPage:
    """Replay the same exact response checks used by live historical-bar fetching."""
    params = expected_params
    normalized = tuple(str(params["symbols"]).split(","))
    page_token = str(params["page_token"]) if params.get("page_token") is not None else None
    if (
        response.status_code != 200
        or response.redirect_chain
        or response.final_url != response.requested_url
    ):
        raise RuntimeError("Alpaca bars page transport must be a direct HTTP 200 response")
    if (
        response.retrieved_at_utc.tzinfo is None
        or response.retrieved_at_utc.utcoffset() is None
    ):
        raise RuntimeError("Alpaca bars page retrieval time must be timezone-aware")
    _verify_bars_page_request_url(response.requested_url, params=params)
    if (response.content_type or "").split(";", maxsplit=1)[0].strip().lower() != "application/json":
        raise RuntimeError("Alpaca bars page response must use application/json")
    if (
        response.body_length != len(response.body)
        or response.sha256 != sha256(response.body).hexdigest()
        or response.body_representation != "http_entity_encoded"
    ):
        raise RuntimeError("Alpaca bars page response body metadata is inconsistent")
    try:
        payload = parse_strict_json_object(response.body, label="Alpaca bars page response")
    except ValueError as exc:
        raise RuntimeError("Alpaca bars page response is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Alpaca bars page response must be an object")
    raw_bars = payload.get("bars", {})
    if not isinstance(raw_bars, dict):
        raise RuntimeError("Alpaca bars page has invalid bars")
    unexpected = sorted(
        set(str(symbol).upper() for symbol in raw_bars).difference(
            normalized
        )
    )
    if unexpected:
        raise RuntimeError(
            "Alpaca bars page returned unexpected symbols: "
            + ", ".join(unexpected)
        )
    bars: dict[str, tuple[dict[str, Any], ...]] = {}
    for symbol, rows in raw_bars.items():
        if str(symbol).upper() in bars:
            raise RuntimeError("Alpaca bars page has colliding normalized symbols")
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) for row in rows
        ):
            raise RuntimeError(
                f"Alpaca bars page has invalid rows for {symbol}"
            )
        bars[str(symbol).upper()] = tuple(
            {str(key): value for key, value in row.items()}
            for row in rows
        )
    next_value = payload.get("next_page_token")
    next_token = (
        str(next_value).strip()
        if next_value is not None and str(next_value).strip()
        else None
    )
    return AlpacaBarsPage(
        request_page_token=page_token,
        next_page_token=next_token,
        bars=bars,
        response_headers={
            str(key): str(value)
            for key, value in response.safe_headers
        },
        raw_payload={
            str(key): value for key, value in payload.items()
        },
        raw_body=response.body,
        requested_url=response.requested_url,
        status_code=response.status_code,
        retrieved_at_utc=response.retrieved_at_utc,
        final_url=response.final_url,
        redirect_chain=response.redirect_chain,
        transport_response=response,
    )
