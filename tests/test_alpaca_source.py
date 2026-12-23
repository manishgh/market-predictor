from __future__ import annotations

import json
import unittest
from dataclasses import replace
from datetime import UTC, date, datetime
from hashlib import sha256
from unittest.mock import Mock
from urllib.parse import urlencode

from market_predictor.config import Settings
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.http import HttpByteResponse


def _bars_url(
    symbols: str,
    *,
    start: datetime,
    end: datetime,
    asof: date | None,
    adjustment: str = "all",
) -> str:
    params: dict[str, object] = {
        "symbols": symbols,
        "timeframe": "1Min",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "feed": "sip",
        "limit": 10_000,
        "adjustment": adjustment,
        "sort": "asc",
    }
    if asof is not None:
        params["asof"] = asof.isoformat()
    return f"https://data.alpaca.markets/v2/stocks/bars?{urlencode(params)}"


class AlpacaSourceTests(unittest.TestCase):
    def test_prospective_news_page_preserves_exact_http_body(self) -> None:
        source = AlpacaSource(
            Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret")
        )
        payload = {
            "news": [
                {
                    "id": 1,
                    "created_at": "2026-08-15T10:00:00Z",
                    "updated_at": "2026-08-15T10:05:00Z",
                    "headline": "Broker action",
                    "source": "benzinga",
                    "symbols": ["AAPL"],
                }
            ],
            "next_page_token": "next",
        }
        body = json.dumps(payload, sort_keys=True).encode()
        final_url = "https://data.alpaca.markets/v1beta1/news?symbols=AAPL"
        redirect_chain = (
            "https://data.alpaca.markets/news-redirect",
            final_url,
        )
        client = Mock()
        client.get_bytes_with_metadata.return_value = _byte_response(
            body,
            "https://data.alpaca.markets/v1beta1/news",
            final_url=final_url,
            redirect_chain=redirect_chain,
        )
        source.client = client

        page = source.fetch_news_page_observed(
            "AAPL",
            datetime(2026, 8, 15, 9, tzinfo=UTC),
            datetime(2026, 8, 15, 11, tzinfo=UTC),
        )

        self.assertEqual(page.raw_body, body)
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.next_page_token, "next")
        self.assertEqual(page.news[0]["id"], 1)
        self.assertEqual(page.final_url, final_url)
        self.assertEqual(page.redirect_chain, redirect_chain)
        self.assertEqual(client.get_bytes_with_metadata.call_args.kwargs["maximum_body_bytes"], 16 * 1024 * 1024)

        source.fetch_news_page_observed(
            "AAPL", datetime(2026, 8, 15, 9, tzinfo=UTC), datetime(2026, 8, 15, 11, tzinfo=UTC),
            maximum_body_bytes=8 * 1024 * 1024,
        )
        self.assertEqual(client.get_bytes_with_metadata.call_args.kwargs["maximum_body_bytes"], 8 * 1024 * 1024)


    def test_multi_symbol_bar_page_preserves_tokens_and_rate_headers(
        self,
    ) -> None:
        source = AlpacaSource(
            Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret")
        )
        client = Mock()
        payload = {
            "bars": {
                "AAPL": [
                    {
                        "t": "2026-07-01T13:30:00Z",
                        "o": 100.0,
                        "h": 101.0,
                        "l": 99.0,
                        "c": 100.5,
                        "v": 1000,
                    }
                ]
            },
            "next_page_token": "next",
        }
        body = json.dumps(payload, sort_keys=True).encode()
        start = datetime(2026, 7, 1, 13, 30, tzinfo=UTC)
        end = datetime(2026, 7, 1, 14, 30, tzinfo=UTC)
        requested_url = _bars_url(
            "AAPL,MSFT",
            start=start,
            end=end,
            asof=date(2026, 7, 1),
        )
        retrieved_at = datetime(2026, 7, 1, 14, 31, tzinfo=UTC)
        client.get_bytes_with_metadata.return_value = HttpByteResponse(
            body=body,
            requested_url=requested_url,
            final_url=requested_url,
            redirect_chain=(),
            status_code=200,
            retrieved_at_utc=retrieved_at,
            content_type="application/json",
            content_encoding=None,
            etag=None,
            last_modified=None,
            body_length=len(body),
            sha256=sha256(body).hexdigest(),
            body_representation="http_entity_encoded",
            safe_headers=(("x-ratelimit-remaining", "199"),),
        )
        source.client = client

        page = source.fetch_bars_page(
            ("AAPL", "MSFT"),
            start,
            end,
            timeframe="1Min",
            asof=date(2026, 7, 1),
        )

        self.assertEqual(page.next_page_token, "next")
        self.assertEqual(len(page.bars["AAPL"]), 1)
        self.assertEqual(
            page.response_headers["x-ratelimit-remaining"],
            "199",
        )
        self.assertEqual(page.raw_body, body)
        self.assertEqual(page.requested_url, requested_url)
        self.assertEqual(page.final_url, requested_url)
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.retrieved_at_utc, retrieved_at)
        self.assertEqual(page.redirect_chain, ())
        params = client.get_bytes_with_metadata.call_args.kwargs["params"]
        self.assertEqual(params["symbols"], "AAPL,MSFT")
        self.assertEqual(params["feed"], "sip")
        self.assertEqual(params["adjustment"], "all")
        self.assertEqual(params["sort"], "asc")
        self.assertEqual(params["asof"], "2026-07-01")
        self.assertFalse(
            client.get_bytes_with_metadata.call_args.kwargs["allow_redirects"]
        )

    def test_bar_page_explicit_adjustment_preserves_exact_transport(self) -> None:
        start = datetime(2020, 1, 2, 5, tzinfo=UTC)
        end = datetime(2020, 1, 3, 4, 59, 59, 999999, tzinfo=UTC)
        asof = date(2020, 1, 2)
        body = json.dumps({"bars": {"AAPL": []}, "next_page_token": None}).encode()
        for adjustment in ("raw", "all"):
            with self.subTest(adjustment=adjustment):
                source = AlpacaSource(Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret"))
                url = _bars_url("AAPL", start=start, end=end, asof=asof, adjustment=adjustment)
                response = replace(_byte_response(body, url), sha256=sha256(body).hexdigest())
                client = Mock()
                client.get_bytes_with_metadata.return_value = response
                source.client = client
                page = source.fetch_bars_page(
                    ("AAPL",), start, end, timeframe="1Min", asof=asof, adjustment=adjustment,
                )
                self.assertIs(page.transport_response, response)
                self.assertEqual(page.raw_body, body)
                self.assertEqual(client.get_bytes_with_metadata.call_args.kwargs["params"], {
                    "symbols": "AAPL", "timeframe": "1Min", "start": start.isoformat(), "end": end.isoformat(),
                    "feed": "sip", "limit": 10_000, "adjustment": adjustment, "sort": "asc", "asof": asof.isoformat(),
                })
                client.get_bytes_with_metadata.assert_called_once()

    def test_bar_page_rejects_invalid_adjustment_before_http(self) -> None:
        source = AlpacaSource(Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret"))
        client = Mock()
        source.client = client
        for adjustment in ("", "split", "dividend", "RAW", "ALL", " raw", "all ", "none"):
            with self.subTest(adjustment=adjustment):
                with self.assertRaisesRegex(ValueError, "adjustment"):
                    source.fetch_bars_page(
                        ("AAPL",), datetime(2020, 1, 2, 5, tzinfo=UTC), datetime(2020, 1, 3, 5, tzinfo=UTC),
                        timeframe="1Day", asof=date(2020, 1, 2), adjustment=adjustment,
                    )
                self.assertEqual(client.mock_calls, [])

    def test_bar_page_rejects_transport_query_with_opposite_adjustment(self) -> None:
        start = datetime(2020, 1, 2, 5, tzinfo=UTC)
        end = datetime(2020, 1, 3, 5, tzinfo=UTC)
        asof = date(2020, 1, 2)
        body = json.dumps({"bars": {"AAPL": []}, "next_page_token": None}).encode()
        for adjustment in ("raw", "all"):
            with self.subTest(adjustment=adjustment):
                source = AlpacaSource(Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret"))
                url = _bars_url(
                    "AAPL", start=start, end=end, asof=asof,
                    adjustment="all" if adjustment == "raw" else "raw",
                )
                client = Mock()
                client.get_bytes_with_metadata.return_value = replace(
                    _byte_response(body, url), sha256=sha256(body).hexdigest(),
                )
                source.client = client
                with self.assertRaisesRegex(RuntimeError, "query"):
                    source.fetch_bars_page(
                        ("AAPL",), start, end, timeframe="1Min", asof=asof, adjustment=adjustment,
                    )

    def test_multi_symbol_bar_page_rejects_unexpected_symbol(self) -> None:
        source = AlpacaSource(
            Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret")
        )
        client = Mock()
        body = json.dumps(
            {"bars": {"TSLA": []}, "next_page_token": None}
        ).encode()
        start = datetime(2026, 7, 1, 13, 30, tzinfo=UTC)
        end = datetime(2026, 7, 1, 14, 30, tzinfo=UTC)
        requested_url = _bars_url(
            "AAPL", start=start, end=end, asof=date(2026, 7, 1)
        )
        client.get_bytes_with_metadata.return_value = HttpByteResponse(
            body=body,
            requested_url=requested_url,
            final_url=requested_url,
            redirect_chain=(),
            status_code=200,
            retrieved_at_utc=datetime(2026, 7, 1, 14, 31, tzinfo=UTC),
            content_type="application/json",
            content_encoding=None,
            etag=None,
            last_modified=None,
            body_length=len(body),
            sha256=sha256(body).hexdigest(),
            body_representation="http_entity_encoded",
            safe_headers=(),
        )
        source.client = client

        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            source.fetch_bars_page(
                ("AAPL",),
                start,
                end,
                timeframe="1Min",
                asof=date(2026, 7, 1),
            )

    def test_multi_symbol_bar_page_rejects_unverifiable_transport(self) -> None:
        source = AlpacaSource(
            Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret")
        )
        body = json.dumps({"bars": {"AAPL": []}, "next_page_token": None}).encode()
        start = datetime(2026, 7, 1, 13, 30, tzinfo=UTC)
        end = datetime(2026, 7, 1, 14, 30, tzinfo=UTC)
        url = _bars_url(
            "AAPL",
            start=start,
            end=end,
            asof=date(2026, 7, 1),
        )
        base = HttpByteResponse(
            body=body,
            requested_url=url,
            final_url=url,
            redirect_chain=(),
            status_code=200,
            retrieved_at_utc=datetime(2026, 7, 1, 14, 31, tzinfo=UTC),
            content_type="application/json",
            content_encoding=None,
            etag=None,
            last_modified=None,
            body_length=len(body),
            sha256=sha256(body).hexdigest(),
            body_representation="http_entity_encoded",
            safe_headers=(),
        )
        mutations = {
            "status": replace(base, status_code=302),
            "redirect": replace(
                base,
                final_url=f"{url}&redirected=true",
                redirect_chain=(url, f"{url}&redirected=true"),
            ),
            "body_hash": replace(base, sha256="0" * 64),
            "query": replace(
                base,
                requested_url=f"{url}&feed=iex",
                final_url=f"{url}&feed=iex",
            ),
        }
        for name, response in mutations.items():
            with self.subTest(name=name):
                client = Mock()
                client.get_bytes_with_metadata.return_value = response
                source.client = client
                with self.assertRaisesRegex(RuntimeError, "transport|metadata|query"):
                    source.fetch_bars_page(
                        ("AAPL",),
                        start,
                        end,
                        timeframe="1Min",
                        asof=date(2026, 7, 1),
                    )

    def test_multi_symbol_bar_page_requires_asof_and_sip(self) -> None:
        start = datetime(2026, 7, 1, 13, 30, tzinfo=UTC)
        end = datetime(2026, 7, 1, 14, 30, tzinfo=UTC)
        source = AlpacaSource(
            Settings(ALPACA_API_KEY_ID="key", ALPACA_API_SECRET_KEY="secret")
        )
        with self.assertRaisesRegex(ValueError, "asof"):
            source.fetch_bars_page(("AAPL",), start, end, timeframe="1Min")

        iex_source = AlpacaSource(
            Settings(
                ALPACA_API_KEY_ID="key",
                ALPACA_API_SECRET_KEY="secret",
                ALPACA_STOCK_FEED="iex",
            )
        )
        with self.assertRaisesRegex(ValueError, "SIP"):
            iex_source.fetch_bars_page(
                ("AAPL",),
                start,
                end,
                timeframe="1Min",
                asof=date(2026, 7, 1),
            )


def _byte_response(
    body: bytes,
    url: str,
    *,
    final_url: str | None = None,
    redirect_chain: tuple[str, ...] = (),
) -> HttpByteResponse:
    return HttpByteResponse(
        body=body,
        requested_url=url,
        final_url=final_url or url,
        redirect_chain=redirect_chain,
        status_code=200,
        retrieved_at_utc=datetime(2026, 8, 15, 12, 0, 1, tzinfo=UTC),
        content_type="application/json",
        content_encoding=None,
        etag=None,
        last_modified=None,
        body_length=len(body),
        sha256="0" * 64,
        body_representation="http_entity_encoded",
        safe_headers=(("content-type", "application/json"),),
    )


if __name__ == "__main__":
    unittest.main()
