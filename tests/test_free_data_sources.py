"""Offline unit tests for $0/month free data source adapters (FRED, FINRA, Finviz, OPRA)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any

import pytest

from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.alpaca_opra_snapshots import parse_alpaca_opra_snapshot_payload
from market_predictor.sources.finra_short import (
    FinraShortSource,
    parse_finra_daily_short_volume,
    parse_finra_short_interest_records,
)
from market_predictor.sources.finviz_screener import (
    FinvizScreenerSource,
    parse_finviz_earnings_date,
    parse_finviz_screener_csv,
)
from market_predictor.sources.fred_macro import (
    FredMacroSource,
    parse_fred_api_observations,
    parse_fred_csv,
    shift_xnys_sessions,
)
from market_predictor.sources.http import HttpByteResponse


def _byte_response(body: bytes, url: str) -> HttpByteResponse:
    return HttpByteResponse(
        body=body,
        requested_url=url,
        final_url=url,
        redirect_chain=(),
        status_code=200,
        retrieved_at_utc=datetime(2026, 12, 10, 22, 0, tzinfo=UTC),
        content_type="text/plain",
        content_encoding=None,
        etag=None,
        last_modified=None,
        body_length=len(body),
        sha256=sha256(body).hexdigest(),
        body_representation="http_entity_encoded",
        safe_headers=(),
    )


class _StubHttpClient:
    def __init__(self, response: HttpByteResponse | None = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def get_bytes_with_metadata(self, url: str, **kwargs: Any) -> HttpByteResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response

    def post_bytes_with_metadata(self, url: str, **kwargs: Any) -> HttpByteResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


def test_fred_csv_parser_skips_missing_dots_and_shifts_xnys_publication_lag() -> None:
    csv_text = (
        "observation_date,BAMLH0A0HYM2\n"
        "2024-05-03,3.15\n"
        "2024-05-04,.\n"
        "2024-05-06,3.22\n"
    )
    rows = parse_fred_csv(csv_text, "BAMLH0A0HYM2", publication_lag_sessions=1)
    assert len(rows) == 2
    # Friday 2024-05-03 + 1 XNYS session -> Monday 2024-05-06
    assert rows[0].observation_date == date(2024, 5, 3)
    assert rows[0].available_date == date(2024, 5, 6)
    assert rows[0].value == pytest.approx(3.15)
    # Monday 2024-05-06 + 1 XNYS session -> Tuesday 2024-05-07
    assert rows[1].observation_date == date(2024, 5, 6)
    assert rows[1].available_date == date(2024, 5, 7)
    assert rows[1].available_date > rows[1].observation_date
    # Holiday check: Memorial Day 2024-05-27 is skipped from Friday 2024-05-24
    assert shift_xnys_sessions(date(2024, 5, 24), 1) == date(2024, 5, 28)


def test_fred_api_vintage_and_secret_redaction() -> None:
    payload = {
        "observations": [
            {"date": "2024-05-03", "value": "3.15", "realtime_start": "2024-05-08"},
            {"date": "2024-05-06", "value": ".", "realtime_start": "2024-05-08"},
        ]
    }
    obs = parse_fred_api_observations(payload, "BAMLH0A0HYM2", publication_lag_sessions=1)
    assert len(obs) == 1
    # realtime_start (2024-05-08) is later than 1-session shift (2024-05-06)
    assert obs[0].available_date == date(2024, 5, 8)

    secret = "SUPER_SECRET_FRED_KEY_999"
    failing_client = _StubHttpClient(
        error=RuntimeError(f"GET failed: https://api.stlouisfed.org/fred/series/observations?api_key={secret}")
    )
    src = FredMacroSource(api_key=secret, client=failing_client)  # type: ignore[arg-type]
    with pytest.raises(DataReadinessError) as exc_info:
        src.fetch_series("T10Y2Y")
    assert secret not in str(exc_info.value)
    assert "<REDACTED>" in str(exc_info.value)


def test_finra_daily_short_volume_aggregates_venues_skips_footer_and_stamps_post_close() -> None:
    session = date(2024, 5, 15)
    raw = (
        "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        "20240515|AAPL|1000|50|2500|Q\n"
        "20240515|AAPL|500|10|1500|N\n"
        "20240515|MSFT|400|0|1000|B\n"
        "2\n"
    )
    rows = parse_finra_daily_short_volume(raw, session)
    assert [r.symbol for r in rows] == ["AAPL", "MSFT"]
    aapl = rows[0]
    assert aapl.short_volume == 1500
    assert aapl.short_exempt_volume == 60
    assert aapl.total_volume == 4000
    assert aapl.short_volume_ratio == pytest.approx(1500 / 4000)
    assert aapl.markets == "N,Q"
    clock = resolve_xnys_session_clock(session)
    assert aapl.available_at_utc > clock.session_close_utc

    bad_raw = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20240516|AAPL|10|0|20|Q\n"
    with pytest.raises(DataReadinessError, match="mismatched row date"):
        parse_finra_daily_short_volume(bad_raw, session)


def test_finra_short_interest_enforces_dissemination_date_and_rejects_settlement_lookahead() -> None:
    valid_records = [
        {
            "symbolCode": "aapl",
            "settlementDate": "2024-05-15",
            "disseminationDate": "2024-05-24",
            "currentShortPositionQuantity": 120_000_000,
            "previousShortPositionQuantity": 110_000_000,
            "averageDailyVolumeQuantity": 55_000_000,
            "daysToCoverQuantity": 2.18,
            "changePercent": 9.09,
        }
    ]
    parsed = parse_finra_short_interest_records(valid_records)
    assert len(parsed) == 1
    assert parsed[0].symbol == "AAPL"
    assert parsed[0].settlement_date == date(2024, 5, 15)
    assert parsed[0].dissemination_date == date(2024, 5, 24)
    assert parsed[0].available_date == date(2024, 5, 24)

    # Rejects explicit attempt to use settlement_date as available_date
    with pytest.raises(DataReadinessError, match="prohibited"):
        parse_finra_short_interest_records(valid_records, allow_settlement_as_available=True)

    # Rejects missing dissemination_date
    with pytest.raises(DataReadinessError, match="missing an explicit dissemination_date"):
        parse_finra_short_interest_records(
            [{"symbolCode": "AAPL", "settlementDate": "2024-05-15", "currentShortPositionQuantity": 100}]
        )

    # Rejects dissemination_date < settlement_date
    with pytest.raises(DataReadinessError, match="< settlement_date"):
        parse_finra_short_interest_records(
            [
                {
                    "symbolCode": "AAPL",
                    "settlementDate": "2024-05-15",
                    "disseminationDate": "2024-05-14",
                    "currentShortPositionQuantity": 100,
                }
            ]
        )

    # Rejects pre-dissemination available_date lookahead
    with pytest.raises(DataReadinessError, match="lookahead rejected"):
        parse_finra_short_interest_records(
            [
                {
                    "symbolCode": "AAPL",
                    "settlementDate": "2024-05-15",
                    "disseminationDate": "2024-05-24",
                    "availableDate": "2024-05-15",
                    "currentShortPositionQuantity": 100,
                }
            ]
        )


def test_finra_short_interest_reads_every_page() -> None:
    rows = [
        {"symbolCode": symbol, "settlementDate": "2024-05-15", "disseminationDate": "2024-05-29", "currentShortPositionQuantity": 100}
        for symbol in ("A", "DAKT", "NET", "SHOP", "W")
    ]

    class Pages:
        offsets: list[int] = []

        def post_bytes_with_metadata(self, url: str, *, payload: dict[str, Any], headers: dict[str, str]) -> HttpByteResponse:
            self.offsets.append(payload["offset"])
            page = rows[payload["offset"]:payload["offset"] + payload["limit"]]
            return _byte_response(json.dumps(page).encode(), url)

    fetched = FinraShortSource(client=Pages()).fetch_short_interest(settlement_date=date(2024, 5, 15), limit=2)  # type: ignore[arg-type]
    assert [r.symbol for r in fetched.records] == ["A", "DAKT", "NET", "SHOP", "W"]
    assert Pages.offsets == [0, 2, 4]


def test_finra_source_fetch_short_volume_uses_expected_url() -> None:
    body = b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20240515|NVDA|300|0|600|Q\n"
    stub = _StubHttpClient(response=_byte_response(body, "https://cdn.finra.org/equity/regsho/daily/CNMSshvol20240515.txt"))
    src = FinraShortSource(client=stub)  # type: ignore[arg-type]
    fetched = src.fetch_daily_short_volume(date(2024, 5, 15))
    assert len(fetched.records) == 1
    assert fetched.records[0].symbol == "NVDA"
    assert stub.calls[0]["url"].endswith("CNMSshvol20240515.txt")


def test_finviz_screener_csv_parsing_explicit_nones_and_auth_redaction() -> None:
    obs = datetime(2026, 12, 10, 21, 30, tzinfo=UTC)
    csv_text = (
        "Ticker,Company,Sector,Industry,Market Cap,P/E,Forward P/E,EPS next Q,EPS Surprise,"
        "Earnings Date,Short Float,Analyst Recom,Target Price,Price,Volume\n"
        'AAPL,"Apple Inc.",Technology,Consumer Electronics,3.50T,32.5,29.1,2.35,4.2%,Jan 28 AMC,0.85%,1.9,255.00,235.10,"45,000,000"\n'
        'NEWCO,"New Co",-,-,450.5M,-,-,-,-,-,18.40%,-,-,12.50,120000\n'
    )
    rows = parse_finviz_screener_csv(csv_text, observed_at_utc=obs)
    assert len(rows) == 2
    aapl, newco = rows
    assert aapl.market_cap_usd == pytest.approx(3.5e12)
    assert aapl.earnings_date == date(2027, 1, 28)
    assert aapl.earnings_session == "AMC"
    assert aapl.short_float_pct == pytest.approx(0.85)
    assert aapl.volume == 45_000_000
    # Unavailable fields stay None, NEVER 0 or 'Industrials'
    assert newco.sector is None
    assert newco.industry is None
    assert newco.pe_ratio is None
    assert newco.earnings_date is None
    assert newco.earnings_session == "UNKNOWN"
    assert newco.market_cap_usd == pytest.approx(450.5e6)

    d_bmo, sess_bmo = parse_finviz_earnings_date("Oct 31/b", reference_date=date(2026, 10, 15))
    assert d_bmo == date(2026, 10, 31)
    assert sess_bmo == "BMO"

    # Auth token redaction in both success URL and raised exception
    secret_token = "FINVIZ_TOP_SECRET_AUTH_XYZ"
    url_with_secret = f"https://elite.finviz.com/export.ashx?v=152&auth={secret_token}"
    ok_stub = _StubHttpClient(response=_byte_response(csv_text.encode("utf-8"), url_with_secret))
    ok_src = FinvizScreenerSource(auth_token=secret_token, client=ok_stub)  # type: ignore[arg-type]
    fetched = ok_src.fetch_screener(view=152)
    assert secret_token not in fetched.redacted_url
    assert "<REDACTED>" in fetched.redacted_url

    err_stub = _StubHttpClient(error=RuntimeError(f"GET failed: {url_with_secret} status=403"))
    err_src = FinvizScreenerSource(auth_token=secret_token, client=err_stub)  # type: ignore[arg-type]
    with pytest.raises(DataReadinessError) as exc_info:
        err_src.fetch_screener(view=152)
    assert secret_token not in str(exc_info.value)


def test_alpaca_opra_snapshot_payload_parser() -> None:
    obs = datetime(2026, 12, 10, 20, 55, tzinfo=UTC)
    payload = {
        "snapshots": {
            "SPY261218C00600000": {
                "latestQuote": {"bp": 5.0, "ap": 5.4, "t": "2026-12-10T20:54:00Z"},
                "latestTrade": {"p": 5.2, "t": "2026-12-10T20:53:00Z"},
                "impliedVolatility": 0.16,
                "greeks": {"delta": 0.51, "gamma": 0.04, "theta": -0.10, "vega": 0.25},
            }
        }
    }
    rows = parse_alpaca_opra_snapshot_payload(payload, underlying="SPY", observed_at_utc=obs)
    assert len(rows) == 1
    assert rows[0].option_type == "call"
    assert rows[0].strike == pytest.approx(600.0)
    assert rows[0].mid_price == pytest.approx(5.2)
    assert rows[0].delta == pytest.approx(0.51)


def test_fred_rejects_zero_publication_lag() -> None:
    with pytest.raises(ValueError, match="publication_lag_sessions"):
        parse_fred_csv("observation_date,T10Y2Y\n2024-05-03,-0.30\n", "T10Y2Y", publication_lag_sessions=0)
    with pytest.raises(ValueError, match="publication_lag_sessions"):
        parse_fred_api_observations({"observations": []}, "T10Y2Y", publication_lag_sessions=0)


def test_finviz_us_datetime_earnings_and_fractional_finra_volume() -> None:
    assert parse_finviz_earnings_date("11/23/2026 4:30:00 PM", reference_date=date(2026, 12, 9)) == (
        date(2026, 11, 23),
        "AMC",
    )
    assert parse_finviz_earnings_date("11/11/2026 8:30:00 AM", reference_date=date(2026, 12, 9)) == (
        date(2026, 11, 11),
        "BMO",
    )
    rows = parse_finra_daily_short_volume(
        "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        "20240515|A|306513.965665|154.0|600000.5|B,Q,N\n",
        date(2024, 5, 15),
    )
    assert len(rows) == 1
    assert rows[0].short_volume == 306514
    assert rows[0].total_volume == 600000
