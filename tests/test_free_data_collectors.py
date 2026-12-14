"""Offline unit tests for atomic SHA-256 free-feed collectors and run config orchestration."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.collection.free_feeds import (
    collect_alpaca_opra_snapshots,
    collect_finra_daily_short_volume,
    collect_finra_short_interest,
    collect_finviz_screener_snapshot,
    collect_fred_macro_series,
    collect_ibkr_short_borrow,
    collect_ibkr_wsh_events,
    collect_macro_etf_bars,
    run_free_data_collectors,
)
from market_predictor.collection.free_feeds.cli import main as free_feeds_cli_main
from market_predictor.core.run_config import FreeDataCollectorsRunConfig, load_any_run_config, load_run_config
from market_predictor.evidence.hashing import file_sha256
from market_predictor.sources.alpaca_opra_snapshots import (
    AlpacaOpraSnapshotSource,
    OpraChainSnapshotFetchResult,
    parse_alpaca_opra_snapshot_payload,
)
from market_predictor.sources.cboe_vix import CboeVixSource
from market_predictor.sources.finra_short import FinraShortSource
from market_predictor.sources.finviz_screener import FinvizScreenerSource
from market_predictor.sources.fred_macro import FredMacroSource
from market_predictor.sources.http import HttpByteResponse
from market_predictor.sources.ibkr_short_and_events import IbkrShortBorrowSource, IbkrWshEventsSource

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_resp(body: bytes, url: str) -> HttpByteResponse:
    return HttpByteResponse(
        body=body,
        requested_url=url,
        final_url=url,
        redirect_chain=(),
        status_code=200,
        retrieved_at_utc=datetime(2026, 12, 10, 22, 0, tzinfo=UTC),
        content_type="application/json",
        content_encoding=None,
        etag=None,
        last_modified=None,
        body_length=len(body),
        sha256=sha256(body).hexdigest(),
        body_representation="http_entity_encoded",
        safe_headers=(),
    )


class _RoutedHttpClient:
    def __init__(self, responses: dict[str, bytes]) -> None:
        self._responses = responses

    def _lookup(self, url: str, params: dict[str, Any] | None = None) -> HttpByteResponse:
        for key, body in self._responses.items():
            if key in url or (params and any(key in str(v) for v in params.values())):
                qs = "&".join(f"{k}={v}" for k, v in (params or {}).items())
                full_url = f"{url}?{qs}" if qs else url
                return _make_resp(body, full_url)
        raise AssertionError(f"Unexpected HTTP request: {url} params={params}")

    def get_bytes_with_metadata(self, url: str, *, params: dict[str, Any] | None = None, **_: Any) -> HttpByteResponse:
        return self._lookup(url, params)

    def post_bytes_with_metadata(self, url: str, **_: Any) -> HttpByteResponse:
        return self._lookup(url, None)


class _FakeAlpacaBarsSource:
    def fetch_daily_bars(self, ticker: str, start: datetime, end: datetime | None = None) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": [date(2024, 5, 14), date(2024, 5, 15)],
                "open": [100.0, 101.0],
                "high": [102.0, 103.0],
                "low": [99.0, 100.0],
                "close": [101.0, 102.5],
                "volume": [1_000_000, 1_100_000],
            }
        )


class _FakeOpraSource:
    def __init__(self, configured: bool = True) -> None:
        self._configured = configured

    @property
    def is_configured(self) -> bool:
        return self._configured

    def fetch_chain_snapshot(self, underlying: str, *, limit: int = 1000) -> OpraChainSnapshotFetchResult:
        obs = datetime(2026, 12, 10, 20, 55, tzinfo=UTC)
        payload = {
            "snapshots": {
                f"{underlying}261218C00100000": {
                    "latestQuote": {"bp": 3.0, "ap": 3.2, "t": "2026-12-10T20:54:00Z"},
                    "impliedVolatility": 0.22,
                    "greeks": {"delta": 0.50},
                },
                f"{underlying}261218P00100000": {
                    "latestQuote": {"bp": 2.8, "ap": 3.0, "t": "2026-12-10T20:54:00Z"},
                    "impliedVolatility": 0.24,
                    "greeks": {"delta": -0.50},
                },
                f"{underlying}270115P00090000": {
                    "latestQuote": {"bp": 1.1, "ap": 1.3, "t": "2026-12-10T20:54:00Z"},
                    "impliedVolatility": 0.29,
                    "greeks": {"delta": -0.25},
                },
                f"{underlying}270115C00110000": {
                    "latestQuote": {"bp": 0.9, "ap": 1.1, "t": "2026-12-10T20:54:00Z"},
                    "impliedVolatility": 0.21,
                    "greeks": {"delta": 0.25},
                },
            }
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        contracts = tuple(parse_alpaca_opra_snapshot_payload(payload, underlying=underlying, observed_at_utc=obs))
        return OpraChainSnapshotFetchResult(
            underlying=underlying,
            requested_url=f"https://data.alpaca.markets/v1beta1/options/snapshots/{underlying}",
            observed_at_utc=obs,
            available_date=date(2026, 12, 10),
            raw_body=raw,
            sha256=sha256(raw).hexdigest(),
            contracts=contracts,
        )


def _assert_manifest_hashes_match(manifest_path: Path) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    assert payload["files"], "manifest must list written artifacts"
    for entry in payload["files"]:
        file_path = base_dir / entry["path"]
        assert file_path.is_file(), f"missing file from manifest: {file_path}"
        assert file_sha256(file_path) == entry["sha256"]
    return dict(payload)


def test_free_data_collectors_toml_validates_and_hashes() -> None:
    toml_path = REPO_ROOT / "configs" / "runs" / "free_data_collectors.toml"
    cfg = load_run_config(toml_path, FreeDataCollectorsRunConfig)
    any_cfg = load_any_run_config(toml_path)
    assert cfg == any_cfg
    assert cfg.fred_series == ("BAMLH0A0HYM2", "T10Y2Y", "DFII10", "T10YIE", "DGS10", "DGS2", "DFF")
    assert cfg.macro_etf_tickers == ("HYG", "IEF", "RSP", "SPY", "SGOV")
    assert cfg.enable_cboe_vix is True
    assert cfg.enable_ibkr_wsh_events is False
    assert len(cfg.config_sha256()) == 64


def test_individual_collectors_write_atomic_sha256_manifests_and_redact_secrets(tmp_path: Path) -> None:
    session = date(2024, 5, 15)
    secret_auth = "SECRET_FINVIZ_TOKEN_999"

    client = _RoutedHttpClient(
        {
            "BAMLH0A0HYM2": b"observation_date,BAMLH0A0HYM2\n2024-05-13,3.10\n2024-05-14,3.20\n",
            "T10Y2Y": b"observation_date,T10Y2Y\n2024-05-13,-0.35\n2024-05-14,-0.30\n",
            "CNMSshvol20240515": b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20240515|AAPL|100|0|200|Q\n",
            "consolidatedShortInterest": json.dumps(
                [
                    {
                        "symbolCode": "AAPL",
                        "settlementDate": "2024-05-15",
                        "disseminationDate": "2024-05-24",
                        "currentShortPositionQuantity": 1000000,
                    }
                ]
            ).encode("utf-8"),
            "export.ashx": (
                b"Ticker,Company,Sector,Industry,Market Cap,Earnings Date,Short Float,Price,Volume\n"
                b"AAPL,Apple Inc.,Technology,Consumer Electronics,3.2T,May 02 AMC,0.80%,190.0,40000000\n"
            ),
        }
    )

    fred_res = collect_fred_macro_series(
        output_root=tmp_path,
        series_ids=("BAMLH0A0HYM2", "T10Y2Y"),
        start_date=date(2024, 5, 1),
        end_date=session,
        source=FredMacroSource(client=client),  # type: ignore[arg-type]
    )
    assert fred_res.status == "complete"
    assert fred_res.manifest_path is not None
    _assert_manifest_hashes_match(fred_res.manifest_path)

    etf_res = collect_macro_etf_bars(
        output_root=tmp_path,
        tickers=("HYG", "IEF"),
        start_date=date(2024, 5, 1),
        end_date=session,
        alpaca_source=_FakeAlpacaBarsSource(),  # type: ignore[arg-type]
    )
    assert etf_res.status == "complete"
    assert etf_res.manifest_path is not None
    _assert_manifest_hashes_match(etf_res.manifest_path)

    finra_src = FinraShortSource(client=client)  # type: ignore[arg-type]
    vol_res = collect_finra_daily_short_volume(output_root=tmp_path, session_date=session, source=finra_src)
    assert vol_res.status == "complete"
    assert vol_res.manifest_path is not None
    _assert_manifest_hashes_match(vol_res.manifest_path)

    si_res = collect_finra_short_interest(output_root=tmp_path, session_date=session, source=finra_src)
    assert si_res.status == "complete"
    assert si_res.manifest_path is not None
    si_manifest = _assert_manifest_hashes_match(si_res.manifest_path)
    assert si_manifest["dissemination_dates"] == ["2024-05-24"]

    finviz_src = FinvizScreenerSource(auth_token=secret_auth, client=client)  # type: ignore[arg-type]
    fv_res = collect_finviz_screener_snapshot(output_root=tmp_path, session_date=session, source=finviz_src)
    assert fv_res.status == "complete"
    assert fv_res.manifest_path is not None
    fv_manifest_text = fv_res.manifest_path.read_text(encoding="utf-8")
    assert secret_auth not in fv_manifest_text
    fv_manifest = _assert_manifest_hashes_match(fv_res.manifest_path)
    assert fv_manifest["earnings_calendar_rows"] == 1

    # Re-running same date preserves immutability and returns skipped
    fv_second = collect_finviz_screener_snapshot(output_root=tmp_path, session_date=session, source=finviz_src)
    assert fv_second.status == "skipped"

    class _FakeFtp:
        def __init__(self, host: str, timeout: float = 30.0) -> None:
            pass

        def __enter__(self) -> _FakeFtp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def login(self, user: str = "", passwd: str = "") -> str:
            return "230"

        def retrbinary(self, cmd: str, cb: Any) -> str:
            cb(b"#BOF|2024.05.15|08:00:00\n#SYM|CUR|NAME|CON|ISIN|REBATERATE|FEERATE|AVAILABLE|\nAAPL|USD|APPLE|1|US1|4.0|0.25|>10000000|\n")
            return "226"

    ibkr_res = collect_ibkr_short_borrow(
        output_root=tmp_path,
        session_date=session,
        source=IbkrShortBorrowSource(ftp_factory=_FakeFtp),
    )
    assert ibkr_res.status == "complete"
    assert ibkr_res.manifest_path is not None
    _assert_manifest_hashes_match(ibkr_res.manifest_path)

    opra_res = collect_alpaca_opra_snapshots(
        output_root=tmp_path,
        session_date=date(2026, 12, 10),
        tickers=("SPY",),
        source=_FakeOpraSource(configured=True),  # type: ignore[arg-type]
    )
    assert opra_res.status == "complete"
    assert opra_res.manifest_path is not None
    _assert_manifest_hashes_match(opra_res.manifest_path)
    surface_df = pd.read_parquet(opra_res.output_dir / "option_surface_inputs.parquet")  # type: ignore[operator]
    assert len(surface_df) == 1
    assert surface_df.loc[0, "atm_straddle_price"] == pytest.approx(6.0)
    assert surface_df.loc[0, "skew_25d_iv"] == pytest.approx(0.08)


def test_missing_credentials_report_environment_pending_honestly(tmp_path: Path) -> None:
    session = date(2024, 5, 15)
    fv_pending = collect_finviz_screener_snapshot(
        output_root=tmp_path,
        session_date=session,
        source=FinvizScreenerSource(auth_token=None),
    )
    assert fv_pending.status == "environment_pending"

    wsh_pending = collect_ibkr_wsh_events(
        output_root=tmp_path,
        session_date=session,
        source=IbkrWshEventsSource(gateway_url=None),
    )
    assert wsh_pending.status == "environment_pending"

    opra_pending = collect_alpaca_opra_snapshots(
        output_root=tmp_path,
        session_date=session,
        tickers=("SPY",),
        source=AlpacaOpraSnapshotSource(alpaca_source=None),
    )
    assert opra_pending.status == "environment_pending"


def test_runner_and_cli_orchestrate_feeds_and_invoke_memory_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    guarded_stages: list[str] = []
    client = _RoutedHttpClient(
        {
            "BAMLH0A0HYM2": b"observation_date,BAMLH0A0HYM2\n2024-05-14,3.20\n",
            "T10Y2Y": b"observation_date,T10Y2Y\n2024-05-14,-0.30\n",
            "VIX_History.csv": b"DATE,OPEN,HIGH,LOW,CLOSE\n05/14/2024,13.5,14.0,13.0,13.42\n05/15/2024,13.4,13.6,12.4,12.45\n",
            "VIX3M_History.csv": b"DATE,OPEN,HIGH,LOW,CLOSE\n05/14/2024,15.1,15.3,14.8,15.05\n05/15/2024,15.0,15.1,14.5,14.62\n",
        }
    )
    cfg = FreeDataCollectorsRunConfig(
        output_root=tmp_path,
        enable_fred_macro=True,
        enable_macro_etfs=False,
        enable_cboe_vix=True,
        enable_finra_short_volume=False,
        enable_finra_short_interest=False,
        enable_finviz_screener=True,
        enable_ibkr_short_borrow=False,
        enable_ibkr_wsh_events=True,
        enable_alpaca_opra_snapshots=False,
        use_heavy_job_lease=False,
    )
    summary = run_free_data_collectors(
        cfg,
        session_date=date(2024, 5, 15),
        fred_source=FredMacroSource(client=client),  # type: ignore[arg-type]
        cboe_vix_source=CboeVixSource(client=client),  # type: ignore[arg-type]
        finviz_source=FinvizScreenerSource(auth_token=None),
        ibkr_wsh_source=IbkrWshEventsSource(gateway_url=None),
        memory_guard=guarded_stages.append,
    )
    statuses = {r.feed_name: r.status for r in summary.results}
    assert statuses["fred_macro"] == "complete"
    assert statuses["cboe_vix"] == "complete"
    assert statuses["finviz_screener"] == "environment_pending"
    assert statuses["ibkr_wsh_events"] == "environment_pending"
    assert statuses["macro_etfs"] == "skipped"
    assert summary.overall_status == "environment_pending"
    assert guarded_stages == [
        "free_feeds:fred_macro",
        "free_feeds:cboe_vix",
        "free_feeds:finviz_screener",
        "free_feeds:ibkr_wsh_events",
    ]
    assert (tmp_path / "_runs" / "2024-05-15_summary.json").is_file()

    # Smoke test CLI wiring with patched runner
    monkeypatch.setattr(
        "market_predictor.collection.free_feeds.cli.run_free_data_collectors",
        lambda *args, **kwargs: summary,
    )
    exit_code = free_feeds_cli_main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "runs" / "free_data_collectors.toml"),
            "--session-date",
            "2024-05-15",
            "--output-root",
            str(tmp_path),
            "--no-lease",
        ]
    )
    assert exit_code == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["session_date"] == "2024-05-15"
