"""Offline unit tests for the guarded market-data transport."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from market_predictor.catalyst_model_lab.calendar_clock import resolve_overnight_window
from market_predictor.catalyst_model_lab.d2_session_decision import (
    D2_DELTA_SCHEMA_VERSION,
    decision_generation_dir,
    publish_session_decision,
    write_artifact,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.option_contract_reference import AlpacaOptionReferenceClient
from market_predictor.catalyst_model_lab.prospective_collector import LiveCaptureBlockedError
from market_predictor.catalyst_model_lab.prospective_manifest import PROSPECTIVE_MANIFEST_SCHEMA_VERSION
from market_predictor.catalyst_model_lab.prospective_market_transport import _request_budget, run_live_closing_window
from tests.catalyst_model_lab.prospective_test_fixtures import d3_signoff_fixture

_ENTRY = date(2026, 11, 30)
_FREEZE = datetime(2026, 11, 27, 17, 40, tzinfo=UTC)
_CLOSE = _FREEZE + timedelta(minutes=20)


class _Clock:
    def __init__(self) -> None:
        self.now = _FREEZE + timedelta(minutes=10)

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class _Client:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.calls: list[tuple[str, datetime]] = []
        self.cycle = False
        self.receipt_after_close = False
        self.explicit_bad_feed: str | None = None

    def get(self, url: str, *, timeout: float) -> tuple[int, bytes]:
        assert 0 < timeout <= 5
        self.calls.append((url, self.clock.now))
        path = urlsplit(url).path
        query = parse_qs(urlsplit(url).query)
        stamp = self.clock.now.isoformat()
        payload: dict[str, Any]
        if path.endswith("/quotes/latest"):
            assert query["feed"] == ["sip"]
            payload = {"quotes": {query["symbols"][0]: {"t": stamp, "bp": 229.99, "ap": 230.01, "bs": 12, "as": 20}}}
        else:
            assert query["feed"] == ["opra"]
            assert query["expiration_date_gte"] == ["2026-12-01"]
            if path.endswith("/BRK.B"):
                return 403, b"{}"
            if self.receipt_after_close and self.clock.now >= _CLOSE - timedelta(minutes=1):
                self.clock.now = _CLOSE + timedelta(seconds=1)
            token = query.get("page_token")
            key = "AAPL261211P00230000" if token else "AAPL261211C00230000"
            payload = {
                "snapshots": {key: {"latestQuote": {"t": stamp, "bp": 3.9, "ap": 4.1, "bs": 12, "as": 20}}},
                "next_page_token": "continuation" if self.cycle or not token else None,
            }
            if self.explicit_bad_feed is not None:
                payload["feed"] = self.explicit_bad_feed
        return 200, json.dumps(payload).encode()


@pytest.fixture
def capture(tmp_path: Path) -> dict[str, Any]:
    decision = tmp_path / f"{_ENTRY.isoformat()}.json"
    generation = "a" * 32
    generation_dir = decision_generation_dir(decision, generation)
    generation_dir.mkdir(parents=True)
    delta_sha = write_artifact(generation_dir / "delta.json", {
        "schema_version": D2_DELTA_SCHEMA_VERSION,
        "target_entry_session_date": _ENTRY.isoformat(),
    })
    members = [
        {"issuer_id": "cik:0000320193", "primary_ticker": "AAPL", "secondary_tickers": []},
        {"issuer_id": "cik:0001067983", "primary_ticker": "BRK-A", "secondary_tickers": ["BRK-B"]},
        {"issuer_id": "cik:0001018724", "primary_ticker": "AMZN", "secondary_tickers": []},
    ]
    manifest = {
        "schema_version": PROSPECTIVE_MANIFEST_SCHEMA_VERSION,
        "manifest_status": "ELIGIBLE",
        "status_reason": None,
        "eligible_for_live_capture": True,
        "entry_session_date": _ENTRY.isoformat(),
        "prior_session_date": _FREEZE.date().isoformat(),
        "freeze_cutoff_utc": _FREEZE.isoformat(),
        "prior_session_close_utc": _CLOSE.isoformat(),
        "decision_cutoff_utc": "2026-11-30T14:35:00+00:00",
        "constituent_issuer_count": len(members),
        "total_active_share_lines": 4,
        "constituents": members,
        "constituents_sha256": json_sha256(members),
        "input_provenance": [{"category": "dated_sp500_constituent_changes", "sha256": delta_sha}],
    }
    manifest["manifest_sha256"] = json_sha256(manifest)
    manifest_file_sha = write_artifact(generation_dir / "manifest.json", manifest)
    publish_session_decision(
        decision, generation=generation, delta_sha256=delta_sha,
        manifest=manifest, manifest_file_sha256=manifest_file_sha,
    )
    clock = _Clock()
    return {
        "entry_session_date": _ENTRY,
        "d2_decision_path": decision,
        "expected_d2_decision_sha256": bytes_sha256(decision.read_bytes()),
        "calendar_rows": [
            {
                "ticker": ticker, "event_id": f"event-{index}", "entry_session_date": _ENTRY.isoformat(),
                "relay_first_seen_at_utc": seen.isoformat(),
            }
            for index, (ticker, seen) in enumerate((
                ("AAPL", _FREEZE), ("AAPL", _FREEZE), ("BRK.B", _FREEZE),
                ("AMZN", _FREEZE + timedelta(seconds=1)), ("ZZZZ", _FREEZE),
            ))
        ],
        "d3_signoff": d3_signoff_fixture(),
        "output_dir": tmp_path / "output",
        "lease_path": tmp_path / "runtime" / "collector.lease.lock",
        "client": _Client(clock),
        "max_requests_per_minute": 120,
        "clock": clock,
        "sleep": clock.sleep,
    }


def test_full_sweeps_archive_continuations_and_preserve_name_failures(capture: dict[str, Any]) -> None:
    result = run_live_closing_window(**capture)
    assert [target["ticker"] for target in result["capture_targets"]] == ["AAPL", "BRK-B"]
    assert result["capture_targets"][0]["event_ids"] == ["event-0", "event-1"]
    assert result["rejected_calendar_rows"][0]["ticker"] == "AMZN"
    assert result["manifest_issuer_count"] == 3
    assert len(capture["client"].calls) == 10
    assert capture["client"].calls[0][1] == _CLOSE - timedelta(minutes=5)
    assert capture["client"].calls[5][1] == _CLOSE - timedelta(minutes=1)
    directory = capture["output_dir"] / _ENTRY.isoformat()
    assert json.loads((directory / "coverage.json").read_bytes()) == result
    for leg in result["feed_results"]:
        if leg["ticker"] == "BRK-B" and leg["feed"] == "opra":
            assert leg["status"] == "provider_http_403"
            assert leg["receipts"] == []
        if leg["ticker"] == "AAPL" and leg["feed"] == "opra":
            assert leg["status"] == "captured"
            assert len(leg["receipts"]) == 2
            assert leg["exchange_quotes_in_anchor_minute"] == (2 if leg["sweep_id"] == "anchor" else 0)
            for receipt in leg["receipts"]:
                payload = directory / receipt["category"] / receipt["payload_filename"]
                assert bytes_sha256(payload.read_bytes()) == receipt["payload_sha256"]
    with pytest.raises(FileExistsError):
        run_live_closing_window(**capture)
    assert len(capture["client"].calls) == 10


@pytest.mark.parametrize("failure", ["d3", "changed_d2", "late"])
def test_failed_admission_never_calls_provider(capture: dict[str, Any], failure: str) -> None:
    if failure == "d3":
        capture["d3_signoff"].pop("gate_d3_2")
    elif failure == "changed_d2":
        capture["expected_d2_decision_sha256"] = "0" * 64
    else:
        capture["clock"].now = _CLOSE
    with pytest.raises(LiveCaptureBlockedError if failure == "d3" else ValueError):
        run_live_closing_window(**capture)
    assert not capture["client"].calls
    assert not capture["output_dir"].exists()


def test_pagination_cycle_records_failure_without_archiving_partial_sweep(capture: dict[str, Any]) -> None:
    capture["client"].cycle = True
    result = run_live_closing_window(**capture)
    legs = [leg for leg in result["feed_results"] if leg["ticker"] == "AAPL" and leg["feed"] == "opra"]
    assert [leg["status"] for leg in legs] == ["pagination_token_cycle", "pagination_token_cycle"]
    assert all(not leg["receipts"] for leg in legs)


def test_late_receipt_is_not_archived_and_sibling_gaps_are_visible(capture: dict[str, Any]) -> None:
    capture["client"].receipt_after_close = True
    result = run_live_closing_window(**capture)
    anchor = { (leg["ticker"], leg["feed"]): leg for leg in result["feed_results"] if leg["sweep_id"] == "anchor" }
    assert anchor[("AAPL", "opra")]["status"] == "receipt_outside_sweep_window"
    assert not anchor[("AAPL", "opra")]["receipts"]
    assert anchor[("BRK-B", "sip")]["status"] == "closing_deadline"
    assert all(request_at < _CLOSE for _, request_at in capture["client"].calls)


class _ReferenceClient:
    def __init__(self) -> None:
        self.adjusted = False

    def get(self, url: str, *, timeout: float) -> tuple[int, bytes]:
        assert 0 < timeout <= 5
        parts = urlsplit(url)
        assert parts.netloc == "paper-api.alpaca.markets"
        assert parts.path == "/v2/options/contracts"
        query = parse_qs(parts.query)
        assert query["show_deliverables"] == ["true"]
        if query["underlying_symbols"] != ["AAPL"]:
            return 200, b'{"option_contracts":[]}'
        token = query.get("page_token")
        option_code = "P" if token else "C"
        underlying_asset_id = "b0b6dd9d-8b9b-48a9-ba46-b9d54906e415"
        payload = {
            "option_contracts": [{
                "id": f"98359ef7-5124-49f3-85ea-5cf02df6def{2 if token else 1}",
                "symbol": f"AAPL261211{option_code}00230000", "status": "active",
                "expiration_date": "2026-12-11", "type": "put" if token else "call",
                "strike_price": "230", "root_symbol": "AAPL", "underlying_symbol": "AAPL",
                "underlying_asset_id": underlying_asset_id, "multiplier": "100", "size": "100",
                "deliverables": [{
                    "type": "equity", "symbol": "AAPL", "amount": "99" if self.adjusted else "100",
                    "asset_id": underlying_asset_id, "allocation_percentage": "100",
                    "delayed_settlement": False, "settlement_method": "CCC", "settlement_type": "T+1",
                }],
            }],
            "next_page_token": None if token else "reference-continuation",
        }
        return 200, json.dumps(payload).encode()


@pytest.mark.parametrize("adjusted", [False, True])
def test_native_quote_pages_need_verified_contract_deliverables(capture: dict[str, Any], adjusted: bool) -> None:
    reference = _ReferenceClient()
    reference.adjusted = adjusted
    result = run_live_closing_window(**capture, reference_client=reference)
    aapl, berkshire = result["market_quote_qualification"]
    assert aapl["verified_reference_contracts"] == (0 if adjusted else 2)
    assert aapl["market_quotes_qualified"] is not adjusted
    assert aapl["status"] == ("unverified_contract_reference" if adjusted else "valid")
    if not adjusted:
        assert aapl["selection"]["call_contract_symbol"] == "AAPL261211C00230000"
        assert aapl["selection"]["put_contract_symbol"] == "AAPL261211P00230000"
        assert aapl["selection"]["synchronized_spot"] == 230
    assert berkshire["status"] == "unverified_contract_reference"
    assert len(result["reference_results"][0]["receipts"]) == 2


def test_derived_session_keeps_only_the_normalized_move_and_clocks(capture: dict[str, Any]) -> None:
    capture["d3_signoff"] = None
    result = run_live_closing_window(**capture, capture_mode="derived", reference_client=_ReferenceClient())
    assert result["capture_mode"] == "derived"
    assert result["raw_retention_enabled"] is result["formal_w6_raw_evidence"] is result["broker_enabled"] is False
    aapl = result["market_quote_qualification"][0]
    assert aapl["market_quotes_qualified"]
    assert set(aapl["selection"]) == {
        "implied_move", "observation_anchor_utc", "call_quote_utc", "put_quote_utc", "spot_utc",
        "call_receipt_utc", "put_receipt_utc", "spot_receipt_utc",
    }
    assert aapl["selection"]["implied_move"] == pytest.approx(8 / 230)
    directory = capture["output_dir"] / _ENTRY.isoformat()
    files = list(directory.iterdir())
    assert [file.name for file in files] == ["coverage.json"]
    saved = files[0].read_text()
    for unauthorized in (
        '"bp"', '"ap"', '"bs"', '"as"', "synchronized_spot", "call_mid", "put_mid", "relative_spread",
        "AAPL261211", "b0b6dd9d", "continuation", "request_uri", "payload_sha256", "underlying_asset_id",
    ):
        assert unauthorized not in saved
    assert all(not leg["receipts"] for leg in result["feed_results"] + result["reference_results"])


def test_derived_reports_wrong_feed_as_a_gap_without_leaking_provider_response(capture: dict[str, Any]) -> None:
    capture["d3_signoff"] = None
    capture["client"].explicit_bad_feed = "indicative"
    result = run_live_closing_window(**capture, capture_mode="derived", reference_client=_ReferenceClient())
    aapl = result["market_quote_qualification"][0]
    assert not aapl["market_quotes_qualified"]
    assert aapl["selection"] is None
    legs = [leg for leg in result["feed_results"] if leg["ticker"] == "AAPL" and leg["feed"] == "opra"]
    assert [leg["status"] for leg in legs] == ["invalid_provider_page"] * 2
    directory = capture["output_dir"] / _ENTRY.isoformat()
    assert [file.name for file in directory.iterdir()] == ["coverage.json"]
    assert "indicative" not in (directory / "coverage.json").read_text()


@pytest.mark.parametrize(("budget", "root_feasible"), [(120, False), (200, False), (10_000, True)])
def test_request_budget_exposes_overloaded_anchor(budget: int, root_feasible: bool) -> None:
    report = _request_budget(101, budget, _FREEZE, resolve_overnight_window(_ENTRY))
    assert report["root_quote_requests_per_sweep"] == 202
    assert report["maximum_anchor_request_slots"] == budget
    assert report["anchor_can_start_all_root_requests_before_latency"] is root_feasible


@pytest.mark.parametrize("url", [
    "https://paper-api.alpaca.markets/v2/orders?show_deliverables=true",
    "https://api.alpaca.markets/v2/options/contracts?show_deliverables=true",
    "https://paper-api.alpaca.markets:443/v2/options/contracts?show_deliverables=true",
    "https://paper-api.alpaca.markets/v2/options/contracts?show_deliverables=true&page_token=%26feed%3Dopra",
])
def test_reference_client_rejects_other_routes_and_unsafe_tokens(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def network_forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The reference client issued a request for a rejected URL")

    monkeypatch.setattr("market_predictor.catalyst_model_lab.option_contract_reference.requests.get", network_forbidden)
    with pytest.raises(ValueError):
        AlpacaOptionReferenceClient("test-key", "test-secret").get(url, timeout=1.0)
