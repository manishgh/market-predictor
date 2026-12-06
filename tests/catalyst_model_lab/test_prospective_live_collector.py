"""Tests for D3-1 read-only probe validation, single-writer lease isolation, and W6 collector dry-run."""

from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from market_predictor.catalyst_model_lab import prospective_live_collector
from market_predictor.catalyst_model_lab.prospective_collector import BrokerDisabledError, evaluate_prospective_capture_check
from market_predictor.catalyst_model_lab.prospective_live_collector import (
    CollectorLeaseBusyError,
    catalyst_lab_collector_lease,
    compute_closing_window_schedule,
    plan_closing_window_request_budget,
    poll_tradingflow_relay_readonly,
    run_closing_window_collector_dry_run,
    validate_d3_1_live_probe_responses,
)
from market_predictor.catalyst_model_lab.prospective_manifest import build_sp500_prospective_manifest
from market_predictor.heavy_jobs import heavy_job_lease
from tests.catalyst_model_lab.prospective_test_fixtures import d3_signoff_fixture
from tests.catalyst_model_lab.test_prospective_manifest_and_collector import (
    _build_five_stock_single_session_bundle,
    _configure_portable_manifest_archive_roots,
    _generated_manifest_archive_roots,
)

__all__ = ['_configure_portable_manifest_archive_roots', '_generated_manifest_archive_roots']


@pytest.mark.parametrize("ticker", ["MSFT", "XOM", "SPY"])
def test_feed_probe_matches_the_actual_option_underlying(ticker: str) -> None:
    doc = d3_signoff_fixture()
    gate = doc["gate_d3_1"]
    original = gate["opra_probe"]["occ_symbol"]
    contract = original.replace("AAPL", ticker)
    opra = gate["opra_probe"]
    opra["occ_symbol"] = opra["contract_listing"]["symbol"] = contract
    opra["request_url"] = opra["request_url"].replace(original, contract)
    opra["payload"]["quotes"][contract] = opra["payload"]["quotes"].pop(original)
    sip = gate["sip_probe"]
    sip["request_url"] = sip["request_url"].replace("SPY,AAPL", "SPY" if ticker == "SPY" else f"SPY,{ticker}")
    sip["payload"]["quotes"][ticker] = sip["payload"]["quotes"].pop("AAPL")
    result = validate_d3_1_live_probe_responses(**gate, d3_2_terms=doc["gate_d3_2"])
    assert result["gate_d3_1_probe_passed"]


def test_d3_1_live_probe_validator_enforces_opra_sip_and_keeps_retention_off_without_d3_2() -> None:
    """Verify D3-1 probe validator rejects indicative/stale/crossed/denied responses and requires D3-2 for retention."""
    doc = d3_signoff_fixture()
    valid_opra = doc["gate_d3_1"]["opra_probe"]
    valid_sip = doc["gate_d3_1"]["sip_probe"]
    valid_opra["request_url"] += "&api_key=SECRET123"

    # 1. Passing D3-1 WITHOUT D3-2 terms keeps `raw_retention_enabled == False`!
    res_probe_only = validate_d3_1_live_probe_responses(opra_probe=valid_opra, sip_probe=valid_sip, d3_2_terms=None)
    assert res_probe_only["gate_d3_1_probe_passed"] is True
    assert res_probe_only["gate_d3_2_retention_passed"] is False
    assert res_probe_only["raw_retention_enabled"] is False
    assert res_probe_only["live_capture_authorized"] is False
    assert "SECRET123" not in res_probe_only["opra_probe_summary"]["request_url"]
    assert "api_key=REDACTED" in res_probe_only["opra_probe_summary"]["request_url"]

    # 2. Indicative OPRA, stale quote, crossed quote, and HTTP 403 fail D3-1
    ind_res = validate_d3_1_live_probe_responses(
        opra_probe={**valid_opra, "payload": {**valid_opra["payload"], "feed": "indicative"}},
        sip_probe=valid_sip,
    )
    assert ind_res["gate_d3_1_probe_passed"] is False
    assert "opra_disqualified_feed_indicative" in ind_res["blockers"]

    crossed_sip = deepcopy(valid_sip)
    crossed_sip["payload"]["quotes"]["SPY"]["bp"] = 4.30
    assert validate_d3_1_live_probe_responses(opra_probe=valid_opra, sip_probe=crossed_sip)["gate_d3_1_probe_passed"] is False

    denied_opra = {**valid_opra, "http_status": 403}
    assert validate_d3_1_live_probe_responses(opra_probe=denied_opra, sip_probe=valid_sip)["gate_d3_1_probe_passed"] is False

    # 3. Passing BOTH D3-1 and D3-2 authorizes retention
    both_ok = validate_d3_1_live_probe_responses(opra_probe=valid_opra, sip_probe=valid_sip, d3_2_terms=doc["gate_d3_2"])
    assert both_ok["gate_d3_1_probe_passed"] is True
    assert both_ok["gate_d3_2_retention_passed"] is True
    assert both_ok["raw_retention_enabled"] is True
    assert both_ok["live_capture_authorized"] is True


def test_closing_schedule_early_close_budget_and_lease_isolation_from_scheduled_jobs(tmp_path: Path) -> None:
    """Verify Black Friday 13:00 NY early close window and complete lease isolation from heavy_job_lease."""
    # Entry session Monday 2026-11-30 -> prior session Friday 2026-11-27 (13:00 EST = 18:00 UTC early close!)
    sched_bf = compute_closing_window_schedule(date(2026, 11, 30))
    assert sched_bf.prior_session_date == "2026-11-27"
    assert sched_bf.is_early_close is True
    assert sched_bf.roster_freeze_cutoff_utc == "2026-11-27T17:40:00+00:00"
    assert sched_bf.closing_capture_start_utc == "2026-11-27T17:55:00+00:00"
    assert sched_bf.closing_anchor_earliest_utc == "2026-11-27T17:59:00+00:00"
    assert sched_bf.prior_session_close_utc == "2026-11-27T18:00:00+00:00"

    budget = plan_closing_window_request_budget(constituent_issuer_count=500, scheduled_overnight_candidates=25)
    assert budget.wildcard_news_websocket_connections == 0
    assert budget.within_rate_budget is True

    # Verify isolation from `heavy_job_lease` (22:35 and 23:00 Berlin scheduled jobs) AND single-writer contention
    runtime_dir = tmp_path / "runtime"
    collector_lock = tmp_path / "collector_runtime/collector.lease.lock"
    with heavy_job_lease("scheduled-2235-forward-scoring", runtime_dir=runtime_dir):
        with catalyst_lab_collector_lease(collector_lock) as meta:
            assert meta["broker_enabled"] is False
            # Second concurrent collector writer MUST fail immediately with CollectorLeaseBusyError
            with pytest.raises(CollectorLeaseBusyError):
                with catalyst_lab_collector_lease(collector_lock):
                    pass


def test_collector_restarts_after_writer_exits_abruptly(tmp_path: Path) -> None:
    lease = tmp_path / "collector.lease.lock"
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from market_predictor.catalyst_model_lab.prospective_live_collector import catalyst_lab_collector_lease\n"
        "with catalyst_lab_collector_lease(Path(sys.argv[1])):\n"
        "    os._exit(17)\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(lease)], timeout=30, check=False)
    assert result.returncode == 17
    with catalyst_lab_collector_lease(lease) as owner:
        assert owner["lease_path"] == str(lease.resolve())


def test_collector_dry_run_reconnects_duplicates_partial_pages_clock_skew_and_readonly_relay(tmp_path: Path) -> None:
    """Replay reconnects, duplicate quotes, partial pages, missing inputs, clock skew, and read-only SQLite relay."""
    man = build_sp500_prospective_manifest(entry_session_date=date(2026, 7, 8))
    base = _build_five_stock_single_session_bundle(date(2026, 7, 8), date(2026, 7, 7))

    # Build a synthetic TradingFlow SQLite DB (`EarningsCalendarEvents` + `NewsItems`) with 7-digit .NET ticks
    tf_db = tmp_path / "tradingflow_mock.db"
    conn = sqlite3.connect(tf_db)
    try:
        conn.execute(
            "CREATE TABLE EarningsCalendarEvents ("
            "Id TEXT PRIMARY KEY, Ticker TEXT, ReportDateExchange TEXT, "
            "ScheduledAtUtc TEXT, ReleaseWindow TEXT, FirstSeenAtUtc TEXT)"
        )

        conn.execute(
            "CREATE TABLE NewsItems ("
            "Id TEXT PRIMARY KEY, Ticker TEXT, Timestamp TEXT, Headline TEXT, "
            "Provider TEXT, Source TEXT, IngestedAt TEXT)"
        )
        # Unconfirmed scheduled event (`ORCL`) preserved in denominator
        conn.execute(
            "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?)",
            ("cal:ORCL:2026-07-08", "ORCL", "2026-07-07", "2026-07-07 20:15:00", "AfterMarketClose", "2026-07-07 15:00:00.1234567"),
        )
        conn.execute(
            "INSERT INTO NewsItems VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "alpaca:9991",
                "AAPL",
                "2026-07-07 20:10:00",
                "Apple Reports Q3 EPS $1.55 Beats $1.48 Estimate",
                "alpaca",
                "benzinga",
                "2026-07-07 20:10:02.7654321",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # Verify read-only relay polling directly
    polled_sched, polled_news = poll_tradingflow_relay_readonly(
        tf_db_path=tf_db,
        manifest=man,
        collector_observed_at_utc=datetime(2026, 7, 7, 20, 20, 0, tzinfo=UTC),
    )
    assert len(polled_sched) == 1 and polled_sched[0]["ticker"] == "ORCL"
    assert len(polled_news) == 1 and polled_news[0]["local_receipt_utc"] == "2026-07-07T20:20:00+00:00"
    assert polled_news[0]["relay_ingested_at_utc"] == "2026-07-07T20:10:02.765432+00:00"

    # Inject:
    # 1. Reconnect + late duplicate on AAPL OPRA (early receipt 19:59:41Z must beat reconnected duplicate 19:59:49Z!)
    # 2. Truncated partial pagination (`next_page_token="tok2"`) on MSFT OPRA -> MSFT straddle rejected cleanly!
    # 3. Clock-skewed future quote (`t = 20:05:00Z` vs `local_receipt_utc = 19:59:41Z`) on AMZN -> skewed quote stripped!
    opra_caps = []
    for idx, cap in enumerate(base["raw_opra_captures"]):
        u_tkr = cap["underlying_ticker"]
        cap_with_sweep = {**cap, "entry_session_date": "2026-07-08", "sweep_id": f"s-{idx}"}
        if u_tkr == "AAPL":
            opra_caps.append({**cap_with_sweep, "local_receipt_utc": "2026-07-07T19:59:49Z", "reconnected_before_page": True})
            opra_caps.append({**cap_with_sweep, "local_receipt_utc": "2026-07-07T19:59:41Z"})
        elif u_tkr == "MSFT":
            opra_caps.append({**cap_with_sweep, "payload": {**cap["payload"], "next_page_token": "unfollowed_page_2"}})
        elif u_tkr == "AMZN":
            snaps_with_skew = dict(cap["payload"]["snapshots"])
            snaps_with_skew["AMZN260715C00210000"] = {
                "latestQuote": {"bp": 3.0, "ap": 3.1, "bs": 5, "as": 5, "t": "2026-07-07T20:05:00Z"}
            }
            opra_caps.append({**cap_with_sweep, "payload": {**cap["payload"], "snapshots": snaps_with_skew}})
        else:
            opra_caps.append(cap_with_sweep)

    dry_fixture = {
        **base,
        "raw_opra_captures": opra_caps,
        "tf_sqlite_path": str(tf_db),
        "relay_poll_utc": "2026-07-07T20:20:00Z",
    }
    out_dir = tmp_path / "dry_out"
    lease_p = tmp_path / "lease/collector.lease.lock"
    rep = run_closing_window_collector_dry_run(
        dry_run_fixture=dry_fixture,
        manifests_by_session={"2026-07-08": man},
        output_dir=out_dir,
        lease_path=lease_p,
        expected_session_count=1,
    )
    assert rep["broker_enabled"] is False
    assert rep["raw_retention_active"] is False  # D3 not signed off -> zero raw retention!
    diag = rep["transport_fault_diagnostics"]
    assert diag["reconnect_events_handled"] == 1
    assert diag["partial_opra_sweeps_rejected"] == 1
    assert diag["clock_skew_quotes_rejected"] == 1
    # 5 base scheduled + 1 ORCL unconfirmed from SQLite = 6 total; MSFT lost OPRA due to partial page -> 4 Arm B eligible!
    assert rep["replay_summary"]["total_scheduled_events"] == 6
    assert rep["replay_summary"]["eligible_arm_a_count"] == 5
    assert rep["replay_summary"]["eligible_arm_b_count"] == 4

    saved_rows = [
        json.loads(line)
        for line in (out_dir / "replay_check/prospective_feature_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    aapl_r = next(r for r in saved_rows if r["ticker"] == "AAPL")
    assert aapl_r["call_receipt_utc"].startswith("2026-07-07T19:59:41")

    # Verify forbidden broker URL in dry-run fixture raises BrokerDisabledError immediately
    bad_fixture = {
        **dry_fixture,
        "raw_sip_captures": [{**base["raw_sip_captures"][0], "request_uri": "https://paper-api.alpaca.markets/v2/orders"}],
    }
    with pytest.raises(BrokerDisabledError):
        run_closing_window_collector_dry_run(
            dry_run_fixture=bad_fixture,
            manifests_by_session={"2026-07-08": man},
            output_dir=tmp_path / "bad_out",
            lease_path=lease_p,
        )


@pytest.mark.parametrize(
    "defect",
    ["request_feed", "sip_request_feed", "wrong_endpoint", "wrong_host", "symbols", "non_occ", "expired", "unlisted",
     "closed_session", "malformed_time", "stale_quote", "incomplete_retention"],
)
def test_d3_probe_rejects_invalid_request_or_rights_dimension(defect: str) -> None:
    doc = d3_signoff_fixture()
    opra = doc["gate_d3_1"]["opra_probe"]
    sip = doc["gate_d3_1"]["sip_probe"]
    terms = doc["gate_d3_2"]
    sym = opra["occ_symbol"]
    if defect == "request_feed":
        opra["request_url"] = opra["request_url"].replace("feed=opra", "feed=indicative")
    elif defect == "sip_request_feed":
        sip["request_url"] = sip["request_url"].replace("feed=sip", "feed=iex")
    elif defect == "wrong_endpoint":
        opra["request_url"] = opra["request_url"].replace("/quotes/latest", "/snapshots")
    elif defect == "wrong_host":
        sip["request_url"] = sip["request_url"].replace("data.alpaca.markets", "example.com")
    elif defect == "symbols":
        sip["request_url"] = sip["request_url"].replace("SPY,AAPL", "SPY,MSFT")
    elif defect in ("non_occ", "expired"):
        invalid = "AAPL" if defect == "non_occ" else "AAPL260706C00230000"
        opra["occ_symbol"] = invalid
        opra["request_url"] = opra["request_url"].replace(sym, invalid)
        opra["payload"]["quotes"][invalid] = opra["payload"]["quotes"].pop(sym)
        opra["contract_listing"]["symbol"] = invalid
        opra["contract_listing"]["expiration_date"] = "2026-07-06"
    elif defect == "unlisted":
        opra.pop("contract_listing")
    elif defect == "closed_session":
        for leg in (opra, sip):
            for key in ("request_utc", "receipt_utc"):
                leg[key] = leg[key].replace("2026-07-07", "2026-07-05")
            for quote in leg["payload"]["quotes"].values():
                quote["t"] = quote["t"].replace("2026-07-07", "2026-07-05")
        opra["contract_listing"]["observed_at_utc"] = "2026-07-03T19:57:00Z"
    elif defect == "malformed_time":
        opra["request_utc"] = "not-a-timestamp"
    elif defect == "stale_quote":
        opra["payload"]["quotes"][sym]["t"] = "2026-07-07T19:50:00Z"
    else:
        terms.pop("deletion_obligations")
        legacy_terms = validate_d3_1_live_probe_responses(
            opra_probe=opra,
            sip_probe=sip,
            d3_2_terms={
                key: terms[key]
                for key in (
                    "automated_local_retention_permitted",
                    "research_replay_permitted",
                    "storage_boundary",
                    "retention_limit_days",
                    "agreement_version",
                )
            },
        )
        assert legacy_terms["gate_d3_2_retention_passed"] is False
    result = validate_d3_1_live_probe_responses(opra_probe=opra, sip_probe=sip, d3_2_terms=terms)
    assert result["gate_d3_1_probe_passed"] is (defect == "incomplete_retention")
    assert result["raw_retention_enabled"] is False
    assert result["live_capture_authorized"] is False


def test_d3_quotes_response_without_echoed_feed_validates_the_requested_feeds() -> None:
    doc = d3_signoff_fixture()
    for leg in doc["gate_d3_1"].values():
        leg["payload"].pop("feed")
    result = validate_d3_1_live_probe_responses(**doc["gate_d3_1"], d3_2_terms=doc["gate_d3_2"])
    assert result["gate_d3_1_probe_passed"] is True
    assert result["opra_probe_summary"]["requested_feed"] == "opra"
    assert result["sip_probe_summary"]["requested_feed"] == "sip"


@pytest.mark.parametrize("feed", ["opra", "sip"])
@pytest.mark.parametrize("fault", ["missing_middle", "wrong_token_terminal", "cycle", "conflict", "wrong_request", "retry"])
def test_pagination_requires_exact_request_chain_on_each_feed(tmp_path: Path, feed: str, fault: str) -> None:
    day, prior = date(2026, 7, 8), date(2026, 7, 7)
    base = _build_five_stock_single_session_bundle(day, prior)
    name = f"raw_{feed}_captures"
    first, *others = base[name]
    uri = (
        "https://data.alpaca.markets/v1beta1/options/snapshots/AAPL?feed=opra" if feed == "opra"
        else "https://data.alpaca.markets/v2/stocks/quotes/latest?feed=sip&symbols=AAPL"
    )
    root = {**first, "sweep_id": "aapl-1", "request_uri": uri, "payload": {**first["payload"], "next_page_token": "second"}}
    middle = {**root, "request_uri": f"{uri}&page_token=second", "payload": {"feed": feed, "next_page_token": "third"}}
    terminal = {**middle, "request_uri": f"{uri}&page_token=third", "payload": {"feed": feed}}
    if fault == "missing_middle":
        pages = [root, terminal]
    elif fault == "wrong_token_terminal":
        pages = [root, middle, {**terminal, "request_uri": f"{uri}&page_token=unexpected"}]
    elif fault == "cycle":
        pages = [root, {**middle, "payload": {"feed": feed, "next_page_token": "second"}}, terminal]
    elif fault == "conflict":
        pages = [root, {**root, "payload": {"feed": feed, "next_page_token": "second"}}, middle, terminal]
    elif fault == "wrong_request":
        pages = [root, middle, {**terminal, "request_uri": f"{uri}&limit=1&page_token=third"}]
    else:
        pages = [root, {**root, "reconnected_before_page": True}, middle, terminal]
    data = {**base, name: [*pages, *others]}
    report = run_closing_window_collector_dry_run(
        dry_run_fixture=data,
        manifests_by_session={day: build_sp500_prospective_manifest(entry_session_date=day)},
        output_dir=tmp_path / "out",
        lease_path=tmp_path / "collector.lock",
    )
    counts = report["transport_fault_diagnostics"]
    assert counts[f"partial_{feed}_sweeps_rejected"] == (fault != "retry")
    assert report["replay_summary"]["eligible_arm_b_count"] == (5 if fault == "retry" else 4)
    if fault == "retry":
        replay = json.loads((tmp_path / "out/replay_check/prospective_coverage_check_report.json").read_text())
        assert counts["reconnect_events_handled"] == 1
        assert replay["capture_feed_diagnostics"][f"{feed}_pages_inspected"] == 7


@pytest.mark.parametrize("scenario", ["no_rights", "authorized_pair", "dict_only", "one_original_missing", "wrong_endpoint"])
def test_collector_archives_only_an_authorized_pair_with_original_payload_hashes(tmp_path: Path, scenario: str) -> None:
    day, prior = date(2026, 7, 8), date(2026, 7, 7)
    base = _build_five_stock_single_session_bundle(day, prior)
    source_by_feed = {"opra": base["raw_opra_captures"][0], "sip": base["raw_sip_captures"][0]}
    originals = {}
    for feed, source in source_by_feed.items():
        endpoint = "v1beta1/options/snapshots/AAPL" if feed == "opra" else "v2/stocks/quotes/latest"
        if feed == "sip" and scenario == "wrong_endpoint":
            endpoint = "v2/stocks/snapshots"
        source["request_uri"] = (
            f"https://user:SECRET@data.alpaca.markets/{endpoint}?feed={feed}&api_key=SECRET&signature=SECRET"
        )
        original = (json.dumps(source["payload"], indent=4) + "\n").encode()
        originals[feed] = original
        if scenario != "dict_only" and (scenario != "one_original_missing" or feed == "opra"):
            if feed == "sip":
                source["payload_base64"] = base64.b64encode(original).decode()
            else:
                source["payload_bytes"] = original
        source["request_utc"] = "2026-07-07T19:59:40Z"
        base[f"raw_{feed}_captures"] = [source]
    if scenario != "no_rights":
        base["d3_signoff"] = d3_signoff_fixture()
    archive = tmp_path / "out/raw_archive"
    report = run_closing_window_collector_dry_run(
        dry_run_fixture=base,
        manifests_by_session={day: build_sp500_prospective_manifest(entry_session_date=day)},
        output_dir=archive.parent,
        lease_path=tmp_path / "collector.lock",
        allow_raw_retention_in_dry_run=True,
    )
    assert report["raw_retention_active"] is (scenario == "authorized_pair")
    assert report["raw_payloads_archived_count"] == (2 if scenario == "authorized_pair" else 0)
    if scenario != "authorized_pair":
        assert not archive.exists()
        if scenario != "no_rights":
            assert report["raw_retention_diagnostics"]["pages_excluded_from_paired_archive"] == 2
        return
    receipts = [json.loads(p.read_bytes()) for p in archive.rglob("*.receipt.json")]
    assert {row["category"] for row in receipts} == {"opra_snapshots", "sip_quotes"}
    for path in archive.rglob("*.receipt.json"):
        row = json.loads(path.read_bytes())
        raw = path.with_name(row["payload_filename"]).read_bytes()
        assert row["payload_sha256"] == sha256(raw).hexdigest()
        feed = row["category"].split("_")[0]
        assert raw == originals[feed]
        assert json.loads(raw) == source_by_feed[feed]["payload"]
        assert row["local_receipt_utc"] == "2026-07-07T19:59:41+00:00"
        assert row["request_utc"] == "2026-07-07T19:59:40+00:00"
        assert "SECRET" not in path.read_text()
        assert "api_key=REDACTED" in row["request_uri"]
        assert "signature=REDACTED" in row["request_uri"]


@pytest.mark.parametrize("scheduler_first", [False, True])
@pytest.mark.parametrize("scheduler_filename", ["heavy-job.lock", "heavy-job.owner.json"])
def test_collector_rejects_real_scheduler_files_in_both_acquisition_orders(
    tmp_path: Path, scheduler_first: bool, scheduler_filename: str,
) -> None:
    runtime = tmp_path / "runtime"
    path = runtime / scheduler_filename
    if scheduler_first:
        with heavy_job_lease("test", runtime_dir=runtime):
            before = path.stat()
            with pytest.raises(ValueError):
                with catalyst_lab_collector_lease(path):
                    pass
            after = path.stat()
            assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
    else:
        with pytest.raises(ValueError):
            with catalyst_lab_collector_lease(path):
                pass
        assert not path.exists()
        with heavy_job_lease("test", runtime_dir=runtime):
            assert path.is_file()
            with catalyst_lab_collector_lease(tmp_path / "collector/collector.lease.lock"):
                assert path.is_file()


def test_alternate_collector_lease_cannot_write_the_same_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    day = date(2026, 7, 8)
    base = _build_five_stock_single_session_bundle(day, date(2026, 7, 7))
    manifests = {day: build_sp500_prospective_manifest(entry_session_date=day)}
    nested = False

    def try_second_writer(**kwargs: Any) -> dict[str, Any]:
        nonlocal nested
        if not nested:
            nested = True
            with pytest.raises(CollectorLeaseBusyError):
                run_closing_window_collector_dry_run(
                    dry_run_fixture=base,
                    manifests_by_session=manifests,
                    output_dir=tmp_path / "sub/../out",
                    lease_path=tmp_path / "alternate.lock",
                )
        return evaluate_prospective_capture_check(**kwargs)

    monkeypatch.setattr(prospective_live_collector, "evaluate_prospective_capture_check", try_second_writer)
    run_closing_window_collector_dry_run(
        dry_run_fixture=base, manifests_by_session=manifests, output_dir=tmp_path / "out", lease_path=tmp_path / "main.lock",
    )
    assert nested


def test_relay_preserves_collector_availability_and_polls_each_sessions_own_manifest(tmp_path: Path) -> None:
    first, second = date(2026, 7, 7), date(2026, 7, 8)
    manifests = {}
    for day, allowed in ((first, {"MSFT"}), (second, {"AAPL", "NVDA"})):
        manifest = build_sp500_prospective_manifest(entry_session_date=day)
        manifests[day] = replace(
            manifest, constituents=tuple(c for c in manifest.constituents if c.primary_ticker in allowed)
        )
    db = tmp_path / "relay.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE EarningsCalendarEvents "
            "(Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ScheduledAtUtc TEXT, ReleaseWindow TEXT, FirstSeenAtUtc TEXT)"
        )
        conn.execute(
            "CREATE TABLE NewsItems (Id TEXT, Ticker TEXT, Timestamp TEXT, Headline TEXT, Provider TEXT, Source TEXT, IngestedAt TEXT)"
        )
        for ticker, prior in (("MSFT", "2026-07-06"), ("AAPL", "2026-07-07"), ("NVDA", "2026-07-07")):
            conn.execute(
                "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?)",
                (f"calendar:{ticker}", ticker, prior, f"{prior} 20:15:00", "AfterMarketClose", f"{prior} 14:01:00"),
            )
            conn.execute(
                "INSERT INTO NewsItems VALUES (?, ?, ?, ?, ?, ?, ?)",
                (f"news:{ticker}", ticker, f"{prior} 20:05:00", f"{ticker} Reports Q3 Earnings Beat", "alpaca", "benzinga",
                 f"{prior} 20:05:01"),
            )
        conn.execute(
            "INSERT INTO NewsItems VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("next-session-news", "MSFT", "2026-07-07 20:10:00", "MSFT Reports Q4 Earnings Beat", "alpaca", "benzinga",
             "2026-07-07 20:10:01"),
        )
    late = datetime(2026, 7, 8, 15, 0, tzinfo=UTC)
    before = db.read_bytes()
    cal, news = poll_tradingflow_relay_readonly(tf_db_path=db, manifest=manifests[second], collector_observed_at_utc=late)
    assert {row["ticker"] for row in cal} == {"AAPL", "NVDA"}
    assert all(row["calendar_first_seen_utc"] == late.isoformat() for row in cal)
    assert all(row["relay_first_seen_at_utc"] == "2026-07-07T14:01:00+00:00" for row in cal)
    assert all(row["local_receipt_utc"] == late.isoformat() for row in news)
    assert all(row["relay_ingested_at_utc"] == "2026-07-07T20:05:01+00:00" for row in news)
    assert all(row["published_at_utc"] == "2026-07-07T20:05:00+00:00" for row in news)
    first_cal, first_news = poll_tradingflow_relay_readonly(
        tf_db_path=db, manifest=manifests[first], collector_observed_at_utc=late
    )
    assert [row["event_id"] for row in first_cal] == ["calendar:MSFT"]
    assert [row["event_id"] for row in first_news] == ["news:MSFT"]
    day1 = _build_five_stock_single_session_bundle(first, date(2026, 7, 6))
    day2 = _build_five_stock_single_session_bundle(second, first)
    bundle = {
        "decision_sessions": [first.isoformat(), second.isoformat()],
        "tf_sqlite_path": str(db),
        "relay_poll_utc_by_session": {first.isoformat(): "2026-07-07T13:34:00Z", second.isoformat(): late.isoformat()},
        "sec_8k_filings": [row for day, ticker in ((day1, "MSFT"), (day2, "AAPL")) for row in day["sec_8k_filings"]
                           if row["ticker"] == ticker],
        "bars": [*day1["bars"], *day2["bars"]],
        "vix_observations": [*day1["vix_observations"], *day2["vix_observations"]],
    }
    out = tmp_path / "out"
    run_closing_window_collector_dry_run(
        dry_run_fixture=bundle, manifests_by_session=manifests, expected_session_count=2,
        output_dir=out, lease_path=tmp_path / "collector.lock",
    )
    saved = (out / "replay_check/prospective_feature_rows.jsonl").read_text()
    rows = {r["ticker"]: r for r in map(json.loads, saved.splitlines())}
    assert rows["MSFT"]["event_id"] == "calendar:MSFT"
    assert rows["MSFT"]["entry_session_date"] == first.isoformat()
    assert rows["MSFT"]["first_public_release_utc"] == "2026-07-06T20:05:00+00:00"
    assert rows["AAPL"]["event_id"] == "calendar:AAPL"
    assert rows["AAPL"]["entry_session_date"] == second.isoformat()
    assert rows["AAPL"]["first_public_release_utc"] == "2026-07-07T20:15:00+00:00"
    assert rows["AAPL"]["eligible_arm_a"] is True
    assert rows["NVDA"]["event_status"] == "unconfirmed_release"
    assert rows["NVDA"]["eligible_arm_a"] is False
    assert db.read_bytes() == before
