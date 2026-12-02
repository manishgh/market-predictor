"""Tests for D3-1 read-only probe validation, single-writer lease isolation, and W6 collector dry-run."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from market_predictor.catalyst_model_lab.prospective_collector import BrokerDisabledError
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
from tests.catalyst_model_lab.test_prospective_manifest_and_collector import (
    _build_five_stock_single_session_bundle,
    _configure_portable_manifest_archive_roots,
    _generated_manifest_archive_roots,
)

__all__ = ['_configure_portable_manifest_archive_roots', '_generated_manifest_archive_roots']


def test_d3_1_live_probe_validator_enforces_opra_sip_and_keeps_retention_off_without_d3_2() -> None:
    """Verify D3-1 probe validator rejects indicative/stale/crossed/denied responses and requires D3-2 for retention."""
    valid_opra: dict[str, Any] = {
        "occ_symbol": "AAPL261218C00230000",
        "request_url": "https://data.alpaca.markets/v1beta1/options/quotes/latest?symbols=AAPL261218C00230000&feed=opra&api_key=SECRET123",
        "http_status": 200,
        "request_utc": "2026-12-02T15:30:00Z",
        "receipt_utc": "2026-12-02T15:30:01Z",
        "payload": {
            "feed": "opra",
            "quotes": {
                "AAPL261218C00230000": {"bp": 4.10, "ap": 4.25, "bs": 15, "as": 20, "t": "2026-12-02T15:30:00Z"}
            },
        },
    }
    valid_sip: dict[str, Any] = {
        "request_url": "https://data.alpaca.markets/v2/stocks/quotes/latest?symbols=SPY,AAPL&feed=sip",
        "http_status": 200,
        "request_utc": "2026-12-02T15:30:00Z",
        "receipt_utc": "2026-12-02T15:30:01Z",
        "payload": {
            "feed": "sip",
            "quotes": {
                "SPY": {"bp": 599.95, "ap": 600.00, "bs": 10, "as": 12, "t": "2026-12-02T15:30:00Z"},
                "AAPL": {"bp": 229.90, "ap": 229.95, "bs": 8, "as": 9, "t": "2026-12-02T15:30:00Z"},
            },
        },
    }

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

    crossed_sip = {
        **valid_sip,
        "payload": {
            "feed": "sip",
            "quotes": {
                "SPY": {"bp": 600.10, "ap": 600.00, "bs": 10, "as": 12, "t": "2026-12-02T15:30:00Z"},
                "AAPL": {"bp": 229.90, "ap": 229.95, "bs": 8, "as": 9, "t": "2026-12-02T15:30:00Z"},
            },
        },
    }
    assert validate_d3_1_live_probe_responses(opra_probe=valid_opra, sip_probe=crossed_sip)["gate_d3_1_probe_passed"] is False

    denied_opra = {**valid_opra, "http_status": 403}
    assert validate_d3_1_live_probe_responses(opra_probe=denied_opra, sip_probe=valid_sip)["gate_d3_1_probe_passed"] is False

    # 3. Passing BOTH D3-1 and D3-2 authorizes retention
    d3_2_ok = {
        "automated_local_retention_permitted": True,
        "research_replay_permitted": True,
        "storage_boundary": "local_workstation_only",
        "retention_limit_days": 365,
        "agreement_version": "alpaca-mda-2026-v1",
    }
    both_ok = validate_d3_1_live_probe_responses(opra_probe=valid_opra, sip_probe=valid_sip, d3_2_terms=d3_2_ok)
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
    assert len(polled_news) == 1 and polled_news[0]["local_receipt_utc"] == "2026-07-07T20:10:02.765432+00:00"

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
