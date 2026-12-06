"""Scheduler regressions for dated D2, relay version clocks, and missed windows."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from market_predictor.catalyst_model_lab import preclose_capture_task as task
from market_predictor.catalyst_model_lab.calendar_clock import resolve_overnight_window
from market_predictor.catalyst_model_lab.d2_session_decision import (
    D2_DELTA_SCHEMA_VERSION,
    decision_generation_path,
    publish_session_decision,
    write_artifact,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.preclose_calendar_archive import read_verified_calendar_pages
from market_predictor.catalyst_model_lab.prospective_collector import D3GateEvaluation


@pytest.fixture
def options(tmp_path: Path) -> dict[str, Any]:
    return {
        "roster_root": tmp_path / "roster",
        "tf_db_path": tmp_path / "relay.db",
        "d3_signoff_path": tmp_path / "d3.json",
        "output_dir": tmp_path / "capture",
        "lease_path": tmp_path / "capture.lease.lock",
        "max_requests_per_minute": 120,
        "capture_mode": "raw_w6",
    }


def _successful_roster(roster: Path) -> Path:
    entry, prior = "2026-12-03", "2026-12-02"
    freeze = "2026-12-02T20:40:00+00:00"
    attempt = roster / "attempts" / entry / "test_attempt"
    decision = attempt / "decision" / f"{entry}.json"
    generation = "a" * 32
    delta_path = decision_generation_path(decision, generation, "delta.json")
    delta_path.parent.mkdir(parents=True)
    delta_hash = write_artifact(delta_path, {
        "schema_version": D2_DELTA_SCHEMA_VERSION,
        "target_entry_session_date": entry,
    })
    manifest = {
        "eligible_for_live_capture": True,
        "manifest_status": "VERIFIED_PIT_MANIFEST_WITH_SOURCED_ZERO_CHANGES",
        "status_reason": None,
        "entry_session_date": entry,
        "prior_session_date": prior,
        "freeze_cutoff_utc": freeze,
        "constituent_issuer_count": 1,
        "constituents": [{"primary_ticker": "ABC", "secondary_tickers": ["ABC.A"]}],
        "input_provenance": [{"category": "dated_sp500_constituent_changes", "sha256": delta_hash}],
    }
    manifest["manifest_sha256"] = json_sha256(manifest)
    manifest_hash = write_artifact(delta_path.with_name("manifest.json"), manifest)
    publish_session_decision(
        decision, generation=generation, delta_sha256=delta_hash,
        manifest=manifest, manifest_file_sha256=manifest_hash,
    )
    receipt = {
        "scope": "d2_roster_only",
        "entry_session_date": entry,
        "prior_session_date": prior,
        "freeze_cutoff_utc": freeze,
        "status": manifest["manifest_status"],
        "eligible_for_live_capture": True,
        "started_at_utc": "2026-12-02T20:30:00Z",
        "observed_at_utc": "2026-12-02T20:30:30Z",
        "acquisition_finished_at_utc": "2026-12-02T20:30:31Z",
        "decision_publication_finished_at_utc": "2026-12-02T20:30:32Z",
        "status_path": str(attempt / "status.json"),
        "decision_path": str(decision),
        "delta_sha256": delta_hash,
    }
    write_artifact(attempt / "status.json", receipt)
    scheduler = roster / "scheduler" / "sessions" / f"{entry}.json"
    scheduler.parent.mkdir(parents=True)
    write_artifact(scheduler, {**receipt, "invocation_id": "test-invocation"})
    return decision


def _calendar(path: Path, *, include_current_row: bool) -> None:
    recent = "2026-12-02 18:00:00.1234567+00:00"
    past = "2026-11-28 18:00:00+00:00"
    future = "2026-12-02 20:45:00+00:00"
    valid_version = recent if include_current_row else past
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE EarningsCalendarEvents (Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ReleaseWindow TEXT, "
            "ScheduledAtUtc TEXT, FirstSeenAtUtc TEXT, LastSeenAtUtc TEXT, ProviderReceivedAtUtc TEXT)"
        )
        db.executemany("INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            ("valid", "ABC-A", "2026-12-02", "AfterMarketClose", None, past, valid_version, valid_version),
            ("revised", "ABC", "2026-12-03", "BeforeMarketOpen", None, past, future, future),
            ("late", "ABC", "2026-12-03", "BeforeMarketOpen", None, future, future, future),
            ("unknown", "ABC", "2026-12-03", "Unknown", None, past, past, past),
        ])
        db.commit()


def _archive_page(
    db_path: Path, day: str, items: list[dict[str, str]], *,
    hour: int = 18, advertised: int | None = None, total_pages: int = 1, capture_date: str = "2026-12-02",
) -> Path:
    root = db_path.parent / "raw" / "finviz" / capture_date
    root.mkdir(parents=True, exist_ok=True)
    archive_id = f"{capture_date.replace('-', '')}T{hour:02d}00000000000Z-{day}"
    payload = root / f"{archive_id}-earnings_calendar_json.json"
    digest = write_artifact(payload, {
        "page": 1, "totalPages": total_pages,
        "totalItemsCount": len(items) if advertised is None else advertised, "items": items,
    })
    write_artifact(payload.with_name(payload.name + ".manifest.json"), {
        "schemaVersion": 1, "source": "finviz", "artifactType": "earnings_calendar_json",
        "archiveId": archive_id, "payloadFileName": payload.name,
        "byteLength": payload.stat().st_size, "sha256": digest, "receivedAtUtc": f"{capture_date}T{hour:02d}:00:00Z",
        "http": {
            "statusCode": 200,
            "requestUri": f"https://elite.finviz.com:443/api/calendar/earnings?dateFrom={day}&page=1",
        },
    })
    return payload


def test_early_close_calendar_requires_weekend_report_dates(tmp_path: Path) -> None:
    db = tmp_path / "relay.db"
    for day in ("2026-11-27", "2026-11-28", "2026-11-30"):
        _archive_page(db, day, [], total_pages=0, capture_date="2026-11-27", hour=16)
    window = resolve_overnight_window(date(2026, 11, 30))
    archive, evidence = read_verified_calendar_pages(
        tmp_path / "raw" / "finviz", window, datetime(2026, 11, 27, 17, 40, tzinfo=UTC),
        datetime(2026, 11, 27, 17, 50, tzinfo=UTC),
    )
    assert set(archive) == {"2026-11-27", "2026-11-28", "2026-11-30"}
    assert evidence["dates"]["2026-11-29"]["status"] == "MISSING_DATED_FINVIZ_RECEIPT"


@pytest.mark.parametrize("with_member", [True, False])
def test_complete_archived_pages_supply_candidate_or_verified_zero(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], with_member: bool,
) -> None:
    _successful_roster(options["roster_root"])
    db = options["tf_db_path"]
    _archive_page(db, "2026-12-02", [
        {"ticker": "ABC.A", "company": "Issuer ABC", "earningsDate": "2026-12-02T16:00:00"},
    ] if with_member else [], total_pages=int(with_member))
    _archive_page(db, "2026-12-03", [
        {"ticker": "OUTSIDE", "company": "Not a member", "earningsDate": "2026-12-03T08:00:00"},
    ])
    options["d3_signoff_path"].write_text("{}", encoding="utf-8")
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    if not with_member:
        monkeypatch.setattr(task, "evaluate_d3_signoff", lambda _: D3GateEvaluation(True, True, True, 30, ()))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert status["calendar_completeness_verified"] is True
    assert status["candidate_count"] == int(with_member)
    assert all(
        item["status"] == "VERIFIED_COMPLETE_FINVIZ_DATE" for item in status["finviz_calendar_archive"]["dates"].values()
    )
    if with_member:
        assert code == 2  # D3 is still blocked, but the raw page supplies the known candidate.
        assert status["calendar_candidates"][0]["ticker"] == "ABC.A"
        assert status["calendar_candidates"][0]["release_window"] == "AfterMarketClose"
    else:
        assert code == 0
        assert status["status"] == "NO_SCHEDULED_CANDIDATES"


@pytest.mark.parametrize("fault", ["absent", "mutated", "truncated", "later_conflict", "multiple_pages"])
def test_bad_archive_preserves_known_relay_candidate(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], fault: str,
) -> None:
    _successful_roster(options["roster_root"])
    db = options["tf_db_path"]
    _calendar(db, include_current_row=True)
    _archive_page(db, "2026-12-03", [], total_pages=0)
    if fault != "absent":
        path = _archive_page(
            db, "2026-12-02", [], total_pages=2 if fault == "multiple_pages" else 1,
            advertised=1 if fault == "truncated" else None,
        )
        if fault == "mutated":
            path.write_text("{}", encoding="utf-8")
        elif fault == "later_conflict":
            _archive_page(db, "2026-12-02", [], hour=19, total_pages=2)
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2
    assert status["calendar_completeness_verified"] is False
    assert status["candidate_count"] == 1
    assert status["calendar_candidates"][0]["event_id"] == "valid"
    assert status["finviz_calendar_archive"]["dates"]["2026-12-02"]["status"] == (
        "MISSING_DATED_FINVIZ_RECEIPT" if fault == "absent" else "UNVERIFIED_FINVIZ_PAGE"
    )


def test_missing_d2_and_d3_are_dated_gaps(monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]) -> None:
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2
    assert status["entry_session_date"] == "2026-12-03"
    assert status["candidate_count"] is None
    assert set(status["blockers"]) == {"d2_roster", "d3_authorization", "d3_signoff_file"}
    assert json.loads(Path(status["scheduler_status_path"]).read_text(encoding="utf-8")) == status


def test_d2_generation_tampering_blocks_capture(monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]) -> None:
    decision = _successful_roster(options["roster_root"])
    delta = decision_generation_path(decision, "a" * 32, "delta.json")
    delta.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2
    assert "delta hash or date" in status["blockers"]["d2_roster"]


@pytest.mark.parametrize("include_current_row", [True, False])
def test_relay_requires_current_version_and_same_day_source_receipt(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], include_current_row: bool,
) -> None:
    _successful_roster(options["roster_root"])
    _calendar(options["tf_db_path"], include_current_row=include_current_row)
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2  # No D3 document, including when calendar evidence is good.
    assert status["d2_evidence"]["constituent_issuer_count"] == 1
    assert status["relay_rows_in_report_date_range"] == 4
    assert status["calendar_candidates"][0]["event_id"] == "valid"
    assert status["candidate_count"] == 1
    assert status["report_dates_without_current_relay_evidence"] == (
        ["2026-12-03"] if include_current_row else ["2026-12-02", "2026-12-03"]
    )
    assert {row["reason"] for row in status["calendar_coverage_gaps"]} == {
        "calendar_version_updated_after_freeze", "event_first_seen_after_freeze", "overnight_release_window_unverified",
    }


def test_authorized_scheduler_passes_bound_evidence_to_transport(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any],
) -> None:
    from types import SimpleNamespace

    from pydantic import SecretStr

    from market_predictor import config
    from market_predictor.catalyst_model_lab import prospective_market_transport as transport

    decision = _successful_roster(options["roster_root"])
    _calendar(options["tf_db_path"], include_current_row=True)
    options["d3_signoff_path"].write_text("{}", encoding="utf-8")
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    monkeypatch.setattr(task, "evaluate_d3_signoff", lambda _: D3GateEvaluation(True, True, True, 30, ()))
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(
        alpaca_api_key_id="test-key", alpaca_api_secret_key=SecretStr("test-secret"),
    ))

    def run(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["entry_session_date"] == date(2026, 12, 3)
        assert kwargs["d2_decision_path"] == decision
        assert kwargs["expected_d2_decision_sha256"] == bytes_sha256(decision.read_bytes())
        assert isinstance(kwargs["reference_client"], transport.AlpacaOptionReferenceClient)
        assert [row["event_id"] for row in kwargs["calendar_rows"]] == ["valid"]
        return {
            "capture_targets": [{"ticker": "ABC-A"}],
            "market_quote_qualification": [{"market_quotes_qualified": False}],
            "rejected_calendar_rows": [],
            "coverage_sha256": "test-report-sha",
            "feed_results": [{
                "ticker": "ABC-A", "feed": "sip", "sweep_id": "anchor",
                "status": "captured", "exchange_quotes_in_anchor_minute": 2,
            }],
        }

    monkeypatch.setattr(transport, "run_live_closing_window", run)
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2
    assert status["status"] == "CAPTURED_WITH_COVERAGE_GAPS"
    assert status["missing_anchor_feeds"] == [{"ticker": "ABC-A", "feed": "opra"}]
    assert status["capture_coverage_sha256"] == "test-report-sha"


def test_default_scheduler_publishes_derived_coverage_without_d3_file(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any],
) -> None:
    from types import SimpleNamespace

    from pydantic import SecretStr

    from market_predictor import config
    from market_predictor.catalyst_model_lab import prospective_market_transport as transport

    _successful_roster(options["roster_root"])
    db = options["tf_db_path"]
    _archive_page(db, "2026-12-02", [
        {"ticker": "ABC.A", "company": "Issuer ABC", "earningsDate": "2026-12-02T16:00:00"},
    ])
    _archive_page(db, "2026-12-03", [], total_pages=0)
    options.pop("capture_mode")
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(
        alpaca_api_key_id="test-key", alpaca_api_secret_key=SecretStr("test-secret"),
    ))
    expected_output = options["lease_path"].parent / "derived_preclose_capture"

    def run(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["capture_mode"] == "derived"
        assert kwargs["d3_signoff"] is None
        assert kwargs["output_dir"] == expected_output
        assert [row["ticker"] for row in kwargs["calendar_rows"]] == ["ABC.A"]
        report: dict[str, Any] = {
            "capture_mode": "derived",
            "capture_targets": [{"ticker": "ABC-A"}],
            "market_quote_qualification": [{"market_quotes_qualified": True, "implied_move": 0.035}],
            "rejected_calendar_rows": [],
            "feed_results": [{
                "ticker": "ABC-A", "feed": feed, "sweep_id": "anchor",
                "status": "captured", "exchange_quotes_in_anchor_minute": 2,
            } for feed in ("opra", "sip")],
        }
        report["coverage_sha256"] = json_sha256(report)
        path = expected_output / "2026-12-03" / "coverage.json"
        path.parent.mkdir(parents=True)
        write_artifact(path, report)
        return report

    monkeypatch.setattr(transport, "run_live_closing_window", run)
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 0
    assert status["status"] == "CAPTURED_DERIVED_FEATURES"
    assert status["capture_mode"] == "derived_only"
    assert status["raw_retention_enabled"] is False
    assert status["w6_completion_evidence"] is False
    assert status["market_quote_qualified_share_lines"] == 1
    assert not options["d3_signoff_path"].exists()
    assert not options["output_dir"].exists()
    assert {path.name for path in (expected_output / "2026-12-03").iterdir()} == {"coverage.json"}
    code, raw = task.run_scheduled_preclose_capture(**options, capture_mode="raw_w6")
    assert code == 2
    assert raw["status"] == "BLOCKED_CAPTURE_INPUTS"
    assert "d3_authorization" in raw["blockers"]
    assert not (options["output_dir"] / "2026-12-03").exists()


@pytest.mark.parametrize("with_partial_current_rows", [False, True])
def test_unproven_calendar_never_reports_zero_candidates(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], with_partial_current_rows: bool,
) -> None:
    _successful_roster(options["roster_root"])
    _calendar(options["tf_db_path"], include_current_row=False)
    with closing(sqlite3.connect(options["tf_db_path"])) as connection:
        connection.execute("DELETE FROM EarningsCalendarEvents")
        if with_partial_current_rows:
            # Rows on both dates can represent a truncated page or partial refresh.
            recent = "2026-12-02T18:00:00Z"
            connection.executemany("INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
                ("partial1", "OUTSIDE", "2026-12-02", "AfterMarketClose", None, recent, recent, recent),
                ("partial2", "OUTSIDE", "2026-12-03", "BeforeMarketOpen", None, recent, recent, recent),
            ])
        connection.commit()
    options["d3_signoff_path"].write_text("{}", encoding="utf-8")
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 20, 50, tzinfo=UTC))
    monkeypatch.setattr(task, "evaluate_d3_signoff", lambda _: D3GateEvaluation(True, True, True, 30, ()))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2
    assert status["status"] == "NO_VERIFIED_CANDIDATES"
    assert status["candidate_count"] is None
    assert status["calendar_completeness_verified"] is False
    assert status["report_dates_without_current_relay_evidence"] == (
        [] if with_partial_current_rows else ["2026-12-02", "2026-12-03"]
    )


def test_postclose_audit_recovers_published_transport_without_repolling(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any],
) -> None:
    output = options["output_dir"]
    entry = "2026-12-03"
    session_file = output / "scheduler" / "sessions" / f"{entry}.json"
    session_file.parent.mkdir(parents=True)
    coverage_file = output / entry / "coverage.json"
    coverage_file.parent.mkdir()
    receipt = {
        "status": "RUNNING",
        "entry_session_date": entry,
        "capture_coverage_path": str(coverage_file),
        "calendar_candidates_sha256": "calendar-proof",
        "d2_evidence": {"d2_decision_file_sha256": "roster-proof"},
        "calendar_coverage_gaps": [],
        "calendar_completeness_verified": False,
        "report_dates_without_current_relay_evidence": [],
    }
    write_artifact(session_file, receipt)
    coverage = {
        "entry_session_date": entry,
        "calendar_rows_sha256": "calendar-proof",
        "d2_decision_sha256": "roster-proof",
        "capture_targets": [{"ticker": "ABC"}],
        "market_quote_qualification": [{"market_quotes_qualified": False}],
        "rejected_calendar_rows": [],
        "feed_results": [{
            "ticker": "ABC", "feed": "sip", "sweep_id": "anchor",
            "status": "captured", "exchange_quotes_in_anchor_minute": 1,
        }],
    }
    digest = json_sha256(coverage)
    write_artifact(coverage_file, {**coverage, "coverage_sha256": digest})
    monkeypatch.setattr(task, "_utc_now", lambda: datetime(2026, 12, 2, 21, 10, tzinfo=UTC))
    code, status = task.run_scheduled_preclose_capture(**options)
    assert code == 2
    assert status["status"] == "CAPTURED_WITH_COVERAGE_GAPS"
    assert status["capture_coverage_sha256"] == digest
    assert status["missing_anchor_feeds"] == [{"ticker": "ABC", "feed": "opra"}]


@pytest.mark.parametrize(
    ("clock", "status", "entry", "early_close"),
    [
        ("2026-11-26T20:50:00Z", "SKIPPED_NON_SESSION", None, None),
        ("2026-11-28T20:50:00Z", "SKIPPED_NON_SESSION", None, None),
        ("2026-11-27T16:50:00Z", "SKIPPED_BEFORE_CAPTURE", None, None),
        ("2026-11-27T17:50:00Z", "BLOCKED_CAPTURE_INPUTS", "2026-11-30", True),
        ("2026-11-27T18:10:00Z", "MISSED_CAPTURE_START", "2026-11-30", True),
        ("2026-03-16T19:50:00Z", "BLOCKED_CAPTURE_INPUTS", "2026-03-17", False),
        ("2026-12-02T20:50:00Z", "BLOCKED_CAPTURE_INPUTS", "2026-12-03", False),
    ],
)
def test_xnys_trigger_slots(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    clock: str,
    status: str,
    entry: str | None,
    early_close: bool | None,
) -> None:
    monkeypatch.setattr(task, "_utc_now", lambda: datetime.fromisoformat(clock))
    _, result = task.run_scheduled_preclose_capture(**options)
    assert result["status"] == status
    assert result.get("entry_session_date") == entry
    assert result.get("prior_session_is_early_close") is early_close
