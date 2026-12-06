"""Gate and journal the recurring S&P 500 closing market-data capture."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from market_predictor.catalyst_model_lab.calendar_clock import OvernightEventWindow, parse_utc_timestamp
from market_predictor.catalyst_model_lab.d2_roster_adapter import D2_FREEZE_BEFORE_CLOSE
from market_predictor.catalyst_model_lab.d2_session_decision import read_session_decision
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.preclose_calendar_archive import read_verified_calendar_pages
from market_predictor.catalyst_model_lab.preclose_capture_calendar import (
    read_calendar_candidates,
    reconcile_calendar_candidates,
)
from market_predictor.catalyst_model_lab.preclose_roster_task import _session_for_clock, _write_status
from market_predictor.catalyst_model_lab.prospective_collector import evaluate_d3_signoff
from market_predictor.locking import LockTimeout, file_lock

CaptureMode = Literal["derived_only", "raw_w6"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _read_object(raw: bytes) -> dict[str, Any]:
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("Evidence must contain one JSON object.")
    return document


def _bind_d2(
    roster_root: Path, window: OvernightEventWindow, freeze: datetime, status: dict[str, Any],
) -> tuple[Path, str, dict[str, Any]]:
    entry, prior = window.entry_session_date.isoformat(), window.prior_session_date.isoformat()
    scheduler_path = roster_root / "scheduler" / "sessions" / f"{entry}.json"
    evidence: dict[str, Any] = {"scheduler_status_path": str(scheduler_path)}
    status["d2_evidence"] = evidence
    scheduler_bytes = scheduler_path.read_bytes()
    scheduler = _read_object(scheduler_bytes)
    evidence.update(
        scheduler_status_sha256=bytes_sha256(scheduler_bytes),
        scheduler_invocation_id=scheduler.get("invocation_id"),
        roster_status=scheduler.get("status"),
        roster_reason=scheduler.get("reason"),
    )
    if (
        scheduler.get("scope") != "d2_roster_only"
        or scheduler.get("entry_session_date") != entry
        or scheduler.get("prior_session_date") != prior
        or scheduler.get("eligible_for_live_capture") is not True
        or parse_utc_timestamp(scheduler.get("freeze_cutoff_utc")) != freeze
    ):
        raise ValueError("The dated roster scheduler record does not confirm an eligible D2 decision.")
    started = parse_utc_timestamp(scheduler.get("started_at_utc"))
    observed = parse_utc_timestamp(scheduler.get("observed_at_utc"))
    acquired = parse_utc_timestamp(scheduler.get("acquisition_finished_at_utc"))
    published = parse_utc_timestamp(scheduler.get("decision_publication_finished_at_utc"))
    if (
        started is None or observed is None or acquired is None or published is None
        or not window.prior_session_open_utc <= started <= observed <= acquired <= published <= freeze
    ):
        raise ValueError("The dated roster record does not prove acquisition and publication before the freeze.")
    attempt_status = Path(scheduler["status_path"]).resolve(strict=True)
    parent = (roster_root / "attempts" / entry).resolve()
    if attempt_status.name != "status.json" or attempt_status.parent.parent != parent:
        raise ValueError("The dated scheduler record references a different roster attempt directory.")
    attempt_bytes = attempt_status.read_bytes()
    if any(scheduler.get(key) != value for key, value in _read_object(attempt_bytes).items()):
        raise ValueError("The roster attempt receipt differs from the dated scheduler record.")
    decision_path = Path(scheduler["decision_path"]).resolve(strict=True)
    if decision_path != attempt_status.parent / "decision" / f"{entry}.json":
        raise ValueError("The roster decision is outside the dated roster attempt.")
    decision_bytes = decision_path.read_bytes()
    decision_sha256 = bytes_sha256(decision_bytes)
    manifest = read_session_decision(decision_path, decision_bytes, window.entry_session_date)
    if (
        manifest.get("eligible_for_live_capture") is not True
        or manifest.get("manifest_status") != scheduler.get("status")
        or manifest.get("prior_session_date") != prior
        or parse_utc_timestamp(manifest.get("freeze_cutoff_utc")) != freeze
        or _read_object(decision_bytes).get("delta_sha256") != scheduler.get("delta_sha256")
    ):
        raise ValueError("The verified D2 decision conflicts with the dated roster success.")
    evidence.update(
        attempt_status_path=str(attempt_status),
        attempt_status_sha256=bytes_sha256(attempt_bytes),
        d2_decision_path=str(decision_path),
        d2_decision_file_sha256=decision_sha256,
        delta_sha256=scheduler["delta_sha256"],
        manifest_sha256=manifest["manifest_sha256"],
        constituent_issuer_count=manifest["constituent_issuer_count"],
    )
    return decision_path, decision_sha256, manifest


def _run_attempt(
    *,
    window: OvernightEventWindow,
    freeze: datetime,
    roster_root: Path,
    tf_db_path: Path,
    d3_signoff_path: Path,
    output_dir: Path,
    lease_path: Path,
    max_requests_per_minute: int,
    status: dict[str, Any],
    scheduler_path: Path,
    capture_mode: CaptureMode,
) -> int:
    blockers: dict[str, Any] = {}
    status["blockers"] = blockers
    d3_doc = None
    if capture_mode == "raw_w6":
        status["d3_signoff_path"] = str(d3_signoff_path)
        try:
            d3_bytes = d3_signoff_path.read_bytes()
            status["d3_signoff_file_sha256"] = bytes_sha256(d3_bytes)
            d3_doc = _read_object(d3_bytes)
        except (OSError, ValueError) as error:
            blockers["d3_signoff_file"] = str(error)
        d3 = evaluate_d3_signoff(d3_doc)
        status["d3_gate"] = d3.to_dict()
        status["raw_retention_enabled"] = d3.live_capture_authorized
        if not d3.live_capture_authorized:
            blockers["d3_authorization"] = list(d3.blockers)

    try:
        decision_path, decision_sha256, manifest = _bind_d2(roster_root, window, freeze, status)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        blockers["d2_roster"] = str(error)
        status.update(status="BLOCKED_CAPTURE_INPUTS", candidate_count=None)
        return 2

    status["calendar_db_path"] = str(tf_db_path)
    observed = _utc_now()
    archive_root = tf_db_path.parent / "raw" / "finviz"
    archive, archive_evidence = read_verified_calendar_pages(archive_root, window, freeze, observed)
    status["finviz_calendar_archive"] = archive_evidence
    try:
        relay_rows, relay_gaps, relay_count, current_rows = read_calendar_candidates(
            tf_db_path, window, freeze, manifest, observed,
        )
    except (OSError, sqlite3.Error) as error:
        status["calendar_relay_error"] = str(error)
        relay_rows, relay_gaps, relay_count, current_rows = [], [], None, {}
    calendar_rows, excluded = reconcile_calendar_candidates(archive, relay_rows, relay_gaps, window, manifest)
    missing_days = {
        window.prior_session_date.isoformat(), window.entry_session_date.isoformat(),
    } - current_rows.keys()
    complete_dates = all(
        evidence["status"] == "VERIFIED_COMPLETE_FINVIZ_DATE" for evidence in archive_evidence["dates"].values()
    )
    complete = complete_dates and not archive_evidence["unverified_manifest_paths"] and not excluded
    status.update(
        calendar_read_started_at_utc=observed.isoformat(),
        calendar_read_finished_at_utc=_utc_now().isoformat(),
        relay_rows_in_report_date_range=relay_count,
        relay_rows_received_on_capture_date_before_freeze_by_report_date=current_rows,
        report_dates_without_current_relay_evidence=sorted(missing_days),
        calendar_completeness_verified=complete,
        calendar_completeness_reason=(
            "All report dates have a complete, verified Finviz page and no unresolved current relay candidates."
            if complete else "At least one dated Finviz response or known calendar candidate remains unverified."
        ),
        calendar_candidates=calendar_rows,
        calendar_candidates_sha256=json_sha256(calendar_rows),
        candidate_count=len(calendar_rows) if calendar_rows or complete else None,
        calendar_coverage_gaps=excluded,
    )
    if blockers:
        status["status"] = "BLOCKED_CAPTURE_INPUTS"
        return 2
    if not calendar_rows:
        status["status"] = "NO_SCHEDULED_CANDIDATES" if complete else "NO_VERIFIED_CANDIDATES"
        return 0 if complete else 2

    from market_predictor.catalyst_model_lab.prospective_market_transport import (
        AlpacaMarketDataClient,
        AlpacaOptionReferenceClient,
        run_live_closing_window,
    )
    from market_predictor.config import get_settings

    settings = get_settings()
    if not settings.alpaca_api_key_id or not (
        settings.alpaca_api_secret_key and settings.alpaca_api_secret_key.get_secret_value()
    ):
        blockers["alpaca_credentials"] = "Set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY for the task user."
        status["status"] = "BLOCKED_CAPTURE_INPUTS"
        return 2
    status["capture_coverage_path"] = str(output_dir / window.entry_session_date.isoformat() / "coverage.json")
    if _utc_now() >= window.option_window_start_utc:
        status.update(status="MISSED_CAPTURE_START", reason="Input checks finished after the first sweep window began.")
        return 2
    _write_status(scheduler_path, status)
    key_id = settings.alpaca_api_key_id
    secret_key = settings.alpaca_api_secret_key.get_secret_value()
    result = run_live_closing_window(
        entry_session_date=window.entry_session_date,
        d2_decision_path=decision_path,
        expected_d2_decision_sha256=decision_sha256,
        calendar_rows=calendar_rows,
        d3_signoff=d3_doc,
        output_dir=output_dir,
        lease_path=lease_path,
        client=AlpacaMarketDataClient(key_id, secret_key),
        reference_client=AlpacaOptionReferenceClient(key_id, secret_key),
        max_requests_per_minute=max_requests_per_minute,
        capture_mode="derived" if capture_mode == "derived_only" else "raw",
    )
    return _record_transport_summary(status, result)


def _record_transport_summary(status: dict[str, Any], coverage: dict[str, Any]) -> int:
    targets = coverage["capture_targets"]
    expected = {(target["ticker"], feed) for target in targets for feed in ("opra", "sip")}
    anchored = {
        (leg["ticker"], leg["feed"])
        for leg in coverage["feed_results"]
        if leg["sweep_id"] == "anchor"
        and leg["status"] == "captured"
        and leg["exchange_quotes_in_anchor_minute"] > 0
    }
    missing_anchors = [{"ticker": ticker, "feed": feed} for ticker, feed in sorted(expected - anchored)]
    qualified = [row for row in coverage["market_quote_qualification"] if row["market_quotes_qualified"] is True]
    target_count = len(expected) // 2
    derived = status.get("capture_mode") == "derived_only"
    coverage_gaps = (
        missing_anchors or not targets or coverage["rejected_calendar_rows"]
        or status["calendar_coverage_gaps"] or not status["calendar_completeness_verified"]
        or (derived and len(qualified) != target_count)
    )
    successful_status = "CAPTURED_DERIVED_FEATURES" if derived else "CAPTURED_TRANSPORT"
    status.update(
        status="CAPTURED_WITH_COVERAGE_GAPS" if coverage_gaps else successful_status,
        capture_coverage_sha256=coverage["coverage_sha256"],
        capture_target_share_lines=target_count,
        market_quote_qualified_share_lines=len(qualified),
        market_quote_unqualified_share_lines=target_count - len(qualified),
        missing_anchor_feeds=missing_anchors,
        rejected_calendar_rows=coverage["rejected_calendar_rows"],
    )
    return 2 if coverage_gaps else 0


def _recover_published_capture(status: dict[str, Any], coverage_path: Path) -> int | None:
    if not coverage_path.is_file():
        return None
    coverage = _read_object(coverage_path.read_bytes())
    digest = coverage.pop("coverage_sha256", None)
    if (
        digest != json_sha256(coverage)
        or coverage.get("entry_session_date") != status.get("entry_session_date")
        or coverage.get("calendar_rows_sha256") != status.get("calendar_candidates_sha256")
        or coverage.get("d2_decision_sha256") != status.get("d2_evidence", {}).get("d2_decision_file_sha256")
        or (status.get("capture_mode") == "derived_only" and coverage.get("capture_mode") != "derived")
    ):
        raise ValueError("The published transport report does not match the interrupted recorder invocation.")
    coverage["coverage_sha256"] = digest
    return _record_transport_summary(status, coverage)


def run_scheduled_preclose_capture(
    *,
    roster_root: Path,
    tf_db_path: Path,
    d3_signoff_path: Path,
    output_dir: Path,
    lease_path: Path,
    max_requests_per_minute: int,
    capture_mode: CaptureMode = "derived_only",
) -> tuple[int, dict[str, Any]]:
    if capture_mode not in ("derived_only", "raw_w6"):
        raise ValueError("Invalid pre-close capture mode.")
    now = _utc_now()
    status: dict[str, Any] = {
        "scope": "sp500_earnings_preclose_capture",
        "invocation_id": uuid4().hex,
        "scheduler_started_at_utc": now.isoformat(),
        "broker_enabled": False,
        "capture_mode": capture_mode,
        "raw_retention_enabled": False,
        "w6_completion_evidence": False,
        "calendar_completeness_verified": False,
        "calendar_completeness_reason": (
            "The relay exposes row-level receipts without a completed provider window or page-set receipt "
            "that proves the full session calendar."
        ),
    }
    window = _session_for_clock(now)
    if window is None:
        return 0, {**status, "status": "SKIPPED_NON_SESSION"}
    close = window.prior_session_close_utc
    # Allow a delayed Task Scheduler start until the first sweep should begin.
    # No delayed invocation is allowed to substitute a later quote for that sweep.
    if now < close - timedelta(minutes=10):
        return 0, {**status, "status": "SKIPPED_BEFORE_CAPTURE"}

    entry = window.entry_session_date.isoformat()
    freeze = close - D2_FREEZE_BEFORE_CLOSE
    output_dir = output_dir.resolve()
    roster_root = roster_root.resolve()
    if capture_mode == "derived_only":
        derived_dir = (lease_path.resolve().parent / "derived_preclose_capture").resolve()
        if derived_dir.is_relative_to(output_dir) or output_dir.is_relative_to(derived_dir):
            raise ValueError("Derived capture and raw W6 output must use separate directories.")
        output_dir = derived_dir
    if output_dir == roster_root:
        raise ValueError("Capture output and roster output must use distinct directories.")
    root = output_dir / "scheduler"
    path = root / "sessions" / f"{entry}.json"
    status.update(window.to_dict(), freeze_cutoff_utc=freeze.isoformat(), scheduler_status_path=str(path))
    try:
        with file_lock(path, timeout=0):
            previous = _read_object(path.read_bytes()) if path.is_file() else None
            if previous is not None and previous.get("status") != "RUNNING":
                return int(previous["scheduler_exit_code"]), previous
            now = _utc_now()
            status = previous or {**status, "status": "RUNNING", "candidate_count": None}
            _write_status(path, status)
            _write_status(root / "latest.json", {"scheduler_status_path": str(path)})
            try:
                if now >= window.option_window_start_utc:
                    recovered = (
                        _recover_published_capture(status, output_dir / entry / "coverage.json")
                        if previous and status.get("capture_coverage_path")
                        else None
                    )
                    if recovered is None:
                        status.update(
                            status="MISSED_CAPTURE_START",
                            reason="There is no finished capture record and the first sweep window has started.",
                        )
                        code = 2
                    else:
                        code = recovered
                else:
                    code = _run_attempt(
                        window=window,
                        freeze=freeze,
                        roster_root=roster_root,
                        tf_db_path=tf_db_path,
                        d3_signoff_path=d3_signoff_path,
                        output_dir=output_dir,
                        lease_path=lease_path,
                        max_requests_per_minute=max_requests_per_minute,
                        status=status,
                        scheduler_path=path,
                        capture_mode=capture_mode,
                    )
            except Exception as error:
                # Do not expose exceptions from provider clients, which may contain secrets.
                status.update(status="ERROR_CAPTURE", error_type=type(error).__name__)
                code = 3
            status["scheduler_finished_at_utc"] = _utc_now().isoformat()
            status["scheduler_exit_code"] = code
            _write_status(path, status)
            return code, status
    except LockTimeout:
        return 2, {**status, "status": "BLOCKED_ALREADY_RUNNING"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster-root", required=True, type=Path)
    parser.add_argument("--tradingflow-db", required=True, type=Path)
    parser.add_argument("--d3-signoff", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--lease-path", required=True, type=Path)
    parser.add_argument("--max-requests-per-minute", required=True, type=int)
    parser.add_argument("--capture-mode", choices=("derived_only", "raw_w6"), default="derived_only")
    args = parser.parse_args()
    code, status = run_scheduled_preclose_capture(
        roster_root=args.roster_root,
        tf_db_path=args.tradingflow_db,
        d3_signoff_path=args.d3_signoff,
        output_dir=args.output_dir,
        lease_path=args.lease_path,
        max_requests_per_minute=args.max_requests_per_minute,
        capture_mode=args.capture_mode,
    )
    print(json.dumps(status, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
