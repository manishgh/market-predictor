"""Run a roster-only attempt in the pre-close XNYS scheduler windows."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import (
    MARKET_TIMEZONE,
    OvernightEventWindow,
    get_xnys_calendar,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.d2_roster_adapter import D2_FREEZE_BEFORE_CLOSE
from market_predictor.locking import LockTimeout, file_lock


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _session_for_clock(now: datetime) -> OvernightEventWindow | None:
    calendar = get_xnys_calendar()
    ny_day = pd.Timestamp(now.astimezone(ZoneInfo(MARKET_TIMEZONE)).date())
    if not calendar.is_session(ny_day):
        return None
    return resolve_overnight_window(pd.Timestamp(calendar.next_session(ny_day)).date())


def _inside_window(now: datetime, window: OvernightEventWindow, *, manual: bool) -> bool:
    close = window.prior_session_close_utc
    freeze = close - D2_FREEZE_BEFORE_CLOSE
    if not window.prior_session_open_utc <= now < freeze:
        return False
    # The first window includes a short lead for an operator's flagless Task
    # Scheduler Start. The scheduled pulses occur at close minus 60 and 30.
    return (
        manual
        or close - timedelta(minutes=75) <= now < close - timedelta(minutes=45)
        or close - timedelta(minutes=30) <= now
    )


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_scheduled_preclose_roster(
    *, mp_root: Path, tf_root: Path, output_dir: Path, maximum_pages: int, manual: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Return a scheduler exit code and status without reusing earlier D2 evidence."""
    root = output_dir.resolve() / "scheduler"
    now = _utc_now()
    status: dict[str, Any] = {
        "scope": "d2_roster_only",
        "invocation_id": uuid4().hex,
        "scheduler_started_at_utc": now.isoformat(),
        "eligible_for_live_capture": False,
    }
    try:
        window = _session_for_clock(now)
        if window is None or not _inside_window(now, window, manual=manual):
            status.update(status="BLOCKED_OUTSIDE_WINDOW" if manual else "SKIPPED_OUTSIDE_WINDOW")
            return (2 if manual else 0), status

        entry_date = window.entry_session_date.isoformat()
        status_path = root / "sessions" / f"{entry_date}.json"
        status.update(
            entry_session_date=entry_date,
            prior_session_date=window.prior_session_date.isoformat(),
            prior_close_utc=window.prior_session_close_utc.isoformat(),
            freeze_cutoff_utc=(window.prior_session_close_utc - D2_FREEZE_BEFORE_CLOSE).isoformat(),
            scheduler_status_path=str(status_path),
        )
        with file_lock(status_path, timeout=0):
            if not _inside_window(_utc_now(), window, manual=manual):
                status.update(status="BLOCKED_OUTSIDE_WINDOW")
                return 2, status
            # This also invalidates a successful prior invocation if we are
            # terminated before check_preclose_roster can return.
            status.update(status="RUNNING")
            _write_status(status_path, status)
            try:
                _write_status(root / "latest.json", {"scheduler_status_path": str(status_path)})

                from market_predictor.catalyst_model_lab.preclose_roster import check_preclose_roster

                status.update(check_preclose_roster(
                    entry_session_date=window.entry_session_date,
                    mp_root=mp_root,
                    tf_root=tf_root,
                    output_dir=output_dir,
                    maximum_pages=maximum_pages,
                ))
                code = 0 if status["eligible_for_live_capture"] is True else 2
            except Exception as error:
                status.update(status="ERROR_ROSTER_RUN", reason=str(error), eligible_for_live_capture=False)
                code = 3
            status["scheduler_finished_at_utc"] = _utc_now().isoformat()
            _write_status(status_path, status)
            return code, status
    except LockTimeout as error:
        status.update(status="BLOCKED_ALREADY_RUNNING", reason=str(error), eligible_for_live_capture=False)
        return 2, status
    except Exception as error:
        status.update(status="ERROR_SCHEDULER", reason=str(error), eligible_for_live_capture=False)
        return 3, status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trading-flow-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--maximum-pages", type=int, choices=range(1, 21), default=12)
    parser.add_argument("--manual", action="store_true")
    args = parser.parse_args()
    code, status = run_scheduled_preclose_roster(
        mp_root=args.data_root,
        tf_root=args.trading_flow_root,
        output_dir=args.output_dir,
        maximum_pages=args.maximum_pages,
        manual=args.manual,
    )
    print(json.dumps(status, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
