"""Regression tests for the XNYS roster scheduler and attempt handoff."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from market_predictor.catalyst_model_lab import preclose_roster, preclose_roster_task


@pytest.mark.parametrize(
    ("local_time", "entry_date"),
    [
        ("2026-03-16T20:00:00", date(2026, 3, 17)),  # US DST starts first
        ("2026-10-26T20:30:00", date(2026, 10, 27)),  # Europe's DST ends first
        ("2026-11-25T21:00:00", date(2026, 11, 27)),  # Skip Thanksgiving
        ("2026-11-27T18:00:00", date(2026, 11, 30)),  # 13:00 New York close
        ("2026-12-02T20:53:00", date(2026, 12, 3)),  # Flagless operator catch-up
        ("2026-12-02T21:30:00", date(2026, 12, 3)),  # Second standard pulse
    ],
)
def test_xnys_pulses(local_time: str, entry_date: date) -> None:
    now = datetime.fromisoformat(local_time).replace(tzinfo=ZoneInfo("Europe/Berlin")).astimezone(UTC)
    window = preclose_roster_task._session_for_clock(now)
    assert window is not None
    assert window.entry_session_date == entry_date
    assert preclose_roster_task._inside_window(now, window, manual=False)


@pytest.mark.parametrize(
    "local_time",
    [
        "2026-11-26T21:00:00",  # Thanksgiving
        "2026-11-28T21:00:00",  # Saturday
        "2026-11-27T21:00:00",  # Normal pulse after an early close
        "2026-12-02T20:30:00",  # Inactive summer pulse in December
        "2026-12-02T21:20:00",  # Between pulses
        "2026-12-02T21:40:00",  # At the freeze, do not start fresh work
    ],
)
def test_inactive_pulses_never_acquire(
    local_time: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    now = datetime.fromisoformat(local_time).replace(tzinfo=ZoneInfo("Europe/Berlin")).astimezone(UTC)
    monkeypatch.setattr(preclose_roster_task, "_utc_now", lambda: now)
    code, status = preclose_roster_task.run_scheduled_preclose_roster(
        mp_root=tmp_path, tf_root=tmp_path, output_dir=tmp_path, maximum_pages=1,
    )
    assert code == 0
    assert status["status"] == "SKIPPED_OUTSIDE_WINDOW"
    assert status["eligible_for_live_capture"] is False
    assert not (tmp_path / "scheduler").exists()


def test_only_current_invocation_can_report_eligible(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    now = datetime(2026, 12, 2, 20, tzinfo=UTC)
    monkeypatch.setattr(preclose_roster_task, "_utc_now", lambda: now)
    session_status = tmp_path / "scheduler" / "sessions" / "2026-12-03.json"
    options = dict(mp_root=tmp_path, tf_root=tmp_path, output_dir=tmp_path, maximum_pages=1)

    def succeeds(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["entry_session_date"] == date(2026, 12, 3)
        assert kwargs["output_dir"] == tmp_path
        return {"status": "ELIGIBLE", "eligible_for_live_capture": True}

    monkeypatch.setattr(preclose_roster, "check_preclose_roster", succeeds)
    assert preclose_roster_task.run_scheduled_preclose_roster(**options)[0] == 0
    earlier = json.loads(session_status.read_text(encoding="utf-8"))
    assert earlier["eligible_for_live_capture"] is True

    now = now.replace(minute=20)
    assert preclose_roster_task.run_scheduled_preclose_roster(**options)[0] == 0
    assert json.loads(session_status.read_text(encoding="utf-8")) == earlier

    now = now.replace(minute=30)

    def interrupted(**kwargs: Any) -> dict[str, Any]:
        running = json.loads(session_status.read_text(encoding="utf-8"))
        assert running["status"] == "RUNNING"
        assert running["eligible_for_live_capture"] is False
        assert running["invocation_id"] != earlier["invocation_id"]
        raise KeyboardInterrupt

    monkeypatch.setattr(preclose_roster, "check_preclose_roster", interrupted)
    with pytest.raises(KeyboardInterrupt):
        preclose_roster_task.run_scheduled_preclose_roster(**options)
    assert json.loads(session_status.read_text(encoding="utf-8"))["eligible_for_live_capture"] is False

    def blocked(**kwargs: Any) -> dict[str, Any]:
        return {"status": "BLOCKED_ACQUISITION", "eligible_for_live_capture": False}

    monkeypatch.setattr(preclose_roster, "check_preclose_roster", blocked)
    assert preclose_roster_task.run_scheduled_preclose_roster(**options)[0] == 2
    assert json.loads(session_status.read_text(encoding="utf-8"))["status"] == "BLOCKED_ACQUISITION"

    def failed(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Acquisition process failed")

    monkeypatch.setattr(preclose_roster, "check_preclose_roster", failed)
    assert preclose_roster_task.run_scheduled_preclose_roster(**options)[0] == 3
    assert json.loads(session_status.read_text(encoding="utf-8"))["status"] == "ERROR_ROSTER_RUN"
