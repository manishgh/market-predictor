"""Acquire one fresh public S&P 500 observation and check its D2 binding."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from market_predictor.catalyst_model_lab.calendar_clock import (
    MARKET_TIMEZONE,
    parse_utc_timestamp,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.d2_roster_adapter import (
    D2_FREEZE_BEFORE_CLOSE,
    DEFAULT_AUG15_EVENTS_REL,
    DEFAULT_AUG15_MEMBERSHIP_REL,
    build_proposed_sp500_session_delta,
)
from market_predictor.catalyst_model_lab.d2_session_decision import write_artifact
from market_predictor.core.errors import MarketPredictorError
from market_predictor.research_lane.live_cohort import _collect_research_lane_observed_sp500_membership
from market_predictor.universe.sp500.observed_membership_authority import ObservedMembershipConfig


class _FreezePassed(ValueError):
    """The live attempt reached a checkpoint after the session freeze."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def check_preclose_roster(
    *,
    entry_session_date: date,
    mp_root: Path,
    tf_root: Path,
    output_dir: Path,
    maximum_pages: int,
) -> dict[str, Any]:
    """Run an isolated attempt; only a verified, timely decision exposes its evidence."""
    attempt = output_dir.resolve() / "attempts" / entry_session_date.isoformat() / uuid4().hex
    # Windows can report access denied when another writer just created a
    # shared parent. makedirs verifies that such a path is a directory.
    os.makedirs(attempt.parent, exist_ok=True)
    attempt.mkdir()
    status_path = attempt / "status.json"
    acquisition_root = attempt / "acquisition"
    observed_root = attempt / "observed"
    decision_dir = attempt / "decision"
    decision_path = decision_dir / f"{entry_session_date.isoformat()}.json"
    status: dict[str, Any] = {
        "scope": "d2_roster_only",
        "entry_session_date": entry_session_date.isoformat(),
        "status_path": str(status_path),
        "eligible_for_live_capture": False,
    }

    failure_status = "BLOCKED_INVALID_SESSION"
    eligible_pointer_published = False
    try:
        window = resolve_overnight_window(entry_session_date)
        freeze = window.prior_session_close_utc - D2_FREEZE_BEFORE_CLOSE
        started = _utc_now()
        status.update(
            prior_session_date=window.prior_session_date.isoformat(),
            freeze_cutoff_utc=freeze.isoformat(),
            started_at_utc=started.isoformat(),
        )
        if started > freeze:
            raise _FreezePassed("The attempt started after the prior XNYS session's roster freeze.")
        if started.astimezone(ZoneInfo(MARKET_TIMEZONE)).date() < window.prior_session_date:
            failure_status = "BLOCKED_BEFORE_PRIOR_SESSION"
            raise ValueError("A fresh observation must cover the prior XNYS session. Run on that session date.")

        failure_status = "BLOCKED_ACQUISITION"
        observation_name = started.strftime("sp500_observed_%Y%m%dT%H%M%SZ")
        try:
            receipt = _collect_research_lane_observed_sp500_membership(
                base_membership_directory=mp_root / DEFAULT_AUG15_MEMBERSHIP_REL,
                closed_event_directory=mp_root / DEFAULT_AUG15_EVENTS_REL,
                output_directory=acquisition_root / observation_name,
                config=ObservedMembershipConfig(maximum_pages=maximum_pages),
                user_agent=os.environ.get("SEC_USER_AGENT") or dotenv_values(mp_root / ".env").get("SEC_USER_AGENT"),
            )
        finally:
            acquisition_finished = _utc_now()
            status["acquisition_finished_at_utc"] = acquisition_finished.isoformat()

        observed_at = parse_utc_timestamp(receipt["observed_at_utc"])
        status["observed_at_utc"] = receipt["observed_at_utc"]
        status["effective_horizon_date"] = receipt["effective_horizon_date"]
        if receipt["status"] != "complete" or observed_at is None or observed_at < started:
            raise ValueError("Acquisition did not return a complete, fresh observation for this attempt.")
        if max(acquisition_finished, observed_at) > freeze:
            raise _FreezePassed("Acquisition finished or received evidence after the roster freeze.")
        if observed_at > acquisition_finished:
            raise ValueError("The source receipt clock is later than the acquisition finish clock.")

        decision_checked = acquisition_finished

        def verify_clock_before_publish() -> None:
            nonlocal decision_checked
            checked_at = _utc_now()
            status["decision_checked_at_utc"] = checked_at.isoformat()
            if checked_at > freeze:
                raise _FreezePassed("D2 verification finished after the roster freeze.")
            if checked_at < decision_checked:
                raise ValueError("The decision clock moved backwards during this attempt.")
            decision_checked = checked_at

        def prepare_eligible_observation() -> None:
            verify_clock_before_publish()
            acquisition_root.rename(observed_root)
            verify_clock_before_publish()

        failure_status = "BLOCKED_D2"
        built = build_proposed_sp500_session_delta(
            entry_session_date=entry_session_date,
            mp_root=mp_root,
            tf_root=tf_root,
            observed_root=acquisition_root,
            delta_output_dir=decision_dir,
            before_eligible_publish=prepare_eligible_observation,
        )
        # The D2 publisher verified this generation with the authoritative
        # reader before running the pre-publication clock check.
        manifest = built.manifest
        eligible_pointer_published = manifest.eligible_for_live_capture
        if eligible_pointer_published:
            published_at = _utc_now()
            status["decision_publication_finished_at_utc"] = published_at.isoformat()
            if published_at > freeze:
                raise _FreezePassed("The D2 decision pointer finished publishing after the roster freeze.")
            if published_at < decision_checked:
                raise ValueError("The decision publication clock moved backwards during this attempt.")
        status.update(
            status=manifest.manifest_status,
            reason=manifest.status_reason,
            decision_path=str(decision_path),
            delta_sha256=built.delta_sha256,
        )
        if manifest.eligible_for_live_capture:
            status.update(
                eligible_for_live_capture=True,
                observed_root=str(observed_root),
                observation_path=str(observed_root / observation_name),
            )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, MarketPredictorError) as error:
        if eligible_pointer_published:
            decision_path.rename(decision_path.with_suffix(".unpublished"))
        if observed_root.exists():
            # Keep even a complete acquisition outside the eligible observation root
            # when the binding fails or its publish window expires.
            observed_root.rename(acquisition_root)
        status.update(
            status="BLOCKED_FREEZE_PASSED" if isinstance(error, _FreezePassed) else failure_status,
            reason=str(error),
        )

    status["finished_at_utc"] = _utc_now().isoformat()
    temporary_status = attempt / ".status.tmp"
    write_artifact(temporary_status, status)
    temporary_status.replace(status_path)
    return status
