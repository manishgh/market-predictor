"""Read TradingFlow's current earnings calendar and verify availability at the D2 freeze."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from market_predictor.catalyst_model_lab.calendar_clock import (
    MARKET_TIMEZONE,
    OvernightEventWindow,
    parse_utc_timestamp,
)
from market_predictor.catalyst_model_lab.prospective_live_collector import _normalize_sqlite_utc


def _relay_clock(value: Any) -> datetime | None:
    try:
        return parse_utc_timestamp(_normalize_sqlite_utc(value))
    except ValueError:
        return None


def _member_tickers(manifest: dict[str, Any]) -> set[str]:
    return {
        ticker.replace(".", "-")
        for issuer in manifest["constituents"]
        for ticker in (issuer["primary_ticker"], *issuer["secondary_tickers"])
    }


def read_calendar_candidates(
    db_path: Path, window: OvernightEventWindow, freeze: datetime, manifest: dict[str, Any],
    observed_at: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, dict[str, int]]:
    """Return candidates, gaps, and total and current relay row counts by report date."""
    valid_tickers = _member_tickers(manifest)
    prior = window.prior_session_date.isoformat()
    entry = window.entry_session_date.isoformat()
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as connection:
        rows = connection.execute(
            "SELECT Id, Ticker, ReportDateExchange, ReleaseWindow, ScheduledAtUtc, "
            "FirstSeenAtUtc, LastSeenAtUtc, ProviderReceivedAtUtc "
            "FROM EarningsCalendarEvents WHERE ReportDateExchange BETWEEN ? AND ? ORDER BY Id",
            (prior, entry),
        ).fetchall()
    candidates: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    refresh_start = datetime.combine(window.prior_session_date, time.min, ZoneInfo(MARKET_TIMEZONE))
    current_rows: dict[str, int] = {}
    for event_id, ticker, day, release_window, scheduled, first_seen, last_seen, received in rows:
        first, last, provider = (_relay_clock(value) for value in (first_seen, last_seen, received))
        if provider is not None and last is not None and refresh_start <= provider <= last <= freeze:
            current_rows[day] = current_rows.get(day, 0) + 1
        ticker = str(ticker or "").strip().upper()
        if ticker.replace(".", "-") not in valid_tickers:
            continue
        if day == prior and release_window in ("BeforeMarketOpen", "DuringMarket"):
            continue
        if day == entry and release_window in ("AfterMarketClose", "DuringMarket"):
            continue
        scheduled_clock = _relay_clock(scheduled)
        record = {
            "event_id": str(event_id),
            "ticker": ticker,
            "entry_session_date": entry,
            "report_date_exchange": day,
            "release_window": release_window,
            "scheduled_release_utc": scheduled_clock.isoformat() if scheduled_clock else None,
            "relay_first_seen_at_utc": first.isoformat() if first else None,
            "relay_last_seen_at_utc": last.isoformat() if last else None,
            "relay_provider_received_at_utc": provider.isoformat() if provider else None,
            "collector_observed_at_utc": observed_at.isoformat(),
        }
        # TradingFlow replaces the schedule in place. FirstSeenAtUtc only dates the
        # row's creation, so the current revision also needs proof it predates freeze.
        if first is None or last is None or provider is None or not first <= last or provider > last:
            gaps.append({**record, "reason": "unverified_calendar_version_clocks"})
        elif first > freeze:
            gaps.append({**record, "reason": "event_first_seen_after_freeze"})
        elif max(last, provider) > freeze:
            gaps.append({**record, "reason": "calendar_version_updated_after_freeze"})
        elif (
            (day == prior and release_window != "AfterMarketClose")
            or (day == entry and release_window != "BeforeMarketOpen")
            or (prior < day < entry and (
                scheduled_clock is None
                or not window.prior_session_close_utc <= scheduled_clock < window.entry_session_open_utc
            ))
        ):
            gaps.append({**record, "reason": "overnight_release_window_unverified"})
        else:
            candidates.append(record)
    return candidates, gaps, len(rows), current_rows


def reconcile_calendar_candidates(
    archived_by_date: dict[str, list[dict[str, Any]]],
    relay_candidates: list[dict[str, Any]],
    relay_gaps: list[dict[str, Any]],
    window: OvernightEventWindow,
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prefer verified dated schedules and retain independently known candidates on unresolved dates."""
    members = _member_tickers(manifest)
    archived: dict[tuple[str, str], dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for day, rows in archived_by_date.items():
        for row in rows:
            ticker = row["ticker"].replace(".", "-")
            if ticker not in members:
                continue
            archived[(day, ticker)] = row
            scheduled = parse_utc_timestamp(row["scheduled_release_utc"])
            if scheduled is not None and window.prior_session_close_utc <= scheduled < window.entry_session_open_utc:
                candidates.append(row)
    gaps: list[dict[str, Any]] = []
    for row in (*relay_candidates, *relay_gaps):
        day = row["report_date_exchange"]
        raw = archived.get((day, row["ticker"].replace(".", "-")))
        if raw is not None:
            # A row rewritten after freeze cannot revise the archived as-of schedule.
            if (
                "reason" not in row
                and row["scheduled_release_utc"] is not None
                and row["scheduled_release_utc"] != raw["scheduled_release_utc"]
                and row["relay_provider_received_at_utc"] >= raw["relay_provider_received_at_utc"]
            ):
                gaps.append({**row, "reason": "calendar_schedule_conflicts_with_dated_archive"})
            continue
        if "reason" in row:
            gaps.append(row)
            continue
        candidates.append(row)
        if day in archived_by_date:
            gaps.append({**row, "reason": "known_relay_candidate_missing_from_dated_archive"})
    candidates.sort(key=lambda row: (row["report_date_exchange"], row["ticker"], row["event_id"]))
    return candidates, gaps
