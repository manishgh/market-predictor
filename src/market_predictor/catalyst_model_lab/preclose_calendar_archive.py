"""Verify complete, dated Finviz calendar responses emitted by TradingFlow."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from market_predictor.catalyst_model_lab.calendar_clock import MARKET_TIMEZONE, OvernightEventWindow
from market_predictor.catalyst_model_lab.hashing import bytes_sha256
from market_predictor.catalyst_model_lab.prospective_live_collector import _normalize_sqlite_utc

_MANIFEST_SUFFIX = ".manifest.json"
_PAYLOAD_SUFFIX = "-earnings_calendar_json.json"
_ARCHIVE_PREFIX = re.compile(r"^(\d{8}T\d{6})(\d{7})Z-")
_PROVIDER_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def _object(raw: bytes) -> dict[str, Any]:
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def _archive_clock(name: str) -> datetime | None:
    match = _ARCHIVE_PREFIX.match(name)
    if match is None:
        return None
    try:
        return datetime.strptime("".join(match.groups())[:-1], "%Y%m%dT%H%M%S%f").replace(tzinfo=UTC)
    except ValueError:
        return None


def _request(receipt: dict[str, Any]) -> tuple[date, int]:
    uri = urlsplit(receipt["http"]["requestUri"])
    query = parse_qs(uri.query, strict_parsing=True)
    if (
        uri.scheme != "https" or uri.netloc not in {"elite.finviz.com", "elite.finviz.com:443"}
        or uri.path != "/api/calendar/earnings"
        or uri.fragment or set(query) != {"dateFrom", "page"}
        or any(len(values) != 1 for values in query.values())
    ):
        raise ValueError("Unexpected Finviz request identity")
    return date.fromisoformat(query["dateFrom"][0]), int(query["page"][0])


def _verified_page(
    payload_path: Path, receipt: dict[str, Any], requested_day: date,
    received_at: datetime, window: OvernightEventWindow, observed_at: datetime,
) -> tuple[list[dict[str, Any]], str]:
    raw = payload_path.read_bytes()
    digest = bytes_sha256(raw)
    if (
        receipt.get("schemaVersion") != 1 or receipt.get("source") != "finviz"
        or receipt.get("artifactType") != "earnings_calendar_json"
        or receipt.get("payloadFileName") != payload_path.name
        or receipt.get("archiveId") != payload_path.name.removesuffix(_PAYLOAD_SUFFIX)
        or receipt.get("byteLength") != len(raw) or receipt.get("sha256") != digest
        or receipt["http"].get("statusCode") != 200
    ):
        raise ValueError("The Finviz manifest does not verify its payload and successful response")
    page = _object(raw)
    items = page.get("items")
    if (
        type(page.get("page")) is not int or page["page"] != 1
        or type(page.get("totalPages")) is not int or page["totalPages"] not in (0, 1)
        or type(page.get("totalItemsCount")) is not int or not isinstance(items, list)
        or page["totalItemsCount"] != len(items) or (page["totalPages"] == 0 and items)
    ):
        raise ValueError("The latest Finviz response lacks a complete one-page result")
    records: dict[str, dict[str, Any]] = {}
    market = ZoneInfo(MARKET_TIMEZONE)
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("An earnings item is malformed")
        ticker = item["ticker"].strip().upper()
        share_line = ticker.replace(".", "-")
        stamp = item["earningsDate"]
        if not ticker or not item["company"].strip() or not _PROVIDER_TIMESTAMP.fullmatch(stamp):
            raise ValueError("An earnings item lacks its ticker, issuer, or local schedule")
        scheduled = datetime.fromisoformat(stamp).replace(tzinfo=market)
        if scheduled.date() != requested_day or share_line in records:
            raise ValueError("The report date or ticker conflicts with the Finviz request")
        utc = scheduled.astimezone(UTC)
        if scheduled != utc.astimezone(market) or scheduled.utcoffset() != scheduled.replace(fold=1).utcoffset():
            raise ValueError("The provider reports an ambiguous exchange-local timestamp")
        report_date = requested_day.isoformat()
        event_key = bytes_sha256(f"finviz|{ticker}|{report_date}".encode())[:32]
        # Finviz uses 16:00 for the after-close bucket even on early-close days.
        release_window = (
            "AfterMarketClose" if scheduled.time() >= time(16)
            else "BeforeMarketOpen" if scheduled.time() < time(9, 30)
            else "DuringMarket"
        )
        records[share_line] = {
            "event_id": f"finviz:{event_key}",
            "ticker": ticker,
            "entry_session_date": window.entry_session_date.isoformat(),
            "report_date_exchange": report_date,
            "release_window": release_window,
            "scheduled_release_utc": utc.isoformat(),
            "relay_first_seen_at_utc": received_at.isoformat(),
            "relay_provider_received_at_utc": received_at.isoformat(),
            "collector_observed_at_utc": observed_at.isoformat(),
            "calendar_source": "tradingflow_finviz_immutable_page",
            "calendar_source_payload_sha256": digest,
        }
    return list(records.values()), digest


def read_verified_calendar_pages(
    archive_root: Path, window: OvernightEventWindow, freeze: datetime, observed_at: datetime,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Verify every exchange date spanning close to open; never fall back past a newer bad response."""
    prior, entry = window.prior_session_date, window.entry_session_date
    days = {prior + timedelta(days=offset) for offset in range((entry - prior).days + 1)}
    refresh_start = datetime.combine(prior, time.min, ZoneInfo(MARKET_TIMEZONE))
    snapshots = defaultdict(list)
    global_gaps: list[str] = []
    folder = archive_root / freeze.date().isoformat()
    for payload in sorted(folder.glob(f"*{_PAYLOAD_SUFFIX}")):
        filename_clock = _archive_clock(payload.name)
        if (
            filename_clock is not None and refresh_start <= filename_clock <= freeze
            and not payload.with_name(f"{payload.name}{_MANIFEST_SUFFIX}").is_file()
        ):
            global_gaps.append(str(payload))
    for path in sorted(folder.glob(f"*{_PAYLOAD_SUFFIX}{_MANIFEST_SUFFIX}")):
        filename_clock = _archive_clock(path.name)
        if filename_clock is not None and not refresh_start <= filename_clock <= freeze:
            continue
        try:
            raw_manifest = path.read_bytes()
            receipt = _object(raw_manifest)
            requested_day, page = _request(receipt)
            if requested_day not in days:
                continue
            stamp = _normalize_sqlite_utc(receipt["receivedAtUtc"])
            received = datetime.fromisoformat(stamp) if stamp is not None else None
            if (
                received is None or filename_clock is None
                or not refresh_start <= received <= freeze or abs(received - filename_clock) > timedelta(seconds=2)
            ):
                raise ValueError("The archive filename and receipt clocks do not agree")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            global_gaps.append(str(path))
            continue
        snapshots[requested_day].append((received, page, path, receipt, bytes_sha256(raw_manifest)))
    records: dict[str, list[dict[str, Any]]] = {}
    dated_status: dict[str, Any] = {}
    for day in sorted(days):
        responses = snapshots[day]
        key = day.isoformat()
        if not responses:
            dated_status[key] = {"status": "MISSING_DATED_FINVIZ_RECEIPT"}
            continue
        latest_time = max(row[0] for row in responses)
        latest = [row for row in responses if row[0] == latest_time]
        received, page, manifest, receipt, manifest_digest = latest[0]
        evidence = {"manifest_path": str(manifest), "manifest_sha256": manifest_digest, "received_at_utc": received.isoformat()}
        try:
            if page != 1 or len(latest) != 1:
                raise ValueError("The latest Finviz response cannot identify a complete, unambiguous single page")
            rows, digest = _verified_page(
                manifest.with_name(manifest.name.removesuffix(_MANIFEST_SUFFIX)),
                receipt, day, received, window, observed_at,
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            reason = str(error) if isinstance(error, ValueError) else type(error).__name__
            dated_status[key] = {**evidence, "status": "UNVERIFIED_FINVIZ_PAGE", "reason": reason}
            continue
        records[key] = rows
        dated_status[key] = {
            **evidence, "status": "VERIFIED_COMPLETE_FINVIZ_DATE", "payload_sha256": digest, "provider_rows": len(rows),
        }
    return records, {"archive_path": str(folder), "dates": dated_status, "unverified_manifest_paths": global_gaps}
