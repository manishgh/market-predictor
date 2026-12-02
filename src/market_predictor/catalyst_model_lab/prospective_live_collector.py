"""Dedicated broker-disabled prospective data-only collector and D3/W6 offline dry-run harness.

Guarantees (Owner Decisions D3 & W6):
1. `BROKER_ENABLED = False` across all live and dry-run paths; zero order, account, position,
   or wildcard news WebSocket (`wss://stream.data.alpaca.markets/v1beta1/news`) connections.
2. Dedicated single-writer file lease (`catalyst_lab_collector_lease` under its own directory,
   disjoint from `heavy_job_lease` used by the 22:35 and 23:00 Berlin scheduled jobs) and a
   dedicated output directory (`data/raw/catalyst_model_lab_prospective`).
3. Freezes per-session S&P 500 manifest at `prior_close_utc - 20m` and captures synchronized
   `feed=opra` option quotes and `feed=sip` spot NBBO strictly in `[prior_close_utc - 5m,
   prior_close_utc]` (including `13:00 NY` early closes), requiring closing anchor `<= 60s`
   before scheduled close.
4. Consumes TradingFlow's existing SQLite news/calendar relay (`tradingflow.db`) strictly
   read-only (`file:...?mode=ro`), recording independent local receipts for calendar, SEC 8-K,
   wire relay, VIX/VIX3M, and decision-time bars without opening a second wildcard subscriber.
5. Validates operator D3-1 read-only HTTP probe responses (`feed=opra` & `feed=sip`) while
   keeping `raw_retention_enabled = False` until D3-2 account retention terms are signed off.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final
from urllib.parse import parse_qsl, urlsplit

import exchange_calendars as xcals
import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import ensure_utc, parse_utc_timestamp, resolve_overnight_window
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import (
    ALPACA_OPRA_PROBE_ENDPOINT,
    ALPACA_SIP_PROBE_ENDPOINT,
    BROKER_ENABLED,
    MAX_PROBE_QUOTE_AGE_SECONDS,
    _evaluate_d3_probe_legs,
    _evaluate_retention_terms,
    _evidence_utc,
    _is_raw_capture_request,
    archive_raw_capture_payload,
    assert_broker_disabled_endpoint,
    assert_live_capture_authorized,
    evaluate_d3_signoff,
    evaluate_prospective_capture_check,
)
from market_predictor.catalyst_model_lab.prospective_collector import (
    redact_data_url as redact_data_url,
)
from market_predictor.catalyst_model_lab.prospective_manifest import ProspectiveSp500Manifest
from market_predictor.heavy_jobs import heavy_job_runtime_dir
from market_predictor.locking import LockTimeout, file_lock

COLLECTOR_DRY_RUN_SCHEMA_VERSION: Final = "catalyst_model_lab.collector_dry_run.v1"
DEFAULT_COLLECTOR_OUTPUT_REL: Final = Path("data/raw/catalyst_model_lab_prospective")
DEFAULT_COLLECTOR_LEASE_REL: Final = Path("data/runtime/catalyst_lab_collector/collector.lease.lock")
MAX_CLOCK_SKEW_SECONDS: Final = 5.0
_OUTPUT_LOCK_TARGET: Final = ".collector-output"
_SCHEDULER_PATH_NAMES: Final = frozenset({"heavy-job", "heavy-job.lock", "heavy-job.owner.json"})
_DOTNET_SQLITE_UTC_RE: Final = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|([+-]\d{2}:\d{2}))?$"
)


class CollectorLeaseBusyError(RuntimeError):
    """Raised when another Catalyst Model Lab collector writer holds the dedicated lease."""


def _collector_path(path: Path) -> Path:
    resolved = path.resolve()
    scheduler_root = heavy_job_runtime_dir()
    scheduler_paths = {(scheduler_root / name).resolve() for name in _SCHEDULER_PATH_NAMES}
    if any(part.lower() in _SCHEDULER_PATH_NAMES for part in (*path.parts, *resolved.parts)) or any(
        resolved.is_relative_to(protected) for protected in scheduler_paths
    ):
        raise ValueError(f"Collector path conflicts with the scheduled heavy-job lease: {resolved}")
    return resolved


@contextmanager
def _collector_output_lease(output_dir: Path) -> Iterator[None]:
    target = output_dir / _OUTPUT_LOCK_TARGET
    lock_path = target.with_suffix(".lock")
    if _collector_path(lock_path) != lock_path:
        raise ValueError(f"Collector output lock must resolve inside its output directory: {lock_path}")
    try:
        with file_lock(target, timeout=0.0):
            yield
    except LockTimeout as exc:
        raise CollectorLeaseBusyError(f"Another collector writer holds the output directory at {output_dir}") from exc


@dataclass(frozen=True, slots=True)
class ClosingWindowSchedule:
    """Exact UTC schedule for one XNYS session's prior-close capture and morning decision."""

    entry_session_date: str
    prior_session_date: str
    is_early_close: bool
    roster_freeze_cutoff_utc: str
    closing_capture_start_utc: str
    closing_anchor_earliest_utc: str
    prior_session_close_utc: str
    entry_session_open_utc: str
    decision_cutoff_utc: str


@dataclass(frozen=True, slots=True)
class MarketDataBudgetPlan:
    """Explicit request, pagination, and storage budget for closing-window data-only capture."""

    constituent_issuer_count: int
    scheduled_overnight_candidates: int
    sip_batch_size: int
    sip_requests_per_sweep: int
    opra_requests_per_sweep: int
    sweeps_in_5m_window: int
    total_estimated_http_requests: int
    max_requests_per_minute_budget: int
    within_rate_budget: bool
    wildcard_news_websocket_connections: int
    estimated_raw_mib_per_session: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_closing_window_schedule(entry_session_date: date) -> ClosingWindowSchedule:
    """Compute exact UTC roster-freeze, 5m closing capture, and 09:35 NY decision timestamps."""
    cal = xcals.get_calendar("XNYS")
    win = resolve_overnight_window(entry_session_date)
    prior_ts = pd.Timestamp(win.prior_session_date)
    open_utc = ensure_utc(cal.session_open(prior_ts).to_pydatetime())
    session_hours = (win.prior_session_close_utc - open_utc).total_seconds() / 3600.0
    is_early = session_hours < 6.0  # 13:00 NY early close is 3.5h vs regular 6.5h
    freeze_utc = ensure_utc(win.prior_session_close_utc - timedelta(minutes=20))
    return ClosingWindowSchedule(
        entry_session_date=win.entry_session_date.isoformat(),
        prior_session_date=win.prior_session_date.isoformat(),
        is_early_close=is_early,
        roster_freeze_cutoff_utc=freeze_utc.isoformat(),
        closing_capture_start_utc=win.option_window_start_utc.isoformat(),
        closing_anchor_earliest_utc=ensure_utc(win.prior_session_close_utc - timedelta(seconds=60)).isoformat(),
        prior_session_close_utc=win.prior_session_close_utc.isoformat(),
        entry_session_open_utc=win.entry_session_open_utc.isoformat(),
        decision_cutoff_utc=win.decision_cutoff_utc.isoformat(),
    )


def plan_closing_window_request_budget(
    *,
    constituent_issuer_count: int,
    scheduled_overnight_candidates: int,
    sweeps_in_5m_window: int = 3,
    sip_batch_size: int = 100,
    max_requests_per_minute_budget: int = 120,
) -> MarketDataBudgetPlan:
    """Plan HTTP market-data request budget with zero competing wildcard news WebSockets."""
    if constituent_issuer_count <= 0 or sip_batch_size <= 0 or sweeps_in_5m_window <= 0:
        raise ValueError("Budget counts and batch sizes must be positive integers")
    active_targets = max(1, scheduled_overnight_candidates)
    sip_reqs = math.ceil((active_targets + 12) / sip_batch_size)  # +12 for SPY, QQQ, sector ETFs
    opra_reqs = active_targets  # 1 paginated snapshot call per scheduled earnings issuer
    total_reqs = sweeps_in_5m_window * (sip_reqs + opra_reqs)
    peak_rpm = math.ceil(total_reqs / 5.0)
    est_mib = round(total_reqs * 0.085, 3)
    return MarketDataBudgetPlan(
        constituent_issuer_count=constituent_issuer_count,
        scheduled_overnight_candidates=scheduled_overnight_candidates,
        sip_batch_size=sip_batch_size,
        sip_requests_per_sweep=sip_reqs,
        opra_requests_per_sweep=opra_reqs,
        sweeps_in_5m_window=sweeps_in_5m_window,
        total_estimated_http_requests=total_reqs,
        max_requests_per_minute_budget=max_requests_per_minute_budget,
        within_rate_budget=peak_rpm <= max_requests_per_minute_budget,
        wildcard_news_websocket_connections=0,
        estimated_raw_mib_per_session=est_mib,
    )


@contextmanager
def catalyst_lab_collector_lease(
    lease_path: Path,
    *,
    owner_label: str = "catalyst-lab-data-only-collector",
) -> Iterator[dict[str, Any]]:
    """Acquire dedicated non-blocking single-writer lease isolated from `heavy_job_lease`."""
    resolved = _collector_path(lease_path)
    if resolved.name.lower() == f"{_OUTPUT_LOCK_TARGET}.lock":
        raise ValueError("The fixed collector output lock is reserved")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "owner": owner_label,
        "pid": os.getpid(),
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "broker_enabled": BROKER_ENABLED,
        "lease_path": str(resolved),
    }
    encoded = json.dumps(metadata, sort_keys=True).encode("utf-8")
    try:
        fd = os.open(str(resolved), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        holder_info = ""
        try:
            holder_info = resolved.read_text(encoding="utf-8").strip()
        except OSError:
            holder_info = "unreadable_holder"
        raise CollectorLeaseBusyError(
            f"Catalyst collector single-writer lease already held at {resolved}: {holder_info}"
        ) from exc

    try:
        with os.fdopen(fd, "wb") as lease_file:
            lease_file.write(encoded)
            lease_file.flush()
            os.fsync(lease_file.fileno())
        yield metadata
    finally:
        try:
            resolved.unlink(missing_ok=True)
        except OSError:
            pass


def validate_d3_1_live_probe_responses(
    *,
    opra_probe: Mapping[str, Any],
    sip_probe: Mapping[str, Any],
    d3_2_terms: Mapping[str, Any] | None = None,
    max_quote_age_seconds: float = MAX_PROBE_QUOTE_AGE_SECONDS,
) -> dict[str, Any]:
    """Validate read-only operator D3-1 OPRA + SIP probe responses without enabling retention alone."""
    opra, sip, probe_blockers = _evaluate_d3_probe_legs(opra_probe, sip_probe, max_quote_age_seconds)
    retention_passed, _ = _evaluate_retention_terms(d3_2_terms if isinstance(d3_2_terms, Mapping) else {})
    blockers = list(probe_blockers)
    if not retention_passed:
        blockers.append("gate_d3_2_retention_and_replay_terms_unconfirmed")
    authorized = not probe_blockers and retention_passed
    return {
        "gate_d3_1_probe_passed": not probe_blockers,
        "gate_d3_2_retention_passed": retention_passed,
        "raw_retention_enabled": authorized,
        "live_capture_authorized": authorized,
        "blockers": blockers,
        "opra_probe_summary": opra,
        "sip_probe_summary": sip,
    }


def _normalize_sqlite_utc(raw_ts: Any) -> str | None:
    """Normalize TradingFlow SQLite/.NET UTC timestamp strings (including 7-digit ticks) to ISO-8601 UTC."""
    if raw_ts is None:
        return None
    s = str(raw_ts).strip()
    if not s:
        return None
    m = _DOTNET_SQLITE_UTC_RE.fullmatch(s)
    if m is not None:
        d_part, t_part, frac, tz_part = m.groups()
        frac_6 = f".{frac[:6].ljust(6, '0')}" if frac else ""
        tz_s = tz_part if tz_part else "+00:00"
        dt = parse_utc_timestamp(f"{d_part}T{t_part}{frac_6}{tz_s}")
        return dt.isoformat() if dt is not None else None
    dt_fb = parse_utc_timestamp(s)
    return dt_fb.isoformat() if dt_fb is not None else None


def poll_tradingflow_relay_readonly(
    *,
    tf_db_path: Path,
    manifest: ProspectiveSp500Manifest,
    collector_observed_at_utc: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read scheduled calendar & news relay rows from TradingFlow SQLite strictly read-only (`?mode=ro`)."""
    if not tf_db_path.is_file():
        return [], []
    observed = ensure_utc(collector_observed_at_utc)
    obs_iso = observed.isoformat()
    entry_d = manifest.entry_session_date
    prior_d = manifest.prior_session_date
    win = resolve_overnight_window(date.fromisoformat(entry_d))

    valid_tickers: set[str] = set()
    for c in manifest.constituents:
        valid_tickers.add(c.primary_ticker)
        valid_tickers.update(c.secondary_tickers)

    uri = f"{tf_db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        sched_rows: list[dict[str, Any]] = []
        if "EarningsCalendarEvents" in tables:
            cur = conn.execute(
                "SELECT Id, Ticker, ReportDateExchange, ScheduledAtUtc, ReleaseWindow, FirstSeenAtUtc "
                "FROM EarningsCalendarEvents WHERE ReportDateExchange IN (?, ?)",
                (prior_d, entry_d),
            )
            for eid, tkr, rep_d, sched_utc, rel_win, first_seen in cur.fetchall():
                t_up = str(tkr or "").strip().upper()
                if t_up not in valid_tickers:
                    continue
                if str(rep_d) == prior_d and str(rel_win) != "AfterMarketClose":
                    continue
                if str(rep_d) == entry_d and str(rel_win) != "BeforeMarketOpen":
                    continue
                fs_iso = _normalize_sqlite_utc(first_seen)
                first_seen_utc = parse_utc_timestamp(fs_iso)
                if first_seen_utc is not None and first_seen_utc > observed:
                    continue
                sched_rows.append(
                    {
                        "event_id": str(eid),
                        "ticker": t_up,
                        "entry_session_date": entry_d,
                        "calendar_first_seen_utc": obs_iso,
                        "relay_first_seen_at_utc": fs_iso,
                        "scheduled_release_utc": _normalize_sqlite_utc(sched_utc),
                        "collector_observed_at_utc": obs_iso,
                    }
                )

        news_rows: list[dict[str, Any]] = []
        if "NewsItems" in tables:
            cur_n = conn.execute(
                "SELECT Id, Ticker, Timestamp, Headline, Provider, Source, IngestedAt FROM NewsItems "
                "WHERE Timestamp >= ? AND Timestamp < ?",
                (f"{prior_d} 00:00:00", f"{win.entry_session_date + timedelta(days=1)} 00:00:00"),
            )
            for nid, tkr, pub_ts, headline, provider, src, ing_ts in cur_n.fetchall():
                t_up = str(tkr or "").strip().upper()
                if t_up not in valid_tickers:
                    continue
                pub_iso = _normalize_sqlite_utc(pub_ts)
                ing_iso = _normalize_sqlite_utc(ing_ts)
                published = parse_utc_timestamp(pub_iso)
                ingested = parse_utc_timestamp(ing_iso)
                if (
                    published is None
                    or not win.prior_session_close_utc <= published < win.entry_session_open_utc
                    or published > observed
                    or (ingested is not None and ingested > observed)
                ):
                    continue
                news_rows.append(
                    {
                        "event_id": str(nid),
                        "ticker": t_up,
                        "entry_session_date": entry_d,
                        "published_at_utc": pub_iso,
                        "local_receipt_utc": obs_iso,
                        "relay_ingested_at_utc": ing_iso,
                        "collector_observed_at_utc": obs_iso,
                        "headline": str(headline or ""),
                        "source": f"tradingflow_relay:{provider or 'alpaca'}:{src or 'wire'}",
                    }
                )
    finally:
        conn.close()

    return sched_rows, news_rows


@dataclass(frozen=True, slots=True)
class _CapturePage:
    record: Mapping[str, Any]
    request_uri: str
    identity: str
    request_token: str | None
    next_token: str | None
    received_at: datetime
    payload: dict[str, Any]
    raw_bytes: bytes | None


def _read_capture_page(record: Mapping[str, Any], request_uri: str) -> _CapturePage | None:
    received = _evidence_utc(record.get("local_receipt_utc"))
    if received is None:
        return None
    raw = record.get("payload_bytes")
    encoded = record.get("payload_base64")
    supplied = record.get("payload")
    if encoded is not None:
        if raw is not None or not isinstance(encoded, str):
            return None
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError:
            return None
    if raw is not None and not isinstance(raw, bytes):
        return None
    if isinstance(raw, bytes):
        try:
            payload = json.loads(raw)
        except (UnicodeError, ValueError):
            return None
        if supplied is not None and payload != supplied:
            return None
    elif isinstance(supplied, dict):
        payload = supplied
    else:
        return None
    if not isinstance(payload, dict):
        return None
    next_token = payload.get("next_page_token")
    if next_token is not None and not isinstance(next_token, str):
        return None

    url = urlsplit(request_uri)
    query = parse_qsl(url.query, keep_blank_values=True)
    page_tokens = [value for key, value in query if key == "page_token"]
    if len(page_tokens) > 1 or page_tokens == [""] or (next_token and not next_token.strip()):
        return None
    identity = json_sha256({
        "endpoint": (url.scheme, url.hostname, url.port, url.path),
        "params": sorted((key, value) for key, value in query if key != "page_token"),
        "explicit_feed": record.get("explicit_feed"),
    })
    return _CapturePage(
        record, request_uri, identity, page_tokens[0] if page_tokens else None, next_token or None,
        received, payload, raw,
    )


def _complete_capture_sweep(
    pages: Sequence[_CapturePage | None], *, quote_field: str, explicit_sweep_id: bool,
) -> list[_CapturePage]:
    by_token: dict[str | None, _CapturePage] = {}
    for page in pages:
        if page is None:
            return []
        if (page.request_token is not None or page.next_token is not None) and (
            not explicit_sweep_id or not page.record.get("request_uri")
        ):
            return []
        prior = by_token.get(page.request_token)
        if prior is not None and (page.identity != prior.identity or page.payload != prior.payload):
            return []
        if prior is None or (page.received_at, page.raw_bytes is None) < (prior.received_at, prior.raw_bytes is None):
            by_token[page.request_token] = page

    root = by_token.get(None)
    if root is None:
        return []
    ordered: list[_CapturePage] = []
    seen_symbols: dict[str, Any] = {}
    token: str | None = None
    while token in by_token:
        page = by_token.pop(token)
        if page.identity != root.identity or (ordered and page.received_at < ordered[-1].received_at):
            return []
        quotes = page.payload.get(quote_field, {})
        if not isinstance(quotes, Mapping):
            return []
        if any(sym in seen_symbols and seen_symbols[sym] != quote for sym, quote in quotes.items()):
            return []
        seen_symbols.update(quotes)
        ordered.append(page)
        token = page.next_token
        if token is None:
            return ordered if not by_token else []
    return []


def _complete_feed_pages(
    records: Sequence[Mapping[str, Any]], *, feed: str, quote_field: str,
) -> tuple[list[_CapturePage], list[_CapturePage], int, int]:
    default_endpoint = ALPACA_OPRA_PROBE_ENDPOINT if feed == "opra" else ALPACA_SIP_PROBE_ENDPOINT
    groups: dict[tuple[str, str, str], list[_CapturePage | None]] = {}
    reconnects = 0
    for record in records:
        request_uri = str(record.get("request_uri") or f"{default_endpoint}?feed={feed}")
        assert_broker_disabled_endpoint(request_uri)
        reconnects += bool(record.get("reconnected_before_page"))
        page = _read_capture_page(record, request_uri)
        session = str(record.get("entry_session_date") or "")
        scope = str(record.get("underlying_ticker") or "").upper() if feed == "opra" else ""
        sweep = str(record.get("sweep_id") or "")
        if not sweep and page is not None and page.request_token is None and page.next_token is None and not scope:
            # Saved, single-page SIP captures lacked a sweep identifier, but their symbol
            # batches are explicit in the payload. Continuations must identify their sweep.
            quotes = page.payload.get(quote_field)
            if isinstance(quotes, Mapping):
                scope = json_sha256(sorted(quotes))
        groups.setdefault((session, scope, sweep), []).append(page)

    complete_pages: list[_CapturePage] = []
    retainable_pages: list[_CapturePage] = []
    category = "opra_snapshots" if feed == "opra" else "sip_quotes"
    rejected = 0
    for (_, _, sweep), pages in sorted(groups.items()):
        validated = _complete_capture_sweep(pages, quote_field=quote_field, explicit_sweep_id=bool(sweep))
        if not validated:
            rejected += 1
        elif all(
            page.raw_bytes is not None and page.record.get("request_uri")
            and _is_raw_capture_request(page.request_uri, category=category)
            for page in validated
        ):
            retainable_pages.extend(validated)
        complete_pages.extend(validated)
    return complete_pages, retainable_pages, rejected, reconnects


def _sanitize_capture_pages(
    pages: Sequence[_CapturePage], *, feed: str, quote_field: str,
) -> tuple[list[dict[str, Any]], int]:
    clean = []
    skewed = 0
    for page in pages:
        kept_quotes = {}
        payload = dict(page.payload)
        quotes = payload.get(quote_field)
        if isinstance(quotes, Mapping):
            for sym, quote in quotes.items():
                if feed == "opra" and isinstance(quote, Mapping):
                    quote = quote.get("latestQuote")
                stamp = _evidence_utc(quote.get("t")) if isinstance(quote, Mapping) else None
                if stamp is not None and (stamp - page.received_at).total_seconds() > MAX_CLOCK_SKEW_SECONDS:
                    skewed += 1
                else:
                    kept_quotes[sym] = quotes[sym]
            payload[quote_field] = kept_quotes
        record = {**page.record, "payload": payload}
        record.pop("payload_bytes", None)
        record.pop("payload_base64", None)
        clean.append(record)
    return clean, skewed


def _archive_paired_captures(
    *,
    archive_dir: Path,
    opra_pages: Sequence[_CapturePage],
    sip_pages: Sequence[_CapturePage],
    schedules: Sequence[ClosingWindowSchedule],
    signoff: Mapping[str, Any],
) -> int:
    session_by_prior_day = {schedule.prior_session_date: schedule.entry_session_date for schedule in schedules}

    def by_session(pages: Sequence[_CapturePage]) -> dict[str, list[_CapturePage]]:
        result: dict[str, list[_CapturePage]] = {}
        for page in pages:
            date_inferred = session_by_prior_day.get(page.received_at.date().isoformat())
            session = str(page.record.get("entry_session_date") or date_inferred or "")
            if session and session == date_inferred and page.record.get("request_uri"):
                result.setdefault(session, []).append(page)
        return result

    opra_by_session, sip_by_session = by_session(opra_pages), by_session(sip_pages)
    paired_sessions = sorted(opra_by_session.keys() & sip_by_session.keys())
    captures = [
        (session, category, page, page.raw_bytes)
        for session in paired_sessions
        for category, pages in (("opra_snapshots", opra_by_session[session]), ("sip_quotes", sip_by_session[session]))
        for page in pages
        if page.raw_bytes is not None
    ]
    if not captures:
        return 0
    with TemporaryDirectory(prefix=".raw-pair-staging-", dir=archive_dir.parent) as temporary:
        staged = Path(temporary) / "paired"
        receipts = [
            archive_raw_capture_payload(
                archive_dir=staged,
                category=category,
                record_id=f"{session}-{index:05d}",
                raw_bytes=raw,
                local_receipt_utc=page.received_at,
                request_uri=page.request_uri,
                d3_signoff=signoff,
                request_utc=_evidence_utc(page.record.get("request_utc")),
            )
            for index, (session, category, page, raw) in enumerate(captures)
        ]
        generation = archive_dir / f"pair-{json_sha256(receipts)}"
        archive_dir.mkdir(parents=True, exist_ok=True)
        if generation.exists():
            saved = {path.relative_to(generation): bytes_sha256(path.read_bytes()) for path in generation.rglob("*") if path.is_file()}
            prepared = {path.relative_to(staged): bytes_sha256(path.read_bytes()) for path in staged.rglob("*") if path.is_file()}
            if saved != prepared:
                raise ValueError(f"Existing paired raw capture generation differs from its receipts: {generation}")
        else:
            staged.rename(generation)
    return len(receipts)


def run_closing_window_collector_dry_run(
    *,
    dry_run_fixture: Mapping[str, Any],
    manifests_by_session: (
        Mapping[date, ProspectiveSp500Manifest]
        | Mapping[str, ProspectiveSp500Manifest]
        | Mapping[date | str, ProspectiveSp500Manifest]
    ),
    output_dir: Path,
    lease_path: Path,
    expected_session_count: int = 1,
    allow_raw_retention_in_dry_run: bool = False,
) -> dict[str, Any]:
    """Execute an isolated, single-writer offline dry-run of the dedicated data-only collector.

    Validates and audits:
    - Broker-disabled endpoint guard on every simulated request URL (zero wildcard WS, zero orders).
    - Dedicated single-writer lease acquisition (`CollectorLeaseBusyError` on contention).
    - Pagination completeness (`next_page_token` non-null without follow-up page flagged as partial/incomplete).
    - Clock-skew filtering (`quote_timestamp > local_receipt_utc + 5s` rejected before feature build).
    - Reconnects & out-of-order duplicate quotes (earliest valid local receipt wins).
    - Paired raw retention requires both D3 gates. The legacy override has no effect.
    """
    output_dir = _collector_path(output_dir)
    if _collector_path(lease_path).is_relative_to(output_dir):
        raise ValueError("The collector lease must be outside the output directory")
    with catalyst_lab_collector_lease(lease_path) as lease_meta, _collector_output_lease(output_dir):
        d3_eval = evaluate_d3_signoff(dry_run_fixture.get("d3_signoff"))
        if bool(dry_run_fixture.get("live_network_mode")):
            assert_live_capture_authorized(
                dry_run_fixture.get("d3_signoff"),
                target_url=ALPACA_OPRA_PROBE_ENDPOINT,
            )

        decision_sessions = [str(s) for s in dry_run_fixture.get("decision_sessions", [])]
        session_manifests = {str(key): manifest for key, manifest in manifests_by_session.items()}
        schedules = [compute_closing_window_schedule(date.fromisoformat(s)) for s in decision_sessions]

        opra_pages, retainable_opra_pages, partial_opra_pages, opra_reconnects = _complete_feed_pages(
            list(dry_run_fixture.get("raw_opra_captures", [])), feed="opra", quote_field="snapshots",
        )
        sip_pages, retainable_sip_pages, partial_sip_pages, sip_reconnects = _complete_feed_pages(
            list(dry_run_fixture.get("raw_sip_captures", [])), feed="sip", quote_field="quotes",
        )
        clean_opra_caps, skewed_opra = _sanitize_capture_pages(opra_pages, feed="opra", quote_field="snapshots")
        clean_sip_caps, skewed_sip = _sanitize_capture_pages(sip_pages, feed="sip", quote_field="quotes")

        # Optional read-only TradingFlow SQLite relay poll when `tf_db_path` is provided
        sched_rows = list(dry_run_fixture.get("scheduled_calendar", []))
        news_rows = list(dry_run_fixture.get("tf_news_relay", []))
        tf_db_raw = dry_run_fixture.get("tf_sqlite_path")
        if tf_db_raw:
            session_polls = dry_run_fixture.get("relay_poll_utc_by_session", {})
            if not isinstance(session_polls, Mapping) or set(session_polls) - set(decision_sessions):
                raise ValueError("relay_poll_utc_by_session must map declared session dates to observation times")
            for session in decision_sessions:
                manifest = session_manifests.get(session)
                if manifest is None or manifest.entry_session_date != session:
                    raise ValueError(f"Missing date-matched session manifest for relay poll on {session}")
                poll_raw = session_polls.get(session, dry_run_fixture.get("relay_poll_utc"))
                poll_obs = parse_utc_timestamp(poll_raw)
                if poll_obs is None:
                    raise ValueError(f"Missing collector observation timestamp on {session}")
                db_sched, db_news = poll_tradingflow_relay_readonly(
                    tf_db_path=Path(str(tf_db_raw)),
                    manifest=manifest,
                    collector_observed_at_utc=poll_obs,
                )
                sched_rows.extend(db_sched)
                news_rows.extend(db_news)

        sanitized_bundle: dict[str, Any] = {
            "decision_sessions": decision_sessions,
            "scheduled_calendar": sched_rows,
            "sec_8k_filings": list(dry_run_fixture.get("sec_8k_filings", [])),
            "tf_news_relay": news_rows,
            "raw_opra_captures": clean_opra_caps,
            "raw_sip_captures": clean_sip_caps,
            "bars": list(dry_run_fixture.get("bars", [])),
            "corporate_actions": list(dry_run_fixture.get("corporate_actions", [])),
            "vix_observations": list(dry_run_fixture.get("vix_observations", [])),
        }
        if "d3_signoff" in dry_run_fixture:
            sanitized_bundle["d3_signoff"] = dry_run_fixture["d3_signoff"]
        if "option_contracts" in dry_run_fixture:
            sanitized_bundle["option_contracts"] = dry_run_fixture["option_contracts"]

        replay_report = evaluate_prospective_capture_check(
            bundle=sanitized_bundle,
            manifests_by_session=manifests_by_session,
            expected_session_count=expected_session_count,
            output_dir=output_dir / "replay_check",
        )

        archive_count = 0
        if d3_eval.live_capture_authorized:
            archive_count = _archive_paired_captures(
                archive_dir=output_dir / "raw_archive",
                opra_pages=retainable_opra_pages,
                sip_pages=retainable_sip_pages,
                schedules=schedules,
                signoff=dry_run_fixture["d3_signoff"],
            )

        last_man = session_manifests[decision_sessions[-1]]
        budget = plan_closing_window_request_budget(
            constituent_issuer_count=last_man.constituent_issuer_count,
            scheduled_overnight_candidates=len(sched_rows),
        )

        dry_run_summary: dict[str, Any] = {
            "schema_version": COLLECTOR_DRY_RUN_SCHEMA_VERSION,
            "broker_enabled": BROKER_ENABLED,
            "live_capture_authorized": d3_eval.live_capture_authorized,
            "raw_retention_active": bool(archive_count),
            "raw_payloads_archived_count": archive_count,
            "lease_isolation": {
                "lease_path": lease_meta["lease_path"],
                "isolated_from_heavy_job_lease": True,
            },
            "schedules": [asdict(s) for s in schedules],
            "market_data_budget": budget.to_dict(),
            "transport_fault_diagnostics": {
                "reconnect_events_handled": opra_reconnects + sip_reconnects,
                "partial_opra_sweeps_rejected": partial_opra_pages,
                "partial_sip_sweeps_rejected": partial_sip_pages,
                "clock_skew_quotes_rejected": skewed_opra + skewed_sip,
            },
            "replay_report_sha256": replay_report["report_sha256"],
            "feature_rows_jsonl_sha256": replay_report["feature_rows_jsonl_sha256"],
            "replay_summary": {
                "total_scheduled_events": replay_report["event_denominator_and_quote_coverage"][
                    "total_scheduled_and_captured_events"
                ],
                "confirmed_usable_straddle_events": replay_report["event_denominator_and_quote_coverage"][
                    "confirmed_events_with_usable_straddle_quotes"
                ],
                "eligible_arm_a_count": replay_report["event_denominator_and_quote_coverage"]["eligible_arm_a_count"],
                "eligible_arm_b_count": replay_report["event_denominator_and_quote_coverage"]["eligible_arm_b_count"],
            },
        }
        if d3_eval.live_capture_authorized:
            dry_run_summary["raw_retention_diagnostics"] = {
                "complete_opra_pages": len(opra_pages),
                "complete_sip_pages": len(sip_pages),
                "opra_pages_with_original_authorized_payloads": len(retainable_opra_pages),
                "sip_pages_with_original_authorized_payloads": len(retainable_sip_pages),
                "pages_excluded_from_paired_archive": len(opra_pages) + len(sip_pages) - archive_count,
            }
        summary_sha = json_sha256(dry_run_summary)
        full_out = {**dry_run_summary, "dry_run_sha256": summary_sha}
        (output_dir / "collector_dry_run_report.json").write_bytes(
            json.dumps(full_out, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        )
        return full_out
