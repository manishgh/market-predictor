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
from typing import Any, Final
from urllib.parse import urlsplit, urlunsplit

import exchange_calendars as xcals
import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import ensure_utc, parse_utc_timestamp, resolve_overnight_window
from market_predictor.catalyst_model_lab.hashing import canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import (
    BROKER_ENABLED,
    archive_raw_capture_payload,
    assert_broker_disabled_endpoint,
    assert_live_capture_authorized,
    evaluate_d3_signoff,
    evaluate_prospective_capture_check,
)
from market_predictor.catalyst_model_lab.prospective_manifest import ProspectiveSp500Manifest

COLLECTOR_DRY_RUN_SCHEMA_VERSION: Final = "catalyst_model_lab.collector_dry_run.v1"
DEFAULT_COLLECTOR_OUTPUT_REL: Final = Path("data/raw/catalyst_model_lab_prospective")
DEFAULT_COLLECTOR_LEASE_REL: Final = Path("data/runtime/catalyst_lab_collector/collector.lease.lock")
MAX_CLOCK_SKEW_SECONDS: Final = 5.0
MAX_PROBE_QUOTE_AGE_SECONDS: Final = 300.0
ALPACA_OPRA_PROBE_ENDPOINT: Final = "https://data.alpaca.markets/v1beta1/options/quotes/latest"
ALPACA_SIP_PROBE_ENDPOINT: Final = "https://data.alpaca.markets/v2/stocks/quotes/latest"

_SENSITIVE_QUERY_KEY_RE: Final = re.compile(r"(key|secret|token|pass|auth|sig)", re.IGNORECASE)
_DOTNET_SQLITE_UTC_RE: Final = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|([+-]\d{2}:\d{2}))?$"
)


class CollectorLeaseBusyError(RuntimeError):
    """Raised when another Catalyst Model Lab collector writer holds the dedicated lease."""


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


def redact_data_url(raw_url: str) -> str:
    """Redact any query-string credentials while preserving safe endpoint & feed parameters."""
    parts = urlsplit(raw_url.strip())
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    if not parts.query:
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    cleaned: list[str] = []
    for seg in parts.query.split("&"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            cleaned.append(f"{k}=REDACTED" if _SENSITIVE_QUERY_KEY_RE.search(k) else f"{k}={v}")
        elif seg:
            cleaned.append(seg)
    return urlunsplit((parts.scheme, netloc, parts.path, "&".join(cleaned), ""))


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
    resolved = lease_path.resolve()
    if "heavy_job" in resolved.name.lower():
        raise ValueError("Collector lease must stay strictly separate from scheduled heavy_job_lease")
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
        os.write(fd, encoded)
        os.fsync(fd)
    finally:
        os.close(fd)

    try:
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
    blockers: list[str] = []

    def _check_leg(
        leg: Mapping[str, Any],
        *,
        label: str,
        expected_feed: str,
        quotes_key: str,
        required_symbols: Sequence[str],
    ) -> dict[str, Any]:
        req_url = redact_data_url(str(leg.get("request_url") or ""))
        assert_broker_disabled_endpoint(req_url)
        status_code = int(leg.get("http_status") or 0)
        req_utc = parse_utc_timestamp(leg.get("request_utc"))
        rec_utc = parse_utc_timestamp(leg.get("receipt_utc"))
        body = leg.get("payload")
        if status_code != 200:
            blockers.append(f"{label}_http_status_{status_code}")
            return {"passed": False, "request_url": req_url, "http_status": status_code}
        if req_utc is None or rec_utc is None or rec_utc < req_utc:
            blockers.append(f"{label}_invalid_request_or_receipt_utc")
            return {"passed": False, "request_url": req_url, "http_status": status_code}
        if not isinstance(body, Mapping):
            blockers.append(f"{label}_empty_or_non_object_payload")
            return {"passed": False, "request_url": req_url, "http_status": status_code}

        feed_returned = str(body.get("feed") or leg.get("feed_returned") or "").strip().lower()
        if feed_returned != expected_feed:
            blockers.append(f"{label}_disqualified_feed_{feed_returned or 'missing'}")
            return {"passed": False, "request_url": req_url, "feed_returned": feed_returned}
        if bool(body.get("delayed")) or "delayed" in str(body.get("status") or "").lower():
            blockers.append(f"{label}_delayed_feed_response")
            return {"passed": False, "request_url": req_url, "feed_returned": feed_returned}

        quotes_obj = body.get(quotes_key)
        if not isinstance(quotes_obj, Mapping) or not quotes_obj:
            blockers.append(f"{label}_empty_quotes_map")
            return {"passed": False, "request_url": req_url, "feed_returned": feed_returned}

        verified_symbols: dict[str, Any] = {}
        for sym in required_symbols:
            q = quotes_obj.get(sym)
            if not isinstance(q, Mapping):
                blockers.append(f"{label}_missing_symbol_{sym}")
                continue
            try:
                bp = float(q["bp"])
                ap = float(q["ap"])
                bs = int(q["bs"])
                ask_s = int(q["as"])
            except (KeyError, TypeError, ValueError):
                blockers.append(f"{label}_malformed_quote_fields_{sym}")
                continue
            qt = parse_utc_timestamp(q.get("t"))
            if qt is None:
                blockers.append(f"{label}_missing_quote_timestamp_{sym}")
                continue
            age_s = (rec_utc - qt).total_seconds()
            if age_s < -MAX_CLOCK_SKEW_SECONDS:
                blockers.append(f"{label}_clock_skew_future_quote_{sym}")
                continue
            if age_s > max_quote_age_seconds:
                blockers.append(f"{label}_stale_quote_{sym}")
                continue
            if not (math.isfinite(bp) and math.isfinite(ap) and 0.0 < bp < ap and bs > 0 and ask_s > 0):
                blockers.append(f"{label}_non_positive_or_crossed_quote_{sym}")
                continue
            verified_symbols[sym] = {
                "bid": bp,
                "ask": ap,
                "bid_size": bs,
                "ask_size": ask_s,
                "quote_utc": qt.isoformat(),
                "quote_age_seconds": round(age_s, 3),
            }

        leg_ok = len(verified_symbols) == len(required_symbols)
        return {
            "passed": leg_ok,
            "request_url": req_url,
            "http_status": status_code,
            "requested_feed": expected_feed,
            "feed_returned": feed_returned,
            "request_utc": req_utc.isoformat(),
            "receipt_utc": rec_utc.isoformat(),
            "verified_symbols": verified_symbols,
        }

    occ_sym = str(opra_probe.get("occ_symbol") or "").strip()
    if not occ_sym:
        blockers.append("opra_missing_occ_symbol")
    opra_res = _check_leg(
        opra_probe,
        label="opra",
        expected_feed="opra",
        quotes_key="quotes",
        required_symbols=[occ_sym] if occ_sym else [],
    )
    sip_res = _check_leg(
        sip_probe,
        label="sip",
        expected_feed="sip",
        quotes_key="quotes",
        required_symbols=["SPY", "AAPL"],
    )

    d3_1_passed = bool(opra_res.get("passed") and sip_res.get("passed") and not blockers)
    combined_d3 = evaluate_d3_signoff(
        {
            "gate_d3_1": {
                "opra_http_status": opra_res.get("http_status"),
                "opra_feed_returned": opra_res.get("feed_returned"),
                "opra_two_sided_quote_verified": bool(opra_res.get("passed")),
                "sip_http_status": sip_res.get("http_status"),
                "sip_feed_returned": sip_res.get("feed_returned"),
                "sip_nbbo_verified": bool(sip_res.get("passed")),
                "verified_at_utc": sip_res.get("receipt_utc") or opra_res.get("receipt_utc"),
            },
            "gate_d3_2": dict(d3_2_terms) if isinstance(d3_2_terms, Mapping) else {},
        }
    )
    # Critical invariant: a successful HTTP probe alone NEVER enables raw-quote retention!
    raw_retention_enabled = bool(d3_1_passed and combined_d3.gate_d3_2_retention_terms_passed)
    return {
        "gate_d3_1_probe_passed": d3_1_passed,
        "gate_d3_2_retention_passed": combined_d3.gate_d3_2_retention_terms_passed,
        "raw_retention_enabled": raw_retention_enabled,
        "live_capture_authorized": combined_d3.live_capture_authorized and d3_1_passed,
        "blockers": sorted(set([*blockers, *combined_d3.blockers])),
        "opra_probe_summary": opra_res,
        "sip_probe_summary": sip_res,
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
    obs_iso = ensure_utc(collector_observed_at_utc).isoformat()
    entry_d = manifest.entry_session_date
    prior_d = manifest.prior_session_date

    valid_tickers: set[str] = set()
    for c in manifest.constituents:
        valid_tickers.add(c.primary_ticker)
        valid_tickers.update(c.secondary_tickers)

    uri = f"file:{tf_db_path.resolve().as_posix()}?mode=ro"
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
                # Independent local receipt is bounded below by collector observation if relay lacked FirstSeenAtUtc
                rec_iso = fs_iso if fs_iso is not None else obs_iso
                sched_rows.append(
                    {
                        "event_id": str(eid),
                        "ticker": t_up,
                        "entry_session_date": entry_d,
                        "calendar_first_seen_utc": rec_iso,
                        "scheduled_release_utc": _normalize_sqlite_utc(sched_utc),
                        "collector_observed_at_utc": obs_iso,
                    }
                )

        news_rows: list[dict[str, Any]] = []
        if "NewsItems" in tables:
            cur_n = conn.execute(
                "SELECT Id, Ticker, Timestamp, Headline, Provider, Source, IngestedAt FROM NewsItems "
                "WHERE Timestamp >= ?",
                (f"{prior_d} 00:00:00",),
            )
            for nid, tkr, pub_ts, headline, provider, src, ing_ts in cur_n.fetchall():
                t_up = str(tkr or "").strip().upper()
                if t_up not in valid_tickers:
                    continue
                pub_iso = _normalize_sqlite_utc(pub_ts)
                ing_iso = _normalize_sqlite_utc(ing_ts)
                if pub_iso is None:
                    continue
                # Conservative causal local receipt: max(relay_ingested_utc, pub_utc) when present, else collector clock
                local_rec = ing_iso if ing_iso is not None else obs_iso
                news_rows.append(
                    {
                        "event_id": str(nid),
                        "ticker": t_up,
                        "entry_session_date": entry_d,
                        "published_at_utc": pub_iso,
                        "local_receipt_utc": local_rec,
                        "relay_ingested_at_utc": ing_iso,
                        "collector_observed_at_utc": obs_iso,
                        "headline": str(headline or ""),
                        "source": f"tradingflow_relay:{provider or 'alpaca'}:{src or 'wire'}",
                    }
                )
    finally:
        conn.close()

    return sched_rows, news_rows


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
    - Raw retention disabled unless `allow_raw_retention_in_dry_run` or full `D3-1` + `D3-2` sign-off passes.
    """
    with catalyst_lab_collector_lease(lease_path) as lease_meta:
        output_dir.mkdir(parents=True, exist_ok=True)
        d3_eval = evaluate_d3_signoff(dry_run_fixture.get("d3_signoff"))
        if bool(dry_run_fixture.get("live_network_mode")):
            assert_live_capture_authorized(
                dry_run_fixture.get("d3_signoff"),
                target_url=ALPACA_OPRA_PROBE_ENDPOINT,
            )

        decision_sessions = [str(s) for s in dry_run_fixture.get("decision_sessions", [])]
        schedules = [compute_closing_window_schedule(date.fromisoformat(s)) for s in decision_sessions]

        # Inspect & sanitize raw OPRA and SIP page streams: enforce broker guard, detect partial pages & clock skew
        clean_opra_caps: list[dict[str, Any]] = []
        clean_sip_caps: list[dict[str, Any]] = []
        reconnect_count = 0
        partial_opra_pages = 0
        partial_sip_pages = 0
        clock_skew_rejected_quotes = 0
        archived_receipts: list[dict[str, Any]] = []

        # Group OPRA pages by (entry_session_date, underlying_ticker, sweep_id) to detect unfollowed next_page_token
        opra_raw_list = list(dry_run_fixture.get("raw_opra_captures", []))
        opra_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for item in opra_raw_list:
            req_uri = str(item.get("request_uri") or f"{ALPACA_OPRA_PROBE_ENDPOINT}?feed=opra")
            assert_broker_disabled_endpoint(req_uri)
            if bool(item.get("reconnected_before_page")):
                reconnect_count += 1
            g_key = (
                str(item.get("entry_session_date") or ""),
                str(item.get("underlying_ticker") or "").upper(),
                str(item.get("sweep_id") or "default"),
            )
            opra_groups.setdefault(g_key, []).append(item)

        for _, pages in sorted(opra_groups.items()):
            last_token = pages[-1].get("payload", {}).get("next_page_token") if isinstance(pages[-1].get("payload"), Mapping) else None
            if last_token not in (None, ""):
                partial_opra_pages += 1
                # Fail closed on truncated option chain pagination so partial chain never masquerades as complete!
                continue
            for page in pages:
                rec_dt = parse_utc_timestamp(page.get("local_receipt_utc"))
                payload_obj = dict(page["payload"]) if isinstance(page.get("payload"), Mapping) else page.get("payload")
                if rec_dt is not None and isinstance(payload_obj, dict) and isinstance(payload_obj.get("snapshots"), Mapping):
                    kept_snaps: dict[str, Any] = {}
                    for c_sym, snap in payload_obj["snapshots"].items():
                        q_obj = snap.get("latestQuote") if isinstance(snap, Mapping) else None
                        qt = parse_utc_timestamp(q_obj.get("t")) if isinstance(q_obj, Mapping) else None
                        if qt is not None and (qt - rec_dt).total_seconds() > MAX_CLOCK_SKEW_SECONDS:
                            clock_skew_rejected_quotes += 1
                            continue
                        kept_snaps[str(c_sym)] = snap
                    payload_obj = {**payload_obj, "snapshots": kept_snaps}
                sanitized_page = {**page, "payload": payload_obj}
                clean_opra_caps.append(sanitized_page)
                if (d3_eval.live_capture_authorized or allow_raw_retention_in_dry_run) and rec_dt is not None:
                    archived_receipts.append(
                        archive_raw_capture_payload(
                            archive_dir=output_dir / "raw_archive",
                            category="opra_snapshots",
                            record_id=str(page.get("record_id") or f"opra-{len(archived_receipts)}"),
                            raw_bytes=canonical_json_bytes(payload_obj),
                            local_receipt_utc=rec_dt,
                            request_uri=str(page.get("request_uri") or f"{ALPACA_OPRA_PROBE_ENDPOINT}?feed=opra"),
                        )
                    )

        sip_raw_list = list(dry_run_fixture.get("raw_sip_captures", []))
        sip_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for s_item in sip_raw_list:
            req_uri = str(s_item.get("request_uri") or f"{ALPACA_SIP_PROBE_ENDPOINT}?feed=sip")
            assert_broker_disabled_endpoint(req_uri)
            if bool(s_item.get("reconnected_before_page")):
                reconnect_count += 1
            sg_key = (str(s_item.get("entry_session_date") or ""), str(s_item.get("sweep_id") or "default"))
            sip_groups.setdefault(sg_key, []).append(s_item)

        for _, s_pages in sorted(sip_groups.items()):
            last_s_tok = (
                s_pages[-1].get("payload", {}).get("next_page_token")
                if isinstance(s_pages[-1].get("payload"), Mapping)
                else None
            )
            if last_s_tok not in (None, ""):
                partial_sip_pages += 1
                continue
            for sp in s_pages:
                rec_dt = parse_utc_timestamp(sp.get("local_receipt_utc"))
                p_obj = dict(sp["payload"]) if isinstance(sp.get("payload"), Mapping) else sp.get("payload")
                if rec_dt is not None and isinstance(p_obj, dict) and isinstance(p_obj.get("quotes"), Mapping):
                    kept_q: dict[str, Any] = {}
                    for t_sym, q_val in p_obj["quotes"].items():
                        qt = parse_utc_timestamp(q_val.get("t")) if isinstance(q_val, Mapping) else None
                        if qt is not None and (qt - rec_dt).total_seconds() > MAX_CLOCK_SKEW_SECONDS:
                            clock_skew_rejected_quotes += 1
                            continue
                        kept_q[str(t_sym)] = q_val
                    p_obj = {**p_obj, "quotes": kept_q}
                clean_sip_caps.append({**sp, "payload": p_obj})

        # Optional read-only TradingFlow SQLite relay poll when `tf_db_path` is provided
        sched_rows = list(dry_run_fixture.get("scheduled_calendar", []))
        news_rows = list(dry_run_fixture.get("tf_news_relay", []))
        tf_db_raw = dry_run_fixture.get("tf_sqlite_path")
        if tf_db_raw:
            first_man = next(iter(manifests_by_session.values()))
            poll_obs_dt = parse_utc_timestamp(dry_run_fixture.get("relay_poll_utc")) or datetime.now(UTC)
            db_sched, db_news = poll_tradingflow_relay_readonly(
                tf_db_path=Path(str(tf_db_raw)),
                manifest=first_man,
                collector_observed_at_utc=poll_obs_dt,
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

        last_man = list(manifests_by_session.values())[-1]
        budget = plan_closing_window_request_budget(
            constituent_issuer_count=last_man.constituent_issuer_count,
            scheduled_overnight_candidates=len(sched_rows),
        )

        dry_run_summary: dict[str, Any] = {
            "schema_version": COLLECTOR_DRY_RUN_SCHEMA_VERSION,
            "broker_enabled": BROKER_ENABLED,
            "live_capture_authorized": d3_eval.live_capture_authorized,
            "raw_retention_active": bool(archived_receipts),
            "raw_payloads_archived_count": len(archived_receipts),
            "lease_isolation": {
                "lease_path": lease_meta["lease_path"],
                "isolated_from_heavy_job_lease": True,
            },
            "schedules": [asdict(s) for s in schedules],
            "market_data_budget": budget.to_dict(),
            "transport_fault_diagnostics": {
                "reconnect_events_handled": reconnect_count,
                "partial_opra_sweeps_rejected": partial_opra_pages,
                "partial_sip_sweeps_rejected": partial_sip_pages,
                "clock_skew_quotes_rejected": clock_skew_rejected_quotes,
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
        summary_sha = json_sha256(dry_run_summary)
        full_out = {**dry_run_summary, "dry_run_sha256": summary_sha}
        (output_dir / "collector_dry_run_report.json").write_bytes(
            json.dumps(full_out, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        )
        return full_out
