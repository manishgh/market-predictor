"""Live, data-only Alpaca transport for one verified XNYS closing window."""

from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

import requests

from market_predictor.catalyst_model_lab.calendar_clock import OvernightEventWindow, resolve_overnight_window
from market_predictor.catalyst_model_lab.d2_session_decision import read_session_decision, write_artifact
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.option_contract_reference import (
    ALPACA_OPTION_REFERENCE_ENDPOINT,
    standard_reference_spec,
    valid_page_token,
)
from market_predictor.catalyst_model_lab.option_contract_reference import (
    AlpacaOptionReferenceClient as AlpacaOptionReferenceClient,
)
from market_predictor.catalyst_model_lab.prospective_collector import (
    ALPACA_SIP_PROBE_ENDPOINT,
    BROKER_ENABLED,
    _evidence_utc,
    _is_raw_capture_request,
    archive_raw_capture_payload,
    assert_broker_disabled_endpoint,
    assert_live_capture_authorized,
    evaluate_d3_signoff,
    parse_alpaca_opra_snapshot_payload,
    parse_alpaca_sip_quotes_payload,
    redact_data_url,
)
from market_predictor.catalyst_model_lab.prospective_live_collector import (
    _CapturePage,
    _collector_output_lease,
    _collector_path,
    _complete_capture_sweep,
    _read_capture_page,
    catalyst_lab_collector_lease,
)
from market_predictor.catalyst_model_lab.prospective_manifest import PROSPECTIVE_MANIFEST_SCHEMA_VERSION
from market_predictor.catalyst_model_lab.schemas import (
    FeatureConfig,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingSpotObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import evaluate_straddle_quotes

_OPRA_BASE = "https://data.alpaca.markets/v1beta1/options/snapshots"
_TICKER = re.compile(r"[A-Z0-9]+(?:[.-][A-Z0-9]+)*")
_ISSUER = re.compile(r"cik:[0-9]{10}")
_EXPIRY_DAYS = 14
_DERIVED_SELECTION_FIELDS = frozenset({
    "implied_move", "observation_anchor_utc", "call_quote_utc", "put_quote_utc", "spot_utc",
    "call_receipt_utc", "put_receipt_utc", "spot_receipt_utc",
})


class MarketDataClient(Protocol):
    def get(self, url: str, *, timeout: float) -> tuple[int, bytes]: ...


class AlpacaMarketDataClient:
    """Issue only market-data GET requests without redirects or account calls."""

    def __init__(self, key_id: str, secret_key: str) -> None:
        if not key_id.strip() or not secret_key.strip():
            raise ValueError("Existing Alpaca market-data credentials are required")
        self._headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
            "Accept": "application/json",
        }

    def get(self, url: str, *, timeout: float) -> tuple[int, bytes]:
        assert_broker_disabled_endpoint(url)
        parts = urlsplit(url)
        if (
            parts.netloc != "data.alpaca.markets"
            or parts.fragment
            or not any(_is_raw_capture_request(url, category=category) for category in ("opra_snapshots", "sip_quotes"))
        ):
            raise ValueError("Request is outside the closing-window market data endpoints")
        with requests.get(url, headers=self._headers, timeout=timeout, allow_redirects=False) as response:
            return response.status_code, response.content


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _scheduled_share_lines(
    manifest: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], freeze: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    members = manifest["constituents"]
    if not isinstance(members, list) or not members or len(members) != manifest["constituent_issuer_count"]:
        raise ValueError("Eligible D2 roster has an invalid constituent count")
    if json_sha256(members) != manifest["constituents_sha256"]:
        raise ValueError("D2 roster constituent digest mismatch")
    by_ticker: dict[str, tuple[str, str]] = {}
    seen_issuers: set[str] = set()
    for member in members:
        issuer_id = member["issuer_id"]
        if not isinstance(issuer_id, str) or not _ISSUER.fullmatch(issuer_id) or issuer_id in seen_issuers:
            raise ValueError("D2 roster has an invalid or repeated permanent issuer identity")
        seen_issuers.add(issuer_id)
        for ticker in (member["primary_ticker"], *member["secondary_tickers"]):
            if not isinstance(ticker, str) or not _TICKER.fullmatch(ticker):
                raise ValueError("D2 roster has an invalid share-line ticker")
            canonical = ticker.replace(".", "-")
            if canonical in by_ticker:
                raise ValueError("D2 roster repeats a share-line ticker")
            by_ticker[canonical] = issuer_id, ticker
    if len(by_ticker) != manifest["total_active_share_lines"]:
        raise ValueError("D2 roster share-line count mismatch")
    targets: dict[tuple[str, str], set[str]] = {}
    rejected: list[dict[str, str]] = []
    for row in rows:
        ticker = str(row.get("ticker") or "").strip().upper()
        event_id = str(row.get("event_id") or "")
        identity = by_ticker.get(ticker.replace(".", "-"))
        if row.get("entry_session_date") != manifest["entry_session_date"] or identity is None:
            continue
        first_seen = _evidence_utc(row.get("relay_first_seen_at_utc"))
        if not event_id or first_seen is None or first_seen > freeze:
            rejected.append({"ticker": ticker, "event_id": event_id, "reason": "unverified_calendar_at_freeze"})
            continue
        targets.setdefault(identity, set()).add(event_id)
    return [
        {"issuer_id": issuer_id, "ticker": ticker, "event_ids": sorted(event_ids)}
        for (issuer_id, ticker), event_ids in sorted(targets.items(), key=lambda item: item[0][1])
    ], rejected


@dataclass(slots=True)
class _Leg:
    ticker: str
    feed: str
    sweep_id: str
    page_token: str | None = None
    status: str = "closing_deadline"
    attempts: list[dict[str, Any]] = field(default_factory=list)
    pages: list[_CapturePage] = field(default_factory=list)

    @property
    def provider_ticker(self) -> str:
        return self.ticker.replace("-", ".")

    @property
    def quote_field(self) -> str:
        return {"opra": "snapshots", "sip": "quotes", "reference": "option_contracts"}[self.feed]

    @property
    def category(self) -> str:
        return {"opra": "opra_snapshots", "sip": "sip_quotes", "reference": "option_reference"}[self.feed]

    def url(self, entry: date) -> str:
        if self.feed in {"opra", "reference"}:
            endpoint = f"{_OPRA_BASE}/{self.provider_ticker}"
            params = {
                "feed": self.feed, "limit": "1000",
                "expiration_date_gte": (entry + timedelta(days=1)).isoformat(),
                "expiration_date_lte": (entry + timedelta(days=_EXPIRY_DAYS)).isoformat(),
            }
            if self.feed == "reference":
                endpoint = ALPACA_OPTION_REFERENCE_ENDPOINT
                del params["feed"]
                params.update(underlying_symbols=self.provider_ticker, status="active", show_deliverables="true")
        else:
            endpoint = ALPACA_SIP_PROBE_ENDPOINT
            params = {"feed": self.feed, "symbols": self.provider_ticker}
        if self.page_token is not None:
            params["page_token"] = self.page_token
        return f"{endpoint}?{urlencode(params)}"


def _request_page(
    leg: _Leg, *, entry: date, request_at: datetime, deadline: datetime,
    client: MarketDataClient, clock: Callable[[], datetime],
) -> bool:
    url = leg.url(entry)
    attempt: dict[str, Any] = {"request_uri": redact_data_url(url), "request_utc": request_at.isoformat()}
    leg.attempts.append(attempt)
    try:
        status, raw = client.get(url, timeout=min(5.0, (deadline - request_at).total_seconds()))
    except (OSError, requests.RequestException):
        attempt["local_receipt_utc"] = clock().isoformat()
        leg.status = "provider_transport_error"
        return False

    receipt = clock()
    attempt.update(local_receipt_utc=receipt.isoformat(), http_status=status)
    if not request_at <= receipt <= deadline:
        leg.status = "receipt_outside_sweep_window"
        return False
    if status != 200:
        leg.status = f"provider_http_{status}"
        return False
    record = {
        **attempt,
        "request_uri": url,
        "entry_session_date": entry.isoformat(),
        "underlying_ticker": leg.ticker,
        "sweep_id": leg.sweep_id,
        "explicit_feed": leg.feed,
        "payload_bytes": raw,
    }
    page = _read_capture_page(record, url)
    if (
        page is None
        or page.payload.get("feed", leg.feed) != leg.feed
        or page.payload.get("delayed")
        or "delayed" in str(page.payload.get("status", "")).lower()
        or not isinstance(page.payload.get(leg.quote_field), list if leg.feed == "reference" else dict)
    ):
        leg.status = "invalid_provider_page"
        return False
    leg.pages.append(page)
    if page.next_token is not None:
        if not valid_page_token(page.next_token):
            leg.status = "invalid_pagination_token"
            return False
        if any(previous.request_token == page.next_token for previous in leg.pages):
            leg.status = "pagination_token_cycle"
            return False
        leg.page_token = page.next_token
        return True
    if leg.feed == "reference":
        leg.status = "captured" if any(item.payload["option_contracts"] for item in leg.pages) else "empty_reference"
        return False
    complete = _complete_capture_sweep(leg.pages, quote_field=leg.quote_field, explicit_sweep_id=True)
    if not complete:
        leg.status = "inconsistent_provider_pages"
    elif leg.feed == "sip":
        quotes = {symbol for item in complete for symbol in item.payload["quotes"]}
        leg.status = (
            "response_symbols_do_not_match_request" if quotes - {leg.provider_ticker}
            else "captured" if quotes else "empty_sip_quote"
        )
    else:
        leg.status = "captured" if any(item.payload["snapshots"] for item in complete) else "empty_opra_snapshots"
    return False


def _capture_sweep(
    *, targets: Sequence[Mapping[str, Any]], name: str, entry: date, start: datetime,
    deadline: datetime, request_not_before: datetime, min_request_spacing: timedelta, client: MarketDataClient,
    clock: Callable[[], datetime], sleep: Callable[[float], None], feeds: Sequence[str] = ("sip", "opra"),
) -> tuple[list[_Leg], datetime]:
    legs = [_Leg(target["ticker"], feed, name) for target in targets for feed in feeds]
    pending = deque(legs)
    next_request = max(start, request_not_before)
    while pending:
        if next_request >= deadline:
            break
        now = clock()
        if now < next_request:
            sleep((next_request - now).total_seconds())
            now = clock()
        if now < next_request or now >= deadline:
            break
        leg = pending.popleft()
        if _request_page(leg, entry=entry, request_at=now, deadline=deadline, client=client, clock=clock):
            pending.append(leg)
        next_request = now + min_request_spacing
    return legs, next_request


def _report_attempts(leg: _Leg, *, retain_raw: bool) -> list[dict[str, Any]]:
    if retain_raw:
        return leg.attempts
    fields = {"request_utc", "local_receipt_utc", "http_status"}
    return [{key: value for key, value in attempt.items() if key in fields} for attempt in leg.attempts]


def _report_leg(
    leg: _Leg, *, archive_dir: Path | None, d3_signoff: Mapping[str, Any] | None,
    window_start: datetime, anchor: datetime,
) -> dict[str, Any]:
    receipts = []
    exchange_clocks: list[datetime] = []
    window_quote_count = 0
    anchor_quote_count = 0
    if leg.status in {"captured", "empty_sip_quote", "empty_opra_snapshots"}:
        for index, page in enumerate(leg.pages):
            assert page.raw_bytes is not None
            if archive_dir is not None:
                receipt = archive_raw_capture_payload(
                    archive_dir=archive_dir,
                    category=leg.category,
                    record_id=f"{leg.sweep_id}-{leg.ticker}-{index:04d}",
                    raw_bytes=page.raw_bytes,
                    local_receipt_utc=page.received_at,
                    request_uri=page.request_uri,
                    d3_signoff=d3_signoff,
                    request_utc=_evidence_utc(page.record["request_utc"]),
                )
                receipts.append(receipt)
            for symbol, node in page.payload[leg.quote_field].items():
                if leg.feed == "sip" and symbol != leg.provider_ticker:
                    continue
                quote = node.get("latestQuote") if leg.feed == "opra" and isinstance(node, dict) else node
                stamp = _evidence_utc(quote.get("t")) if isinstance(quote, dict) else None
                if stamp is not None:
                    exchange_clocks.append(stamp)
                    window_quote_count += int(window_start <= stamp <= page.received_at)
                    anchor_quote_count += int(anchor <= stamp <= page.received_at)
    return {
        "ticker": leg.ticker,
        "provider_ticker": leg.provider_ticker,
        "feed": leg.feed,
        "sweep_id": leg.sweep_id,
        "status": leg.status,
        "attempts": _report_attempts(leg, retain_raw=archive_dir is not None),
        "receipts": receipts,
        "response_pages": len(leg.pages),
        "earliest_exchange_quote_utc": min(exchange_clocks).isoformat() if exchange_clocks else None,
        "latest_exchange_quote_utc": max(exchange_clocks).isoformat() if exchange_clocks else None,
        "exchange_quotes_in_closing_window": window_quote_count,
        "exchange_quotes_in_anchor_minute": anchor_quote_count,
    }


def _report_reference(leg: _Leg, directory: Path | None) -> dict[str, Any]:
    receipts = []
    if directory is not None and leg.status in {"captured", "empty_reference"}:
        category = directory / leg.category
        category.mkdir(exist_ok=True)
        for index, page in enumerate(leg.pages):
            assert page.raw_bytes is not None
            name = f"{leg.ticker}-{index:04d}.json"
            payload_path = category / name
            with payload_path.open("xb") as file:
                file.write(page.raw_bytes)
            receipts.append({
                "category": leg.category,
                "payload_filename": name,
                "payload_sha256": bytes_sha256(page.raw_bytes),
                "request_uri": redact_data_url(page.request_uri),
                "request_utc": page.record["request_utc"],
                "local_receipt_utc": page.received_at.isoformat(),
            })
    return {
        "ticker": leg.ticker, "status": leg.status, "response_pages": len(leg.pages),
        "attempts": _report_attempts(leg, retain_raw=directory is not None), "receipts": receipts,
    }


def _verified_references(leg: _Leg, issuer_id: str) -> dict[str, OptionContractSpec]:
    if leg.status != "captured":
        return {}
    rows_by_symbol: dict[str, dict[str, Any]] = {}
    ids_by_symbol: dict[Any, str] = {}
    underlying_id: str | None = None
    specs = {}
    for page in leg.pages:
        for row in page.payload["option_contracts"]:
            if not isinstance(row, dict):
                continue
            symbol = row.get("symbol")
            if not isinstance(symbol, str):
                continue
            if rows_by_symbol.setdefault(symbol, row) != row:
                return {}
            spec = standard_reference_spec(row, leg.provider_ticker, issuer_id)
            if spec is None:
                continue
            if underlying_id is not None and row["underlying_asset_id"] != underlying_id:
                return {}
            underlying_id = row["underlying_asset_id"]
            if ids_by_symbol.setdefault(row["id"], symbol) != symbol:
                return {}
            specs[symbol] = spec
    return specs


def _qualify_market_quotes(
    targets: Sequence[Mapping[str, Any]], legs: Sequence[_Leg], references: Sequence[_Leg],
    window: OvernightEventWindow, *, retain_raw: bool,
) -> list[dict[str, Any]]:
    reports = []
    reference_by_ticker = {leg.ticker: leg for leg in references}
    for target in targets:
        ticker = target["ticker"]
        issuer_id = target["issuer_id"]
        reference = reference_by_ticker.get(ticker)
        specs = _verified_references(reference, issuer_id) if reference is not None else {}
        option_quotes: list[OptionQuoteSnapshot] = []
        spot_quotes: list[UnderlyingSpotObservation] = []
        malformed_pages = 0
        for leg in legs:
            if leg.ticker != ticker or leg.status != "captured":
                continue
            for page in leg.pages:
                assert page.raw_bytes is not None
                try:
                    if leg.feed == "opra":
                        quotes, _ = parse_alpaca_opra_snapshot_payload(
                            page.raw_bytes, expected_underlying=leg.provider_ticker, underlying_issuer_id=issuer_id,
                            local_receipt_utc=page.received_at, explicit_feed="opra", verified_contracts_by_symbol=specs,
                        )
                        option_quotes.extend(quote for quote in quotes if quote.contract.contract_symbol in specs)
                    else:
                        spots, _ = parse_alpaca_sip_quotes_payload(
                            page.raw_bytes, issuer_id_by_ticker={leg.provider_ticker: issuer_id},
                            local_receipt_utc=page.received_at, explicit_feed="sip",
                        )
                        spot_quotes.extend(spots)
                except (TypeError, ValueError, AttributeError, OverflowError):
                    malformed_pages += 1
        reason = "unverified_contract_reference" if not specs else "no_option_quotes_with_verified_contract"
        # Market evidence uses a strict exchange-close cutoff. Release confirmation is downstream.
        status, selection = evaluate_straddle_quotes(
            window, window.prior_session_close_utc, option_quotes, spot_quotes,
            FeatureConfig(require_prospective_local_receipt=True),
            ticker=ticker.replace("-", "."), issuer_id=issuer_id, no_quotes_reason=reason,
        )
        if not retain_raw:
            selection = {key: value for key, value in selection.items() if key in _DERIVED_SELECTION_FIELDS}
        reports.append({
            **target,
            "status": status,
            "market_quotes_qualified": status == "valid",
            "verified_reference_contracts": len(specs),
            "malformed_quote_pages": malformed_pages,
            "selection": selection if status == "valid" else None,
        })
    return reports


def _request_budget(
    targets: int, maximum_per_minute: int, configured_at: datetime, window: OvernightEventWindow,
) -> dict[str, int | bool]:
    """Lower bound on required calls and upper bound on available starts, excluding latency."""
    starts = max(configured_at, window.option_window_start_utc)
    anchor = window.prior_session_close_utc - timedelta(minutes=1)
    pre_anchor_seconds = max(0.0, (anchor - starts).total_seconds())
    anchor_seconds = max(0.0, (window.prior_session_close_utc - max(starts, anchor)).total_seconds())
    reference_seconds = max(0.0, (window.option_window_start_utc - configured_at).total_seconds())
    anchor_slots = math.ceil(anchor_seconds * maximum_per_minute / 60)
    return {
        "configured_requests_per_minute": maximum_per_minute,
        "root_quote_requests_per_sweep": 2 * targets,
        "root_reference_requests": targets,
        "maximum_pre_anchor_request_slots": math.ceil(pre_anchor_seconds * maximum_per_minute / 60),
        "maximum_anchor_request_slots": anchor_slots,
        "maximum_reference_request_slots": math.ceil(reference_seconds * maximum_per_minute / 60),
        "anchor_can_start_all_root_requests_before_latency": 2 * targets <= anchor_slots,
    }


def run_live_closing_window(
    *,
    entry_session_date: date,
    d2_decision_path: Path,
    expected_d2_decision_sha256: str,
    calendar_rows: Sequence[Mapping[str, Any]],
    d3_signoff: Mapping[str, Any] | None,
    output_dir: Path,
    lease_path: Path,
    client: MarketDataClient,
    max_requests_per_minute: int,
    reference_client: MarketDataClient | None = None,
    capture_mode: str = "raw",
    clock: Callable[[], datetime] = _utc_now,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Capture scheduled share lines across the D2 roster and publish immutable evidence."""
    if capture_mode not in {"raw", "derived"}:
        raise ValueError("Closing capture mode must be raw or derived")
    retain_raw = capture_mode == "raw"
    if retain_raw:
        d3_status = assert_live_capture_authorized(d3_signoff, target_url=ALPACA_SIP_PROBE_ENDPOINT)
    else:
        if d3_signoff is not None:
            raise ValueError("Derived capture does not take a D3 raw signoff document")
        d3_status = evaluate_d3_signoff(None)
    if type(max_requests_per_minute) is not int or max_requests_per_minute <= 0:
        raise ValueError("The configured request budget must be a positive integer")
    window = resolve_overnight_window(entry_session_date)
    close = window.prior_session_close_utc
    anchor = close - timedelta(seconds=60)
    freeze = close - timedelta(minutes=20)
    if not freeze <= clock() < close:
        raise ValueError("Live transport must be started between the dated D2 freeze and prior XNYS close")
    decision = d2_decision_path.read_bytes()
    if bytes_sha256(decision) != expected_d2_decision_sha256:
        raise ValueError("D2 decision bytes changed after scheduler verification")
    manifest = read_session_decision(d2_decision_path, decision, entry_session_date)
    if (
        manifest.get("eligible_for_live_capture") is not True
        or manifest.get("schema_version") != PROSPECTIVE_MANIFEST_SCHEMA_VERSION
        or manifest.get("prior_session_date") != window.prior_session_date.isoformat()
        or _evidence_utc(manifest.get("freeze_cutoff_utc")) != freeze
        or _evidence_utc(manifest.get("prior_session_close_utc")) != close
        or _evidence_utc(manifest.get("decision_cutoff_utc")) != window.decision_cutoff_utc
    ):
        raise ValueError("No matching eligible D2 roster for this XNYS closing window")
    targets, rejected = _scheduled_share_lines(manifest, calendar_rows, freeze)
    calendar_rows_sha256 = json_sha256([dict(row) for row in calendar_rows])
    output = _collector_path(output_dir)
    generation = output / entry_session_date.isoformat()
    spacing = timedelta(seconds=60 / max_requests_per_minute)
    with catalyst_lab_collector_lease(lease_path), _collector_output_lease(output):
        if generation.exists():
            raise FileExistsError(f"Closing capture generation already exists for {entry_session_date}")
        budget = _request_budget(len(targets), max_requests_per_minute, clock(), window)
        results = []
        references: list[_Leg] = []
        if targets:
            request_not_before = window.option_window_start_utc
            if reference_client is not None:
                references, request_not_before = _capture_sweep(
                    targets=targets, name="reference", entry=entry_session_date, start=freeze,
                    deadline=window.option_window_start_utc, request_not_before=freeze,
                    min_request_spacing=spacing, client=reference_client, clock=clock, sleep=sleep, feeds=("reference",),
                )
            for name, start, deadline in (
                ("window", window.option_window_start_utc, anchor),
                ("anchor", anchor, close),
            ):
                legs, request_not_before = _capture_sweep(
                    targets=targets, name=name, entry=entry_session_date, start=start,
                    deadline=deadline, request_not_before=request_not_before,
                    min_request_spacing=spacing, client=client, clock=clock, sleep=sleep,
                )
                results.extend(legs)
        d3_terms = d3_status.to_dict()
        coverage = {
            "schema_version": "catalyst_model_lab.closing_market_transport.v1",
            "entry_session_date": entry_session_date.isoformat(),
            "clock_finished_utc": clock().isoformat(),
            "prior_session_date": window.prior_session_date.isoformat(),
            "closing_capture_start_utc": window.option_window_start_utc.isoformat(),
            "closing_anchor_earliest_utc": anchor.isoformat(),
            "prior_session_close_utc": close.isoformat(),
            "d2_decision_sha256": expected_d2_decision_sha256,
            "manifest_sha256": manifest["manifest_sha256"],
            "manifest_issuer_count": manifest["constituent_issuer_count"],
            "calendar_rows_sha256": calendar_rows_sha256,
            "capture_targets": targets,
            "rejected_calendar_rows": rejected,
            "d3_gate_status": d3_terms,
            "capture_mode": capture_mode,
            "raw_retention_enabled": retain_raw,
            "formal_w6_raw_evidence": retain_raw,
            "broker_enabled": BROKER_ENABLED,
            "request_budget": budget,
            "transport_only": True,
            "market_quote_qualification": _qualify_market_quotes(
                targets, results, references, window, retain_raw=retain_raw,
            ),
        }
        with TemporaryDirectory(prefix=".closing-market-", dir=output) as temp:
            staged = Path(temp) / "generation"
            staged.mkdir()
            archive_dir = staged if retain_raw else None
            coverage["feed_results"] = [
                _report_leg(
                    leg, archive_dir=archive_dir, d3_signoff=d3_signoff, window_start=window.option_window_start_utc,
                    anchor=anchor,
                )
                for leg in results
            ]
            coverage["reference_results"] = [_report_reference(leg, archive_dir) for leg in references]
            coverage["coverage_sha256"] = json_sha256(coverage)
            write_artifact(staged / "coverage.json", coverage)
            staged.rename(generation)
    return coverage
