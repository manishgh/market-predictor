"""Broker-disabled offline prospective collector, relay consumer, and 20-session coverage check (W5b / D2-D3).

Implements:
1. Hard broker-disabled endpoint guard (`BROKER_ENABLED = False`; rejects any order/position/account URL).
2. Independent `D3` pre-capture sign-off gate (`Gate D3-1` live `feed=opra` + `feed=sip` verification and
   `Gate D3-2` raw-quote local retention/replay rights), blocking live polling until both gates are confirmed.
3. Raw payload archiver (SHA-256 receipted, credential-free) and strict parsers for Alpaca `feed=opra`
   option chain snapshots (rejecting `feed=indicative` and OCC adjusted roots) and `feed=sip` equity NBBO.
4. Read-only TradingFlow news/calendar relay consumer preserving every scheduled S&P 500 event in the
   denominator (including missing-quote names, unconfirmed calendar rows, and `< 5`-candidate sessions).
5. Outcome-blind `N = 1` first-event verification and `20`-session S&P 500 coverage-check evaluator (`D2`).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse, urlsplit, urlunsplit

import exchange_calendars as xcals

from market_predictor.catalyst_model_lab.archive_audit import (
    resolve_default_mp_root,
    resolve_default_tf_root,
)
from market_predictor.catalyst_model_lab.calendar_clock import (
    ensure_utc,
    is_xnys_session,
    parse_utc_timestamp,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.historical_cohort import (
    _PREVIEW_OR_COMMENTARY_HEADLINE_RE,
    _is_direct_issuer_actual_release_headline,
    _tokens_from_company_name,
)
from market_predictor.catalyst_model_lab.prospective_manifest import (
    ProspectiveSp500Manifest,
    build_sp500_prospective_manifests_for_sessions,
)
from market_predictor.catalyst_model_lab.schemas import (
    CorporateAction,
    EarningsEvent,
    EventFeatureRow,
    FeatureConfig,
    HeadlineRevision,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_feature_rows

PROSPECTIVE_COVERAGE_SCHEMA_VERSION: Final = "catalyst_model_lab.prospective_coverage_check.v1"
BROKER_ENABLED: Final[bool] = False
ALPACA_OPRA_PROBE_ENDPOINT: Final = "https://data.alpaca.markets/v1beta1/options/quotes/latest"
ALPACA_SIP_PROBE_ENDPOINT: Final = "https://data.alpaca.markets/v2/stocks/quotes/latest"
MAX_PROBE_QUOTE_AGE_SECONDS: Final = 300.0
_SENSITIVE_QUERY_KEY_RE: Final = re.compile(r"(key|secret|token|pass|auth|sig)", re.IGNORECASE)

_FORBIDDEN_BROKER_HOSTS: Final = frozenset(
    {
        "api.alpaca.markets",
        "paper-api.alpaca.markets",
        "broker-api.alpaca.markets",
        "broker-api.sandbox.alpaca.markets",
    }
)

_FORBIDDEN_BROKER_PATH_FRAGMENTS: Final = (
    "/v2/orders",
    "/v2/positions",
    "/v2/account",
    "/v2/watchlists",
    "/v2/portfolio",
    "/v1/trading",
    "/orders",
    "/positions",
)

# Forbidden outcome fields during the outcome-blind D2 20-session coverage check
_FORBIDDEN_OUTCOME_KEYS: Final = frozenset(
    {
        "outcomes",
        "returns",
        "exit_bars",
        "exit_10d_close",
        "future_excess_return",
        "future_excess_return_10d_vs_spy",
        "realized_pnl",
    }
)

# Standard 21-char padded OR compact OCC symbol: e.g. "AAPL  261016C00200000" or "BRK.B261016P00450500" or adjusted "O1261016C00070000"
_OCC_SYMBOL_RE: Final = re.compile(r"^([A-Z.]{1,6}?)([0-9]*)\s*([0-9]{2})([0-9]{2})([0-9]{2})([CP])([0-9]{8})$")

_SEC_ITEM_TOKEN_RE: Final = re.compile(r"^[0-9]{1,2}\.[0-9]{2}$")

# Prospective general-relay guard: headline must explicitly report financial/earnings results
# AND must not be an investor-conference, fireside-chat, scheduling, or dividend-only notice.
_PROSPECTIVE_EARNINGS_RESULTS_TERM_RE: Final = re.compile(
    r"\b(?:"
    r"q[1-4]\b|"
    r"(?:first|second|third|fourth)[\s\-]quarter|"
    r"quarterly\s+(?:results|earnings|financial|revenue|eps)|"
    r"fiscal\s+(?:20[0-9]{2}\s+)?(?:q[1-4]|results|earnings)|"
    r"full[\s\-]year\s+(?:results|earnings)|"
    r"earnings\s+(?:release|results|beat|beats|miss|misses|insights|surprise|conference\s+call)|"
    r"eps\b|earnings\s+per\s+share|"
    r"preliminary\s+(?:q[1-4]|quarterly|fiscal|full[\s\-]year|results|earnings|revenue|sales|eps)"
    r")",
    re.IGNORECASE,
)

_PROSPECTIVE_NON_EARNINGS_NOTICE_RE: Final = re.compile(
    r"\b(?:"
    r"investor\s+conference|fireside\s+chat|non[\s\-]deal\s+roadshow|"
    r"to\s+participate\s+in|participates?\s+in|participation\s+(?:in|at)|"
    r"to\s+present\s+at|presents?\s+at|presentation\s+at|"
    r"upcoming\s+conference|conference\s+presentation|"
    r"schedules?\s+(?:q[1-4]|first|second|third|fourth|quarterly|fiscal|earnings|conference\s+call|webcast)|"
    r"sets?\s+date\s+for|announces?\s+(?:date\s+for|q[1-4]\s+[0-9]{4}\s+earnings\s+release\s+date|conference\s+call\s+date)|"
    r"to\s+host\s+(?:q[1-4]|quarterly|earnings|conference\s+call|webcast)|"
    r"webcast\s+(?:alert|notice|reminder)|"
    r"declares?\s+(?:regular\s+)?(?:quarterly\s+|monthly\s+|annual\s+|special\s+)?(?:cash\s+)?dividend"
    r")\b",
    re.IGNORECASE,
)


def _strict_int(value: Any) -> int | None:
    return value if type(value) is int else None


def _strict_bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _strict_number(value: Any) -> float | None:
    if type(value) in (int, float):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    return None


def _parse_sec_8k_item_202(filing_row: dict[str, Any]) -> tuple[bool, str]:
    """Return `(True, normalized_items_str)` iff `filing_row` is an 8-K with explicit, parsed Item `2.02`."""
    if "form_type" in filing_row and filing_row["form_type"] is not None:
        ft = filing_row["form_type"]
        if not isinstance(ft, str) or ft.strip().upper() not in ("8-K", "8-K/A"):
            return False, ""

    if "item_codes" not in filing_row or filing_row["item_codes"] is None:
        return False, ""

    raw_ic = filing_row["item_codes"]
    raw_parts: list[str] = []
    if isinstance(raw_ic, str):
        cleaned = re.sub(r"\bitem\s+", "", raw_ic.strip(), flags=re.IGNORECASE)
        raw_parts = [p for p in re.split(r"[,;\s|]+", cleaned) if p]
    elif isinstance(raw_ic, (list, tuple)) and all(isinstance(x, str) for x in raw_ic):
        for elem in raw_ic:
            cleaned = re.sub(r"\bitem\s+", "", elem.strip(), flags=re.IGNORECASE)
            raw_parts.extend(p for p in re.split(r"[,;\s|]+", cleaned) if p)
    else:
        return False, ""

    if not raw_parts:
        return False, ""

    normalized: list[str] = []
    for tok in raw_parts:
        if not _SEC_ITEM_TOKEN_RE.match(tok):
            return False, ""
        if tok not in normalized:
            normalized.append(tok)

    if "2.02" not in normalized:
        return False, ""
    return True, ",".join(normalized)


def _is_prospective_earnings_release_wire(
    headline: str,
    *,
    tickers: tuple[str, ...],
    issuer_tokens: frozenset[str],
) -> bool:
    """Return True iff general-relay `headline` is genuine direct-issuer earnings release evidence."""
    text = headline.strip()
    if not text:
        return False
    if _PREVIEW_OR_COMMENTARY_HEADLINE_RE.search(text):
        return False
    if _PROSPECTIVE_NON_EARNINGS_NOTICE_RE.search(text):
        return False
    if not _PROSPECTIVE_EARNINGS_RESULTS_TERM_RE.search(text):
        return False
    return any(_is_direct_issuer_actual_release_headline(text, ticker=tk, issuer_tokens=issuer_tokens) for tk in tickers)


class BrokerDisabledError(PermissionError):
    """Raised whenever any trading, order, account, or broker endpoint is requested."""


class LiveCaptureBlockedError(PermissionError):
    """Raised when live network capture is attempted before both D3-1 and D3-2 gates are verified."""


class OutcomeBlindnessViolationError(ValueError):
    """Raised if outcome/return columns are supplied to the outcome-blind D2 coverage check."""


@dataclass(frozen=True, slots=True)
class D3GateEvaluation:
    """Independent evaluation of Owner Decision D3 technical entitlement and retention-terms gates."""

    gate_d3_1_technical_entitlement_passed: bool
    gate_d3_2_retention_terms_passed: bool
    live_capture_authorized: bool
    retention_limit_days: int | str | None
    blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "broker_enabled": BROKER_ENABLED,
            "gate_d3_1_technical_entitlement_passed": self.gate_d3_1_technical_entitlement_passed,
            "gate_d3_2_retention_terms_passed": self.gate_d3_2_retention_terms_passed,
            "live_capture_authorized": self.live_capture_authorized,
            "retention_limit_days": self.retention_limit_days,
            "blockers": list(self.blockers),
        }


def assert_broker_disabled_endpoint(url: str) -> None:
    """Enforce hard broker-disabled boundary (`D3` & `PLAN.md`): zero order, account, or trading endpoints."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path_low = (parsed.path or "").lower()
    if host in _FORBIDDEN_BROKER_HOSTS:
        raise BrokerDisabledError(f"Broker host {host!r} is strictly disabled in Catalyst Model Lab")
    for frag in _FORBIDDEN_BROKER_PATH_FRAGMENTS:
        if frag in path_low:
            raise BrokerDisabledError(f"Broker/trading path {parsed.path!r} is strictly disabled in Catalyst Model Lab")
    if parsed.scheme not in ("https", "http", "file", ""):
        if parsed.scheme in ("wss", "ws") and "news" in path_low:
            raise BrokerDisabledError(
                "Competing Alpaca news WebSocket connections are forbidden; consume TradingFlow's single-owner relay read-only"
            )
        raise BrokerDisabledError(f"Unsupported endpoint scheme {parsed.scheme!r}")


def redact_data_url(raw_url: str) -> str:
    """Keep data-request provenance while stripping credentials."""
    try:
        parts = urlsplit(raw_url.strip())
        host = parts.hostname or ""
        if parts.port is not None:
            host = f"{host}:{parts.port}"
    except ValueError:
        return ""
    query = urlencode(
        [(key, "REDACTED" if _SENSITIVE_QUERY_KEY_RE.search(key) else value)
         for key, value in parse_qsl(parts.query, keep_blank_values=True)],
        safe=",",
    )
    return urlunsplit((parts.scheme, host, parts.path, query, ""))


def _evidence_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, (str, datetime)):
        return None
    try:
        return parse_utc_timestamp(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def _probe_leg(
    leg: Mapping[str, Any],
    *,
    feed: str,
    endpoint: str,
    symbols: tuple[str, ...],
    max_quote_age_seconds: float,
) -> tuple[dict[str, Any], list[str]]:
    raw_url = str(leg.get("request_url") or "")
    summary: dict[str, Any] = {
        "request_url": redact_data_url(raw_url),
        "http_status": leg.get("http_status"),
        "passed": False,
    }

    def reject(reason: str) -> tuple[dict[str, Any], list[str]]:
        return summary, [f"{feed}_{reason}"]

    try:
        request = urlsplit(raw_url)
        expected = urlsplit(endpoint)
        endpoint_ok = (
            request.scheme == expected.scheme
            and request.hostname == expected.hostname
            and request.port in (None, 443)
            and request.path == expected.path
            and request.username is None
            and request.password is None
            and not request.fragment
        )
    except ValueError:
        endpoint_ok = False
    if not endpoint_ok:
        return reject("invalid_probe_endpoint")
    assert_broker_disabled_endpoint(raw_url)

    query = parse_qs(request.query, keep_blank_values=True)
    if query.get("feed") != [feed] or "page_token" in query:
        return reject("invalid_requested_feed_or_page")
    requested_symbols = query.get("symbols", [])
    if len(requested_symbols) != 1 or sorted(requested_symbols[0].split(",")) != sorted(symbols):
        return reject("invalid_requested_symbols")
    summary["requested_feed"] = feed
    if _strict_int(leg.get("http_status")) != 200:
        return reject("http_status_not_successful")

    req = _evidence_utc(leg.get("request_utc"))
    rec = _evidence_utc(leg.get("receipt_utc"))
    if req is None or rec is None or rec < req:
        return reject("invalid_request_or_receipt_utc")
    if not is_xnys_session(req.date()):
        return reject("outside_xnys_session")
    win = resolve_overnight_window(req.date())
    if not win.entry_session_open_utc <= req <= rec < win.entry_session_close_utc:
        return reject("outside_xnys_session")
    summary.update(request_utc=req.isoformat(), receipt_utc=rec.isoformat())

    if feed == "opra":
        contract = parse_occ_contract_symbol(symbols[0])
        if (
            contract is None
            or contract.contract_symbol != symbols[0]
            or not contract.is_standard
            or contract.expiration_date < req.date()
        ):
            return reject("invalid_or_expired_occ_symbol")
        listing = leg.get("contract_listing")
        if not isinstance(listing, Mapping):
            return reject("missing_contract_listing")
        listed_at = _evidence_utc(listing.get("observed_at_utc"))
        if (
            listing.get("symbol") != contract.contract_symbol
            or listing.get("expiration_date") != contract.expiration_date.isoformat()
            or listing.get("status") != "active"
            or listed_at is None
            or listed_at > req
        ):
            return reject("unverified_contract_listing")

    body = leg.get("payload")
    if not isinstance(body, Mapping):
        return reject("empty_or_non_object_payload")
    for metadata in (body.get("feed"), leg.get("feed_returned")):
        if metadata is not None and str(metadata).strip().lower() != feed:
            return reject(f"disqualified_feed_{str(metadata).strip().lower() or 'empty'}")
    if body.get("feed") is not None or leg.get("feed_returned") is not None:
        summary["feed_returned"] = feed
    if body.get("delayed") or "delayed" in str(body.get("status") or "").lower():
        return reject("delayed_feed_response")
    quotes = body.get("quotes")
    if not isinstance(quotes, Mapping):
        return reject("empty_quotes_map")
    if set(quotes) != set(symbols):
        return reject("response_symbols_do_not_match_request")

    verified: dict[str, Any] = {}
    for sym in symbols:
        quote = quotes[sym]
        if not isinstance(quote, Mapping):
            return reject(f"malformed_quote_fields_{sym}")
        bid, ask = (_strict_number(quote.get(key)) for key in ("bp", "ap"))
        bid_size, ask_size = (_strict_number(quote.get(key)) for key in ("bs", "as"))
        stamp = _evidence_utc(quote.get("t"))
        if stamp is None or not win.entry_session_open_utc <= stamp <= rec:
            return reject(f"invalid_quote_clock_{sym}")
        age = (rec - stamp).total_seconds()
        if age > max_quote_age_seconds:
            return reject(f"stale_quote_{sym}")
        if bid is None or ask is None or bid_size is None or ask_size is None or not (
            0 < bid < ask and bid_size > 0 and ask_size > 0
        ):
            return reject(f"non_positive_or_crossed_quote_{sym}")
        verified[sym] = {
            "bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size,
            "quote_utc": stamp.isoformat(), "quote_age_seconds": round(age, 3),
        }
    summary.update(passed=True, verified_symbols=verified)
    return summary, []


def _evaluate_d3_probe_legs(
    opra_probe: Mapping[str, Any],
    sip_probe: Mapping[str, Any],
    max_quote_age_seconds: float = MAX_PROBE_QUOTE_AGE_SECONDS,
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]:
    if not 0 < max_quote_age_seconds <= MAX_PROBE_QUOTE_AGE_SECONDS:
        raise ValueError(f"max_quote_age_seconds must be in (0, {MAX_PROBE_QUOTE_AGE_SECONDS:g}]")
    opra, opra_blockers = _probe_leg(
        opra_probe, feed="opra", endpoint=ALPACA_OPRA_PROBE_ENDPOINT,
        symbols=(str(opra_probe.get("occ_symbol") or ""),), max_quote_age_seconds=max_quote_age_seconds,
    )
    contract = parse_occ_contract_symbol(str(opra_probe.get("occ_symbol") or ""))
    underlying = contract.underlying_ticker if contract else ""
    sip_symbols = ("SPY",) if underlying == "SPY" else ("SPY", underlying)
    sip, sip_blockers = _probe_leg(
        sip_probe, feed="sip", endpoint=ALPACA_SIP_PROBE_ENDPOINT,
        symbols=sip_symbols, max_quote_age_seconds=max_quote_age_seconds,
    )
    blockers = [*opra_blockers, *sip_blockers]
    if opra["passed"] and sip["passed"] and opra["request_utc"][:10] != sip["request_utc"][:10]:
        blockers.append("opra_sip_probe_session_mismatch")
    return opra, sip, tuple(blockers)


def _evaluate_retention_terms(terms: Mapping[str, Any]) -> tuple[bool, int | str | None]:
    days = terms.get("retention_limit_days")
    valid_days: int | str | None
    if days == "unlimited_local":
        valid_days = "unlimited_local"
    else:
        parsed_days = _strict_int(days)
        valid_days = parsed_days if parsed_days is not None and parsed_days > 0 else None
    feeds = terms.get("feeds")
    users = terms.get("permitted_users")
    approved = (
        terms.get("owner_approved") is True
        and isinstance(feeds, list)
        and len(feeds) == 2
        and "opra" in feeds
        and "sip" in feeds
        and isinstance(users, list)
        and bool(users)
        and all(isinstance(user, str) and user.strip() for user in users)
        and terms.get("automated_local_retention_permitted") is True
        and terms.get("research_replay_permitted") is True
        and terms.get("storage_boundary") == "local_workstation_only"
        and valid_days is not None
        and all(
            isinstance(terms.get(field), str) and str(terms[field]).strip()
            for field in ("agreement_version", "subscriber_class", "deletion_obligations")
        )
    )
    return approved, valid_days


def evaluate_d3_signoff(raw: Mapping[str, Any] | None) -> D3GateEvaluation:
    """Independently evaluate Gate D3-1 (`opra` + `sip`) and Gate D3-2 (local retention & replay rights)."""
    if not raw or not isinstance(raw, Mapping):
        return D3GateEvaluation(
            gate_d3_1_technical_entitlement_passed=False,
            gate_d3_2_retention_terms_passed=False,
            live_capture_authorized=False,
            retention_limit_days=None,
            blockers=("missing_d3_signoff_document",),
        )

    blockers: list[str] = []
    raw_g1 = raw.get("gate_d3_1")
    raw_g2 = raw.get("gate_d3_2")
    g1 = raw_g1 if isinstance(raw_g1, Mapping) else {}
    g2 = raw_g2 if isinstance(raw_g2, Mapping) else {}
    opra, sip = g1.get("opra_probe"), g1.get("sip_probe")
    opra_result, sip_result, probe_blockers = _evaluate_d3_probe_legs(
        opra if isinstance(opra, Mapping) else {},
        sip if isinstance(sip, Mapping) else {},
    )
    if not opra_result["passed"]:
        blockers.append("gate_d3_1_opra_live_quote_unconfirmed")
    if not sip_result["passed"]:
        blockers.append("gate_d3_1_sip_live_nbbo_unconfirmed")
    d3_1_passed = not probe_blockers
    if opra is not None or sip is not None:
        blockers.extend(probe_blockers)

    d3_2_passed, ret_days = _evaluate_retention_terms(g2)
    if not d3_2_passed:
        blockers.append("gate_d3_2_retention_and_replay_terms_unconfirmed")

    return D3GateEvaluation(
        gate_d3_1_technical_entitlement_passed=d3_1_passed,
        gate_d3_2_retention_terms_passed=d3_2_passed,
        live_capture_authorized=bool(d3_1_passed and d3_2_passed),
        retention_limit_days=ret_days,
        blockers=tuple(blockers),
    )


def assert_live_capture_authorized(d3_doc: Mapping[str, Any] | None, *, target_url: str) -> D3GateEvaluation:
    """Enforce both broker-disabled and D3 sign-off checks before any live network polling."""
    assert_broker_disabled_endpoint(target_url)
    status = evaluate_d3_signoff(d3_doc)
    if not status.live_capture_authorized:
        raise LiveCaptureBlockedError(f"Live capture is blocked under Owner Decision D3 ({', '.join(status.blockers)})")
    return status


def _is_raw_capture_request(request_uri: str, *, category: str) -> bool:
    request = urlsplit(request_uri)
    if request.scheme != "https" or request.hostname != "data.alpaca.markets" or request.port not in (None, 443):
        return False
    requested_feed = parse_qs(request.query, keep_blank_values=True).get("feed")
    if category == "opra_snapshots":
        return requested_feed == ["opra"] and bool(re.fullmatch(r"/v1beta1/options/snapshots(?:/[A-Z0-9.]+)?", request.path))
    if category == "sip_quotes":
        return requested_feed == ["sip"] and request.path in ("/v2/stocks/quotes", "/v2/stocks/quotes/latest")
    return False


def archive_raw_capture_payload(
    *,
    archive_dir: Path,
    category: str,
    record_id: str,
    raw_bytes: bytes,
    local_receipt_utc: datetime,
    request_uri: str,
    d3_signoff: Mapping[str, Any] | None = None,
    request_utc: datetime | None = None,
) -> dict[str, Any]:
    """Persist raw response bytes + credential-free SHA-256 receipt sidecar prior to parsing."""
    assert_live_capture_authorized(d3_signoff, target_url=request_uri)
    if not _is_raw_capture_request(request_uri, category=category):
        raise ValueError(f"Raw capture request does not match an authorized market-data feed for {category!r}")
    safe_cat = re.sub(r"[^a-zA-Z0-9_\-]", "_", category)
    safe_id = re.sub(r"[^a-zA-Z0-9_.\-]", "_", record_id)
    cat_dir = archive_dir / safe_cat
    cat_dir.mkdir(parents=True, exist_ok=True)

    payload_sha = bytes_sha256(raw_bytes)
    payload_file = cat_dir / f"{safe_id}.json"
    receipt_file = cat_dir / f"{safe_id}.receipt.json"

    receipt = {
        "category": safe_cat,
        "record_id": record_id,
        "request_uri": redact_data_url(request_uri),
        "local_receipt_utc": ensure_utc(local_receipt_utc).isoformat(),
        "payload_filename": payload_file.name,
        "payload_bytes": len(raw_bytes),
        "payload_sha256": payload_sha,
    }
    if request_utc is not None:
        request_utc = ensure_utc(request_utc)
        if request_utc > ensure_utc(local_receipt_utc):
            raise ValueError("Raw capture request timestamp is after the local receipt")
        receipt["request_utc"] = request_utc.isoformat()
    payload_file.write_bytes(raw_bytes)
    receipt_file.write_bytes(json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    return receipt


def parse_occ_contract_symbol(
    symbol: str,
    *,
    underlying_issuer_id: str | None = None,
    multiplier: int = 100,
    is_standard_override: bool | None = None,
    is_adjusted_override: bool | None = None,
) -> OptionContractSpec | None:
    """Parse standard or adjusted OCC option symbol into `OptionContractSpec`."""
    cleaned = symbol.strip().upper()
    m = _OCC_SYMBOL_RE.match(cleaned)
    if m is None:
        return None

    alpha_root, adj_digits, yy_s, mm_s, dd_s, cp_s, strike_s = m.groups()
    try:
        exp_d = date(2000 + int(yy_s), int(mm_s), int(dd_s))
        strike_px = int(strike_s) / 1000.0
    except ValueError:
        return None
    if strike_px <= 0.0:
        return None

    # Trailing digits in OCC root (e.g., O1, GE1, AAPL1) denote non-standard corporate-action-adjusted deliverables
    has_adj_suffix = bool(adj_digits)
    is_adj = is_adjusted_override if is_adjusted_override is not None else (has_adj_suffix or multiplier != 100)
    is_std = is_standard_override if is_standard_override is not None else (not is_adj and multiplier == 100)
    compact_sym = f"{alpha_root}{adj_digits}{yy_s}{mm_s}{dd_s}{cp_s}{strike_s}"

    return OptionContractSpec(
        contract_symbol=compact_sym,
        underlying_ticker=alpha_root,
        expiration_date=exp_d,
        option_type="call" if cp_s == "C" else "put",
        strike=strike_px,
        multiplier=multiplier,
        is_standard=is_std,
        is_adjusted=is_adj,
        share_unit_basis="raw_as_traded",
        underlying_issuer_id=underlying_issuer_id,
    )


def parse_alpaca_opra_snapshot_payload(
    raw_bytes: bytes,
    *,
    expected_underlying: str,
    underlying_issuer_id: str | None,
    local_receipt_utc: datetime,
    explicit_feed: str | None = None,
    verified_contracts_by_symbol: Mapping[str, OptionContractSpec] | None = None,
) -> tuple[list[OptionQuoteSnapshot], dict[str, Any]]:
    """Parse raw Alpaca `/v1beta1/options/snapshots/{symbol}?feed=opra` bytes into `OptionQuoteSnapshot` rows.

    Strictly rejects `feed="indicative"`, rejects invalid contract-metadata or quote field types, requires
    verified contract metadata (`multiplier`, `is_standard`, `is_adjusted`) before treating any quote as a
    standard unadjusted 100-share contract, and preserves malformed-row counts without aborting valid siblings.
    """
    receipt_utc = ensure_utc(local_receipt_utc)
    payload_sha = bytes_sha256(raw_bytes)
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        return [], {"status": "malformed_json_root", "payload_sha256": payload_sha, "parsed_quotes": 0}

    feed_val = str(doc.get("feed") or explicit_feed or "").strip().lower()
    if feed_val != "opra":
        return [], {
            "status": "disqualified_non_opra_feed",
            "feed_observed": feed_val or "missing",
            "payload_sha256": payload_sha,
            "parsed_quotes": 0,
        }

    snaps = doc.get("snapshots")
    if not isinstance(snaps, dict):
        return [], {"status": "empty_or_missing_snapshots", "payload_sha256": payload_sha, "parsed_quotes": 0}

    exp_u = expected_underlying.strip().upper()
    quotes: list[OptionQuoteSnapshot] = []
    malformed_contracts = 0
    conflicting_contract_metadata = 0
    unverified_contract_metadata = 0
    missing_latest_quote = 0
    wrong_underlying = 0
    rejection_reasons: Counter[str] = Counter()

    for occ_key in sorted(snaps.keys()):
        node = snaps[occ_key]
        if not isinstance(node, dict):
            malformed_contracts += 1
            rejection_reasons["malformed_snapshot_node"] += 1
            continue

        base_spec = parse_occ_contract_symbol(str(occ_key), underlying_issuer_id=underlying_issuer_id)
        if base_spec is None:
            malformed_contracts += 1
            rejection_reasons["invalid_occ_symbol"] += 1
            continue
        ext_spec = verified_contracts_by_symbol.get(base_spec.contract_symbol) if verified_contracts_by_symbol is not None else None
        if (
            base_spec.underlying_ticker != exp_u
            and "." in exp_u
            and base_spec.underlying_ticker == exp_u.replace(".", "")
            and ext_spec is not None
            and ext_spec.underlying_ticker == exp_u
            and ext_spec.contract_symbol == base_spec.contract_symbol
            and underlying_issuer_id is not None
            and ext_spec.underlying_issuer_id == underlying_issuer_id
        ):
            # OCC omits the share-class separator. Only the exact contract
            # reference can bind this root to the share line and its issuer.
            base_spec = replace(base_spec, underlying_ticker=exp_u)
        if base_spec.underlying_ticker != exp_u:
            wrong_underlying += 1
            rejection_reasons["wrong_underlying_ticker"] += 1
            continue

        # Validate EVERY supplied contract metadata field across outer snapshot, nested `contract`, and contract master
        nested_contract: dict[str, Any] | None = None
        if "contract" in node:
            if not isinstance(node["contract"], dict):
                malformed_contracts += 1
                rejection_reasons["malformed_nested_contract_object"] += 1
                continue
            nested_contract = node["contract"]

        outer_mult: int | None = None
        if "multiplier" in node:
            outer_mult = _strict_int(node["multiplier"])
            if outer_mult is None or outer_mult <= 0:
                malformed_contracts += 1
                rejection_reasons["invalid_contract_metadata_type"] += 1
                continue

        nested_mult: int | None = None
        if nested_contract is not None and "multiplier" in nested_contract:
            nested_mult = _strict_int(nested_contract["multiplier"])
            if nested_mult is None or nested_mult <= 0:
                malformed_contracts += 1
                rejection_reasons["invalid_contract_metadata_type"] += 1
                continue

        outer_std: bool | None = None
        if "is_standard" in node:
            outer_std = _strict_bool(node["is_standard"])
            if outer_std is None:
                malformed_contracts += 1
                rejection_reasons["invalid_contract_metadata_type"] += 1
                continue

        nested_std: bool | None = None
        if nested_contract is not None and "is_standard" in nested_contract:
            nested_std = _strict_bool(nested_contract["is_standard"])
            if nested_std is None:
                malformed_contracts += 1
                rejection_reasons["invalid_contract_metadata_type"] += 1
                continue

        outer_adj: bool | None = None
        if "is_adjusted" in node:
            outer_adj = _strict_bool(node["is_adjusted"])
            if outer_adj is None:
                malformed_contracts += 1
                rejection_reasons["invalid_contract_metadata_type"] += 1
                continue

        nested_adj: bool | None = None
        if nested_contract is not None and "is_adjusted" in nested_contract:
            nested_adj = _strict_bool(nested_contract["is_adjusted"])
            if nested_adj is None:
                malformed_contracts += 1
                rejection_reasons["invalid_contract_metadata_type"] += 1
                continue

        if ext_spec is not None and (
            ext_spec.contract_symbol != base_spec.contract_symbol
            or ext_spec.underlying_ticker.strip().upper() != base_spec.underlying_ticker
            or ext_spec.expiration_date != base_spec.expiration_date
            or ext_spec.option_type != base_spec.option_type
            or not math.isclose(ext_spec.strike, base_spec.strike, abs_tol=1e-6)
        ):
            conflicting_contract_metadata += 1
            rejection_reasons["conflicting_contract_metadata"] += 1
            continue

        supplied_mults = [v for v in (outer_mult, nested_mult, ext_spec.multiplier if ext_spec is not None else None) if v is not None]
        supplied_stds = [v for v in (outer_std, nested_std, ext_spec.is_standard if ext_spec is not None else None) if v is not None]
        supplied_adjs = [v for v in (outer_adj, nested_adj, ext_spec.is_adjusted if ext_spec is not None else None) if v is not None]

        if len(set(supplied_mults)) > 1 or len(set(supplied_stds)) > 1 or len(set(supplied_adjs)) > 1:
            conflicting_contract_metadata += 1
            rejection_reasons["conflicting_contract_metadata"] += 1
            continue

        mult = supplied_mults[0] if supplied_mults else None
        is_std = supplied_stds[0] if supplied_stds else None
        is_adj = supplied_adjs[0] if supplied_adjs else None

        if mult is None or is_std is None or is_adj is None:
            unverified_contract_metadata += 1
            rejection_reasons["unverified_contract_metadata"] += 1
            continue

        # OCC adjusted root suffix (e.g. O1...) or contradictory standard/adjusted/multiplier flags fail closed
        has_adj_root = base_spec.is_adjusted
        if has_adj_root and (not is_adj or is_std):
            conflicting_contract_metadata += 1
            rejection_reasons["conflicting_contract_metadata"] += 1
            continue
        if is_std and (is_adj or mult != 100):
            conflicting_contract_metadata += 1
            rejection_reasons["conflicting_contract_metadata"] += 1
            continue

        spec = OptionContractSpec(
            contract_symbol=base_spec.contract_symbol,
            underlying_ticker=base_spec.underlying_ticker,
            expiration_date=base_spec.expiration_date,
            option_type=base_spec.option_type,
            strike=base_spec.strike,
            multiplier=mult,
            is_standard=is_std,
            is_adjusted=is_adj,
            share_unit_basis=ext_spec.share_unit_basis if ext_spec is not None else "raw_as_traded",
            underlying_issuer_id=underlying_issuer_id,
        )

        lq = node.get("latestQuote")
        if not isinstance(lq, dict):
            missing_latest_quote += 1
            rejection_reasons["missing_latest_quote"] += 1
            continue

        q_ts = parse_utc_timestamp(lq.get("t"))
        bp = _strict_number(lq.get("bp"))
        ap = _strict_number(lq.get("ap"))
        bs = _strict_int(lq.get("bs"))
        as_sz = _strict_int(lq.get("as"))
        if q_ts is None or bp is None or ap is None or bs is None or as_sz is None:
            malformed_contracts += 1
            rejection_reasons["malformed_quote_fields"] += 1
            continue

        qid = str(lq.get("qid") or f"{spec.contract_symbol}:{q_ts.isoformat()}")
        quotes.append(
            OptionQuoteSnapshot(
                contract=spec,
                quote_timestamp_utc=q_ts,
                bid=bp,
                ask=ap,
                bid_size=bs,
                ask_size=as_sz,
                source_type="raw_two_sided_quote",
                clock_semantics="prospective_local_receipt",
                local_receipt_utc=receipt_utc,
                quote_id=qid,
            )
        )

    diag = {
        "status": "ok",
        "feed_observed": "opra",
        "payload_sha256": payload_sha,
        "parsed_quotes": len(quotes),
        "malformed_contracts": malformed_contracts,
        "conflicting_contract_metadata": conflicting_contract_metadata,
        "unverified_contract_metadata": unverified_contract_metadata,
        "missing_latest_quote": missing_latest_quote,
        "wrong_underlying": wrong_underlying,
        "contract_rejection_reasons": dict(sorted(rejection_reasons.items())),
        "next_page_token": doc.get("next_page_token"),
    }
    return quotes, diag


def parse_alpaca_sip_quotes_payload(
    raw_bytes: bytes,
    *,
    issuer_id_by_ticker: Mapping[str, str],
    local_receipt_utc: datetime,
    explicit_feed: str | None = None,
) -> tuple[list[UnderlyingSpotObservation], dict[str, Any]]:
    """Parse raw Alpaca `/v2/stocks/quotes(/latest)?feed=sip` bytes into `UnderlyingSpotObservation` rows.

    Computes midpoint `(bp + ap) / 2` strictly from positive, uncrossed two-sided SIP NBBO quotes
    with positive displayed sizes (`bs > 0`, `as > 0`), never substituting `latestTrade` or `dailyBar`.
    """
    receipt_utc = ensure_utc(local_receipt_utc)
    payload_sha = bytes_sha256(raw_bytes)
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        return [], {"status": "malformed_json_root", "payload_sha256": payload_sha, "parsed_spots": 0}

    feed_val = str(doc.get("feed") or explicit_feed or "").strip().lower()
    if feed_val != "sip":
        return [], {
            "status": "disqualified_non_sip_feed",
            "feed_observed": feed_val or "missing",
            "payload_sha256": payload_sha,
            "parsed_spots": 0,
        }

    q_map = doc.get("quotes")
    if not isinstance(q_map, dict):
        return [], {"status": "empty_or_missing_quotes", "payload_sha256": payload_sha, "parsed_spots": 0}

    spots: list[UnderlyingSpotObservation] = []
    rejected_quotes = 0

    for sym_raw in sorted(q_map.keys()):
        tkr = str(sym_raw).strip().upper()
        val = q_map[sym_raw]
        items = val if isinstance(val, list) else ([val] if isinstance(val, dict) else [])
        for item in items:
            if not isinstance(item, dict):
                rejected_quotes += 1
                continue
            s_ts = parse_utc_timestamp(item.get("t"))
            bp = _strict_number(item.get("bp"))
            ap = _strict_number(item.get("ap"))
            bs = _strict_int(item.get("bs"))
            as_sz = _strict_int(item.get("as"))
            if s_ts is None or bp is None or ap is None or bs is None or as_sz is None or bp <= 0.0 or ap < bp or bs <= 0 or as_sz <= 0:
                rejected_quotes += 1
                continue
            spots.append(
                UnderlyingSpotObservation(
                    ticker=tkr,
                    spot_timestamp_utc=s_ts,
                    spot_price=0.5 * (bp + ap),
                    price_basis="raw_as_traded",
                    source_type="sip_spot_quote",
                    clock_semantics="prospective_local_receipt",
                    local_receipt_utc=receipt_utc,
                    issuer_id=issuer_id_by_ticker.get(tkr),
                )
            )

    diag = {
        "status": "ok",
        "feed_observed": "sip",
        "payload_sha256": payload_sha,
        "parsed_spots": len(spots),
        "rejected_quotes": rejected_quotes,
    }
    return spots, diag


def _parse_required_entry_session_date(record: dict[str, Any], *, category: str) -> date:
    raw_d = record.get("entry_session_date")
    if not isinstance(raw_d, str) or not raw_d.strip():
        raise ValueError(f"{category} record is missing string ISO 'entry_session_date'")
    try:
        return date.fromisoformat(raw_d.strip())
    except ValueError as exc:
        raise ValueError(f"{category} record has invalid 'entry_session_date' {raw_d!r}") from exc


def _validate_and_resolve_decision_sessions(
    raw_sessions: Any,
    *,
    expected_session_count: int | None = None,
) -> list[date]:
    """Validate an explicit, duplicate-free, gap-free XNYS trading session grid."""
    if not isinstance(raw_sessions, (list, tuple)) or len(raw_sessions) == 0:
        raise ValueError("decision_sessions must be an explicit non-empty list of XNYS session dates")

    cal = xcals.get_calendar("XNYS")
    parsed: list[date] = []
    for item in raw_sessions:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid session entry {item!r} in decision_sessions")
        try:
            d = date.fromisoformat(item.strip())
        except ValueError as exc:
            raise ValueError(f"Malformed ISO date {item!r} in decision_sessions") from exc
        if not cal.is_session(d.isoformat()):
            raise ValueError(f"Non-XNYS session {d.isoformat()!r} in decision_sessions")
        parsed.append(d)

    if len(set(parsed)) != len(parsed):
        raise ValueError("decision_sessions contains duplicate session dates")

    ordered = sorted(parsed)
    full_xnys_grid = [s.date() for s in cal.sessions_in_range(ordered[0], ordered[-1])]
    if ordered != full_xnys_grid:
        raise ValueError(
            f"decision_sessions ({len(ordered)} dates) skips XNYS trading sessions inside "
            f"[{ordered[0].isoformat()} .. {ordered[-1].isoformat()}] (expected {len(full_xnys_grid)} contiguous sessions)"
        )

    if expected_session_count is not None and len(ordered) != expected_session_count:
        raise ValueError(
            f"Expected {expected_session_count}-session XNYS decision grid, got {len(ordered)} sessions "
            f"([{ordered[0].isoformat()} .. {ordered[-1].isoformat()}])"
        )
    return ordered


def _resolve_session_manifests(
    decision_dates: list[date],
    *,
    manifests_by_session: (
        Mapping[date, ProspectiveSp500Manifest]
        | Mapping[str, ProspectiveSp500Manifest]
        | Mapping[date | str, ProspectiveSp500Manifest]
        | None
    ) = None,
    manifest: ProspectiveSp500Manifest | None = None,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    constituent_changes_path: Path | None = None,
) -> dict[date, ProspectiveSp500Manifest]:
    """Bind every XNYS session in `decision_dates` to its own verified, date-matched frozen manifest."""
    if manifests_by_session is not None and manifest is not None:
        raise ValueError("Pass either manifests_by_session or single-session manifest, not both")

    resolved: dict[date, ProspectiveSp500Manifest] = {}
    if manifests_by_session is not None:
        norm_map: dict[date, ProspectiveSp500Manifest] = {}
        for k, v in manifests_by_session.items():
            kd = date.fromisoformat(k) if isinstance(k, str) else k
            norm_map[kd] = v
        for d in decision_dates:
            m = norm_map.get(d)
            if m is None:
                raise ValueError(f"Missing frozen S&P 500 manifest for session {d.isoformat()}")
            if m.entry_session_date != d.isoformat():
                raise ValueError(f"Manifest date mismatch for session {d.isoformat()}: got manifest for {m.entry_session_date}")
            if not m.eligible_for_live_capture:
                raise ValueError(f"Session {d.isoformat()} manifest is blocked ({m.manifest_status}: {m.status_reason})")
            resolved[d] = m
        return resolved

    if manifest is not None:
        if len(decision_dates) != 1 or manifest.entry_session_date != decision_dates[0].isoformat():
            raise ValueError(
                f"Single manifest for {manifest.entry_session_date} cannot cover session grid "
                f"[{decision_dates[0].isoformat()} .. {decision_dates[-1].isoformat()}]; "
                "each session requires its own date-matched frozen manifest"
            )
        if not manifest.eligible_for_live_capture:
            raise ValueError(
                f"Manifest for {manifest.entry_session_date} is blocked ({manifest.manifest_status}: {manifest.status_reason})"
            )
        return {decision_dates[0]: manifest}

    built = build_sp500_prospective_manifests_for_sessions(
        session_dates=decision_dates,
        mp_root=mp_root,
        tf_root=tf_root,
        constituent_changes_path=constituent_changes_path,
    )
    for d in decision_dates:
        m = built[d]
        if not m.eligible_for_live_capture:
            raise ValueError(f"Session {d.isoformat()} manifest is blocked ({m.manifest_status}: {m.status_reason})")
        resolved[d] = m
    return resolved


def _relay_availability(row: Mapping[str, Any], receipt_field: str) -> datetime | None:
    receipt = parse_utc_timestamp(row.get(receipt_field))
    observation = parse_utc_timestamp(row.get("collector_observed_at_utc"))
    if observation is None:
        return receipt
    upstream = parse_utc_timestamp(
        row.get("relay_ingested_at_utc") if receipt_field == "local_receipt_utc" else row.get("relay_first_seen_at_utc")
    )
    return max(observation, receipt or observation, upstream or observation)


def reconcile_prospective_events_from_relay(
    *,
    scheduled_calendar_rows: list[dict[str, Any]],
    sec_8k_rows: list[dict[str, Any]],
    tf_news_relay_rows: list[dict[str, Any]],
    manifests_by_session: (
        Mapping[date, ProspectiveSp500Manifest]
        | Mapping[str, ProspectiveSp500Manifest]
        | Mapping[date | str, ProspectiveSp500Manifest]
        | None
    ) = None,
    manifest: ProspectiveSp500Manifest | None = None,
) -> tuple[list[EarningsEvent], dict[str, int]]:
    """Build complete prospective S&P 500 event denominator bound per-session to each session's frozen manifest.

    Guarantees:
    - Rejects any record whose `entry_session_date` falls outside the bound session manifest grid.
    - Resolves membership and permanent SEC CIK strictly against THAT session's frozen manifest.
    - Requires explicit parsed SEC Item `2.02` on 8-K filings before confirming earnings.
    - Preserves unrelated relay news in audit provenance without polluting the earnings release clock.
    - Preserves EVERY scheduled S&P 500 calendar event in the denominator (`D2`).
    """
    if manifests_by_session is not None:
        sess_manifests: dict[date, ProspectiveSp500Manifest] = {}
        for k, v in manifests_by_session.items():
            kd = date.fromisoformat(k) if isinstance(k, str) else k
            if v.entry_session_date != kd.isoformat():
                raise ValueError(f"Manifest key {kd.isoformat()} disagrees with manifest.entry_session_date {v.entry_session_date}")
            if not v.eligible_for_live_capture:
                raise ValueError(f"Cannot reconcile prospective events against blocked manifest ({v.manifest_status})")
            sess_manifests[kd] = v
    elif manifest is not None:
        if not manifest.eligible_for_live_capture:
            raise ValueError(f"Cannot reconcile prospective events against blocked manifest ({manifest.manifest_status})")
        sess_manifests = {date.fromisoformat(manifest.entry_session_date): manifest}
    else:
        raise ValueError("Provide manifests_by_session or single-session manifest")

    if not sess_manifests:
        raise ValueError("At least one session manifest is required")

    sec_all_by_key: dict[tuple[str, date], list[dict[str, Any]]] = defaultdict(list)
    sec_202_keys: set[tuple[str, date]] = set()
    rejected_non_202_filings = 0

    for row in sec_8k_rows:
        e_date = _parse_required_entry_session_date(row, category="sec_8k_filings")
        if e_date not in sess_manifests:
            raise ValueError(f"sec_8k_filings entry_session_date {e_date.isoformat()} falls outside declared session grid")
        tkr = str(row.get("ticker") or "").strip().upper()
        c_match, _, _ = sess_manifests[e_date].resolve_ticker(tkr)
        if c_match is None:
            continue
        sec_all_by_key[(c_match.issuer_id, e_date)].append(row)
        has_202, _ = _parse_sec_8k_item_202(row)
        if has_202:
            sec_202_keys.add((c_match.issuer_id, e_date))
        else:
            rejected_non_202_filings += 1

    news_by_key: dict[tuple[str, date], list[dict[str, Any]]] = defaultdict(list)
    for nrow in tf_news_relay_rows:
        e_date = _parse_required_entry_session_date(nrow, category="tf_news_relay")
        if e_date not in sess_manifests:
            raise ValueError(f"tf_news_relay entry_session_date {e_date.isoformat()} falls outside declared session grid")
        tkr = str(nrow.get("ticker") or "").strip().upper()
        c_match, _, _ = sess_manifests[e_date].resolve_ticker(tkr)
        if c_match is None:
            continue
        news_by_key[(c_match.issuer_id, e_date)].append(nrow)

    utc_max = datetime.max.replace(tzinfo=UTC)
    sched_candidates_by_key: dict[tuple[str, date], list[dict[str, Any]]] = defaultdict(list)
    for srow in scheduled_calendar_rows:
        e_date = _parse_required_entry_session_date(srow, category="scheduled_calendar")
        if e_date not in sess_manifests:
            raise ValueError(f"scheduled_calendar entry_session_date {e_date.isoformat()} falls outside declared session grid")
        tkr = str(srow.get("ticker") or "").strip().upper()
        c_match, _, _ = sess_manifests[e_date].resolve_ticker(tkr)
        if c_match is None:
            continue
        sched_candidates_by_key[(c_match.issuer_id, e_date)].append(srow)

    def _sched_sort_key(sr: dict[str, Any]) -> tuple[bool, datetime, str, bytes]:
        seen = _relay_availability(sr, "calendar_first_seen_utc")
        ev_id_s = str(sr.get("event_id") or "")
        return (seen is None, seen if seen is not None else utc_max, ev_id_s, canonical_json_bytes(sr))

    sched_by_key: dict[tuple[str, date], dict[str, Any]] = {k: min(v, key=_sched_sort_key) for k, v in sched_candidates_by_key.items()}

    # Union of ALL scheduled calendar events and any unscheduled explicit Item 2.02 8-K events
    all_keys = sorted(set(sched_by_key.keys()) | sec_202_keys)
    const_by_sess_id: dict[tuple[date, str], Any] = {(d, c.issuer_id): c for d, m in sess_manifests.items() for c in m.constituents}
    events: list[EarningsEvent] = []
    unrelated_relay_preserved = 0
    qualifying_earnings_wires = 0

    for iid, e_date in all_keys:
        sess_manifest = sess_manifests[e_date]
        const = const_by_sess_id[(e_date, iid)]
        win = resolve_overnight_window(e_date)
        sched_row = sched_by_key.get((iid, e_date))
        s8k_list = sorted(sec_all_by_key.get((iid, e_date), []), key=canonical_json_bytes)
        n_list = sorted(news_by_key.get((iid, e_date), []), key=canonical_json_bytes)

        issuer_toks = _tokens_from_company_name(const.company_name)
        all_issuer_tickers = (const.primary_ticker, *const.secondary_tickers)
        wire_revs: list[HeadlineRevision] = []
        valid_wire_times: list[datetime] = []
        valid_wire_receipts: list[datetime] = []
        unrelated_for_event = 0

        for nr in n_list:
            pub = parse_utc_timestamp(nr.get("published_at_utc"))
            rec = _relay_availability(nr, "local_receipt_utc")
            upd = parse_utc_timestamp(nr.get("updated_at_utc"))
            ttl = str(nr.get("headline") or nr.get("title") or "")
            if pub is None:
                unrelated_for_event += 1
                unrelated_relay_preserved += 1
                continue

            is_qualifying_earnings_wire = _is_prospective_earnings_release_wire(ttl, tickers=all_issuer_tickers, issuer_tokens=issuer_toks)
            if not is_qualifying_earnings_wire:
                # Preserve unrelated news (e.g. investor conference notices, previews) in audit provenance
                # WITHOUT adding to `event.revisions` or shifting `first_public_release_utc`.
                unrelated_for_event += 1
                unrelated_relay_preserved += 1
                continue

            qualifying_earnings_wires += 1
            if rec is None or not max(pub, upd or pub) <= rec <= win.decision_cutoff_utc:
                # The input remains in n_list and the event's provenance hash for audit.
                continue
            rev_id_raw = str(nr.get("event_id") or "")
            if not rev_id_raw:
                rev_id_raw = f"relay:{bytes_sha256(canonical_json_bytes(nr))[:16]}"
            wire_revs.append(
                HeadlineRevision(
                    revision_id=rev_id_raw,
                    published_at_utc=pub,
                    updated_at_utc=upd,
                    local_receipt_utc=rec,
                    confirms_earnings_release=False,
                    headline=ttl,
                    source=str(nr.get("source") or "tradingflow_alpaca_relay"),
                )
            )
            valid_wire_times.append(pub)
            if rec is not None:
                valid_wire_receipts.append(rec)

        sec_revs: list[HeadlineRevision] = []
        sec_acc_times: list[datetime] = []
        for sr in s8k_list:
            has_202, norm_items = _parse_sec_8k_item_202(sr)
            if not has_202:
                continue
            acc_t = parse_utc_timestamp(sr.get("accepted_at_utc"))
            rec_t = parse_utc_timestamp(sr.get("local_receipt_utc"))
            if acc_t is None:
                continue
            sec_acc_times.append(acc_t)
            acc_no = str(sr.get("accession_number") or "")
            if not acc_no:
                acc_no = f"sec8k:{bytes_sha256(canonical_json_bytes(sr))[:16]}"
            sec_revs.append(
                HeadlineRevision(
                    revision_id=acc_no,
                    published_at_utc=acc_t,
                    updated_at_utc=None,
                    local_receipt_utc=rec_t,
                    confirms_earnings_release=True,
                    headline=f"SEC Form 8-K Item {norm_items}",
                    source="sec_edgar_8k_item_2_02",
                )
            )

        sec_acc_times.sort()
        valid_wire_times.sort()
        valid_wire_receipts.sort()

        revs = sorted(
            [*sec_revs, *wire_revs],
            key=lambda rv: (
                rv.published_at_utc,
                rv.local_receipt_utc if rv.local_receipt_utc is not None else utc_max,
                rv.revision_id,
                rv.source,
                rv.headline,
            ),
        )

        ev_id = (
            str(sched_row.get("event_id"))
            if sched_row and sched_row.get("event_id")
            else f"prosp:{iid}:{const.primary_ticker}:{e_date.isoformat()}"
        )
        prov_sha = bytes_sha256(
            canonical_json_bytes(
                {
                    "session_manifest_sha256": sess_manifest.manifest_sha256,
                    "entry_session_date": e_date.isoformat(),
                    "scheduled": sched_row,
                    "sec_8k": s8k_list,
                    "news_relay": n_list,
                    "unrelated_relay_news_count": unrelated_for_event,
                }
            )
        )

        cal_seen_utc = _relay_availability(sched_row, "calendar_first_seen_utc") if sched_row else None
        late_calendar_backfill = sched_row is not None and (cal_seen_utc is None or cal_seen_utc > win.prior_session_close_utc)

        if sec_acc_times:
            pub_candidates = [sec_acc_times[0], *valid_wire_times]
            first_pub = min(pub_candidates)
            confirm_utc = sec_acc_times[0]
            receipt_utc = None
            basis = "independent_issuer_confirmation"
            is_conf = True
            cat_src = "prospective_sp500_sec_8k_and_relay" if valid_wire_times else "prospective_sp500_sec_8k"
        elif valid_wire_times:
            first_pub = valid_wire_times[0]
            confirm_utc = None
            receipt_utc = valid_wire_receipts[0] if valid_wire_receipts else None
            basis = "news_proxy_only"
            is_conf = False
            cat_src = "prospective_sp500_relay_news_only"
        else:
            sched_pub = (parse_utc_timestamp(sched_row.get("scheduled_release_utc")) if sched_row else None) or win.prior_session_close_utc
            first_pub = sched_pub
            confirm_utc = None
            receipt_utc = cal_seen_utc
            basis = "calendar_only_unconfirmed"
            is_conf = False
            cat_src = "prospective_sp500_calendar_late_seen" if late_calendar_backfill else "prospective_sp500_scheduled_calendar"

        events.append(
            EarningsEvent(
                event_id=ev_id,
                issuer_id=iid,
                ticker=const.primary_ticker,
                entry_session_date=e_date,
                first_public_release_utc=first_pub,
                issuer_confirmation_utc=confirm_utc,
                catalyst_source=cat_src,
                clock_semantics="prospective_local_receipt",
                local_receipt_utc=receipt_utc,
                liquidity_bucket=const.liquidity_bucket,
                is_xnys_member=True,
                is_confirmed_release=is_conf,
                issuer_id_status="verified_permanent_id",
                membership_status="verified_member",
                release_confirmation_basis=basis,  # type: ignore[arg-type]
                revisions=tuple(revs),
                input_provenance_sha256=prov_sha,
            )
        )

    relay_audit = {
        "unrelated_relay_headlines_preserved_for_audit": unrelated_relay_preserved,
        "qualifying_earnings_release_wires": qualifying_earnings_wires,
        "rejected_missing_or_non_202_sec_filings": rejected_non_202_filings,
    }
    return events, relay_audit


def evaluate_prospective_capture_check(
    *,
    bundle: dict[str, Any],
    manifests_by_session: (
        Mapping[date, ProspectiveSp500Manifest]
        | Mapping[str, ProspectiveSp500Manifest]
        | Mapping[date | str, ProspectiveSp500Manifest]
        | None
    ) = None,
    manifest: ProspectiveSp500Manifest | None = None,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    constituent_changes_path: Path | None = None,
    expected_session_count: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run outcome-blind prospective replay & D2 coverage check (`require_prospective_local_receipt=True`).

    Enforces:
    1. Explicit, gap-free XNYS `decision_sessions` grid (and `len == expected_session_count` when set, e.g. `20`).
    2. Every session in `decision_sessions` is bound to its own date-matched frozen S&P 500 manifest.
    3. Any event, filing, relay item, or session-tagged capture outside `decision_sessions` is rejected.
    4. Outcomes remain strictly unread (`OutcomeBlindnessViolationError` on any outcome key).
    5. Confirmed-event quote coverage counts events that are BOTH confirmed (`eligible_window`) AND quote-valid.
    """
    forbidden_present = sorted(_FORBIDDEN_OUTCOME_KEYS & set(bundle.keys()))
    if forbidden_present:
        raise OutcomeBlindnessViolationError(
            f"Prospective D2 coverage check must run with outcomes unread; forbidden keys present: {forbidden_present}"
        )

    decision_dates = _validate_and_resolve_decision_sessions(
        bundle.get("decision_sessions"),
        expected_session_count=expected_session_count,
    )
    decision_sessions = [d.isoformat() for d in decision_dates]
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    sess_manifests = _resolve_session_manifests(
        decision_dates,
        manifests_by_session=manifests_by_session,
        manifest=manifest,
        mp_root=resolved_mp,
        tf_root=resolved_tf,
        constituent_changes_path=constituent_changes_path,
    )

    d3_eval = evaluate_d3_signoff(bundle.get("d3_signoff"))
    issuer_id_by_sess_ticker: dict[tuple[date, str], str] = {}
    for d_key, s_man in sess_manifests.items():
        for c in s_man.constituents:
            issuer_id_by_sess_ticker[(d_key, c.primary_ticker)] = c.issuer_id
            for st in c.secondary_tickers:
                issuer_id_by_sess_ticker[(d_key, st)] = c.issuer_id

    events, relay_audit = reconcile_prospective_events_from_relay(
        manifests_by_session=sess_manifests,
        scheduled_calendar_rows=list(bundle.get("scheduled_calendar", [])),
        sec_8k_rows=list(bundle.get("sec_8k_filings", [])),
        tf_news_relay_rows=list(bundle.get("tf_news_relay", [])),
    )

    # Optional verified contract-master specs (`OptionContractSpec.from_dict` enforces strict int/bool metadata)
    verified_contracts: dict[str, OptionContractSpec] = {}
    raw_contracts = bundle.get("option_contracts")
    if raw_contracts is not None:
        contract_items = list(raw_contracts.values()) if isinstance(raw_contracts, dict) else list(raw_contracts)
        for rc_item in contract_items:
            if not isinstance(rc_item, dict):
                raise ValueError("option_contracts entries must be JSON objects")
            cspec = OptionContractSpec.from_dict(rc_item)
            sym_up = cspec.contract_symbol.strip().upper()
            if sym_up in verified_contracts and verified_contracts[sym_up] != cspec:
                raise ValueError(f"Conflicting option_contracts metadata for {sym_up!r}")
            verified_contracts[sym_up] = cspec

    scoped_quotes: dict[tuple[date, str], list[OptionQuoteSnapshot]] = defaultdict(list)
    unscoped_quotes: dict[str, list[OptionQuoteSnapshot]] = defaultdict(list)
    opra_page_diagnostics: list[dict[str, Any]] = []

    for cap in bundle.get("raw_opra_captures", []):
        cap_date: date | None = None
        if cap.get("entry_session_date") is not None:
            cap_date = _parse_required_entry_session_date(cap, category="raw_opra_captures")
            if cap_date not in sess_manifests:
                raise ValueError(f"raw_opra_captures entry_session_date {cap_date.isoformat()} falls outside declared session grid")
        u_tkr = str(cap["underlying_ticker"]).strip().upper()
        rec_utc = parse_utc_timestamp(cap["local_receipt_utc"])
        if rec_utc is None:
            continue
        raw_b = cap["payload_bytes"] if isinstance(cap.get("payload_bytes"), bytes) else json.dumps(cap["payload"]).encode("utf-8")
        qs, diag = parse_alpaca_opra_snapshot_payload(
            raw_b,
            expected_underlying=u_tkr,
            underlying_issuer_id=issuer_id_by_sess_ticker.get((cap_date, u_tkr)) if cap_date else None,
            local_receipt_utc=rec_utc,
            explicit_feed=cap.get("explicit_feed"),
            verified_contracts_by_symbol=verified_contracts or None,
        )
        opra_page_diagnostics.append({"underlying_ticker": u_tkr, **diag})
        if qs:
            if cap_date is not None:
                scoped_quotes[(cap_date, u_tkr)].extend(qs)
            else:
                unscoped_quotes[u_tkr].extend(qs)

    scoped_spots: dict[tuple[date, str], list[UnderlyingSpotObservation]] = defaultdict(list)
    unscoped_spots: dict[str, list[UnderlyingSpotObservation]] = defaultdict(list)
    sip_page_diagnostics: list[dict[str, Any]] = []

    for scap in bundle.get("raw_sip_captures", []):
        scap_date: date | None = None
        if scap.get("entry_session_date") is not None:
            scap_date = _parse_required_entry_session_date(scap, category="raw_sip_captures")
            if scap_date not in sess_manifests:
                raise ValueError(f"raw_sip_captures entry_session_date {scap_date.isoformat()} falls outside declared session grid")
        rec_utc = parse_utc_timestamp(scap["local_receipt_utc"])
        if rec_utc is None:
            continue
        raw_b = scap["payload_bytes"] if isinstance(scap.get("payload_bytes"), bytes) else json.dumps(scap["payload"]).encode("utf-8")
        sess_iid_map = (
            {tkr: iid for (d_k, tkr), iid in issuer_id_by_sess_ticker.items() if d_k == scap_date} if scap_date is not None else {}
        )
        sps, sdiag = parse_alpaca_sip_quotes_payload(
            raw_b,
            issuer_id_by_ticker=sess_iid_map,
            local_receipt_utc=rec_utc,
            explicit_feed=scap.get("explicit_feed"),
        )
        sip_page_diagnostics.append(sdiag)
        for sp in sps:
            if scap_date is not None:
                scoped_spots[(scap_date, sp.ticker)].append(sp)
            else:
                unscoped_spots[sp.ticker].append(sp)

    bars: dict[tuple[str, date], UnderlyingBar] = {}
    for b_raw in bundle.get("bars", []):
        b = UnderlyingBar.from_dict(b_raw)
        bars[(b.ticker.upper(), b.session_date)] = b

    corp_actions = [CorporateAction.from_dict(ca) for ca in bundle.get("corporate_actions", [])]
    vix_by_date: dict[date, VixObservation] = {}
    for v_raw in bundle.get("vix_observations", []):
        v = VixObservation.from_dict(v_raw)
        vix_by_date[v.session_date] = v

    # Bind each event's option contracts and SIP spots strictly to THAT event's session manifest issuer_id
    quotes_by_event: dict[str, list[OptionQuoteSnapshot]] = {}
    spots_by_event: dict[str, list[UnderlyingSpotObservation]] = {}
    for ev in events:
        sess_iid = issuer_id_by_sess_ticker.get((ev.entry_session_date, ev.ticker))
        raw_ev_qs = [*scoped_quotes.get((ev.entry_session_date, ev.ticker), ()), *unscoped_quotes.get(ev.ticker, ())]
        quotes_by_event[ev.event_id] = [
            replace(q, contract=replace(q.contract, underlying_issuer_id=sess_iid)) if q.contract.underlying_issuer_id != sess_iid else q
            for q in raw_ev_qs
        ]
        raw_ev_sps = [*scoped_spots.get((ev.entry_session_date, ev.ticker), ()), *unscoped_spots.get(ev.ticker, ())]
        spots_by_event[ev.event_id] = [replace(sp, issuer_id=sess_iid) if sp.issuer_id != sess_iid else sp for sp in raw_ev_sps]

    cfg = FeatureConfig(
        require_prospective_local_receipt=True,
        require_verified_identity_and_membership=True,
        require_independent_release_confirmation=True,
    )
    rows: list[EventFeatureRow] = build_feature_rows(
        events,
        bars_by_ticker_date=bars,
        option_quotes_by_event=quotes_by_event,
        spot_observations_by_event=spots_by_event,
        corporate_actions=corp_actions,
        vix_by_date=vix_by_date,
        config=cfg,
    )

    arm_a_by_sess: Counter[str] = Counter()
    arm_b_by_sess: Counter[str] = Counter()
    arm_c_by_sess: Counter[str] = Counter()
    arm_d_by_sess: Counter[str] = Counter()
    sched_by_sess: Counter[str] = Counter()

    for r in rows:
        ds = r.entry_session_date if isinstance(r.entry_session_date, str) else r.entry_session_date.isoformat()
        sched_by_sess[ds] += 1
        if r.eligible_arm_a:
            arm_a_by_sess[ds] += 1
        if r.eligible_arm_b:
            arm_b_by_sess[ds] += 1
        if r.eligible_arm_c:
            arm_c_by_sess[ds] += 1
        if r.eligible_arm_d:
            arm_d_by_sess[ds] += 1

    valid_opt_rows = [r for r in rows if r.options_status == "valid"]
    confirmed_ev_rows = [r for r in rows if r.event_status == "eligible_window"]
    confirmed_and_usable_rows = [r for r in rows if r.event_status == "eligible_window" and r.options_status == "valid"]

    rows_bytes = b"\n".join(canonical_json_bytes(r.to_dict()) for r in rows) + (b"\n" if rows else b"")
    rows_sha256 = bytes_sha256(rows_bytes)

    n_sess = len(decision_sessions)
    n_sched = len(rows)
    n_conf = len(confirmed_ev_rows)
    n_usable_quotes = len(valid_opt_rows)
    n_conf_usable = len(confirmed_and_usable_rows)

    manifests_sha_map = {d.isoformat(): sess_manifests[d].manifest_sha256 for d in decision_dates}
    last_man = sess_manifests[decision_dates[-1]]
    grid_manifest_sha = last_man.manifest_sha256 if len(decision_dates) == 1 else json_sha256(manifests_sha_map)

    report: dict[str, Any] = {
        "schema_version": PROSPECTIVE_COVERAGE_SCHEMA_VERSION,
        "outcomes_read": False,
        "broker_enabled": BROKER_ENABLED,
        "d3_gate_status": d3_eval.to_dict(),
        "manifest_sha256": grid_manifest_sha,
        "manifests_by_session_sha256": manifests_sha_map,
        "manifest_status": last_man.manifest_status,
        "manifest_issuer_count": last_man.constituent_issuer_count,
        "decision_session_summary": {
            "total_decision_sessions": n_sess,
            "first_decision_session": decision_sessions[0],
            "last_decision_session": decision_sessions[-1],
            "sessions_with_zero_scheduled_events": sum(1 for ds in decision_sessions if sched_by_sess[ds] == 0),
            "sessions_ge_5_eligible_arm_a": sum(1 for ds in decision_sessions if arm_a_by_sess[ds] >= 5),
            "sessions_1_to_4_eligible_arm_a": sum(1 for ds in decision_sessions if 1 <= arm_a_by_sess[ds] < 5),
            "sessions_0_eligible_arm_a": sum(1 for ds in decision_sessions if arm_a_by_sess[ds] == 0),
            "sessions_ge_5_eligible_arm_b_options": sum(1 for ds in decision_sessions if arm_b_by_sess[ds] >= 5),
            "sessions_1_to_4_eligible_arm_b_options": sum(1 for ds in decision_sessions if 1 <= arm_b_by_sess[ds] < 5),
            "sessions_0_eligible_arm_b_options": sum(1 for ds in decision_sessions if arm_b_by_sess[ds] == 0),
            "sessions_ge_5_eligible_arm_c_vix": sum(1 for ds in decision_sessions if arm_c_by_sess[ds] >= 5),
            "sessions_ge_5_eligible_arm_d_all": sum(1 for ds in decision_sessions if arm_d_by_sess[ds] >= 5),
            "pct_sessions_ge_5_arm_a": (100.0 * sum(1 for ds in decision_sessions if arm_a_by_sess[ds] >= 5) / n_sess if n_sess else 0.0),
            "pct_sessions_ge_5_arm_b_options": (
                100.0 * sum(1 for ds in decision_sessions if arm_b_by_sess[ds] >= 5) / n_sess if n_sess else 0.0
            ),
        },
        "event_denominator_and_quote_coverage": {
            "total_scheduled_and_captured_events": n_sched,
            "confirmed_overnight_events": n_conf,
            "events_with_usable_straddle_quotes": n_usable_quotes,
            "confirmed_events_with_usable_straddle_quotes": n_conf_usable,
            "usable_quote_pct_of_denominator": (100.0 * n_usable_quotes / n_sched) if n_sched else 0.0,
            "usable_quote_pct_of_confirmed_overnight": (100.0 * n_conf_usable / n_conf) if n_conf else 0.0,
            "eligible_arm_a_count": sum(1 for r in rows if r.eligible_arm_a),
            "eligible_arm_b_count": sum(1 for r in rows if r.eligible_arm_b),
            "eligible_arm_c_count": sum(1 for r in rows if r.eligible_arm_c),
            "eligible_arm_d_count": sum(1 for r in rows if r.eligible_arm_d),
            "event_status_breakdown": dict(sorted(Counter(r.event_status for r in rows).items())),
            "options_status_breakdown": dict(sorted(Counter(r.options_status for r in rows).items())),
            "gap_status_breakdown": dict(sorted(Counter(r.gap_status for r in rows).items())),
            "vix_status_breakdown": dict(sorted(Counter(r.vix_status for r in rows).items())),
        },
        "capture_feed_diagnostics": {
            "opra_pages_inspected": len(opra_page_diagnostics),
            "opra_disqualified_non_opra_pages": sum(1 for d in opra_page_diagnostics if d.get("status") == "disqualified_non_opra_feed"),
            "opra_malformed_contracts": sum(int(d.get("malformed_contracts", 0)) for d in opra_page_diagnostics),
            "opra_conflicting_contract_metadata": sum(int(d.get("conflicting_contract_metadata", 0)) for d in opra_page_diagnostics),
            "opra_unverified_contract_metadata": sum(int(d.get("unverified_contract_metadata", 0)) for d in opra_page_diagnostics),
            "opra_contract_rejection_reasons": dict(
                sorted(
                    sum(
                        (Counter(d.get("contract_rejection_reasons", {})) for d in opra_page_diagnostics),
                        Counter(),
                    ).items()
                )
            ),
            "sip_pages_inspected": len(sip_page_diagnostics),
            "sip_disqualified_non_sip_pages": sum(1 for d in sip_page_diagnostics if d.get("status") == "disqualified_non_sip_feed"),
            **relay_audit,
        },
        "n1_first_captured_event_verification": {
            "verified": any(r.eligible_arm_d for r in rows),
            "first_eligible_arm_d_event_id": (next((r.event_id for r in rows if r.eligible_arm_d), None)),
        },
        "feature_rows_jsonl_sha256": rows_sha256,
    }
    report["report_sha256"] = json_sha256(report)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "prospective_feature_rows.jsonl").write_bytes(rows_bytes)
        (output_dir / "prospective_coverage_check_report.json").write_bytes(
            json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        )
        (output_dir / "prospective_coverage_check_report.md").write_text(
            render_prospective_coverage_markdown(report),
            encoding="utf-8",
        )

    return report


def render_prospective_coverage_markdown(report: dict[str, Any]) -> str:
    """Render concise Markdown summary for the outcome-blind D2 S&P 500 prospective coverage check."""
    ds = report["decision_session_summary"]
    ev = report["event_denominator_and_quote_coverage"]
    d3 = report["d3_gate_status"]
    lines = [
        "# Prospective S&P 500 Capture & Coverage Check Report (`Outcomes Unread`)",
        "",
        (
            f"- **Schema:** `{report['schema_version']}` "
            f"(`outcomes_read = {report['outcomes_read']}`, `broker_enabled = {report['broker_enabled']}`)"
        ),
        f"- **Report SHA-256:** `{report['report_sha256']}`",
        (
            f"- **Bound S&P 500 Session-Grid Manifest SHA-256:** `{report['manifest_sha256']}` "
            f"(`{ds['total_decision_sessions']}` session manifests; terminal `{report['manifest_issuer_count']}` issuers)"
        ),
        f"- **D3 Live-Capture Authorization:** `{d3['live_capture_authorized']}` (Blockers: `{', '.join(d3['blockers']) or 'none'}`)",
        "",
        "## 1. Event Denominator & Usable Option-Quote Coverage (`Owner Decision D2`)",
        "",
        f"- **Total Scheduled / Captured S&P 500 Events (Complete Denominator):** `{ev['total_scheduled_and_captured_events']}`",
        f"- **Confirmed Overnight Releases (`event_status == eligible_window`):** `{ev['confirmed_overnight_events']}`",
        (
            f"- **Events with Usable Synchronized Straddle Quotes (`options_status == valid`):** "
            f"`{ev['events_with_usable_straddle_quotes']}` (`{ev['usable_quote_pct_of_denominator']:.2f}%` of denominator)"
        ),
        (
            f"- **Confirmed Overnight Events with Usable Straddle Quotes:** "
            f"`{ev['confirmed_events_with_usable_straddle_quotes']}` "
            f"(`{ev['usable_quote_pct_of_confirmed_overnight']:.2f}%` of confirmed overnight)"
        ),
        (
            f"- **Eligible Counts:** Arm A `{ev['eligible_arm_a_count']}`, Arm B `{ev['eligible_arm_b_count']}`, "
            f"Arm C `{ev['eligible_arm_c_count']}`, Arm D `{ev['eligible_arm_d_count']}`"
        ),
        "",
        "## 2. Session Breadth Across Decision Window (`>= 5` Eligible Stocks Check)",
        "",
        (
            f"- **Decision Sessions Evaluated:** `{ds['total_decision_sessions']}` "
            f"(`{ds['first_decision_session']} .. {ds['last_decision_session']}`)"
        ),
        (
            f"- **Arm A / C Sessions with `>= 5` Eligible Stocks:** `{ds['sessions_ge_5_eligible_arm_a']}` "
            f"(`{ds['pct_sessions_ge_5_arm_a']:.2f}%`), `1..4`: `{ds['sessions_1_to_4_eligible_arm_a']}`, "
            f"`0` (all-cash): `{ds['sessions_0_eligible_arm_a']}`"
        ),
        (
            f"- **Arm B / D (Options) Sessions with `>= 5` Eligible Stocks:** "
            f"`{ds['sessions_ge_5_eligible_arm_b_options']}` (`{ds['pct_sessions_ge_5_arm_b_options']:.2f}%`), "
            f"`1..4`: `{ds['sessions_1_to_4_eligible_arm_b_options']}`, "
            f"`0` (all-cash): `{ds['sessions_0_eligible_arm_b_options']}`"
        ),
        "",
    ]
    return "\n".join(lines)
