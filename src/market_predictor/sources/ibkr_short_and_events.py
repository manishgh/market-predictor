"""Interactive Brokers public short-stock borrow FTP and Client Portal Gateway WSH events adapters."""

from __future__ import annotations

import ftplib
import io
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

from market_predictor.config import Settings, get_settings
from market_predictor.core.calendar import MARKET_TIMEZONE, ensure_utc
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.http import HttpClient

DEFAULT_IBKR_SHORTSTOCK_FTP_HOST: Final[str] = "ftp3.interactivebrokers.com"
DEFAULT_IBKR_SHORTSTOCK_FILENAME: Final[str] = "usa.txt"
DEFAULT_IBKR_SHORTSTOCK_USER: Final[str] = "shortstock"

WshTiming = Literal["BMO", "AMC", "INTRADAY", "UNKNOWN"]
WshConfirmationStatus = Literal["CONFIRMED", "UNCONFIRMED", "UNKNOWN"]


@dataclass(frozen=True, slots=True)
class IbkrShortBorrowRecord:
    """One row from IBKR's public short-stock borrow availability file (``usa.txt``)."""

    symbol: str
    currency: str
    name: str | None
    conid: str | None
    isin: str | None
    rebate_rate_pct: float | None
    fee_rate_pct: float | None
    available_shares: int | None
    available_shares_is_lower_bound: bool
    file_timestamp_utc: datetime | None
    observed_at_utc: datetime
    available_date: date

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "currency": self.currency,
            "name": self.name,
            "conid": self.conid,
            "isin": self.isin,
            "rebate_rate_pct": self.rebate_rate_pct,
            "fee_rate_pct": self.fee_rate_pct,
            "available_shares": self.available_shares,
            "available_shares_is_lower_bound": self.available_shares_is_lower_bound,
            "file_timestamp_utc": self.file_timestamp_utc.isoformat() if self.file_timestamp_utc else None,
            "observed_at_utc": self.observed_at_utc.isoformat(),
            "available_date": self.available_date.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class IbkrShortBorrowFetchResult:
    """Raw bytes and parsed short-borrow availability records from IBKR FTP."""

    ftp_host: str
    filename: str
    observed_at_utc: datetime
    available_date: date
    file_timestamp_utc: datetime | None
    raw_body: bytes
    sha256: str
    records: tuple[IbkrShortBorrowRecord, ...]


@dataclass(frozen=True, slots=True)
class WshEarningsEvent:
    """One Wall Street Horizon earnings calendar event via IBKR Client Portal Gateway."""

    symbol: str
    conid: str | None
    earnings_date: date
    timing: WshTiming
    confirmation_status: WshConfirmationStatus
    event_type: str
    observed_at_utc: datetime
    available_date: date

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "conid": self.conid,
            "earnings_date": self.earnings_date.isoformat(),
            "timing": self.timing,
            "confirmation_status": self.confirmation_status,
            "event_type": self.event_type,
            "observed_at_utc": self.observed_at_utc.isoformat(),
            "available_date": self.available_date.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class IbkrWshFetchResult:
    """Raw payload and parsed WSH earnings events from IBKR Client Portal Gateway."""

    requested_url: str
    observed_at_utc: datetime
    available_date: date
    raw_body: bytes
    sha256: str
    events: tuple[WshEarningsEvent, ...]


def _parse_optional_rate(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"NA", "N/A", "-"}:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_available_shares(raw: str) -> tuple[int | None, bool]:
    cleaned = raw.strip().replace(",", "")
    if not cleaned or cleaned.upper() in {"NA", "N/A", "-"}:
        return None, False
    is_lower = cleaned.startswith(">")
    numeric = cleaned.lstrip(">").strip()
    if not numeric:
        return None, False
    try:
        parsed = int(float(numeric))
    except ValueError:
        return None, False
    return (parsed, is_lower) if parsed >= 0 else (None, False)


def _parse_bof_header_timestamp(line: str) -> datetime | None:
    parts = [part.strip() for part in line.split("|")]
    if len(parts) < 3 or parts[0].upper() != "#BOF":
        return None
    eastern = ZoneInfo(MARKET_TIMEZONE)
    for fmt in ("%Y.%m.%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d %H:%M:%S"):
        try:
            return datetime.strptime(f"{parts[1]} {parts[2]}", fmt).replace(tzinfo=eastern).astimezone(UTC)
        except ValueError:
            continue
    return None


def parse_ibkr_shortstock_file(text: str, *, observed_at_utc: datetime) -> list[IbkrShortBorrowRecord]:
    """Parse IBKR ``usa.txt`` short-borrow file (``#SYM|CUR|NAME|CON|ISIN|REBATERATE|FEERATE|AVAILABLE``)."""
    obs_utc = ensure_utc(observed_at_utc)
    available_date = obs_utc.astimezone(ZoneInfo(MARKET_TIMEZONE)).date()
    file_ts: datetime | None = None
    records: list[IbkrShortBorrowRecord] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#BOF|"):
            file_ts = _parse_bof_header_timestamp(line)
            continue
        if line.startswith("#"):
            continue
        parts = [cell.strip() for cell in line.split("|")]
        if len(parts) < 8 or not parts[0]:
            continue
        avail_shares, is_lower = _parse_available_shares(parts[7])
        records.append(
            IbkrShortBorrowRecord(
                symbol=parts[0].upper(),
                currency=parts[1].upper() or "USD",
                name=parts[2] or None,
                conid=parts[3] or None,
                isin=parts[4] or None,
                rebate_rate_pct=_parse_optional_rate(parts[5]),
                fee_rate_pct=_parse_optional_rate(parts[6]),
                available_shares=avail_shares,
                available_shares_is_lower_bound=is_lower,
                file_timestamp_utc=file_ts,
                observed_at_utc=obs_utc,
                available_date=available_date,
            )
        )
    records.sort(key=lambda r: r.symbol)
    return records


def _normalize_wsh_timing(raw: object) -> WshTiming:
    text = str(raw if raw is not None else "").strip().upper()
    if text in {"BMO", "BEFORE_OPEN", "BEFORE OPEN", "BEFORE MARKET OPEN", "PRE_MARKET", "PREMARKET"}:
        return "BMO"
    if text in {"AMC", "AFTER_CLOSE", "AFTER CLOSE", "AFTER MARKET CLOSE", "POST_MARKET", "POSTMARKET"}:
        return "AMC"
    if text in {"INTRADAY", "DURING_MARKET", "DMH", "REGULAR_HOURS"}:
        return "INTRADAY"
    return "UNKNOWN"


def _normalize_wsh_confirmation(item: Mapping[str, Any]) -> WshConfirmationStatus:
    raw_status = item.get("confirmationStatus") or item.get("confirmation_status") or item.get("status")
    if isinstance(raw_status, str) and raw_status.strip():
        upper = raw_status.strip().upper()
        if upper in {"CONFIRMED", "TRUE", "YES"}:
            return "CONFIRMED"
        if upper in {"UNCONFIRMED", "ESTIMATED", "TENTATIVE", "FALSE", "NO"}:
            return "UNCONFIRMED"
    for key in ("confirmed", "isConfirmed", "is_confirmed"):
        val = item.get(key)
        if isinstance(val, bool):
            return "CONFIRMED" if val else "UNCONFIRMED"
    return "UNKNOWN"


def parse_wsh_earnings_events(payload: Any, *, observed_at_utc: datetime) -> list[WshEarningsEvent]:
    """Parse IBKR Client Portal Gateway WSH earnings calendar payloads into structured events."""
    obs_utc = ensure_utc(observed_at_utc)
    available_date = obs_utc.astimezone(ZoneInfo(MARKET_TIMEZONE)).date()

    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, Mapping):
        container = payload.get("events") or payload.get("data") or payload.get("earnings") or []
        if not isinstance(container, list):
            raise DataReadinessError("IBKR WSH payload container must be a list of event objects")
        raw_items = container
    else:
        raise DataReadinessError("IBKR WSH payload must be a JSON object or list of event objects")

    events: list[WshEarningsEvent] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        symbol = str(item.get("symbol") or item.get("ticker") or "").strip().upper()
        raw_date = item.get("earningsDate") or item.get("earnings_date") or item.get("eventDate") or item.get("date")
        if not symbol or raw_date is None or not str(raw_date).strip():
            continue
        date_text = str(raw_date).strip()
        try:
            event_day = (
                date(int(date_text[:4]), int(date_text[4:6]), int(date_text[6:8]))
                if len(date_text) == 8 and date_text.isdigit()
                else date.fromisoformat(date_text[:10])
            )
        except ValueError:
            continue
        raw_conid = item.get("conid") or item.get("conId")
        conid = str(raw_conid).strip() if raw_conid is not None and str(raw_conid).strip() else None
        events.append(
            WshEarningsEvent(
                symbol=symbol,
                conid=conid,
                earnings_date=event_day,
                timing=_normalize_wsh_timing(
                    item.get("timing") or item.get("timeOfDay") or item.get("time_of_day") or item.get("session")
                ),
                confirmation_status=_normalize_wsh_confirmation(item),
                event_type=str(item.get("eventType") or item.get("event_type") or "earnings").strip() or "earnings",
                observed_at_utc=obs_utc,
                available_date=available_date,
            )
        )
    events.sort(key=lambda e: (e.earnings_date, e.symbol))
    return events


class IbkrShortBorrowSource:
    """Fetch IBKR's public US short-stock borrow availability file via stdlib FTP."""

    def __init__(
        self,
        *,
        ftp_host: str = DEFAULT_IBKR_SHORTSTOCK_FTP_HOST,
        filename: str = DEFAULT_IBKR_SHORTSTOCK_FILENAME,
        timeout: float = 30.0,
        ftp_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.ftp_host = ftp_host.strip() or DEFAULT_IBKR_SHORTSTOCK_FTP_HOST
        self.filename = filename.strip() or DEFAULT_IBKR_SHORTSTOCK_FILENAME
        self.timeout = timeout
        self._ftp_factory = ftp_factory or ftplib.FTP

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> IbkrShortBorrowSource:
        return cls(ftp_host=(settings or get_settings()).ibkr_shortstock_ftp_host)

    def fetch_usa_shortstock(self) -> IbkrShortBorrowFetchResult:
        """Download ``usa.txt`` from IBKR shortstock FTP and parse borrow fee/availability rows."""
        buf = io.BytesIO()
        try:
            with self._ftp_factory(self.ftp_host, timeout=self.timeout) as ftp:
                ftp.login(user=DEFAULT_IBKR_SHORTSTOCK_USER, passwd="")
                ftp.retrbinary(f"RETR {self.filename}", buf.write)
        except Exception as exc:
            raise DataReadinessError(
                f"IBKR short-borrow FTP fetch failed ({self.ftp_host}/{self.filename}): {exc}"
            ) from exc

        raw_body = buf.getvalue()
        observed_at = datetime.now(UTC)
        records = parse_ibkr_shortstock_file(raw_body.decode("utf-8", errors="replace"), observed_at_utc=observed_at)
        return IbkrShortBorrowFetchResult(
            ftp_host=self.ftp_host,
            filename=self.filename,
            observed_at_utc=observed_at,
            available_date=observed_at.astimezone(ZoneInfo(MARKET_TIMEZONE)).date(),
            file_timestamp_utc=records[0].file_timestamp_utc if records else None,
            raw_body=raw_body,
            sha256=sha256(raw_body).hexdigest(),
            records=tuple(records),
        )


class IbkrWshEventsSource:
    """Fail-closed Client Portal Gateway REST client for IBKR WSH confirmed earnings events."""

    def __init__(self, *, gateway_url: str | None, client: HttpClient | None = None) -> None:
        self.gateway_url = gateway_url.strip().rstrip("/") if isinstance(gateway_url, str) and gateway_url.strip() else None
        self.client = client or HttpClient(timeout=15)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> IbkrWshEventsSource:
        return cls(gateway_url=(settings or get_settings()).ibkr_gateway_url)

    @property
    def is_configured(self) -> bool:
        return self.gateway_url is not None

    def fetch_earnings_events(
        self,
        *,
        conids: Sequence[str] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> IbkrWshFetchResult:
        """Fetch WSH earnings events from IBKR Client Portal Gateway; fail closed if unconfigured or unreachable."""
        if self.gateway_url is None:
            raise DataReadinessError(
                "IBKR_GATEWAY_URL is not configured. Start and authenticate the local IBKR Client Portal "
                "Gateway and set IBKR_GATEWAY_URL before enabling WSH earnings event collection."
            )

        endpoint = f"{self.gateway_url}/trsrv/wsh/events"
        params: dict[str, Any] = {}
        if conids:
            cleaned = [str(c).strip() for c in conids if str(c).strip()]
            if cleaned:
                params["conids"] = ",".join(cleaned)
        if start_date is not None:
            params["startDate"] = start_date.isoformat()
        if end_date is not None:
            params["endDate"] = end_date.isoformat()

        try:
            response = self.client.get_bytes_with_metadata(
                endpoint, params=params, headers={"Accept": "application/json"}, retries=1
            )
        except Exception as exc:
            raise DataReadinessError(
                f"IBKR Client Portal Gateway is unreachable at {endpoint} ({exc}). "
                "Verify the local Gateway is running and authenticated."
            ) from exc

        try:
            payload = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataReadinessError("IBKR WSH Gateway response is not valid UTF-8 JSON") from exc

        observed_at = response.retrieved_at_utc.astimezone(UTC)
        return IbkrWshFetchResult(
            requested_url=response.requested_url,
            observed_at_utc=observed_at,
            available_date=observed_at.astimezone(ZoneInfo(MARKET_TIMEZONE)).date(),
            raw_body=response.body,
            sha256=response.sha256,
            events=tuple(parse_wsh_earnings_events(payload, observed_at_utc=observed_at)),
        )


__all__ = [
    "DEFAULT_IBKR_SHORTSTOCK_FILENAME",
    "DEFAULT_IBKR_SHORTSTOCK_FTP_HOST",
    "DEFAULT_IBKR_SHORTSTOCK_USER",
    "IbkrShortBorrowFetchResult",
    "IbkrShortBorrowRecord",
    "IbkrShortBorrowSource",
    "IbkrWshEventsSource",
    "IbkrWshFetchResult",
    "WshConfirmationStatus",
    "WshEarningsEvent",
    "WshTiming",
    "parse_ibkr_shortstock_file",
    "parse_wsh_earnings_events",
]
