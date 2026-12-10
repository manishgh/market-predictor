"""FINRA Reg SHO daily short-sale volume and bi-weekly equity short-interest adapters."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.http import HttpClient

FINRA_REGSHO_DAILY_URL_TEMPLATE: Final[str] = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{yyyymmdd}.txt"
FINRA_EQUITY_SHORT_INTEREST_URL: Final[str] = "https://api.finra.org/data/group/otcMarket/name/equityShortInterest"
DEFAULT_REGSHO_PUBLICATION_DELAY_MINUTES: Final[int] = 120


@dataclass(frozen=True, slots=True)
class FinraDailyShortVolumeRecord:
    """Aggregated FINRA Reg SHO daily short-sale volume for one symbol on one XNYS session."""

    session_date: date
    symbol: str
    short_volume: int
    short_exempt_volume: int
    total_volume: int
    short_volume_ratio: float | None
    markets: str
    available_at_utc: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_date": self.session_date.isoformat(),
            "symbol": self.symbol,
            "short_volume": self.short_volume,
            "short_exempt_volume": self.short_exempt_volume,
            "total_volume": self.total_volume,
            "short_volume_ratio": self.short_volume_ratio,
            "markets": self.markets,
            "available_at_utc": self.available_at_utc.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class FinraShortInterestRecord:
    """Bi-weekly FINRA equity short-interest record with explicit dissemination availability."""

    symbol: str
    settlement_date: date
    dissemination_date: date
    available_date: date
    current_short_position_quantity: int
    previous_short_position_quantity: int | None
    average_daily_volume_quantity: float | None
    days_to_cover_quantity: float | None
    change_percent: float | None
    market_class_code: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "settlement_date": self.settlement_date.isoformat(),
            "dissemination_date": self.dissemination_date.isoformat(),
            "available_date": self.available_date.isoformat(),
            "current_short_position_quantity": self.current_short_position_quantity,
            "previous_short_position_quantity": self.previous_short_position_quantity,
            "average_daily_volume_quantity": self.average_daily_volume_quantity,
            "days_to_cover_quantity": self.days_to_cover_quantity,
            "change_percent": self.change_percent,
            "market_class_code": self.market_class_code,
        }


@dataclass(frozen=True, slots=True)
class FinraDailyShortVolumeFetchResult:
    """Raw transport payload and parsed records for one FINRA Reg SHO daily file."""

    session_date: date
    requested_url: str
    observed_at_utc: datetime
    available_at_utc: datetime
    raw_body: bytes
    sha256: str
    records: tuple[FinraDailyShortVolumeRecord, ...]


@dataclass(frozen=True, slots=True)
class FinraShortInterestFetchResult:
    """Raw transport payload and parsed records for FINRA bi-weekly equity short interest."""

    requested_url: str
    observed_at_utc: datetime
    raw_body: bytes
    sha256: str
    records: tuple[FinraShortInterestRecord, ...]


def _opt_int(raw: object) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip().replace(",", "")
    if not text or text.upper() in {"NA", "N/A", "-"}:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _opt_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip().replace(",", "").replace("%", "")
    if not text or text.upper() in {"NA", "N/A", "-"}:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_iso_date(raw: object, *, field_name: str) -> date:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw if raw is not None else "").strip()
    if not text:
        raise DataReadinessError(f"FINRA short interest record is missing required {field_name}")
    try:
        if len(text) == 8 and text.isdigit():
            return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        return date.fromisoformat(text[:10])
    except ValueError as exc:
        raise DataReadinessError(f"FINRA short interest record has invalid {field_name}={text!r}") from exc


def parse_finra_daily_short_volume(
    text: str,
    session_date: date,
    *,
    publication_delay_minutes: int = DEFAULT_REGSHO_PUBLICATION_DELAY_MINUTES,
) -> list[FinraDailyShortVolumeRecord]:
    """Parse FINRA Reg SHO pipe-delimited daily short-sale volume and stamp post-close availability."""
    if publication_delay_minutes <= 0:
        raise ValueError("publication_delay_minutes must be strictly positive")
    clock = resolve_xnys_session_clock(session_date)
    available_at_utc = clock.session_close_utc + timedelta(minutes=publication_delay_minutes)
    if available_at_utc <= clock.session_close_utc:
        raise DataReadinessError("FINRA short volume available_at_utc must be strictly after session close")

    expected_yyyymmdd = session_date.strftime("%Y%m%d")
    aggregated: dict[str, tuple[int, int, int, set[str]]] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [cell.strip() for cell in line.split("|")]
        if len(parts) < 5 or parts[0].lower() == "date" or len(parts[0]) != 8 or not parts[0].isdigit():
            continue
        if parts[0] != expected_yyyymmdd:
            raise DataReadinessError(
                f"FINRA daily short volume file for {session_date.isoformat()} contains mismatched row date {parts[0]}"
            )
        symbol = parts[1].upper()
        short_vol, short_exempt, total_vol = _opt_int(parts[2]), _opt_int(parts[3]), _opt_int(parts[4])
        if not symbol or short_vol is None or short_exempt is None or total_vol is None:
            continue
        if short_vol < 0 or short_exempt < 0 or total_vol < 0:
            continue
        market_code = parts[5].upper() if len(parts) >= 6 and parts[5] else ""
        prev_s, prev_e, prev_t, prev_m = aggregated.get(symbol, (0, 0, 0, set()))
        if market_code:
            prev_m.add(market_code)
        aggregated[symbol] = (prev_s + short_vol, prev_e + short_exempt, prev_t + total_vol, prev_m)

    return [
        FinraDailyShortVolumeRecord(
            session_date=session_date,
            symbol=symbol,
            short_volume=s_vol,
            short_exempt_volume=e_vol,
            total_volume=t_vol,
            short_volume_ratio=float(s_vol / t_vol) if t_vol > 0 else None,
            markets=",".join(sorted(mkts)),
            available_at_utc=available_at_utc,
        )
        for symbol, (s_vol, e_vol, t_vol, mkts) in sorted(aggregated.items())
    ]


def _pick(item: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return None


def parse_finra_short_interest_records(
    records: Sequence[Mapping[str, Any]],
    *,
    allow_settlement_as_available: bool = False,
) -> list[FinraShortInterestRecord]:
    """Parse FINRA bi-weekly short interest enforcing ``available_date == dissemination_date >= settlement_date``."""
    if allow_settlement_as_available:
        raise DataReadinessError(
            "Using settlement_date as available_date for FINRA short interest is prohibited because "
            "FINRA publishes bi-weekly short interest on the later dissemination_date."
        )

    parsed_rows: list[FinraShortInterestRecord] = []
    for idx, item in enumerate(records):
        if not isinstance(item, Mapping):
            raise DataReadinessError(f"FINRA short interest record at index {idx} must be a mapping")
        symbol = str(_pick(item, "symbolCode", "symbol") or "").strip().upper()
        if not symbol:
            continue

        settlement = _parse_iso_date(_pick(item, "settlementDate", "settlement_date"), field_name="settlement_date")
        raw_dissem = _pick(item, "disseminationDate", "dissemination_date", "publicationDate", "publication_date")
        if raw_dissem is None or not str(raw_dissem).strip():
            raise DataReadinessError(
                f"FINRA short interest record for {symbol} ({settlement.isoformat()}) is missing an explicit "
                "dissemination_date/publication_date; refusing to substitute settlement_date as available_date."
            )
        dissemination = _parse_iso_date(raw_dissem, field_name="dissemination_date")
        if dissemination < settlement:
            raise DataReadinessError(
                f"FINRA short interest record for {symbol} has dissemination_date {dissemination.isoformat()} "
                f"< settlement_date {settlement.isoformat()}"
            )

        explicit_avail = _pick(item, "availableDate", "available_date")
        if explicit_avail is not None and str(explicit_avail).strip():
            explicit_avail_date = _parse_iso_date(explicit_avail, field_name="available_date")
            if explicit_avail_date < dissemination:
                raise DataReadinessError(
                    f"FINRA short interest record for {symbol} sets available_date {explicit_avail_date.isoformat()} "
                    f"before dissemination_date {dissemination.isoformat()} (settlement-date lookahead rejected)."
                )

        current_qty = _opt_int(_pick(item, "currentShortPositionQuantity", "current_short_position_quantity"))
        if current_qty is None or current_qty < 0:
            continue
        raw_mc = _pick(item, "marketClassCode", "market_class_code")
        market_class = str(raw_mc).strip() if raw_mc is not None and str(raw_mc).strip() else None

        parsed_rows.append(
            FinraShortInterestRecord(
                symbol=symbol,
                settlement_date=settlement,
                dissemination_date=dissemination,
                available_date=dissemination,
                current_short_position_quantity=current_qty,
                previous_short_position_quantity=_opt_int(
                    _pick(item, "previousShortPositionQuantity", "previous_short_position_quantity")
                ),
                average_daily_volume_quantity=_opt_float(
                    _pick(item, "averageDailyVolumeQuantity", "average_daily_volume_quantity")
                ),
                days_to_cover_quantity=_opt_float(_pick(item, "daysToCoverQuantity", "days_to_cover_quantity")),
                change_percent=_opt_float(_pick(item, "changePercent", "change_percent")),
                market_class_code=market_class,
            )
        )

    parsed_rows.sort(key=lambda r: (r.dissemination_date, r.settlement_date, r.symbol))
    return parsed_rows


class FinraShortSource:
    """Fetch FINRA Reg SHO daily short-sale volume and bi-weekly equity short interest."""

    def __init__(self, *, client: HttpClient | None = None) -> None:
        self.client = client or HttpClient()

    def fetch_daily_short_volume(
        self,
        session_date: date,
        *,
        publication_delay_minutes: int = DEFAULT_REGSHO_PUBLICATION_DELAY_MINUTES,
    ) -> FinraDailyShortVolumeFetchResult:
        """Fetch consolidated NMS Reg SHO short-sale volume file for ``session_date``."""
        clock = resolve_xnys_session_clock(session_date)
        url = FINRA_REGSHO_DAILY_URL_TEMPLATE.format(yyyymmdd=session_date.strftime("%Y%m%d"))
        try:
            response = self.client.get_bytes_with_metadata(url)
        except Exception as exc:
            raise DataReadinessError(
                f"FINRA Reg SHO daily short volume fetch failed for {session_date.isoformat()}: {exc}"
            ) from exc
        records = parse_finra_daily_short_volume(
            response.body.decode("utf-8", errors="replace"),
            session_date,
            publication_delay_minutes=publication_delay_minutes,
        )
        return FinraDailyShortVolumeFetchResult(
            session_date=session_date,
            requested_url=response.requested_url,
            observed_at_utc=response.retrieved_at_utc.astimezone(UTC),
            available_at_utc=clock.session_close_utc + timedelta(minutes=publication_delay_minutes),
            raw_body=response.body,
            sha256=response.sha256,
            records=tuple(records),
        )

    def fetch_short_interest(
        self,
        *,
        symbols: Sequence[str] | None = None,
        settlement_date: date | None = None,
        limit: int = 5000,
    ) -> FinraShortInterestFetchResult:
        """Fetch bi-weekly equity short interest from the public FINRA Query API."""
        if limit < 1 or limit > 50_000:
            raise ValueError("limit must be between 1 and 50000")
        payload: dict[str, Any] = {"limit": limit}
        if settlement_date is not None:
            payload["compareFilters"] = [
                {"compareType": "EQUAL", "fieldName": "settlementDate", "fieldValue": settlement_date.isoformat()}
            ]
        if symbols:
            cleaned = sorted({s.strip().upper() for s in symbols if s.strip()})
            if cleaned:
                payload["domainFilters"] = [{"fieldName": "symbolCode", "values": cleaned}]

        try:
            response = self.client.post_bytes_with_metadata(
                FINRA_EQUITY_SHORT_INTEREST_URL,
                payload=payload,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        except Exception as exc:
            raise DataReadinessError(f"FINRA equity short interest fetch failed: {exc}") from exc

        text = response.body.decode("utf-8", errors="replace").strip()
        if not text:
            raw_records: list[Mapping[str, Any]] = []
        else:
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DataReadinessError("FINRA short interest response is not valid JSON") from exc
            if isinstance(decoded, list):
                raw_records = decoded
            elif isinstance(decoded, Mapping) and isinstance(decoded.get("records"), list):
                raw_records = decoded["records"]
            else:
                raise DataReadinessError("FINRA short interest response must be a JSON list of records")

        return FinraShortInterestFetchResult(
            requested_url=response.requested_url,
            observed_at_utc=response.retrieved_at_utc.astimezone(UTC),
            raw_body=response.body,
            sha256=response.sha256,
            records=tuple(parse_finra_short_interest_records(raw_records)),
        )


__all__ = [
    "DEFAULT_REGSHO_PUBLICATION_DELAY_MINUTES",
    "FINRA_EQUITY_SHORT_INTEREST_URL",
    "FINRA_REGSHO_DAILY_URL_TEMPLATE",
    "FinraDailyShortVolumeFetchResult",
    "FinraDailyShortVolumeRecord",
    "FinraShortInterestFetchResult",
    "FinraShortInterestRecord",
    "FinraShortSource",
    "parse_finra_daily_short_volume",
    "parse_finra_short_interest_records",
]
