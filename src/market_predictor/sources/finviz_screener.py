"""Finviz Elite US equity screener export adapter with strict auth-token redaction."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

from market_predictor.config import Settings, get_settings
from market_predictor.core.calendar import MARKET_TIMEZONE, ensure_utc
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.finviz_news_parser import redact_finviz_auth, redact_url_query
from market_predictor.sources.http import HttpClient

FINVIZ_ELITE_SCREENER_URL: Final[str] = "https://elite.finviz.com/export.ashx"
EarningsSession = Literal["BMO", "AMC", "UNKNOWN"]

_MARKET_CAP_MULTIPLIERS: Final[dict[str, float]] = {
    "T": 1e12,
    "B": 1e9,
    "M": 1e6,
    "K": 1e3,
}
_MONTH_DAY_RE: Final[re.Pattern[str]] = re.compile(
    r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})(?:,?\s*(\d{4}))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class FinvizScreenerRow:
    """One normalized row from a Finviz Elite screener export snapshot."""

    ticker: str
    company: str | None
    sector: str | None
    industry: str | None
    market_cap_usd: float | None
    pe_ratio: float | None
    forward_pe: float | None
    eps_next_q: float | None
    eps_surprise_pct: float | None
    earnings_date: date | None
    earnings_session: EarningsSession
    short_float_pct: float | None
    analyst_recom: float | None
    target_price: float | None
    price: float | None
    volume: int | None
    observed_at_utc: datetime
    available_date: date

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company": self.company,
            "sector": self.sector,
            "industry": self.industry,
            "market_cap_usd": self.market_cap_usd,
            "pe_ratio": self.pe_ratio,
            "forward_pe": self.forward_pe,
            "eps_next_q": self.eps_next_q,
            "eps_surprise_pct": self.eps_surprise_pct,
            "earnings_date": self.earnings_date.isoformat() if self.earnings_date is not None else None,
            "earnings_session": self.earnings_session,
            "short_float_pct": self.short_float_pct,
            "analyst_recom": self.analyst_recom,
            "target_price": self.target_price,
            "price": self.price,
            "volume": self.volume,
            "observed_at_utc": self.observed_at_utc.isoformat(),
            "available_date": self.available_date.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class FinvizScreenerFetchResult:
    """Raw CSV bytes, redacted URL, and parsed rows for a Finviz Elite screener snapshot."""

    view: int
    redacted_url: str
    observed_at_utc: datetime
    available_date: date
    raw_body: bytes
    sha256: str
    rows: tuple[FinvizScreenerRow, ...]


def _clean_text(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"-", "N/A", "NA"}:
        return None
    return text


def _parse_optional_float(raw: object) -> float | None:
    text = _clean_text(raw)
    if text is None:
        return None
    cleaned = text.replace(",", "").replace("%", "").replace("$", "").strip()
    if not cleaned:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_optional_int(raw: object) -> int | None:
    text = _clean_text(raw)
    if text is None:
        return None
    cleaned = text.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return int(round(parsed))


def _parse_market_cap_usd(raw: object) -> float | None:
    text = _clean_text(raw)
    if text is None:
        return None
    cleaned = text.replace(",", "").replace("$", "").strip().upper()
    if not cleaned:
        return None
    suffix = cleaned[-1]
    multiplier = _MARKET_CAP_MULTIPLIERS.get(suffix)
    num_part = cleaned[:-1].strip() if multiplier is not None else cleaned
    try:
        base = float(num_part)
    except ValueError:
        return None
    if not math.isfinite(base) or base < 0.0:
        return None
    return base * (multiplier if multiplier is not None else 1.0)


def parse_finviz_earnings_date(
    raw: str | None,
    *,
    reference_date: date,
) -> tuple[date | None, EarningsSession]:
    """Parse Finviz earnings strings (e.g. ``May 02 AMC``, ``Oct 31/b``, ``2026-12-15 BMO``)."""
    text = _clean_text(raw)
    if text is None:
        return None, "UNKNOWN"

    session: EarningsSession = "UNKNOWN"
    working = text
    lower = working.lower()
    if lower.endswith("/a") or re.search(r"\bamc\b", lower):
        session = "AMC"
        working = re.sub(r"(?i)(?:/a|\bamc\b)", "", working).strip()
    elif lower.endswith("/b") or re.search(r"\bbmo\b", lower):
        session = "BMO"
        working = re.sub(r"(?i)(?:/b|\bbmo\b)", "", working).strip()

    if not working:
        return None, session

    # US datetime format from Finviz Elite v=152 export: e.g. "11/23/2026 4:30:00 PM" or "11/11/2026 8:30:00 AM"
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y"):
        try:
            parsed_dt = datetime.strptime(working, fmt)
            inferred: EarningsSession = session
            if inferred == "UNKNOWN" and "%p" in fmt:
                inferred = "BMO" if parsed_dt.hour < 12 else "AMC"
            return parsed_dt.date(), inferred
        except ValueError:
            continue

    # ISO format: YYYY-MM-DD
    if re.match(r"^\d{4}-\d{2}-\d{2}$", working):
        try:
            return date.fromisoformat(working), session
        except ValueError:
            return None, session

    # Month-day format: May 02 or May 02, 2026
    match = _MONTH_DAY_RE.match(working)
    if match is not None:
        mon_str, day_str, year_str = match.groups()
        day_int = int(day_str)
        mon_int = datetime.strptime(mon_str.title(), "%b").month
        if year_str is not None:
            try:
                return date(int(year_str), mon_int, day_int), session
            except ValueError:
                return None, session
        candidates: list[date] = []
        for yr in (reference_date.year - 1, reference_date.year, reference_date.year + 1):
            try:
                candidates.append(date(yr, mon_int, day_int))
            except ValueError:
                continue
        if candidates:
            nearest = min(candidates, key=lambda d: abs((d - reference_date).days))
            return nearest, session

    return None, session


def _lookup_field(row: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if alias in row:
            return row[alias]
    return None


def parse_finviz_screener_csv(
    csv_text: str,
    *,
    observed_at_utc: datetime,
) -> list[FinvizScreenerRow]:
    """Parse Finviz Elite screener CSV export while keeping unavailable fields explicitly ``None``."""
    obs_utc = ensure_utc(observed_at_utc)
    market_date = obs_utc.astimezone(ZoneInfo(MARKET_TIMEZONE)).date()

    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return []

    parsed: list[FinvizScreenerRow] = []
    for raw_row in reader:
        normalized_row = {
            str(key).strip().lower(): (str(val) if val is not None else "")
            for key, val in raw_row.items()
            if key is not None
        }
        ticker = _clean_text(_lookup_field(normalized_row, ("ticker", "symbol")))
        if ticker is None:
            continue
        earnings_raw = _lookup_field(normalized_row, ("earnings date", "earnings"))
        earnings_dt, earnings_sess = parse_finviz_earnings_date(
            earnings_raw,
            reference_date=market_date,
        )
        parsed.append(
            FinvizScreenerRow(
                ticker=ticker.upper(),
                company=_clean_text(_lookup_field(normalized_row, ("company", "company name"))),
                sector=_clean_text(_lookup_field(normalized_row, ("sector",))),
                industry=_clean_text(_lookup_field(normalized_row, ("industry",))),
                market_cap_usd=_parse_market_cap_usd(_lookup_field(normalized_row, ("market cap", "market_cap"))),
                pe_ratio=_parse_optional_float(_lookup_field(normalized_row, ("p/e", "pe"))),
                forward_pe=_parse_optional_float(_lookup_field(normalized_row, ("forward p/e", "forward pe"))),
                eps_next_q=_parse_optional_float(_lookup_field(normalized_row, ("eps next q", "eps (next q)"))),
                eps_surprise_pct=_parse_optional_float(
                    _lookup_field(normalized_row, ("eps surprise", "eps surprise %", "eps surp."))
                ),
                earnings_date=earnings_dt,
                earnings_session=earnings_sess,
                short_float_pct=_parse_optional_float(_lookup_field(normalized_row, ("short float", "short float %"))),
                analyst_recom=_parse_optional_float(_lookup_field(normalized_row, ("analyst recom", "recom"))),
                target_price=_parse_optional_float(_lookup_field(normalized_row, ("target price",))),
                price=_parse_optional_float(_lookup_field(normalized_row, ("price",))),
                volume=_parse_optional_int(_lookup_field(normalized_row, ("volume",))),
                observed_at_utc=obs_utc,
                available_date=market_date,
            )
        )
    return parsed


class FinvizScreenerSource:
    """Download Finviz Elite US equity screener snapshots without exposing ``FINVIZ_ELITE_AUTH``."""

    def __init__(
        self,
        *,
        auth_token: str | None,
        client: HttpClient | None = None,
    ) -> None:
        cleaned = auth_token.strip() if isinstance(auth_token, str) and auth_token.strip() else None
        self._auth_token = cleaned
        self.client = client or HttpClient()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> FinvizScreenerSource:
        resolved = settings or get_settings()
        return cls(auth_token=resolved.finviz_elite_auth_value)

    @property
    def is_configured(self) -> bool:
        return self._auth_token is not None

    def fetch_screener(
        self,
        *,
        view: int = 152,
        filters: str | None = None,
    ) -> FinvizScreenerFetchResult:
        """Download Finviz Elite screener CSV and scrub auth token from every URL and error."""
        if self._auth_token is None:
            raise DataReadinessError(
                "FINVIZ_ELITE_AUTH is not configured; cannot download Finviz Elite screener export."
            )
        if view < 100 or view > 200:
            raise ValueError("Finviz screener view must be between 100 and 200")

        params: dict[str, Any] = {"v": view, "auth": self._auth_token}
        if view == 152:
            params["c"] = "1,2,3,4,6,7,8,16,17,18,22,23,24,25,30,31,62,63,65,67,68,69"
        if filters and filters.strip():
            params["f"] = filters.strip()

        try:
            response = self.client.get_bytes_with_metadata(
                FINVIZ_ELITE_SCREENER_URL,
                params=params,
                maximum_body_bytes=32 * 1024 * 1024,
            )
        except Exception as exc:
            redacted_msg = redact_finviz_auth(exc, self._auth_token)
            raise DataReadinessError(f"Finviz Elite screener export failed: {redacted_msg}") from None

        obs_utc = response.retrieved_at_utc.astimezone(UTC)
        available_date = obs_utc.astimezone(ZoneInfo(MARKET_TIMEZONE)).date()
        redacted = redact_finviz_auth(redact_url_query(response.requested_url), self._auth_token)
        csv_text = response.body.decode("utf-8", errors="replace")
        rows = parse_finviz_screener_csv(csv_text, observed_at_utc=obs_utc)

        return FinvizScreenerFetchResult(
            view=view,
            redacted_url=redacted,
            observed_at_utc=obs_utc,
            available_date=available_date,
            raw_body=response.body,
            sha256=response.sha256,
            rows=tuple(rows),
        )


__all__ = [
    "EarningsSession",
    "FINVIZ_ELITE_SCREENER_URL",
    "FinvizScreenerFetchResult",
    "FinvizScreenerRow",
    "FinvizScreenerSource",
    "parse_finviz_earnings_date",
    "parse_finviz_screener_csv",
    "redact_finviz_auth",
    "redact_url_query",
]
