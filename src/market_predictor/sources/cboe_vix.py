"""Official CBOE historical daily VIX and VIX3M CSV source adapter."""

from __future__ import annotations

import csv
import io
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from datetime import time as dt_time
from hashlib import sha256
from typing import Any, Final
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.http import HttpClient

CBOE_VIX_CSV_URL: Final[str] = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
CBOE_VIX3M_CSV_URL: Final[str] = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv"
DEFAULT_CBOE_USER_AGENT: Final[str] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 market-predictor/1.0"
)
CBOE_SETTLEMENT_TIME_ET: Final[dt_time] = dt_time(16, 15)
_MARKET_TZ: Final[ZoneInfo] = ZoneInfo(MARKET_TIMEZONE)
_MISSING_TOKENS: Final[frozenset[str]] = frozenset({"", ".", "NA", "N/A", "NULL", "NONE", "NAN"})
_RETRIABLE_STATUSES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})
CBOE_DAILY_COLUMNS: Final[tuple[str, ...]] = (
    "session_date", "available_date", "available_at_utc",
    "vix_close", "vix3m_close", "vix_to_vix3m_ratio", "vix_backwardation",
)


@dataclass(frozen=True, slots=True)
class CboeVixFetchResult:
    """Raw CSV payloads and merged causal daily CBOE VIX/VIX3M DataFrame."""

    observed_at_utc: datetime
    vix_url: str
    vix3m_url: str
    vix_raw_body: bytes
    vix3m_raw_body: bytes
    vix_sha256: str
    vix3m_sha256: str
    frame: pd.DataFrame


def cboe_available_at_utc(session_date: date) -> datetime:
    """Return post-16:15 America/New_York CBOE settlement timestamp converted to UTC."""
    return datetime.combine(session_date, CBOE_SETTLEMENT_TIME_ET, tzinfo=_MARKET_TZ).astimezone(UTC)


def _parse_cboe_date(raw: object) -> date | None:
    text = str(raw if raw is not None else "").strip()
    if not text:
        return None
    try:
        if "/" in text:
            parts = text.split("/")
            return date(int(parts[2].strip()), int(parts[0].strip()), int(parts[1].strip())) if len(parts) == 3 else None
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _parse_positive_close(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if text.upper() in _MISSING_TOKENS:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def parse_cboe_history_csv(csv_text: str, *, series_name: str = "VIX") -> dict[date, float | None]:
    """Parse one CBOE daily CSV into ``{session_date: close_or_None}`` (supports ``MM/DD/YYYY`` & ISO)."""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise DataReadinessError(f"CBOE {series_name} CSV has no header row.")
    header_map = {name.strip().lower(): name for name in reader.fieldnames if name is not None}
    date_col, close_col = header_map.get("date"), header_map.get("close")
    if date_col is None or close_col is None:
        raise DataReadinessError(f"CBOE {series_name} CSV missing DATE/CLOSE columns: {reader.fieldnames}")
    by_date: dict[date, float | None] = {}
    for row in reader:
        parsed_date = _parse_cboe_date(row.get(date_col))
        if parsed_date is not None:
            by_date[parsed_date] = _parse_positive_close(row.get(close_col))
    return by_date


def merge_cboe_vix_series(
    vix_by_date: Mapping[date, float | None],
    vix3m_by_date: Mapping[date, float | None],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Outer-join parsed VIX and VIX3M closes on ``session_date`` with explicit causal availability."""
    all_dates = [
        d for d in sorted(set(vix_by_date) | set(vix3m_by_date))
        if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)
    ]
    s_dates, a_utcs, vix_vals, vix3m_vals, ratios = [], [], [], [], []
    backwardations: list[bool | None] = []
    for d in all_dates:
        vix_v = _parse_positive_close(vix_by_date.get(d))
        vix3m_v = _parse_positive_close(vix3m_by_date.get(d))
        if vix_v is not None and vix3m_v is not None:
            ratio, back = vix_v / vix3m_v, bool(vix_v > vix3m_v)
        else:
            ratio, back = math.nan, None
        s_dates.append(d.isoformat())
        a_utcs.append(cboe_available_at_utc(d).isoformat())
        vix_vals.append(vix_v if vix_v is not None else math.nan)
        vix3m_vals.append(vix3m_v if vix3m_v is not None else math.nan)
        ratios.append(ratio)
        backwardations.append(back)
    return pd.DataFrame(
        {
            "session_date": pd.Series(s_dates, dtype="object"), "available_date": pd.Series(list(s_dates), dtype="object"),
            "available_at_utc": pd.Series(a_utcs, dtype="object"), "vix_close": pd.Series(vix_vals, dtype="float64"),
            "vix3m_close": pd.Series(vix3m_vals, dtype="float64"), "vix_to_vix3m_ratio": pd.Series(ratios, dtype="float64"),
            "vix_backwardation": pd.Series(backwardations, dtype="object"),
        },
        columns=list(CBOE_DAILY_COLUMNS),
    )


class CboeVixSource:
    """Fetch official CBOE daily VIX and VIX3M CSV histories with retry/timeout handling."""

    def __init__(
        self, *, vix_url: str = CBOE_VIX_CSV_URL, vix3m_url: str = CBOE_VIX3M_CSV_URL,
        client: HttpClient | None = None, fetcher: Callable[[str], bytes] | None = None,
        session: Any | None = None, user_agent: str = DEFAULT_CBOE_USER_AGENT,
        timeout: int = 30, retries: int = 3, pause: float = 1.0,
    ) -> None:
        if retries < 1 or timeout <= 0:
            raise ValueError("retries must be >= 1 and timeout must be > 0")
        self.vix_url, self.vix3m_url = vix_url, vix3m_url
        self._fetcher, self._session = fetcher, session
        self.user_agent, self.timeout, self.retries, self.pause = user_agent, timeout, retries, pause
        self.client = client or (
            HttpClient(user_agent=user_agent, timeout=timeout) if fetcher is None and session is None else None
        )

    def _download_bytes(self, url: str, series_name: str) -> tuple[bytes, datetime]:
        if self._fetcher is not None:
            try:
                raw = self._fetcher(url)
            except Exception as exc:
                raise DataReadinessError(f"CBOE {series_name} fetch failed for {url}: {exc}") from exc
            if not isinstance(raw, (bytes, bytearray)):
                raise DataReadinessError(f"CBOE {series_name} fetcher returned non-bytes for {url}")
            return bytes(raw), datetime.now(UTC)

        if self._session is not None:
            last_error: Exception | None = None
            for attempt in range(self.retries):
                try:
                    resp = self._session.get(url, headers={"User-Agent": self.user_agent}, timeout=self.timeout)
                    if int(getattr(resp, "status_code", 200)) in _RETRIABLE_STATUSES and attempt < self.retries - 1:
                        time.sleep(self.pause * (2**attempt))
                        continue
                    resp.raise_for_status()
                    return bytes(resp.content), datetime.now(UTC)
                except requests.RequestException as exc:
                    last_error = exc
                    sc = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
                    if sc is not None and sc not in _RETRIABLE_STATUSES:
                        break
                    if attempt < self.retries - 1:
                        time.sleep(self.pause * (2**attempt))
                except Exception as exc:
                    raise DataReadinessError(f"CBOE {series_name} fetch failed for {url}: {exc}") from exc
            raise DataReadinessError(f"CBOE {series_name} fetch failed for {url}: {last_error}") from last_error

        assert self.client is not None
        try:
            response = self.client.get_bytes_with_metadata(url, retries=self.retries, pause=self.pause)
        except Exception as exc:
            raise DataReadinessError(f"CBOE {series_name} fetch failed for {url}: {exc}") from exc
        return response.body, response.retrieved_at_utc.astimezone(UTC)

    def fetch_daily(self, *, start_date: date | None = None, end_date: date | None = None) -> CboeVixFetchResult:
        """Download and merge daily CBOE VIX and VIX3M close histories."""
        vix_bytes, vix_obs = self._download_bytes(self.vix_url, "VIX")
        vix3m_bytes, vix3m_obs = self._download_bytes(self.vix3m_url, "VIX3M")
        vix_parsed = parse_cboe_history_csv(vix_bytes.decode("utf-8", errors="replace"), series_name="VIX")
        vix3m_parsed = parse_cboe_history_csv(vix3m_bytes.decode("utf-8", errors="replace"), series_name="VIX3M")
        if not vix_parsed or not vix3m_parsed:
            raise DataReadinessError("CBOE VIX or VIX3M CSV response contained zero valid dates.")
        frame = merge_cboe_vix_series(vix_parsed, vix3m_parsed, start_date=start_date, end_date=end_date)
        return CboeVixFetchResult(
            observed_at_utc=max(vix_obs, vix3m_obs), vix_url=self.vix_url, vix3m_url=self.vix3m_url,
            vix_raw_body=vix_bytes, vix3m_raw_body=vix3m_bytes,
            vix_sha256=sha256(vix_bytes).hexdigest(), vix3m_sha256=sha256(vix3m_bytes).hexdigest(), frame=frame,
        )


__all__ = [
    "CBOE_DAILY_COLUMNS", "CBOE_SETTLEMENT_TIME_ET", "CBOE_VIX3M_CSV_URL", "CBOE_VIX_CSV_URL",
    "DEFAULT_CBOE_USER_AGENT", "CboeVixFetchResult", "CboeVixSource",
    "cboe_available_at_utc", "merge_cboe_vix_series", "parse_cboe_history_csv",
]
