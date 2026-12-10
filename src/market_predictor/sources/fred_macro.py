"""Point-in-time FRED macro series adapter (public CSV and optional vintage API)."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Final, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

from market_predictor.config import Settings, get_settings
from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.http import HttpClient

FRED_GRAPH_CSV_URL: Final[str] = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_OBSERVATIONS_URL: Final[str] = "https://api.stlouisfed.org/fred/series/observations"
_API_KEY_PARAM_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(api_key=)[^&\s\"']+")


def redact_fred_secret(value: object, api_key: str | None = None) -> str:
    """Scrub ``api_key=`` query parameters and raw FRED API key literals from strings."""
    text = _API_KEY_PARAM_RE.sub(r"\1<REDACTED>", str(value))
    if api_key:
        text = text.replace(api_key, "<REDACTED>")
    return text


def redact_fred_url(url: str, api_key: str | None = None) -> str:
    """Redact ``api_key`` query parameters from a FRED request URL while keeping non-secret params."""
    parts = urlsplit(url)
    cleaned_pairs = [
        (k, "<REDACTED>" if k.lower() == "api_key" else v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
    ]
    rebuilt = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(cleaned_pairs), parts.fragment))
    return redact_fred_secret(rebuilt, api_key)


def shift_xnys_sessions(start_day: date, sessions_forward: int) -> date:
    """Shift ``start_day`` forward by ``sessions_forward`` XNYS trading sessions."""
    if sessions_forward < 0:
        raise ValueError("sessions_forward must be non-negative")
    cal = get_xnys_calendar()
    ts = pd.Timestamp(start_day)
    if sessions_forward == 0:
        candidates = cal.sessions[cal.sessions >= ts]
        if len(candidates) == 0:
            raise DataReadinessError(f"XNYS calendar has no session on or after {start_day.isoformat()}")
        resolved = pd.Timestamp(candidates[0])
        return date(int(resolved.year), int(resolved.month), int(resolved.day))
    candidates = cal.sessions[cal.sessions > ts]
    if len(candidates) < sessions_forward:
        raise DataReadinessError(
            f"XNYS calendar does not have {sessions_forward} sessions after {start_day.isoformat()}"
        )
    resolved = pd.Timestamp(candidates[sessions_forward - 1])
    return date(int(resolved.year), int(resolved.month), int(resolved.day))


@dataclass(frozen=True, slots=True)
class FredObservation:
    """One causal FRED macro observation with explicit observation and availability dates."""

    series_id: str
    observation_date: date
    available_date: date
    value: float
    realtime_start: date | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "observation_date": self.observation_date.isoformat(),
            "available_date": self.available_date.isoformat(),
            "value": self.value,
            "realtime_start": self.realtime_start.isoformat() if self.realtime_start is not None else None,
        }


@dataclass(frozen=True, slots=True)
class FredSeriesFetchResult:
    """Raw transport payload and parsed causal observations for one FRED series."""

    series_id: str
    source_mode: Literal["fred_public_csv", "fred_api"]
    requested_url: str
    observed_at_utc: datetime
    raw_body: bytes
    sha256: str
    publication_lag_sessions: int
    observations: tuple[FredObservation, ...]


def _parse_optional_fred_float(raw: object) -> float | None:
    text = str(raw if raw is not None else "").strip()
    if not text or text in {".", "NA", "N/A", "nan", "NaN"}:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def parse_fred_csv(
    csv_text: str,
    series_id: str,
    *,
    publication_lag_sessions: int = 1,
) -> list[FredObservation]:
    """Parse public FRED CSV text and apply a conservative XNYS publication-lag shift.

    Skips ``.`` missing markers and non-finite values cleanly.
    """
    if publication_lag_sessions < 1:
        raise ValueError("publication_lag_sessions must be >= 1 to enforce point-in-time causality")
    normalized_series = series_id.strip().upper()
    if not normalized_series:
        raise ValueError("series_id must be non-empty")

    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return []
    header_map = {name.strip().lower(): name for name in reader.fieldnames if name is not None}
    date_col = header_map.get("observation_date") or header_map.get("date")
    value_col = header_map.get(normalized_series.lower())
    if value_col is None:
        non_date_cols = [name for name in reader.fieldnames if name and name != date_col]
        value_col = non_date_cols[0] if len(non_date_cols) == 1 else None
    if date_col is None or value_col is None:
        raise DataReadinessError(
            f"FRED CSV for {normalized_series} is missing required date/value columns: {reader.fieldnames}"
        )

    by_date: dict[date, FredObservation] = {}
    for row in reader:
        raw_date = str(row.get(date_col) or "").strip()
        if not raw_date:
            continue
        try:
            obs_date = date.fromisoformat(raw_date[:10])
        except ValueError:
            continue
        value = _parse_optional_fred_float(row.get(value_col))
        if value is None:
            continue
        avail_date = shift_xnys_sessions(obs_date, publication_lag_sessions)
        by_date[obs_date] = FredObservation(
            series_id=normalized_series,
            observation_date=obs_date,
            available_date=avail_date,
            value=value,
            realtime_start=None,
        )
    return [by_date[key] for key in sorted(by_date)]


def parse_fred_api_observations(
    payload: Mapping[str, Any],
    series_id: str,
    *,
    publication_lag_sessions: int = 1,
) -> list[FredObservation]:
    """Parse FRED JSON ``observations`` using conservative ``max(realtime_start, lagged_date)``."""
    if publication_lag_sessions < 1:
        raise ValueError("publication_lag_sessions must be >= 1 to enforce point-in-time causality")
    normalized_series = series_id.strip().upper()
    if not normalized_series:
        raise ValueError("series_id must be non-empty")
    raw_obs = payload.get("observations")
    if not isinstance(raw_obs, list):
        raise DataReadinessError(f"FRED API response for {normalized_series} is missing an observations list")

    by_date: dict[date, FredObservation] = {}
    for item in raw_obs:
        if not isinstance(item, Mapping):
            continue
        raw_date = str(item.get("date") or "").strip()
        if not raw_date:
            continue
        try:
            obs_date = date.fromisoformat(raw_date[:10])
        except ValueError:
            continue
        value = _parse_optional_fred_float(item.get("value"))
        if value is None:
            continue
        rt_raw = str(item.get("realtime_start") or "").strip()
        rt_date: date | None = None
        if rt_raw:
            try:
                rt_date = date.fromisoformat(rt_raw[:10])
            except ValueError:
                rt_date = None
        lagged = shift_xnys_sessions(obs_date, publication_lag_sessions)
        avail_date = max(lagged, rt_date) if rt_date is not None else lagged
        by_date[obs_date] = FredObservation(
            series_id=normalized_series,
            observation_date=obs_date,
            available_date=avail_date,
            value=value,
            realtime_start=rt_date,
        )
    return [by_date[key] for key in sorted(by_date)]


class FredMacroSource:
    """Fetch FRED macro series via public CSV (default) or authenticated FRED vintage API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: HttpClient | None = None,
    ) -> None:
        cleaned_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._api_key = cleaned_key
        self.client = client or HttpClient(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) market-predictor/1.0"
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> FredMacroSource:
        resolved = settings or get_settings()
        return cls(api_key=resolved.fred_api_key_value)

    @property
    def uses_api_key(self) -> bool:
        return self._api_key is not None

    def fetch_series(
        self,
        series_id: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        publication_lag_sessions: int = 1,
    ) -> FredSeriesFetchResult:
        """Fetch one FRED series and parse causal observations without leaking ``FRED_API_KEY``."""
        normalized_series = series_id.strip().upper()
        if not normalized_series:
            raise ValueError("series_id must be non-empty")

        if self._api_key is not None:
            params: dict[str, Any] = {
                "series_id": normalized_series,
                "api_key": self._api_key,
                "file_type": "json",
            }
            if start_date is not None:
                params["observation_start"] = start_date.isoformat()
            if end_date is not None:
                params["observation_end"] = end_date.isoformat()
            url = FRED_API_OBSERVATIONS_URL
            mode: Literal["fred_public_csv", "fred_api"] = "fred_api"
        else:
            # Public fredgraph.csv serves cached full-series CSVs fast when queried by id alone;
            # start_date/end_date filtering is applied locally below.
            params = {"id": normalized_series}
            url = FRED_GRAPH_CSV_URL
            mode = "fred_public_csv"

        try:
            response = self.client.get_bytes_with_metadata(url, params=params)
        except Exception as exc:
            redacted = redact_fred_secret(exc, self._api_key)
            raise DataReadinessError(f"FRED fetch failed for {normalized_series}: {redacted}") from None

        observed_at = response.retrieved_at_utc.astimezone(UTC)
        redacted_url = redact_fred_url(response.requested_url, self._api_key)
        text = response.body.decode("utf-8", errors="replace")

        if mode == "fred_api":
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DataReadinessError(f"FRED API response for {normalized_series} is not valid JSON") from exc
            if not isinstance(payload, Mapping):
                raise DataReadinessError(f"FRED API response for {normalized_series} must be a JSON object")
            observations = parse_fred_api_observations(
                payload,
                normalized_series,
                publication_lag_sessions=publication_lag_sessions,
            )
        else:
            observations = parse_fred_csv(
                text,
                normalized_series,
                publication_lag_sessions=publication_lag_sessions,
            )

        if start_date is not None:
            observations = [row for row in observations if row.observation_date >= start_date]
        if end_date is not None:
            observations = [row for row in observations if row.observation_date <= end_date]

        return FredSeriesFetchResult(
            series_id=normalized_series,
            source_mode=mode,
            requested_url=redacted_url,
            observed_at_utc=observed_at,
            raw_body=response.body,
            sha256=response.sha256,
            publication_lag_sessions=publication_lag_sessions,
            observations=tuple(observations),
        )


__all__ = [
    "FRED_API_OBSERVATIONS_URL",
    "FRED_GRAPH_CSV_URL",
    "FredMacroSource",
    "FredObservation",
    "FredSeriesFetchResult",
    "parse_fred_api_observations",
    "parse_fred_csv",
    "redact_fred_secret",
    "redact_fred_url",
    "shift_xnys_sessions",
]
