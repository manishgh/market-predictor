"""Offline unit, atomicity, fallback, and causality tests for CBOE VIX/VIX3M free-feed collector."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_ETFS_DIR,
    FREE_FEEDS_MACRO_FRED_DIR,
)
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.cboe_vix import (
    CBOE_DAILY_COLUMNS,
    CBOE_VIX_CSV_URL,
    CboeVixSource,
    cboe_available_at_utc,
    merge_cboe_vix_series,
    parse_cboe_history_csv,
)

SAMPLE_VIX_CSV = (
    "\ufeffDATE,OPEN,HIGH,LOW,CLOSE\n"
    "07/09/2026,14.0,15.0,13.5,14.50\n"
    "12/4/2026,24.0,26.0,23.5,25.00\n"
    "2026-12-07,18.0,19.0,17.5,0.0\n"
    "2026-12-08,19.0,20.0,18.5,-2.5\n"
    "2026-12-09,20.0,21.0,19.5,22.00\n"
)
SAMPLE_VIX3M_CSV = (
    "Date,Open,High,Low,Close\n"
    "07/09/2026,17.0,17.5,16.5,17.50\n"
    "12/04/2026,20.0,21.0,19.5,20.00\n"
    "2026-12-07,19.0,19.5,18.5,19.00\n"
    "2026-12-08,19.0,19.5,18.5,NA\n"
    "2026-12-09,21.0,21.5,20.5,\n"
)


def _write_macro_etfs_and_fred(root: Path, days: list[date], *, breadth_stress_from_idx: int | None = None) -> None:
    etfs_dir = root / FREE_FEEDS_MACRO_ETFS_DIR
    fred_dir = root / FREE_FEEDS_MACRO_FRED_DIR
    etfs_dir.mkdir(parents=True, exist_ok=True)
    fred_dir.mkdir(parents=True, exist_ok=True)
    iso, n = [d.isoformat() for d in days], len(days)
    rsp = [165.0 + 0.05 * i if (breadth_stress_from_idx is None or i < breadth_stress_from_idx) else 140.0 for i in range(n)]
    series = {
        "HYG": [80.0 + 0.01 * i for i in range(n)], "IEF": [95.0] * n,
        "RSP": rsp, "SPY": [500.0 + 0.1 * i for i in range(n)],
    }
    for sym, vals in series.items():
        pd.DataFrame({"symbol": sym, "session_date": iso, "available_date": iso, "close": vals}).to_parquet(
            etfs_dir / f"{sym.lower()}_daily.parquet", index=False
        )
    for sid, fname, val in (("BAMLH0A0HYM2", "bamlh0a0hym2.parquet", 3.2), ("T10Y2Y", "t10y2y.parquet", 0.4)):
        pd.DataFrame({"series_id": sid, "observation_date": iso, "available_date": iso, "value": [val] * n}).to_parquet(
            fred_dir / fname, index=False
        )


def test_parse_and_merge_cboe_csv_dates_missing_and_backwardation_semantics() -> None:
    df = merge_cboe_vix_series(
        parse_cboe_history_csv(SAMPLE_VIX_CSV, series_name="VIX"),
        parse_cboe_history_csv(SAMPLE_VIX3M_CSV, series_name="VIX3M"),
    )
    assert tuple(df.columns) == CBOE_DAILY_COLUMNS
    assert df["session_date"].tolist() == ["2026-07-09", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"]
    assert df["available_date"].tolist() == df["session_date"].tolist()
    assert df.loc[0, "available_at_utc"] == "2026-07-09T20:15:00+00:00"
    assert df.loc[1, "available_at_utc"] == "2026-12-04T21:15:00+00:00"
    assert cboe_available_at_utc(date(2026, 12, 9)).isoformat() == "2026-12-09T21:15:00+00:00"

    assert df.loc[0, "vix_to_vix3m_ratio"] == pytest.approx(14.50 / 17.50)
    assert df.loc[0, "vix_backwardation"] is False
    assert df.loc[1, "vix_to_vix3m_ratio"] == pytest.approx(25.00 / 20.00)
    assert df.loc[1, "vix_backwardation"] is True

    # Non-positive (0.0, -2.5) and missing ("NA", "") stay NaN / None (never zero-filled or False)
    for idx in (2, 3, 4):
        assert math.isnan(float(df.loc[idx, "vix_to_vix3m_ratio"]))
        assert df.loc[idx, "vix_backwardation"] is None
    assert math.isnan(float(df.loc[2, "vix_close"])) and math.isnan(float(df.loc[3, "vix_close"]))
    assert math.isnan(float(df.loc[3, "vix3m_close"])) and math.isnan(float(df.loc[4, "vix3m_close"]))

    with pytest.raises(DataReadinessError):
        parse_cboe_history_csv("<html><body>503 Service Unavailable</body></html>", series_name="VIX")


def test_cboe_vix_source_supports_session_retry_and_user_agent() -> None:
    calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes) -> None:
            self.status_code, self.content = status_code, content

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FlakySession:
        def __init__(self) -> None:
            self._vix_attempts = 0

        def get(self, url: str, *, headers: dict[str, str], timeout: int) -> _FakeResp:
            assert timeout == 15
            calls.append((url, headers["User-Agent"]))
            if url == CBOE_VIX_CSV_URL:
                self._vix_attempts += 1
                return _FakeResp(503, b"retry") if self._vix_attempts == 1 else _FakeResp(200, b"DATE,CLOSE\n12/09/2026,24.0\n")
            return _FakeResp(200, b"DATE,CLOSE\n12/09/2026,20.0\n")

    res = CboeVixSource(session=_FlakySession(), timeout=15, retries=2, pause=0.0).fetch_daily()
    assert len(res.frame) == 1 and res.frame.loc[0, "vix_backwardation"] is True
    assert len(calls) == 3 and all(ua.startswith("Mozilla/5.0") for _, ua in calls)
