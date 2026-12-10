"""Offline unit, atomicity, fallback, and causality tests for CBOE VIX/VIX3M free-feed collector."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.cohorts.shadow.live_risk_guards_loader import load_live_macro_state
from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_CBOE_PATH,
    FREE_FEEDS_MACRO_ETFS_DIR,
    FREE_FEEDS_MACRO_FRED_DIR,
    load_macro_2of3_stress_dates,
)
from market_predictor.collection.free_feeds import collect_cboe_vix, run_free_data_collectors
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import FreeDataCollectorsRunConfig
from market_predictor.evidence.hashing import file_sha256
from market_predictor.sources.cboe_vix import (
    CBOE_DAILY_COLUMNS,
    CBOE_VIX3M_CSV_URL,
    CBOE_VIX_CSV_URL,
    CboeVixSource,
    cboe_available_at_utc,
    merge_cboe_vix_series,
    parse_cboe_history_csv,
)
from market_predictor.sources.fred_macro import FredMacroSource
from market_predictor.sources.http import HttpByteResponse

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


def test_collect_cboe_vix_atomic_manifest_and_fail_closed_preservation(tmp_path: Path) -> None:
    payloads = {CBOE_VIX_CSV_URL: SAMPLE_VIX_CSV.encode("utf-8"), CBOE_VIX3M_CSV_URL: SAMPLE_VIX3M_CSV.encode("utf-8")}
    res = collect_cboe_vix(output_root=tmp_path, source=CboeVixSource(fetcher=lambda url: payloads[url]))
    assert res.status == "complete" and res.row_count == 5
    assert res.output_dir == tmp_path / "macro_regime" / "cboe"
    assert res.manifest_path is not None and res.manifest_path.is_file()
    assert res.manifest_sha256 == file_sha256(res.manifest_path)

    manifest: dict[str, Any] = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["feed_name"] == "cboe_vix" and manifest["both_valid_rows"] == 2
    for entry in manifest["files"]:
        fpath = res.output_dir / entry["path"]
        assert fpath.is_file() and file_sha256(fpath) == entry["sha256"]

    parquet_path = res.output_dir / "cboe_daily.parquet"
    prior_parquet_sha, prior_manifest_sha = file_sha256(parquet_path), file_sha256(res.manifest_path)
    assert pd.read_parquet(parquet_path)["vix_backwardation"].tolist() == [False, True, None, None, None]

    # HTTP failure and malformed CSV must fail closed without touching prior parquet/manifest
    def _boom(_url: str) -> bytes:
        raise ConnectionError("network down")

    failed_http = collect_cboe_vix(output_root=tmp_path, source=CboeVixSource(fetcher=_boom))
    assert failed_http.status == "failed" and failed_http.manifest_path is None
    assert file_sha256(parquet_path) == prior_parquet_sha and file_sha256(res.manifest_path) == prior_manifest_sha

    failed_parse = collect_cboe_vix(output_root=tmp_path, source=CboeVixSource(fetcher=lambda _u: b"bad_header\n1\n"))
    assert failed_parse.status == "failed" and file_sha256(parquet_path) == prior_parquet_sha


def test_runner_isolates_cboe_vix_failure_from_other_feeds(tmp_path: Path) -> None:
    class _StubFredClient:
        def get_bytes_with_metadata(self, url: str, *, params: dict[str, Any] | None = None, **_: Any) -> Any:
            sid = str((params or {}).get("id", "BAMLH0A0HYM2"))
            body = f"observation_date,{sid}\n2026-12-08,3.20\n".encode()
            return HttpByteResponse(
                body=body, requested_url=url, final_url=url, redirect_chain=(), status_code=200,
                retrieved_at_utc=datetime(2026, 12, 9, 22, 0, tzinfo=UTC), content_type="text/csv",
                content_encoding=None, etag=None, last_modified=None, body_length=len(body),
                sha256=sha256(body).hexdigest(), body_representation="http_entity_encoded", safe_headers=(),
            )

    cfg = FreeDataCollectorsRunConfig(
        output_root=tmp_path, enable_fred_macro=True, enable_macro_etfs=False, enable_cboe_vix=True,
        enable_finra_short_volume=False, enable_finra_short_interest=False, enable_finviz_screener=False,
        enable_ibkr_short_borrow=False, enable_ibkr_wsh_events=False, enable_alpaca_opra_snapshots=False,
        use_heavy_job_lease=False,
    )

    def _fail_cboe(_url: str) -> bytes:
        raise TimeoutError("cboe timeout")

    summary = run_free_data_collectors(
        cfg, session_date=date(2026, 12, 9),
        fred_source=FredMacroSource(client=_StubFredClient()),  # type: ignore[arg-type]
        cboe_vix_source=CboeVixSource(fetcher=_fail_cboe), memory_guard=lambda _stage: None,
    )
    by_name = {r.feed_name: r.status for r in summary.results}
    assert by_name["fred_macro"] == "complete" and by_name["cboe_vix"] == "failed"
    assert summary.overall_status == "failed"


def test_loaders_prefer_fresh_cboe_fallback_legacy_and_reject_future_poison(tmp_path: Path) -> None:
    days = [ts.date() for ts in pd.bdate_range(end=date(2026, 12, 9), periods=70)]
    decision_day = days[-1]
    assert decision_day == date(2026, 12, 9)
    _write_macro_etfs_and_fred(tmp_path, days, breadth_stress_from_idx=60)

    # 1. Legacy fallback when fresh free-feed parquet is absent
    legacy_path = tmp_path / "data/research/research_lane/cboe_vol_indices/cboe_daily.parquet"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"session_date": [d.isoformat() for d in days], "vix": [15.0] * len(days), "vix3m": [18.0] * len(days)}
    ).to_parquet(legacy_path, index=False)

    legacy_stress, legacy_meta = load_macro_2of3_stress_dates(tmp_path, days)
    legacy_live = load_live_macro_state(tmp_path, decision_day)
    assert legacy_meta["vix_loaded"] is True and legacy_meta["vix_path"].endswith("cboe_vol_indices/cboe_daily.parquet")
    assert legacy_live.available is True and legacy_live.vix_backwardation is False
    assert decision_day.isoformat() not in legacy_stress and legacy_live.macro_2of3_stress is False

    # 2. Fresh free-feed parquet overrides legacy archive (triggers backwardation + 2-of-3 stress with breadth)
    vix_lines = ["DATE,CLOSE"] + [f"{d.strftime('%m/%d/%Y')},{27.0 if i >= 65 else 15.0}" for i, d in enumerate(days)]
    vix3m_lines = ["DATE,CLOSE"] + [f"{d.strftime('%m/%d/%Y')},{20.0 if i >= 65 else 18.0}" for i, d in enumerate(days)]
    fresh_payloads = {
        CBOE_VIX_CSV_URL: ("\n".join(vix_lines) + "\n").encode("utf-8"),
        CBOE_VIX3M_CSV_URL: ("\n".join(vix3m_lines) + "\n").encode("utf-8"),
    }
    col_res = collect_cboe_vix(
        output_root=tmp_path / "data" / "raw" / "free_feeds",
        source=CboeVixSource(fetcher=lambda url: fresh_payloads[url]),
    )
    assert col_res.status == "complete" and (tmp_path / FREE_FEEDS_MACRO_CBOE_PATH).is_file()

    fresh_stress, fresh_meta = load_macro_2of3_stress_dates(tmp_path, days)
    fresh_live = load_live_macro_state(tmp_path, decision_day)
    assert fresh_meta["vix_loaded"] is True and fresh_meta["vix_path"].endswith("macro_regime/cboe/cboe_daily.parquet")
    assert fresh_live.available is True and fresh_live.vix_backwardation is True
    assert decision_day.isoformat() in fresh_stress and fresh_live.macro_2of3_stress is True

    # 3. Custom parquet using ("date", "vix_close", "vix3m_close") columns works in both loaders
    date_col_parquet = tmp_path / "custom_date_vix.parquet"
    pd.DataFrame(
        {"date": [d.isoformat() for d in days], "vix_close": [26.0] * len(days), "vix3m_close": [20.0] * len(days)}
    ).to_parquet(date_col_parquet, index=False)
    custom_stress, custom_meta = load_macro_2of3_stress_dates(tmp_path, days, vix_parquet=date_col_parquet)
    custom_live = load_live_macro_state(tmp_path, decision_day, vix_parquet=date_col_parquet)
    assert custom_meta["vix_loaded"] is True and decision_day.isoformat() in custom_stress
    assert custom_live.vix_backwardation is True

    # 4. Future-poison invariance: rows with session_date > decision_date have zero effect
    clean_root, poison_root = tmp_path / "clean_fp", tmp_path / "poison_fp"
    for r in (clean_root, poison_root):
        _write_macro_etfs_and_fred(r, days, breadth_stress_from_idx=60)
    clean_vix = pd.DataFrame(
        {"session_date": [d.isoformat() for d in days], "vix_close": [14.0] * len(days), "vix3m_close": [18.0] * len(days)}
    )
    future_rows = pd.DataFrame(
        {
            "session_date": ["2026-12-10", "2026-12-11", "2026-12-14"],
            "vix_close": [90.0, 92.0, 95.0],
            "vix3m_close": [18.0, 18.0, 18.0],
        }
    )
    poison_vix = pd.concat([clean_vix, future_rows], ignore_index=True)
    for r, frame in ((clean_root, clean_vix), (poison_root, poison_vix)):
        p = r / FREE_FEEDS_MACRO_CBOE_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)

    clean_s, _ = load_macro_2of3_stress_dates(clean_root, days)
    poison_s, _ = load_macro_2of3_stress_dates(poison_root, days)
    clean_l, poison_l = load_live_macro_state(clean_root, decision_day), load_live_macro_state(poison_root, decision_day)
    assert clean_s == poison_s and clean_l.macro_2of3_stress == poison_l.macro_2of3_stress
    assert clean_l.vix_backwardation is False and poison_l.vix_backwardation is False

    # 5. Stale CBOE feed (> 10 calendar days old) returns explicit None (never coerced to False)
    stale_vix = tmp_path / "stale_vix.parquet"
    pd.DataFrame({"session_date": ["2026-11-20"], "vix_close": [14.0], "vix3m_close": [18.0]}).to_parquet(
        stale_vix, index=False
    )
    assert load_live_macro_state(tmp_path, decision_day, vix_parquet=stale_vix).vix_backwardation is None
