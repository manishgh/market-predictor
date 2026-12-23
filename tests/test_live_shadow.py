"""One whole night on made-up data: score, save, serve through the API, and stop when any input is stale."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor

from market_predictor.api import create_app
from market_predictor.api_security import ApiSecurityConfig
from market_predictor.cohorts.shadow.live_midcap_features import LIVE_FEATURE_NAMES
from market_predictor.cohorts.shadow.live_scorer import run_live_shadow
from market_predictor.collection.free_feeds.sec_live_collector import collect_sec_live
from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import MidcapLiquidRunConfig
from market_predictor.evidence.hashing import file_sha256
from market_predictor.features.sec_live_store import FACTS_FILE
from market_predictor.modeling.bundles.contracts import (
    DEFAULT_BUNDLE_DIR,
    OOS_PREDICTIONS_REQUIRED_COLUMNS,
    THREE_COHORT_BUNDLE_SCHEMA,
    compute_feature_contract_sha256,
)
from market_predictor.modeling.estimators import Stage2ResidualEstimator
from market_predictor.research_api.stock_predictions_service import StockPredictionsService
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService

DAY = date(2026, 12, 9)
NOW = datetime(2026, 12, 9, 23, 0, tzinfo=UTC)
STOCKS = tuple(f"T{i:02d}" for i in range(1, 41))
INDEX = tuple(f"L{i:02d}" for i in range(1, 41))  # large companies, only in the momentum list
CONFIG = MidcapLiquidRunConfig(top_k=5, hold_rank_buffer=10)


def _parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


class _Sec:
    def identity_for_ticker(self, ticker: str) -> tuple[str, str]:
        return f"{int(ticker[1:]):010d}", ticker

    def fetch_cik_submissions(self, cik: str) -> Mapping[str, object]:
        report = ("10-Q", "2026-11-05T08:00:00.000Z", "", "2026-11-05")
        restated = ("8-K", "2026-12-01T08:00:00.000Z", "4.02", "2026-12-01")
        rows = [restated, report] if cik.endswith("07") else [report]
        return {"name": f"{cik} INC", "sic": "2836" if cik.endswith("09") else "3560", "filings": {"recent": dict(zip(
            ("form", "acceptanceDateTime", "items", "filingDate", "accessionNumber"),
            (*map(list, zip(*rows, strict=True)), [f"{cik}-{i}" for i in range(len(rows))]), strict=True,
        ))}}

    def fetch_cik_company_facts(self, cik: str) -> tuple[Mapping[str, object], Any]:
        shares = [{"end": "2026-10-31", "val": 100_000_000, "accn": f"{cik}-1", "form": "10-Q", "filed": "2026-11-05"}]
        return {"cik": int(cik), "facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": shares}}}}}, None


def _bars(days: list[date]) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    market = rng.normal(0.0004, 0.008, len(days))
    frames = []
    for symbol in ("SPY", *STOCKS, *INDEX):
        own = np.zeros(len(days)) if symbol == "SPY" else rng.normal(0.0, 0.02, len(days))
        close = 60.0 * np.cumprod(1.0 + market + own)
        frames.append(pd.DataFrame({
            "symbol": symbol, "date": days, "open": close * 0.998, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 2_000_000.0,
        }))
    return pd.concat(frames, ignore_index=True)


def _write_bundle(folder: Path) -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, len(LIVE_FEATURE_NAMES)))
    trees = HistGradientBoostingRegressor(max_iter=5)
    model = Stage2ResidualEstimator(residual_estimator=trees, feature_names=LIVE_FEATURE_NAMES).fit(x, x[:, 0])
    cohort = folder / "midcap_liquid"
    cohort.mkdir(parents=True)
    joblib.dump(model, cohort / "model.joblib")
    _parquet(cohort / "oos_predictions.parquet", pd.DataFrame(columns=list(OOS_PREDICTIONS_REQUIRED_COLUMNS), dtype=object))
    contract = compute_feature_contract_sha256(LIVE_FEATURE_NAMES)
    shared = {
        "model_sha256": file_sha256(cohort / "model.joblib"), "feature_contract_sha256": contract,
        "oos_predictions_sha256": file_sha256(cohort / "oos_predictions.parquet"), "actionable": False,
    }
    (cohort / "bundle_manifest.json").write_text(json.dumps({
        "schema": THREE_COHORT_BUNDLE_SCHEMA, "cohort": "midcap_liquid", "research_only": True, "model_name": "test_model",
        "horizon_sessions": 21, "feature_names": list(LIVE_FEATURE_NAMES), **shared,
    }), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({
        "schema": THREE_COHORT_BUNDLE_SCHEMA, "research_only": True, "actionable": False, "cohorts": {"midcap_liquid": {
            "bundle_manifest_path": "midcap_liquid/bundle_manifest.json", "model_path": "midcap_liquid/model.joblib",
            "oos_predictions_path": "midcap_liquid/oos_predictions.parquet",
            "bundle_manifest_sha256": file_sha256(cohort / "bundle_manifest.json"), **shared,
        }},
    }), encoding="utf-8")


@pytest.fixture(scope="module")
def night(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pd.DataFrame]:
    root = tmp_path_factory.mktemp("night")
    feeds = root / "data/raw/free_feeds"
    calendar = get_xnys_calendar()
    days = [pd.Timestamp(s).date() for s in calendar.sessions_window(pd.Timestamp(DAY), -320)]
    iso = [d.isoformat() for d in days]
    for symbol in ("HYG", "IEF", "RSP", "SPY"):
        _parquet(feeds / f"macro_regime/etfs/{symbol.lower()}_daily.parquet", pd.DataFrame(
            {"symbol": symbol, "session_date": iso, "available_date": iso, "close": np.linspace(90.0, 100.0, len(iso))}))
    _parquet(feeds / "macro_regime/fred/fred_macro_observations.parquet", pd.concat([
        pd.DataFrame({"series_id": name, "observation_date": iso, "available_date": iso, "value": 3.0})
        for name in ("BAMLH0A0HYM2", "T10Y2Y")]))
    _parquet(feeds / "macro_regime/cboe/cboe_daily.parquet", pd.DataFrame(
        {"session_date": iso, "available_date": iso, "vix_close": 15.0, "vix3m_close": 18.0}))
    _parquet(feeds / f"finviz_screener/{DAY}/screener_snapshot.parquet", pd.DataFrame({
        "ticker": STOCKS, "industry": "Machinery", "market_cap_usd": 6_000.0,
        "earnings_date": ["2026-12-10" if t == "T11" else "2026-11-05" for t in STOCKS], "earnings_session": "BMO"}))
    _parquet(feeds / f"finra_short/short_interest/{DAY}/equity_short_interest.parquet", pd.DataFrame({
        "symbol": STOCKS, "settlement_date": "2026-11-13", "dissemination_date": "2026-11-24",
        "current_short_position_quantity": 1_000_000.0, "days_to_cover_quantity": [25.0 if t == "T05" else 2.0 for t in STOCKS]}))
    _parquet(feeds / f"sp500_members/{DAY}/members.parquet", pd.DataFrame(
        {"ticker": ["T01", "T02-B", *INDEX], "issuer": ["T01", "T02", "L01", *INDEX[:-1]],  # L01 and L02 are one company
         "as_of_date": "2026-12-08", "observed_at_utc": "2026-12-09T22:45:00+00:00"}))
    assert collect_sec_live(root=root, output_root=feeds, session_date=DAY, tickers=STOCKS, source=_Sec()).status == "complete"
    _write_bundle(root / DEFAULT_BUNDLE_DIR)
    return root, _bars(days)


def _score(root: Path, bars: pd.DataFrame, output: Path, **changes: Any) -> dict[str, Any]:
    options: dict[str, Any] = {"bars_df": bars, "news_articles": (), "now": NOW, "decision_date": DAY, **changes}
    return run_live_shadow(root=root, output_dir=output, midcap_config=CONFIG, **options)


def test_a_fresh_night_is_scored_and_served(night: tuple[Path, pd.DataFrame], tmp_path: Path) -> None:
    root, bars = night
    future = bars.loc[bars["date"] == DAY].assign(date=DAY + timedelta(days=1), close=9_999.0)
    result = _score(root, pd.concat([bars, future]), tmp_path)
    assert result["candidate_counts"] == {"midcap_liquid": 5} and result["actionable"] is False
    scores = pd.read_parquet(Path(result["snapshot_dir"]) / "live_scores.parquet").set_index("ticker")
    # Left out: the S&P 500 stock, the other share class of an S&P 500 company, and the biotech. Everything else is ranked.
    assert set(scores.index) == set(STOCKS) - {"T01", "T02", "T09"}
    assert scores["score"].is_monotonic_decreasing and scores["ref_close_usd"].max() < 9_000.0
    actions = scores["combined_signal_action"]
    assert actions["T05"] == "VETO_HIGH_DTC"
    assert actions["T07"] == "SELL_NEGATIVE_NEWS"  # the restatement notice in the SEC store
    assert actions["T11"] not in {"BUY", "HOLD"}
    assert not {"T05"} & set(scores.index[scores["target_weight"] > 0])
    assert scores["target_weight"].sum() == pytest.approx(1.0 if (actions == "BUY").any() else 0.0)

    momentum = pd.read_parquet(Path(result["snapshot_dir"]) / "sp500_momentum.parquet")
    assert set(momentum["ticker"]) == {"T01", "T02-B", *INDEX} - {"L02"}
    assert not momentum["actionable"].any() and momentum["research_only"].all()
    assert result["sp500_momentum_picks"] == momentum.loc[momentum["picked"], "ticker"].tolist()
    assert 0 < len(result["sp500_momentum_picks"]) <= 5 and set(momentum.loc[momentum["picked"], "rule"]) == {"may_buy"}
    assert momentum["ref_close_usd"].max() < 9_000.0
    assert momentum.set_index("ticker")["rule"]["T02-B"] == "no_data"

    api = TestClient(create_app(
        ThreeCohortResearchService(repository_root=root, bundle_dir=root / DEFAULT_BUNDLE_DIR, shadow_dir=tmp_path),
        stock_predictions_service=StockPredictionsService(root, shadow_dir=tmp_path),
        security_config=ApiSecurityConfig(mode="disabled"),
    ))
    best, pick = scores.index[0], result["sp500_momentum_picks"][0]
    asked = api.post("/v1/research/predictions", json={"tickers": [best, pick, "L02", "T02.B"]}).json()["predictions"]
    assert (asked[0]["midcap"]["rank"], asked[0]["midcap"]["stocks_ranked"]) == (1, len(scores))
    assert (asked[1]["sp500"]["rank"], asked[1]["sp500"]["picked"], asked[1]["midcap"]["status"]) == (1, True, "not_covered")
    assert asked[2]["sp500"]["scored_ticker"] == "L01"  # the other share class of that company
    assert asked[3]["sp500"]["reason"].startswith("Too little price history")
    latest = api.get("/v1/research/cohorts/latest-shadow", params={"cohort": "midcap_liquid"}).json()
    assert [row["rank"] for row in latest["ranked_candidates"]] == [1, 2, 3, 4, 5]
    held = api.post("/v1/research/cohorts/monitor", json={
        "cohort": "midcap_liquid", "positions": [{"ticker": "T07"}], "watchlist": ["T05"]}).json()
    assert held["monitored_positions"][0]["ticker"] == "T07" and held["actionable"] is False
    retired = api.get("/v1/research/cohorts/latest-shadow", params={"cohort": "sp500"})
    assert retired.status_code == 422


def test_scores_do_not_depend_on_later_bars(night: tuple[Path, pd.DataFrame], tmp_path: Path) -> None:
    root, bars = night
    later = bars.loc[bars["date"] == DAY].assign(date=DAY + timedelta(days=1), close=1.0, volume=9e9)
    clean, poisoned = (
        Path(_score(root, frame, tmp_path / name)["snapshot_dir"])
        for name, frame in (("clean", bars), ("poisoned", pd.concat([bars, later])))
    )
    for table in ("live_scores.parquet", "sp500_momentum.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(clean / table), pd.read_parquet(poisoned / table))


@pytest.mark.parametrize(("break_it", "reason"), [
    (lambda root: (root / "data/raw/free_feeds/sec_live/_manifest.json").unlink(), "No usable SEC filings store"),
    (lambda root: _age_sec_store(root), "SEC filings were last checked for 2026-12-08"),
    (lambda root: shutil.move(
        root / f"data/raw/free_feeds/finviz_screener/{DAY}", root / "data/raw/free_feeds/finviz_screener/2026-12-08"),
     "screener snapshot is from 2026-12-08"),
    (lambda root: shutil.rmtree(root / "data/raw/free_feeds/macro_regime/cboe"), "out of date: VIX"),
    (lambda root: shutil.rmtree(root / "data/raw/free_feeds/finra_short"), "short-interest data is missing"),
    (lambda root: shutil.rmtree(root / "data/raw/free_feeds/sp500_members"), "S&P 500 list is missing"),
    (lambda root: _change_index_list(root, as_of_date="2026-12-07"), "S&P 500 list is from 2026-12-07"),
    (lambda root: _change_index_list(root, observed_at_utc="2026-12-10T15:00:00+00:00"), "S&P 500 list is missing"),
])
def test_a_stale_night_stops_and_saves_nothing(
    night: tuple[Path, pd.DataFrame], tmp_path: Path, break_it: Any, reason: str,
) -> None:
    root, bars = night
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    break_it(copy)
    with pytest.raises(DataReadinessError, match=reason):
        _score(copy, bars, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _change_index_list(root: Path, **changes: str) -> None:
    path = root / f"data/raw/free_feeds/sp500_members/{DAY}/members.parquet"
    pd.read_parquet(path).assign(**changes).to_parquet(path, index=False)


def _age_sec_store(root: Path) -> None:
    path = root / "data/raw/free_feeds/sec_live/_manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "session_date": "2026-12-08"}), encoding="utf-8")


def test_missing_price_bars_and_a_missed_night_stop_the_run(night: tuple[Path, pd.DataFrame], tmp_path: Path) -> None:
    root, bars = night
    late = ~((bars["date"] == DAY) & bars["symbol"].isin(STOCKS[:6]))
    with pytest.raises(DataReadinessError, match="stocks have a price bar"):
        _score(root, bars.loc[late], tmp_path / "out")
    with pytest.raises(DataReadinessError, match="can no longer be scored"):
        _score(root, bars, tmp_path / "out", now=datetime(2026, 12, 10, 15, 0, tzinfo=UTC))
    no_large = bars.loc[~((bars["date"] == DAY) & bars["symbol"].isin(INDEX[2:4]))]
    with pytest.raises(DataReadinessError, match="S&P 500 companies have a price"):
        _score(root, no_large, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_missing_company_facts_are_not_treated_as_zero(night: tuple[Path, pd.DataFrame], tmp_path: Path) -> None:
    root, bars = night
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    (copy / f"data/raw/free_feeds/sec_live/company_facts/0000000003/{FACTS_FILE}").unlink()
    with pytest.raises((FileNotFoundError, DataReadinessError)):
        _score(copy, bars, tmp_path / "out")
