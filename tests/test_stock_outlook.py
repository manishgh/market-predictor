"""Outlook models: no input may use a later price, and nothing half-finished or damaged may be served."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from market_predictor.api import create_app
from market_predictor.api_security import ApiSecurityConfig
from market_predictor.cohorts.outlook import daily, models
from market_predictor.cohorts.outlook.contracts import EARNINGS_FILE, GENERAL_FILE, read_daily_outlook
from market_predictor.cohorts.outlook.inputs import (
    EARNINGS_INPUTS,
    earnings_reactions,
    earnings_rows,
    general_rows,
    past_report_inputs,
    reaction_row,
    return_against_spy,
    stock_state,
)
from market_predictor.core.errors import DataReadinessError
from market_predictor.features.panel import ResearchPanel
from market_predictor.research_api.stock_predictions_service import StockPredictionsService

SESSIONS = pd.bdate_range("2025-01-02", periods=420)


def _panel(stocks: int = 30, sessions: int = 420) -> ResearchPanel:
    rng = np.random.default_rng(3)
    close = (50 * np.exp(np.cumsum(rng.normal(0, 0.02, (sessions, stocks)), axis=0))).astype(np.float32)
    spy = (400 * np.exp(np.cumsum(rng.normal(0, 0.01, sessions)))).astype(np.float32)
    return ResearchPanel(
        sessions=SESSIONS[:sessions].to_numpy().astype("datetime64[D]"), security_ids=tuple(f"S{i}" for i in range(stocks)),
        open=close * 0.999, high=close * 1.01, low=close * 0.99, close=close, volume=np.full_like(close, 1e6),
        eligible=np.ones(close.shape, dtype=bool), sector=np.zeros(close.shape, dtype=np.int16), sector_names=("Energy",),
        spy_open=spy, spy_close=spy, qqq_open=spy, qqq_close=spy, development_end=date(2026, 12, 31),
    )


def test_later_prices_do_not_change_earlier_inputs() -> None:
    panel, row = _panel(), 300
    later = np.arange(420) > row
    poisoned = replace(
        panel, spy_close=np.where(later, 1, panel.spy_close),
        **{name: np.where(later[:, None], 9999, getattr(panel, name)) for name in ("open", "high", "low", "close")},
    )
    releases = pd.DataFrame({"stock": [1, 1, 1], "available_at_utc": [
        pd.Timestamp(SESSIONS[r]).tz_localize("America/New_York") + pd.Timedelta(hours=8) for r in (100, 165, row + 1)
    ]})
    first, second = stock_state(panel), stock_state(poisoned)
    pd.testing.assert_frame_equal(general_rows(panel, first, np.asarray([row])), general_rows(poisoned, second, np.asarray([row])))
    a, b = (earnings_rows(s, earnings_reactions(p, releases)) for s, p in ((first, panel), (second, poisoned)))
    assert a["row"].tolist() == [165, row + 1]
    pd.testing.assert_frame_equal(a[list(EARNINGS_INPUTS)], b[list(EARNINGS_INPUTS)])
    assert a["move"].iloc[-1] != b["move"].iloc[-1]


@pytest.mark.parametrize(("released", "reacts"), [
    ("2025-01-07 07:30", "2025-01-07"), ("2025-01-07 15:59", "2025-01-07"), ("2025-01-07 16:00", "2025-01-08"),
    ("2025-01-10 17:00", "2025-01-13"), ("2025-01-11 09:00", "2025-01-13"),
])
def test_a_report_after_the_close_moves_the_next_session(released: str, reacts: str) -> None:
    sessions = SESSIONS.to_numpy().astype("datetime64[D]")
    assert str(sessions[reaction_row(sessions, pd.Timestamp(released, tz="America/New_York").tz_convert("UTC"))]) == reacts


def test_past_reports_never_include_the_report_itself_or_very_old_ones() -> None:
    table = past_report_inputs(pd.DataFrame({"stock": 0, "row": [0, 60, 120, 380], "move": [0.10, -0.20, 0.30, 0.40]}))
    assert table["past_reports"].tolist() == [0, 1, 2, 1]
    assert table["past_size"].tolist()[1:] == pytest.approx([0.10, 0.15, 0.30])
    assert table["past_share_up"].iloc[2] == pytest.approx(0.5)


def test_a_second_release_within_six_weeks_is_not_a_report() -> None:
    panel = _panel()
    days = [pd.Timestamp(SESSIONS[r]).tz_localize("America/New_York") + pd.Timedelta(hours=8) for r in (100, 110, 170)]
    assert earnings_reactions(panel, pd.DataFrame({"stock": 2, "available_at_utc": days}))["row"].tolist() == [100, 170]


def test_return_runs_from_next_open_and_a_bought_out_stock_ends_at_its_last_price() -> None:
    panel = _panel()
    panel.open[115:, 0] = panel.close[115:, 0] = np.nan
    result = return_against_spy(panel, np.asarray([100]), 21)
    spy = panel.spy_open[122] / panel.spy_open[101] - 1
    assert result[0, 0] == pytest.approx(panel.close[114, 0] / panel.open[101, 0] - 1 - spy, abs=1e-5)
    assert result[0, 1] == pytest.approx(panel.open[122, 1] / panel.open[101, 1] - 1 - spy, abs=1e-5)


def test_measured_shares_follow_what_happened() -> None:
    score = pd.Series(np.linspace(0, 1, 1000))
    saved = models._measured_shares(score, score > 0.5)
    loaded = models.OutlookModels({}, {"measured_shares": {"up": saved}})
    assert loaded.measured_share("up", np.asarray([-5.0, 0.25, 0.75, 5.0])).tolist() == [0.0, 0.0, 1.0, 1.0]
    assert models._separates(score, score > 0.5) == pytest.approx(1.0)


def test_each_checked_year_is_predicted_only_from_results_known_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    table = pd.DataFrame({"row": np.arange(300), "year": 2020 + np.arange(300) // 100, "result": 0.0})
    seen: list[int] = []
    monkeypatch.setattr(models.OutlookModels, "predict", lambda self, name, rows: np.zeros(len(rows)))

    def fit(known: pd.DataFrame) -> dict[str, Any]:
        seen.append(int(known["row"].max()))
        return {"rank": None}

    tested = models._by_year(table, fit, results_known_after=22, minimum=50)
    assert seen == [77, 177]
    assert sorted(tested["year"].unique()) == [2021, 2022]


def test_next_report_dates_are_turned_into_the_session_that_reacts() -> None:
    screener = pd.DataFrame({
        "ticker": ["A", "B", "C", "D", "E"], "earnings_date": ["2026-12-22", "2026-12-24", "2026-12-22", None, "2026-12-26"],
        "earnings_session": ["AMC", "BMO", "BMO", None, None],
    })
    assert daily.next_reports(screener, date(2026, 12, 22)) == {
        "A": ("2026-12-22", "after_close", "2026-12-23"), "B": ("2026-12-24", "before_open", "2026-12-24"),
        "E": ("2026-12-26", None, "2026-12-28"),
    }


def test_the_other_share_class_finds_the_company() -> None:
    corpus = SimpleNamespace(ticker_to_cik={"GOOG": "1", "NEW": "2"})
    screener = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "X"], "company": ["Alphabet Inc", "Alphabet Inc", None]})
    assert daily.company_numbers(screener, corpus) == {"GOOG": "1", "GOOGL": "1", "NEW": "2"}  # type: ignore[arg-type]


GENERAL = pd.DataFrame({
    "ticker": ["BRK-B", "SOFI"], "close_usd": [500.0, 20.0], "range_low_pct": [-5.0, -18.0], "range_high_pct": [4.0, 21.0],
    "rank_pct": [60.0, 30.0], "beat_spy_share_pct": [47.0, 46.0], "volatility_20d_pct": [1.0, float("nan")],
})
EARNINGS = pd.DataFrame({
    "ticker": ["SOFI", "FAR", "NODATE"], "report_date": ["2026-12-23", "2027-02-01", None], "report_time": ["after_close", None, None],
    "reaction_session": ["2026-12-24", "2027-02-01", None],
    "expected_move_pct": [7.0, 5.0, 4.0], "move_low_pct": [3.0, 2.0, 1.0], "move_high_pct": [12.0, 9.0, 7.0],
    "usual_move_pct": [8.0, 5.0, 4.0], "past_reports": [4, 4, 4], "up_share_pct": [51.0, 50.0, 50.0],
    "last_reports_json": [json.dumps([{"session": "2026-10-28", "move_against_spy_pct": -6.1}])] * 3,
})


def _saved(root: Path) -> Path:
    return daily.save_day(root, date(2026, 12, 22), {GENERAL_FILE: GENERAL, EARNINGS_FILE: EARNINGS}, {
        "next_session": "2026-12-23", "checks": {"general": {"all": {}}, "earnings": {"all": {"reports": 5}}},
    })


def _client(tmp_path: Path) -> TestClient:
    service = StockPredictionsService(tmp_path, shadow_dir=tmp_path / "shadow", outlook_dir=tmp_path / "outlook")
    security = ApiSecurityConfig(mode="disabled")
    return TestClient(create_app(repository_root=tmp_path, stock_predictions_service=service, security_config=security))


def test_a_day_is_saved_once_and_a_changed_file_is_refused(tmp_path: Path) -> None:
    folder = _saved(tmp_path)
    assert read_daily_outlook(folder).decision_date == date(2026, 12, 22)
    with pytest.raises(DataReadinessError, match="already saved"):
        _saved(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["2026-12-22"]
    GENERAL.assign(rank_pct=99.0).to_parquet(folder / GENERAL_FILE)
    with pytest.raises(DataReadinessError, match="changed after"):
        read_daily_outlook(folder)


def test_api_answers_every_stock_with_a_prediction_or_a_reason(tmp_path: Path) -> None:
    _saved(tmp_path / "outlook")
    client = _client(tmp_path)
    answer = client.post("/v1/research/predictions", json={"tickers": ["sofi", "BRK.B", "ZZZZ"]}).json()
    assert (answer["research_only"], answer["actionable"]) == (True, False)
    sofi, brk, unknown = answer["predictions"]
    assert sofi["general"]["volatility_20d_pct"] is None and sofi["general"]["range_high_pct"] == 21.0
    assert sofi["earnings"]["last_reports"][0]["move_against_spy_pct"] == -6.1
    assert brk["ticker"] == "BRK.B" and brk["general"]["status"] == "predicted"
    assert unknown["general"]["status"] == unknown["earnings"]["status"] == "not_covered"
    assert sofi["midcap"] == {"status": "unavailable", "reason": "No nightly snapshot has been saved yet."}
    due = client.get("/v1/research/predictions/earnings", params={"days": 7}).json()["reports"]
    assert [line["ticker"] for line in due] == ["SOFI"]
    described = {m["model"]: m for m in client.get("/v1/research/predictions/models").json()["models"]}
    assert list(described) == ["midcap", "sp500", "earnings", "general"]
    assert described["earnings"]["measured"] == {"all": {"reports": 5}}


def test_api_says_so_when_the_saved_day_is_damaged(tmp_path: Path) -> None:
    (_saved(tmp_path / "outlook") / EARNINGS_FILE).write_bytes(b"x")
    line: dict[str, Any] = _client(tmp_path).post("/v1/research/predictions", json={"tickers": ["SOFI"]}).json()["predictions"][0]
    assert line["general"]["status"] == "unavailable" and "integrity" in line["general"]["reason"]


def test_predictions_need_the_predictions_scope() -> None:
    from market_predictor.api import _required_scope

    for method, path in (("POST", ""), ("GET", "/earnings"), ("GET", "/models")):
        assert _required_scope(method, f"/v1/research/predictions{path}") == "predictions.read"


def test_a_night_that_is_over_is_not_scored_afterwards(tmp_path: Path) -> None:
    late = datetime(2026, 12, 22, 15, tzinfo=UTC)
    with pytest.raises(DataReadinessError, match="next session has opened"):
        daily.run_daily_outlook(tmp_path, bars_fetcher=lambda s, d: None, decision_date=date(2026, 12, 21), now=late)
