"""Four display-only predictions per stock: mid-cap rank, S&P 500 momentum, the next earnings move, and the general outlook.

Everything was calculated by the nightly job. This module only checks the saved files and looks stocks up.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import pandas as pd

from market_predictor.cohorts.outlook.contracts import DAILY_DIRECTORY, DailyOutlook, latest_day, read_daily_outlook
from market_predictor.cohorts.shadow.contracts import DEFAULT_SHADOW_DIR, INDEX_MOMENTUM_FILENAME, LIVE_SCORES_FILENAME
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.core.calendar import latest_settled_xnys_session
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.paths import resolve_relocatable_path

# Results of the judge on all 21 start days; see "One-time check" in docs/reviews/active_edge_rebuild_handoff.md.
_JUDGED: Final[dict[str, dict[str, Any]]] = {
    "midcap": {
        "predicts": "Rank of a liquid mid-cap against the others for the next 21 sessions; the live model buys the best 15.",
        "trust": "Not proven. It beat SPY on 13 of 21 start days, and not after its market risk was taken out.",
        "measured": {
            "period": "2024-05-29 to 2026-07-08", "median_return_pct": 49, "spy_return_pct": 41, "start_days_ahead_of_spy": "13 of 21",
        },
    },
    "sp500": {
        "predicts": "Momentum rank of an S&P 500 company: its price rise of the past year without the latest month.",
        "trust": "Depends on the market. Far ahead of SPY from 2024 to 2026, behind it from 2018 to 2024.",
        "measured": {
            "period": "2024-05-29 to 2026-07-08", "median_return_pct": 108, "spy_return_pct": 41, "start_days_ahead_of_spy": "21 of 21",
            "earlier_period": "2018 to 2024", "earlier_median_return_pct": 76, "earlier_spy_return_pct": 111,
            "earlier_start_days_ahead_of_spy": "0 of 21",
        },
    },
}
_OUTLOOK: Final[dict[str, dict[str, str]]] = {
    "earnings": {
        "predicts": "Size of the price move against SPY on the session that reacts to the next earnings report.",
        "trust": "The size is partly predictable. The direction is not: close to a coin toss.",
    },
    "general": {
        "predicts": "Likely range of the return against SPY over the next 21 sessions, for any liquid stock.",
        "trust": "The width of the range is useful. The rank and the chance of beating SPY are close to a coin toss.",
    },
}
_MOMENTUM_RULES: Final = {
    "may_buy": "Strong enough to be bought; the 15 highest scores are the picks.",
    "keep_only": "Not strong enough to buy, but an owned stock would be kept.",
    "sell": "Too weak: an owned stock would be sold at the next rebalance.",
}
MODEL_NAMES: Final = ("midcap", "sp500", "earnings", "general")


def _plain(value: Any) -> Any:
    """Parquet value to JSON value; an unknown number becomes null, never zero."""
    if hasattr(value, "item"):
        value = value.item()
    if value is None or value is pd.NA or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(value, 4) if isinstance(value, float) else value


def _lines(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {str(line["ticker"]): {k: _plain(v) for k, v in line.items()} for line in table.to_dict(orient="records")}


def _not_covered(reason: str) -> dict[str, Any]:
    return {"status": "not_covered", "reason": reason}


class _Source:
    """One saved day: its tables by ticker, or the reason why it cannot be read."""

    def __init__(
        self, day: date | None, next_session: str | None, tables: Mapping[str, dict[str, dict[str, Any]]], problem: str | None
    ) -> None:
        self.day, self.next_session, self.tables, self.problem = day, next_session, tables, problem

    def dates(self, latest: date) -> dict[str, Any]:
        return {
            "decision_date": self.day.isoformat() if self.day else None, "next_session": self.next_session,
            "is_latest_session": self.day == latest, "problem": self.problem,
        }


class StockPredictionsService:
    def __init__(self, repository_root: Path, *, shadow_dir: Path | None = None, outlook_dir: Path | None = None) -> None:
        root = repository_root.resolve()
        self.shadow_dir = resolve_relocatable_path(root, shadow_dir or DEFAULT_SHADOW_DIR)
        self.outlook_dir = resolve_relocatable_path(root, outlook_dir or DAILY_DIRECTORY)

    def _snapshot(self) -> _Source:
        folder = latest_day(self.shadow_dir)
        if folder is None:
            return _Source(None, None, {}, "No nightly snapshot has been saved yet.")
        day = date.fromisoformat(folder.name)
        try:
            verified = verify_shadow_snapshot(folder)
            tables = {
                name: _lines(pd.read_parquet(folder / file))
                for name, file in (("midcap", LIVE_SCORES_FILENAME), ("sp500", INDEX_MOMENTUM_FILENAME)) if file in verified["files"]
            }
        except (OSError, ValueError, KeyError, TypeError):
            return _Source(day, None, {}, f"The nightly snapshot of {day} failed its integrity check.")
        return _Source(day, str(verified["intended_entry_date"]), tables, None)

    def _outlook(self) -> tuple[_Source, DailyOutlook | None]:
        folder = latest_day(self.outlook_dir)
        if folder is None:
            return _Source(None, None, {}, "No stock outlook has been saved yet."), None
        try:
            saved = read_daily_outlook(folder)
        except (DataReadinessError, OSError, ValueError, KeyError):
            problem = f"The stock outlook of {folder.name} failed its integrity check."
            return _Source(date.fromisoformat(folder.name), None, {}, problem), None
        tables = {"general": _lines(saved.general), "earnings": _lines(saved.earnings)}
        return _Source(saved.decision_date, str(saved.manifest["next_session"]), tables, None), saved

    def predict(self, *, tickers: Sequence[str]) -> dict[str, Any]:
        snapshot, (outlook, _) = self._snapshot(), self._outlook()
        latest = latest_settled_xnys_session(datetime.now(UTC)).as_of_date
        return {
            "research_only": True, "actionable": False,
            "sources": {"midcap_and_sp500": snapshot.dates(latest), "earnings_and_general": outlook.dates(latest)},
            "predictions": [
                {
                    "ticker": ticker, "midcap": _midcap(snapshot, ticker), "sp500": _sp500(snapshot, ticker),
                    "earnings": _earnings(outlook, ticker), "general": _general(outlook, ticker),
                }
                for ticker in tickers
            ],
        }

    def upcoming_earnings(self, *, days: int) -> dict[str, Any]:
        """Companies whose report moves the price within ``days`` calendar days, soonest first, largest expected move first."""
        outlook, _ = self._outlook()
        latest = latest_settled_xnys_session(datetime.now(UTC)).as_of_date
        last = ((outlook.day or latest) + timedelta(days=days)).isoformat()
        due = [
            {"ticker": ticker, **_earnings(outlook, ticker)} for ticker, line in outlook.tables.get("earnings", {}).items()
            if line["reaction_session"] is not None and line["reaction_session"] <= last
        ]
        due.sort(key=lambda line: (line["reaction_session"], -line["expected_move_pct"], line["ticker"]))
        return {"research_only": True, "actionable": False, "source": outlook.dates(latest), "reports": due}

    def models(self) -> dict[str, Any]:
        """What each prediction means, and how well it did in tests on years it had not seen."""
        snapshot, (outlook, saved) = self._snapshot(), self._outlook()
        described: list[dict[str, Any]] = []
        for name in MODEL_NAMES:
            source = snapshot if name in _JUDGED else outlook
            measured = _JUDGED[name]["measured"] if name in _JUDGED else saved.manifest["checks"][name] if saved else None
            text = _JUDGED.get(name) or _OUTLOOK[name]
            described.append({
                "model": name, "predicts": text["predicts"], "trust": text["trust"], "measured": measured,
                "decision_date": source.day.isoformat() if source.day else None,
                "stocks_covered": len(source.tables.get(name, {})), "problem": source.problem,
            })
        return {"research_only": True, "actionable": False, "models": described}


def _find(source: _Source, table: str, ticker: str, missing: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if source.problem is not None:
        return None, {"status": "unavailable", "reason": source.problem}
    if table not in source.tables:
        return None, {"status": "unavailable", "reason": f"The nightly snapshot of {source.day} does not hold this prediction."}
    line = source.tables[table].get(ticker.replace(".", "-"))  # some callers write BRK.B
    return line, _not_covered(missing)


def _midcap(source: _Source, ticker: str) -> dict[str, Any]:
    line, absent = _find(source, "midcap", ticker, "Not one of the liquid mid-caps scored that night.")
    if line is None:
        return absent
    scored = source.tables["midcap"].values()
    return {
        "status": "predicted", "rank": 1 + sum(other["score"] > line["score"] for other in scored), "stocks_ranked": len(scored),
        "score": line["score"], "action": line["combined_signal_action"], "explanation": line["explanation"],
        "close_usd": line["ref_close_usd"], "next_report_date": line["upcoming_earnings_date"],
    }


def _sp500(source: _Source, ticker: str) -> dict[str, Any]:
    ticker = next((  # the score belongs to the company: GOOGL gets the line saved under GOOG
        own for own, line in source.tables.get("sp500", {}).items()
        if ticker.replace(".", "-") in str(line["share_classes"]).split(",")
    ), ticker)
    line, absent = _find(source, "sp500", ticker, "Not an S&P 500 company.")
    if line is None:
        return absent
    if line["rule"] == "no_data":
        return _not_covered("Too little price history for a one-year momentum score.")
    scores = [other["score"] for other in source.tables["sp500"].values() if other["score"] is not None]
    better = None if line["score"] is None else 1 + sum(score > line["score"] for score in scores)
    return {
        "status": "predicted", "rank": better, "companies_ranked": len(scores), "score": line["score"], "rule": line["rule"],
        "explanation": _MOMENTUM_RULES[line["rule"]], "picked": line["picked"],
        "scored_ticker": line["ticker"], "close_usd": line["ref_close_usd"],
    }


def _earnings(source: _Source, ticker: str) -> dict[str, Any]:
    missing = "No earnings report of the past year is known (they are collected from $1.5 billion), or it trades too little."
    line, absent = _find(source, "earnings", ticker, missing)
    if line is None:
        return absent
    shown = {k: v for k, v in line.items() if k not in {"ticker", "last_reports_json"}}
    return {"status": "predicted", **shown, "last_reports": json.loads(line["last_reports_json"])}


def _general(source: _Source, ticker: str) -> dict[str, Any]:
    line, absent = _find(source, "general", ticker, "Below $300 million, $5 or $1 million traded a day, or less than a year of prices.")
    if line is None:
        return absent
    return {"status": "predicted", **{k: v for k, v in line.items() if k != "ticker"}}


__all__ = ["MODEL_NAMES", "StockPredictionsService"]
