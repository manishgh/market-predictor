"""Grade the immutable five-name decisions using the exchange's actual open dates."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.config import Settings, get_settings
from market_predictor.evidence.hashing import json_sha256
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.research_lane.forward_evaluate import _resolve_outcome_bars
from market_predictor.research_lane.panel import file_sha256
from market_predictor.research_lane.prospective_contracts import get_xnys_calendar, resolve_xnys_session_clock
from market_predictor.research_lane.shortlist_forward import ARMS, RULE, publication_receipt, read_decision, save_json
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.alpaca_corporate_actions import (
    corporate_action_parameters,
    decode_corporate_actions_page,
    fetch_corporate_actions_page,
)

# The first basket was explicitly reviewed before publication receipts existed.
# This exception authenticates those exact bytes, never another draft on its date.
FIRST_DECISION_FILE_SHA256 = "007453aa026c203126da489ff0aa202969f795b549f9c3383ceb435690a19874"
FIRST_DECISION_SHA256 = "766de34d25e9881e41bb8d22a05a2b26256602d05e96553385fb54ea399d8a8a"


def merger_cash(ticker: str | None, entry: date, exit_day: date, adjusted_entry: float | None, cfg: Settings) -> dict[str, Any] | None:
    """Use cash only for an identified, payable conversion on compatible share units."""
    if not ticker or adjusted_entry is None:
        return None
    source = AlpacaSource(cfg)
    seen = set()
    candidates: list[dict[str, Any]] = []
    token = None
    while True:
        args: dict[str, Any] = dict(ticker=ticker, start=entry, end=exit_day, page_token=token)
        response = fetch_corporate_actions_page(source, **args)
        actions, token = decode_corporate_actions_page(response, expected_params=corporate_action_parameters(**args))
        candidates.extend(
            a
            for a in actions.get("cash_mergers", [])
            if a.get("acquiree_symbol") == ticker
            and a.get("id")
            and a.get("effective_date")
            and str(entry) < a["effective_date"] <= str(exit_day)
        )
        if not token:
            break
        if token in seen:
            raise ValueError("repeated corporate-action page")
        seen.add(token)
    if len(candidates) != 1:
        return None
    action = candidates[0]
    if not (action.get("payable_date") and action["payable_date"] <= str(exit_day) and float(action.get("rate") or 0) > 0):
        return None
    page = source.fetch_bars_page(
        (ticker,),
        datetime.combine(entry, time.min, UTC),
        datetime.combine(entry, time.max, UTC),
        timeframe="1Day",
        asof="-",
        adjustment="raw",
    )
    bars: Any = page.bars.get(ticker, [])
    if len(bars) != 1 or not np.isclose(bars[0]["o"], adjusted_entry, rtol=0, atol=1e-8):
        return None
    return action


def observed_prices(paths: EvidencePaths, record: dict[str, Any], entry: Any, exit_time: Any, now: datetime) -> dict[str, Any]:
    """Read only due legs. Tickers for issuers are resolved afresh on each session."""
    cfg = get_settings()
    matured = now >= exit_time
    end_day = exit_time.date() if matured else entry.date()
    ids = set(record["picks"]) | {"benchmark:SPY"}
    lookup = _resolve_outcome_bars(
        paths=paths,
        security_ids=ids,
        earliest_snap=entry.date(),
        eval_day=end_day,
        cfg=cfg,
        cutoff_utc=now,
        allow_retrospective_replay=False,
        unseal_final_test_period=False,
    )
    rows = {}
    for sid in sorted(ids):
        row: dict[str, Any] = {}
        for leg, stamp in [("entry", entry), ("exit", exit_time)]:
            if stamp > now:
                continue
            idx = lookup.sess_to_idx[str(stamp.date())]
            price = lookup.open_close_at(sid, idx)[0]
            row[leg] = float(price) if np.isfinite(price) and price > 0 else None
            row[leg + "_ticker"] = lookup.ticker_at(sid, idx)
        if matured and row["exit"] is None and sid != "benchmark:SPY":
            action = merger_cash(row["entry_ticker"], entry.date(), end_day, row["entry"], cfg)
            if action:
                labels = [d for d in lookup.sessions if d < action["effective_date"]]
                if labels and lookup.ticker_at(sid, lookup.sess_to_idx[labels[-1]]) == row["entry_ticker"]:
                    row.update(exit=float(action["rate"]), merger=action)
        rows[sid] = row
    return rows


def arm_result(ids: list[str], prices: dict[str, Any], prev: dict[str, float]) -> dict[str, Any]:
    target = pd.Series({sid: 1 / len(ids) for sid in ids}, dtype=float)
    delta = float(target.subtract(pd.Series(prev, dtype=float), fill_value=0).abs().sum())
    cost = RULE["fee_per_unit_absolute_weight_change"] * delta
    amounts = {sid: w * prices[sid]["exit"] / prices[sid]["entry"] for sid, w in target.items()}
    total = sum(amounts.values()) if ids else 1.0
    drift = {sid: amount / total for sid, amount in amounts.items() if "merger" not in prices[sid]}
    return {"one_way_turnover": delta / 2, "cost": cost, "gross": total - 1, "net": total - 1 - cost, "drifted_weights": drift}


def period(paths: EvidencePaths, record: dict[str, Any], now: datetime, previous: dict[str, dict[str, float]] | None) -> dict[str, Any]:
    entry, exit_time = pd.Timestamp(record["entry"]), pd.Timestamp(record["exit"])
    base: dict[str, Any] = {"entry": record["entry"], "exit": record["exit"], "missing": [], "prices": {}, "comparisons": None}
    if now < entry:
        return {**base, "status": "pending_entry"}
    prices = observed_prices(paths, record, entry, exit_time, now)
    base["prices"] = prices
    for leg, stamp in [("entry", entry), ("exit", exit_time)]:
        if stamp <= now:
            base["missing"].extend(f"{sid}/{leg}" for sid, row in prices.items() if row.get(leg) is None)
    if base["missing"]:
        return {**base, "status": "incomplete_prices"}
    if now < exit_time:
        return {**base, "status": "pending_exit"}
    if previous is None:
        return {**base, "status": "incomplete_prior_rebalance"}
    arms = {arm: arm_result(record["lists"][arm], prices, previous[arm]) for arm in ARMS}
    spy = prices["benchmark:SPY"]["exit"] / prices["benchmark:SPY"]["entry"] - 1
    comparisons = {arm + "_minus_spy": arms[arm]["net"] - spy for arm in ARMS}
    comparisons["sector_minus_unfiltered"] = arms["sector"]["net"] - arms["unfiltered"]["net"]
    holdings = {}
    for sid, pick in record["picks"].items():
        gross = prices[sid]["exit"] / prices[sid]["entry"] - 1
        weights = {arm: 1 / len(ids) if sid in ids else 0.0 for arm, ids in record["lists"].items()}
        holdings[sid] = {
            "ticker": pick["ticker"],
            "gross": gross,
            "excess": gross - spy,
            "win": gross > spy,
            "weights": weights,
            "paired_gross_contribution": (weights["sector"] - weights["unfiltered"]) * gross,
            "sector": pick["sector"],
            "sector_leader": pick["sector_excess"] > 0,
            "sec_filing": pick["sec_filing"],
            "earnings_8k": pick["earnings_8k"],
            "positive_earnings_reaction": pick["positive_earnings_reaction"],
            "provider_linked_news": pick["provider_linked_news"] if pick["news_coverage"] == "queried" else None,
        }
    return {**base, "status": "complete", "arms": arms, "spy": spy, "comparisons": comparisons, "stock_outcomes": holdings}


def summarize(periods: dict[str, dict[str, Any]]) -> dict[str, Any]:
    complete = [p for p in periods.values() if p["status"] == "complete"]
    rows = pd.DataFrame([row for p in complete for row in p["stock_outcomes"].values()])
    groups = []
    for feature in ["sector", "sector_leader", "sec_filing", "earnings_8k", "positive_earnings_reaction", "provider_linked_news"]:
        if rows.empty:
            break
        for value, group in rows.groupby(feature, dropna=False):
            groups.append(
                {
                    "feature": feature,
                    "value": str(value) if pd.notna(value) else "unknown",
                    "issuer_decisions": len(group),
                    "wins": int(group.win.sum()),
                    "hit_rate": float(group.win.mean()),
                    "mean_excess": float(group.excess.mean()),
                }
            )
    differences = [p["comparisons"]["sector_minus_unfiltered"] for p in complete]
    compounded = {}
    if complete:
        for arm in ARMS:
            compounded[arm] = float(np.prod([1 + p["arms"][arm]["net"] for p in complete]) - 1)
        compounded["spy"] = float(np.prod([1 + p["spy"] for p in complete]) - 1)
    return {
        "completed_pairs": len(complete),
        "sector_wins_vs_unfiltered": sum(d > 1e-12 for d in differences),
        "ties": sum(abs(d) <= 1e-12 for d in differences),
        "compounded": compounded,
        "stock_groups": groups,
    }


def evaluate(paths: EvidencePaths, output: Path, now: datetime) -> dict[str, Any]:
    cal = get_xnys_calendar()
    previous: dict[str, dict[str, float]] | None = {arm: {} for arm in ARMS}
    periods: dict[str, dict[str, Any]] = {}
    days = cal.sessions_in_range(RULE["first_decision"], pd.Timestamp(now.date()))[:: RULE["holding_sessions"]]
    for day in days:
        key = str(day.date())
        decision_file = output / "decisions" / f"{key}.json"
        if not decision_file.exists():
            if now >= cal.session_open(cal.next_session(day)):
                periods[key] = {"status": "missed_publication"}
                previous = None
            continue
        record = read_decision(decision_file)
        grandfathered = (
            key == "2026-11-27"
            and file_sha256(decision_file) == FIRST_DECISION_FILE_SHA256
            and json_sha256(record) == FIRST_DECISION_SHA256
        )
        if not grandfathered:
            try:
                publication_receipt(decision_file, record, resolve_xnys_session_clock(day.date()), verify_only=True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                periods[key] = {
                    "status": "missed_publication" if now >= cal.session_open(cal.next_session(day)) else "unpublished_decision",
                    "publication_error": str(exc),
                    "comparisons": None,
                }
                previous = None
                continue
        sealed = output / "outcomes" / f"{key}.json"
        if sealed.exists():
            artifact = json.loads(sealed.read_text(encoding="utf-8"))
            if artifact["decision_sha256"] != json_sha256(record) or artifact["sha256"] != json_sha256(artifact["period"]):
                raise ValueError(f"sealed outcome mismatch for {key}")
            result = artifact["period"]
        else:
            result = period(paths, record, now, previous)
            if result["status"] == "complete":
                save_json(
                    sealed, {"decision_sha256": json_sha256(record), "sha256": json_sha256(result), "period": result}, create_only=True
                )
        # Keep all expected names visible even before the entry prices exist.
        symbols = {sid: pick["ticker"] for sid, pick in record["picks"].items()}
        symbols["benchmark:SPY"] = "SPY"
        entry_opens = []
        for sid, ticker in symbols.items():
            leg = result["prices"].get(sid, {})
            price = leg.get("entry")
            status = "pending" if now < pd.Timestamp(record["entry"]) else "verified" if price is not None else "missing"
            entry_opens.append(
                {
                    "decision_ticker": ticker,
                    "security_id": sid,
                    "entry_ticker": leg.get("entry_ticker"),
                    "open_usd": price,
                    "status": status,
                }
            )
        periods[key] = {**result, "entry_opens": entry_opens}
        previous = {arm: result["arms"][arm]["drifted_weights"] for arm in ARMS} if result["status"] == "complete" else None
    report = {"as_of_utc": now.isoformat(), "periods": periods, "summary": summarize(periods)}
    save_json(output / "comparison.json", report)
    return report
