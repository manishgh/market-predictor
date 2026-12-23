"""Tonight's outlook for every liquid stock, saved in a dated folder that the HTTP API reads. Never an order or a pick."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import numpy as np
import pandas as pd

from market_predictor.cohorts.outlook.contracts import (
    DAILY_DIRECTORY,
    DAILY_SCHEMA,
    EARNINGS_FILE,
    GENERAL_FILE,
    HOLDING_SESSIONS,
    MANIFEST_FILE,
    MODEL_DIRECTORY,
    read_daily_outlook,
)
from market_predictor.cohorts.outlook.inputs import (
    PAST_REPORTS_USED,
    earnings_reactions,
    earnings_rows,
    general_rows,
    stock_state,
)
from market_predictor.cohorts.outlook.models import OutlookModels, load_models
from market_predictor.cohorts.shadow.live_data_loader import (
    LiveBarsFetcher,
    load_active_exclusions,
    load_finviz_screener,
)
from market_predictor.cohorts.shadow.live_panel import panel_from_bars
from market_predictor.core.calendar import get_xnys_calendar, latest_settled_xnys_session, resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.io import write_json_atomic
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.panel import FloatArray, ResearchPanel
from market_predictor.features.sec_live_store import LiveSecCorpus, load_live_sec_corpus, read_sec_store_status
from market_predictor.universe.sectors import classify_issuer_sector

SMALLEST_COMPANY_USD: Final = 300_000_000.0
LOWEST_PRICE_USD: Final = 5.0
_EARNINGS_RELEASE: Final = "2.02"
_MINIMUM_SHARE_WITH_PRICES: Final = 0.95


def stocks_to_cover(screener: pd.DataFrame, excluded: Collection[str]) -> tuple[str, ...]:
    size, price = (pd.to_numeric(screener[name], errors="coerce") for name in ("market_cap_usd", "price"))
    wanted = screener.loc[(size >= SMALLEST_COMPANY_USD) & (price >= LOWEST_PRICE_USD), "ticker"].astype(str)
    return tuple(sorted(set(wanted) - set(excluded)))


def company_numbers(screener: pd.DataFrame, corpus: LiveSecCorpus) -> dict[str, str]:
    """Ticker to SEC company number. The SEC store knows one share class; the other one has the same company name."""
    known = corpus.ticker_to_cik
    names = {str(t): str(n) for t, n in zip(screener["ticker"], screener["company"], strict=True) if isinstance(n, str) and n.strip()}
    by_name = {names[t]: cik for t, cik in known.items() if t in names}
    return {t: by_name[n] for t, n in names.items() if n in by_name} | dict(known)


def with_sectors(
    panel: ResearchPanel, tickers: Sequence[str], numbers: Mapping[str, str], corpus: LiveSecCorpus, names: Sequence[str], day: date
) -> ResearchPanel:
    """Give each column the sector number that the models were fitted with; a stock without SEC data stays unknown."""
    number = {name: i for i, name in enumerate(names)}
    codes = np.full(len(tickers), -1, dtype=np.int16)
    for i, ticker in enumerate(tickers):
        if (cik := numbers.get(ticker)) is not None:
            sector = classify_issuer_sector(corpus.submissions_meta.get(cik, {}).get("sic"), cik=cik, as_of_date=day)
            codes[i] = number.get(sector, -1)
    return replace(panel, sector=np.broadcast_to(codes, panel.close.shape).copy(), sector_names=tuple(names))


def general_outlook(panel: ResearchPanel, state: dict[str, FloatArray], tickers: Sequence[str], models: OutlookModels) -> pd.DataFrame:
    last = len(panel.sessions) - 1
    rows = general_rows(panel, state, np.asarray([last], dtype=np.int64))
    score, low, high = (models.predict(name, rows) for name in ("rank", "range_low", "range_high"))
    stock = rows["stock"].to_numpy()
    return pd.DataFrame({
        "ticker": [tickers[i] for i in stock], "close_usd": panel.close[last, stock].astype(np.float64),
        "range_low_pct": 100 * np.minimum(low, high), "range_high_pct": 100 * np.maximum(low, high),
        "rank_pct": 100 * pd.Series(score).rank(pct=True).to_numpy(),
        "beat_spy_share_pct": 100 * models.measured_share("rank", score),
        "volatility_20d_pct": 100 * rows["volatility_20d"].to_numpy(dtype=np.float64),
    }).sort_values("ticker", ignore_index=True)


def release_table(corpus: LiveSecCorpus, tickers: Sequence[str], numbers: Mapping[str, str]) -> pd.DataFrame:
    """Every 8-K with results (item 2.02) known at the close, one line per stock and release."""
    found = [
        (i, when) for i, ticker in enumerate(tickers) if (cik := numbers.get(ticker)) is not None
        for when, items in corpus.sec_8k_events_by_sid.get(f"cik:{cik}", ())
        if _EARNINGS_RELEASE in {item.strip() for item in items.split(",")}
    ]
    return pd.DataFrame(found, columns=["stock", "available_at_utc"])


def next_reports(screener: pd.DataFrame, decision_date: date) -> dict[str, tuple[str, str | None, str]]:
    """Ticker to (report day, before the open or after the close, session that reacts), for reports not yet reacted to."""
    found: dict[str, tuple[str, str | None, str]] = {}
    calendar = get_xnys_calendar()
    for ticker, day, session in zip(screener["ticker"], screener["earnings_date"], screener["earnings_session"], strict=True):
        when = pd.to_datetime(day, errors="coerce")
        if pd.isna(when):
            continue
        at = {"AMC": "after_close", "BMO": "before_open"}.get(str(session).strip().upper())
        reacts = calendar.date_to_session(when.normalize(), direction="next")
        if at == "after_close" and reacts == when.normalize():
            reacts = calendar.next_session(reacts)
        if reacts.date() > decision_date:
            found[str(ticker)] = (when.date().isoformat(), at, reacts.date().isoformat())
    return found


def earnings_outlook(
    panel: ResearchPanel, state: dict[str, FloatArray], tickers: Sequence[str], releases: pd.DataFrame,
    upcoming: Mapping[str, tuple[str, str | None, str]], models: OutlookModels,
) -> pd.DataFrame:
    """The move to expect if the company reported before the next session, from its past reports and tonight's prices."""
    n, reports = len(panel.sessions), earnings_reactions(panel, releases)
    usable = np.flatnonzero(panel.eligible[-1])
    asked = pd.DataFrame({"stock": usable, "row": n, "move": np.nan})
    table = earnings_rows(state, pd.concat([reports, asked], ignore_index=True))
    table = table[table["row"] == n].reset_index(drop=True)
    size = np.column_stack([models.predict(name, table) for name in ("size_low", "size_middle", "size_high")])
    size = np.sort(np.maximum(size, 0.0), axis=1)
    history = {
        stock: [
            {"session": str(panel.sessions[row]), "move_against_spy_pct": round(100 * move, 2)}
            for row, move in zip(past["row"], past["move"], strict=True)
        ]
        for stock, past in reports.groupby("stock")
    }
    names = [tickers[i] for i in table["stock"]]
    dates = [upcoming.get(name, (None, None, None)) for name in names]
    return pd.DataFrame({
        "ticker": names, "report_date": [d[0] for d in dates], "report_time": [d[1] for d in dates],
        "reaction_session": [d[2] for d in dates],
        "expected_move_pct": 100 * size[:, 1], "move_low_pct": 100 * size[:, 0], "move_high_pct": 100 * size[:, 2],
        "usual_move_pct": 100 * table["past_size"].to_numpy(dtype=np.float64), "past_reports": table["past_reports"].astype(int),
        "up_share_pct": 100 * models.measured_share("up", models.predict("up", table)),
        "last_reports_json": [json.dumps(history[s][-PAST_REPORTS_USED:][::-1]) for s in table["stock"]],
    }).sort_values("ticker", ignore_index=True)


def save_day(root: Path, decision_date: date, tables: Mapping[str, pd.DataFrame], details: Mapping[str, Any]) -> Path:
    """Write everything next to the final folder and rename it, so a reader never sees half a day."""
    folder, staging = root / decision_date.isoformat(), root / f".{uuid4().hex}.tmp"
    if folder.exists():
        raise DataReadinessError(f"the outlook for {decision_date} is already saved")
    staging.mkdir(parents=True)
    try:
        for name, table in tables.items():
            table.to_parquet(staging / name, index=False)
        write_json_atomic(staging / MANIFEST_FILE, {
            "schema": DAILY_SCHEMA, "research_only": True, "actionable": False, "decision_date": decision_date.isoformat(),
            **details, "files": {name: file_sha256(staging / name) for name in tables},
        })
        os.rename(staging, folder)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return folder


def run_daily_outlook(
    root: Path, *, bars_fetcher: LiveBarsFetcher, decision_date: date | None = None, output_dir: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    recorded_at = now or datetime.now(UTC)
    day = decision_date or latest_settled_xnys_session(recorded_at).as_of_date
    clock = resolve_xnys_session_clock(day)
    if recorded_at >= clock.next_tradable_open_utc:
        raise DataReadinessError(f"{day} can no longer be scored: the next session has opened")
    model_folder = resolve_relocatable_path(root, MODEL_DIRECTORY)
    models = load_models(model_folder)
    screener, source = load_finviz_screener(root, day, next_entry_open_utc=clock.next_tradable_open_utc)
    problems = read_sec_store_status(root).problems(day)
    if source["source_path"] is None or Path(str(source["source_path"])).parent.name != day.isoformat():
        problems.append(f"there is no stock screener snapshot from {day}")
    if problems:
        raise DataReadinessError(f"No outlook saved for {day}. " + "; ".join(problems) + ".")
    excluded, _ = load_active_exclusions(root, day)
    wanted = stocks_to_cover(screener, excluded)
    fetched = bars_fetcher(wanted, day)
    panel, _, tickers = panel_from_bars(
        fetched.bars_df, decision_date=day, security_id_of={t: t for t in wanted}, most_traded=len(wanted),
    )
    priced = int(np.isfinite(panel.close[-1]).sum())
    if priced < _MINIMUM_SHARE_WITH_PRICES * len(wanted):
        raise DataReadinessError(f"No outlook saved for {day}: only {priced} of {len(wanted)} stocks have a price for that day.")
    corpus = load_live_sec_corpus(root, day)
    numbers = company_numbers(screener, corpus)
    panel = with_sectors(panel, tickers, numbers, corpus, models.manifest["sector_names"], day)
    state = stock_state(panel)
    general = general_outlook(panel, state, tickers, models)
    earnings = earnings_outlook(panel, state, tickers, release_table(corpus, tickers, numbers), next_reports(screener, day), models)
    output = resolve_relocatable_path(root, output_dir or DAILY_DIRECTORY)
    folder = save_day(output, day, {GENERAL_FILE: general, EARNINGS_FILE: earnings}, {
        "next_session": clock.next_tradable_session.isoformat(), "recorded_at_utc": recorded_at.isoformat(),
        "sessions_ahead": HOLDING_SESSIONS, "model_manifest_sha256": file_sha256(model_folder / MANIFEST_FILE),
        "checks": models.manifest["checks"], "model_settings": models.manifest["settings"],
        "stocks_requested": len(wanted), "stocks_with_prices": priced,
    })
    saved = read_daily_outlook(folder)
    return {
        "decision_date": day.isoformat(), "saved": folder.as_posix(), "research_only": True, "actionable": False,
        "stocks_requested": len(wanted), "general": len(saved.general), "earnings": len(saved.earnings),
        "with_a_coming_report": int(saved.earnings["report_date"].notna().sum()),
    }


__all__ = ["run_daily_outlook"]
