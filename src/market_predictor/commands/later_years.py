"""``python -m market_predictor.commands.later_years`` collects what the judge needs after 2024-05-28. Finished files are kept."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.training.wider_bars_stream import BACKFILL_DIRECTORY, UNADJUSTED_DIRECTORY
from market_predictor.collection.free_feeds.contracts import write_parquet_atomic
from market_predictor.collection.index_companies import FOLDER as INDEX_FOLDER
from market_predictor.collection.later_years import (
    FIRST_DAY,
    FOLDER,
    LAST_DAY,
    LAST_SAVED,
    continue_filings,
    continue_prices,
    doubtful_companies,
    fetch_ticker_changes,
    save_filings,
)
from market_predictor.collection.merger_payouts import collect_merger_payouts
from market_predictor.collection.noon_prices import FIRST_DAY as FIRST_SESSION
from market_predictor.collection.noon_prices import UNIVERSE, collect_noon_prices, fetch_unadjusted_closes
from market_predictor.evidence.io import write_json_atomic
from market_predictor.features.panel import BAR_DIRECTORY, BAR_MANIFEST, PANEL_DIRECTORY
from market_predictor.universe.operating_stocks import apply_dated_roster_cik_overrides

VOLATILITY_INDEXES = Path("data/research/research_lane/sealed_holdout_extension_20240529_20260708/cboe_daily.parquet")


def last_unadjusted_closes(root: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    canonical = root / UNADJUSTED_DIRECTORY
    units = json.loads((canonical / "_manifest.json").read_text(encoding="utf-8"))["unit_artifacts"]
    files = [canonical / str(unit["bars_path"]).replace("\\", "/") for unit in units if unit.get("role") == "stock"]
    for path in (*files, *sorted((root / UNIVERSE / "bars_raw").glob("raw_shard_*.parquet")), root / INDEX_FOLDER / "raw_close.parquet"):
        frame = cast(Any, pq).read_table(
            path, columns=["ticker", "session_date", "close"], partitioning=None, filters=[("session_date", "=", LAST_SAVED.isoformat())]
        ).to_pandas()
        out |= dict(zip(frame["ticker"].astype(str), frame["close"].astype(float), strict=True))
    return out


def last_saved_closes(root: Path) -> dict[str, float]:
    """Adjusted close of each ticker on the last saved session. Later sources win, as in the panel loader."""
    out: dict[str, float] = {}
    panel, day = root / PANEL_DIRECTORY, LAST_SAVED.isoformat()
    for item in json.loads((panel / BAR_MANIFEST).read_text(encoding="utf-8"))["artifacts"]:
        frame = cast(Any, pq).read_table(
            panel / BAR_DIRECTORY / str(item["path"]), columns=["bar_start_utc", "close"], partitioning=None
        ).to_pandas()
        known = frame.loc[pd.to_datetime(frame["bar_start_utc"], utc=True).dt.strftime("%Y-%m-%d") == day, "close"]
        if len(known):
            out[str(item["ticker"])] = float(known.iloc[0])
    for path in (
        root / BACKFILL_DIRECTORY / "bars" / "missing_members_adjusted_20160104_20240528.parquet",
        *sorted((root / UNIVERSE / "bars_adjusted").glob("shard_*.parquet")), root / INDEX_FOLDER / "adjusted.parquet",
    ):
        frame = cast(Any, pq).read_table(
            path, columns=["ticker", "session_date", "close"], partitioning=None, filters=[("session_date", "=", day)]
        ).to_pandas()
        out |= dict(zip(frame["ticker"].astype(str), frame["close"].astype(float), strict=True))
    return {ticker: close for ticker, close in out.items() if close > 0.0}


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    root = Path.cwd()
    folder = root / FOLDER
    selected = set(json.loads((root / UNIVERSE / "selected_ciks.json").read_text(encoding="utf-8"))["selected_ciks"])
    selected |= set(json.loads((root / INDEX_FOLDER / "cik_sectors.json").read_text(encoding="utf-8")))
    saved = cast(Any, pq).read_table(root / UNIVERSE / "roster_spans.parquet").to_pandas()
    saved, ciks, _ = apply_dated_roster_cik_overrides(saved, tuple(sorted(selected)))
    live = saved[(saved["valid_to"] >= LAST_SAVED) & saved["cik"].isin(ciks)].drop_duplicates("cik")
    if not (folder / "roster_spans.parquet").is_file():
        changes = fetch_ticker_changes(FIRST_DAY, LAST_DAY)
        adjusted, raw, spans, left_out = continue_prices(live, last_saved_closes(root), last_unadjusted_closes(root), changes)
        write_parquet_atomic(folder / "adjusted.parquet", adjusted)
        write_parquet_atomic(folder / "raw_close.parquet", raw)
        write_json_atomic(folder / "left_out.json", left_out)
        write_parquet_atomic(folder / "roster_spans.parquet", pd.concat([saved, spans], ignore_index=True))
        print(f"{len(live)} companies, {len(left_out)} left out, {len(adjusted)} prices", file=sys.stderr, flush=True)
    roster = cast(Any, pq).read_table(folder / "roster_spans.parquet").to_pandas()
    for column in ("valid_from", "valid_to"):
        roster[column] = pd.to_datetime(roster[column]).dt.date
    later = roster[roster["valid_from"] >= FIRST_DAY]
    later = later[later["cik"].isin(ciks)]
    collect_noon_prices(later, folder / "noon_prices", first=FIRST_DAY, last=LAST_DAY)
    write_parquet_atomic(folder / "noon_prices" / "spy_unadjusted_close.parquet", fetch_unadjusted_closes(FIRST_SESSION, LAST_DAY))
    collect_merger_payouts(folder / "merger_payouts.json", first=date(2018, 1, 1), last=LAST_DAY)
    shutil.copyfile(root / VOLATILITY_INDEXES, folder / "cboe_daily.parquet")
    if not (folder / "non8k_catalysts.parquet").is_file():
        save_filings(continue_filings(sorted(later["cik"].unique())), folder)
    sessions = cast(Any, pq).read_table(folder / "adjusted.parquet", columns=["cik"]).to_pandas()["cik"].value_counts().to_dict()
    reporting = set(cast(Any, pq).read_table(folder / "8k_events.parquet", columns=["sec_cik"]).to_pandas()["sec_cik"])
    doubtful = doubtful_companies(sessions, reporting)
    write_json_atomic(folder / "left_out.json", json.loads((folder / "left_out.json").read_text(encoding="utf-8")) | doubtful)
    write_parquet_atomic(folder / "roster_spans.parquet", roster[~(roster["cik"].isin(doubtful) & (roster["valid_from"] >= FIRST_DAY))])
    print(f"{len(doubtful)} companies left out as doubtful", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
