"""``python -m market_predictor.commands.train_stock_outlook``: check the outlook models year by year, then fit and save them."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import numpy as np

from market_predictor.cohorts.outlook.contracts import HOLDING_SESSIONS, MODEL_DIRECTORY
from market_predictor.cohorts.outlook.inputs import (
    earnings_reactions,
    earnings_rows,
    general_rows,
    return_against_spy,
    stock_state,
)
from market_predictor.cohorts.outlook.models import check_and_fit, save_models
from market_predictor.cohorts.training.panel_sector_enrichment import _prepare_verified_panel_and_liquidity
from market_predictor.cohorts.training.wider_bars_stream import compute_pit_liquidity_eligibility
from market_predictor.cohorts.training.wider_panel_loader import (
    WIDER_UNIVERSE_DIRECTORY,
    load_wider_universe_data,
    universe_folders,
)
from market_predictor.core.runtime_memory import guard
from market_predictor.evaluation.inputs import load_company_details
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.evidence.trial_log import append_trial
from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError, heavy_job_lease

LAST_DAY: Final = date(2026, 7, 8)
FIRST_YEAR_CHECKED: Final = 2020
_DAYS_BETWEEN_ROWS: Final = 5
_LOG: Final = Path("data/research/research_lane/trials.jsonl")


def train(root: Path) -> dict[str, object]:
    paths = EvidencePaths(root)
    # The reserved period was opened once, on December 22, 2026; it is ordinary history since then.
    data = load_wider_universe_data(paths, development_end=LAST_DAY, unseal_final_test_period=True)
    guard("after loading the price history")
    raw = data.unadjusted_close
    days = tuple(d.item() for d in data.panel.sessions.astype("datetime64[D]"))
    folders = universe_folders(paths.directory(WIDER_UNIVERSE_DIRECTORY), development_end=LAST_DAY, with_index_companies=True)
    panel = _prepare_verified_panel_and_liquidity(
        data.panel, session_dates=days, unadjusted_close=raw, unadjusted_volume=None,
        submissions_meta=load_company_details(folders), precomputed_panel_cache=None,
    )[4]
    # Every stock with enough price history, price and trading, not only the 1,200 most traded: tonight's list is wider too.
    panel = replace(panel, eligible=compute_pit_liquidity_eligibility(
        panel.close, panel.volume, raw, np.isfinite(panel.close), panel.sessions, decision_start=days[0], top_n=len(panel.security_ids),
    ))
    state = stock_state(panel)
    guard("after building the outlook inputs")
    years = panel.sessions.astype("datetime64[Y]").astype(int) + 1970

    rows = np.arange(0, len(days) - HOLDING_SESSIONS - 1, _DAYS_BETWEEN_ROWS)
    result = return_against_spy(panel, rows, HOLDING_SESSIONS)
    general = general_rows(panel, state, rows)
    general["result"] = result[general["row"].to_numpy() // _DAYS_BETWEEN_ROWS, general["stock"].to_numpy()]
    general = general[np.isfinite(general["result"])].reset_index(drop=True)
    general["year"] = years[general["row"].to_numpy()]

    column = {sid: i for i, sid in enumerate(panel.security_ids)}
    releases = data.releases_202.assign(stock=data.releases_202["security_id"].map(column)).dropna(subset=["stock"])
    reports = earnings_rows(state, earnings_reactions(panel, releases.astype({"stock": int})))
    reports = reports[panel.eligible[reports["row"].to_numpy() - 1, reports["stock"].to_numpy()]].reset_index(drop=True)
    reports["year"] = years[reports["row"].to_numpy()]

    models, evidence = check_and_fit(general, reports, first_year=FIRST_YEAR_CHECKED)
    settings = {"first_year_checked": FIRST_YEAR_CHECKED, "last_day": LAST_DAY.isoformat(), "sessions_held": HOLDING_SESSIONS}
    folder = paths.write(MODEL_DIRECTORY)
    save_models(folder, models, {
        **evidence, "settings": settings, "sector_names": list(panel.sector_names), "input_sha256": data.input_sha256,
        "fitted_at_utc": datetime.now(UTC).isoformat(), "general_rows": len(general), "earnings_reports": len(reports),
    })
    headline = {name: check["all"] for name, check in evidence["checks"].items()}
    append_trial(
        paths.write(_LOG), root=root, command="train-stock-outlook", output=MODEL_DIRECTORY,
        input_sha256=data.input_sha256, settings=settings, headline=headline,
    )
    return {"saved": folder.as_posix(), "checks": evidence["checks"]}


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        with heavy_job_lease("train_stock_outlook"):
            print(json.dumps(train(Path.cwd()), indent=2, allow_nan=False))
    except HeavyJobBusyError as exc:
        print(str(exc), file=sys.stderr)
        return HEAVY_JOB_BUSY_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
