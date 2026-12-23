"""``python -m market_predictor.commands.stock_outlook``: save tonight's display-only outlook for every liquid stock."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from market_predictor.cohorts.outlook.daily import run_daily_outlook
from market_predictor.collection.free_feeds.alpaca_bars_fetcher import fetch_alpaca_trailing_daily_bars
from market_predictor.core.errors import DataReadinessError
from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError, heavy_job_lease


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-date", type=date.fromisoformat)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        with heavy_job_lease("stock_outlook"):
            result = run_daily_outlook(
                Path.cwd(), decision_date=args.decision_date, output_dir=args.output_dir,
                bars_fetcher=lambda symbols, day: fetch_alpaca_trailing_daily_bars(symbols, decision_date=day),
            )
    except HeavyJobBusyError as exc:
        print(str(exc), file=sys.stderr)
        return HEAVY_JOB_BUSY_EXIT_CODE
    except DataReadinessError as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
