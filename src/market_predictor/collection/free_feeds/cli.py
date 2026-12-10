"""CLI entrypoint for ``python -m market_predictor.collection.free_feeds``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from market_predictor.collection.free_feeds.runner import run_free_data_collectors
from market_predictor.core.run_config import FreeDataCollectorsRunConfig, load_run_config
from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError

DEFAULT_CONFIG_PATH = Path("configs/runs/free_data_collectors.toml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m market_predictor.collection.free_feeds",
        description="Run configured $0/month free data collectors with atomic SHA-256 manifests.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to FreeDataCollectorsRunConfig TOML file.",
    )
    parser.add_argument(
        "--session-date",
        type=str,
        default=None,
        help="Optional XNYS session date override (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional output directory override.",
    )
    parser.add_argument(
        "--opra-tickers",
        type=str,
        default=None,
        help="Optional comma-separated tickers for Alpaca OPRA snapshots.",
    )
    parser.add_argument(
        "--no-lease",
        action="store_true",
        help="Bypass the workspace heavy-job lease for isolated test runs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_run_config(args.config, FreeDataCollectorsRunConfig)
    updates: dict[str, object] = {}
    if args.output_root is not None:
        updates["output_root"] = args.output_root
    if args.no_lease:
        updates["use_heavy_job_lease"] = False
    if updates:
        cfg = cfg.model_copy(update=updates)

    session_override = date.fromisoformat(args.session_date) if args.session_date else None
    tickers_override = (
        tuple(t.strip().upper() for t in args.opra_tickers.split(",") if t.strip())
        if args.opra_tickers
        else None
    )

    try:
        summary = run_free_data_collectors(
            cfg,
            session_date=session_override,
            opra_tickers=tickers_override,
            config_path=args.config,
        )
    except HeavyJobBusyError as exc:
        print(str(exc), file=sys.stderr)
        return HEAVY_JOB_BUSY_EXIT_CODE

    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0


__all__ = ["DEFAULT_CONFIG_PATH", "build_parser", "main"]
