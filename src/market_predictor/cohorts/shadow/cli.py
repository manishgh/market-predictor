"""Command line of the nightly live score."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from market_predictor.cohorts.shadow.live_data_loader import LiveBarsFetcher, LiveNewsFetcher
from market_predictor.cohorts.shadow.live_scorer import run_live_shadow
from market_predictor.core.run_config import MidcapLiquidRunConfig, ShadowDailyRunConfig, load_run_config


def main(argv: Sequence[str] | None = None, *, bars_fetcher: LiveBarsFetcher, news_fetcher: LiveNewsFetcher) -> int:
    parser = argparse.ArgumentParser(description="Record one pre-open mid-cap research snapshot from fresh data.")
    parser.add_argument("--config", type=Path, default=Path("configs/runs/shadow_daily.toml"))
    parser.add_argument("--midcap-config", type=Path, default=Path("configs/runs/midcap_liquid.toml"))
    parser.add_argument("--exclusions-config", type=Path, default=Path("configs/runs/exclusions.toml"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--decision-date", type=date.fromisoformat)
    args = parser.parse_args(argv)
    config = load_run_config(args.config, ShadowDailyRunConfig)
    result = run_live_shadow(
        bundle_dir=config.bundle_dir, output_dir=args.output_dir or config.output_dir, decision_date=args.decision_date,
        midcap_config=load_run_config(args.midcap_config, MidcapLiquidRunConfig), exclusions_config=args.exclusions_config,
        bars_fetcher=bars_fetcher, news_fetcher=news_fetcher,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


__all__ = ["main"]
