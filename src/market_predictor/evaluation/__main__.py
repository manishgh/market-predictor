"""``python -m market_predictor.evaluation`` judges every strategy and prints the report table."""

from __future__ import annotations

import argparse
from pathlib import Path

from market_predictor.core.run_config import StrategyJudgingRunConfig, load_run_config
from market_predictor.evaluation.reports import render_report
from market_predictor.evaluation.runner import run_strategy_judging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runs/judge_strategies.toml"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    config = load_run_config(args.config, StrategyJudgingRunConfig)
    print(render_report(run_strategy_judging(args.root.resolve(), config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
