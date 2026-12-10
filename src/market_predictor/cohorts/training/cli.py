"""Command-line entry point for three-cohort development training and bundle export."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from market_predictor.cohorts.training.contracts import COMMAND_NAME
from market_predictor.cohorts.training.runner import run_three_cohort_training
from market_predictor.core.run_config import ThreeCohortTrainingRunConfig, load_run_config


def main(
    argv: Sequence[str] | None = None,
    *,
    run_training: Callable[..., dict[str, Any]] | None = None,
) -> int:
    """Parse CLI arguments and run three-cohort development training."""
    parser = argparse.ArgumentParser(
        prog=COMMAND_NAME,
        description="Train, cross-validate, evaluate, and bundle the three research-lane equity cohorts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional TOML run configuration file (e.g. configs/runs/three_cohort_train.toml).",
    )
    parser.add_argument("--root", type=Path, default=None, help="Workspace root directory.")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional alternate evidence data root.")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Output directory for three-cohort bundle.")
    parser.add_argument("--report-dir", type=Path, default=None, help="Output directory for report.json and summary.md.")
    parser.add_argument(
        "--decision-start",
        type=date.fromisoformat,
        default=None,
        help="First decision date (ISO YYYY-MM-DD).",
    )
    parser.add_argument(
        "--development-end",
        type=date.fromisoformat,
        default=None,
        help="Last development date (ISO YYYY-MM-DD).",
    )
    parser.add_argument(
        "--settlement-ledger",
        type=Path,
        default=None,
        help="Optional verified documentary settlement ledger JSON.",
    )
    parser.add_argument(
        "--corporate-actions-json",
        type=Path,
        default=None,
        help="Optional Alpaca corporate_actions.json bundle.",
    )
    parser.add_argument(
        "--skip-post-may2024-earnings-extension",
        action="store_true",
        default=None,
        help="Skip evaluating the post-May-2024 earnings extension parquet.",
    )
    parser.add_argument(
        "--no-lease",
        action="store_true",
        default=None,
        help="Bypass heavy-job.lock when explicitly authorized for disjoint read-only historical training.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = (
        load_run_config(args.config, ThreeCohortTrainingRunConfig)
        if args.config is not None
        else ThreeCohortTrainingRunConfig()
    )
    train_fn = run_training or run_three_cohort_training
    train_fn(
        root=args.root if args.root is not None else (Path.cwd() if cfg.root == Path(".") else cfg.root),
        data_root=args.data_root if args.data_root is not None else cfg.data_root,
        bundle_dir=args.bundle_dir if args.bundle_dir is not None else cfg.bundle_dir,
        report_dir=args.report_dir if args.report_dir is not None else cfg.report_dir,
        development_end=args.development_end if args.development_end is not None else cfg.development_end,
        decision_start=args.decision_start if args.decision_start is not None else cfg.decision_start,
        settlement_ledger_path=args.settlement_ledger if args.settlement_ledger is not None else cfg.settlement_ledger,
        corporate_actions_json_path=(
            args.corporate_actions_json if args.corporate_actions_json is not None else cfg.corporate_actions_json
        ),
        include_post_may2024_earnings_extension=(
            (not bool(args.skip_post_may2024_earnings_extension))
            if args.skip_post_may2024_earnings_extension is not None
            else cfg.include_post_may2024_earnings_extension
        ),
        use_heavy_job_lease=(
            (not bool(args.no_lease)) if args.no_lease is not None else cfg.use_heavy_job_lease
        ),
    )
    return 0


__all__ = ["main"]
