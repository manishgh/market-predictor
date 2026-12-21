"""Command-line entry point for recording and verifying daily three-cohort shadow snapshots."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from market_predictor.cohorts.shadow.contracts import (
    SHADOW_OBSERVATION_MODE,
    SHADOW_SNAPSHOT_SCHEMA,
    _json_safe,
)
from market_predictor.cohorts.shadow.snapshot_builder import run_shadow_smoke_check_from_bundle
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.core.run_config import (
    MidcapLiquidRunConfig,
    ShadowDailyRunConfig,
    Sp500TwoSignalRunConfig,
    load_run_config,
)


def main(
    argv: Sequence[str] | None = None,
    *,
    run_smoke_check: Callable[..., dict[str, Any]] | None = None,
    run_live_scorer: Callable[..., dict[str, Any]] | None = None,
    verify_snapshot: Callable[..., dict[str, Any]] | None = None,
    default_bars_fetcher: Callable[..., Any] | None = None,
    default_news_fetcher: Callable[..., Any] | None = None,
) -> int:
    """CLI entry point to record and verify an immutable three-cohort shadow snapshot."""
    parser = argparse.ArgumentParser(
        description=(
            "Record and verify an immutable pre-entry three-cohort shadow snapshot "
            "(always research_only=True, actionable=False)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("bundle_smoke", "live"),
        default="bundle_smoke",
        help="Scoring mode: 'bundle_smoke' (historical OOS smoke check) or 'live' (nightly live-date scorer).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional TOML run configuration file (e.g. configs/runs/shadow_daily.toml).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Path to the verified three-cohort model bundle directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory where the immutable shadow snapshot will be written.",
    )
    parser.add_argument(
        "--decision-date",
        type=str,
        default=None,
        help="Optional ISO YYYY-MM-DD decision date (defaults to latest common bundle date or latest settled XNYS session).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum number of ranked shadow candidates to record per cohort.",
    )
    parser.add_argument(
        "--notional-per-order-usd",
        type=float,
        default=None,
        help="Proposed notional per candidate order for the shadow-mode fillability guard (default: 2000.0).",
    )
    parser.add_argument(
        "--midcap-config",
        type=Path,
        default=None,
        help="Optional MidcapLiquidRunConfig TOML (e.g. configs/runs/midcap_liquid.toml).",
    )
    parser.add_argument(
        "--sp500-config",
        type=Path,
        default=None,
        help="Optional Sp500TwoSignalRunConfig TOML (e.g. configs/runs/sp500_two_signal.toml).",
    )
    parser.add_argument(
        "--exclusions-config",
        type=Path,
        default=None,
        help="Optional ExclusionsRunConfig TOML (e.g. configs/runs/exclusions.toml) for live mode.",
    )
    parser.add_argument(
        "--fetch-live-bars",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In live mode, fetch trailing Alpaca SIP daily bars (use --no-fetch-live-bars for offline screener-only runs).",
    )
    parser.add_argument(
        "--fetch-live-news",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In live mode, fetch trailing 60-session causal Alpaca news for catalyst decay, earnings beats & negative-news exits.",
    )
    parser.add_argument(
        "--allow-retrospective-replay",
        action="store_true",
        default=False,
        help="Explicit opt-in for historical audit replay when recorded_at_utc >= intended_entry_open_utc.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_run_config(args.config, ShadowDailyRunConfig) if args.config is not None else ShadowDailyRunConfig()
    midcap_cfg = load_run_config(args.midcap_config, MidcapLiquidRunConfig) if args.midcap_config is not None else None
    sp500_cfg = load_run_config(args.sp500_config, Sp500TwoSignalRunConfig) if args.sp500_config is not None else None

    verify_fn = verify_snapshot or verify_shadow_snapshot
    bundle_dir = args.bundle_dir if args.bundle_dir is not None else cfg.bundle_dir
    output_dir = args.output_dir if args.output_dir is not None else cfg.output_dir
    decision_date = args.decision_date if args.decision_date is not None else cfg.decision_date
    notional = args.notional_per_order_usd if args.notional_per_order_usd is not None else cfg.notional_per_order_usd

    if args.mode == "live":
        if run_live_scorer is None:
            from market_predictor.cohorts.shadow.live_scorer import run_live_three_cohort_shadow

            live_fn: Callable[..., dict[str, Any]] = run_live_three_cohort_shadow
        else:
            live_fn = run_live_scorer
        live_kwargs: dict[str, Any] = {
            "bundle_dir": bundle_dir,
            "output_dir": output_dir,
            "decision_date": decision_date,
            "top_k": args.top_k,
            "notional_per_order_usd": notional,
            "midcap_config": midcap_cfg,
            "sp500_config": sp500_cfg,
            "exclusions_config": args.exclusions_config,
            "fetch_live_bars": bool(args.fetch_live_bars),
            "fetch_live_news": bool(args.fetch_live_news),
            "allow_retrospective_replay": bool(args.allow_retrospective_replay),
        }
        if default_bars_fetcher is not None:
            live_kwargs["bars_fetcher"] = default_bars_fetcher
        if default_news_fetcher is not None:
            live_kwargs["news_fetcher"] = default_news_fetcher
        result = live_fn(**live_kwargs)
    else:
        smoke_fn = run_smoke_check or run_shadow_smoke_check_from_bundle
        smoke_kwargs: dict[str, Any] = {
            "bundle_dir": bundle_dir,
            "output_dir": output_dir,
            "decision_date": decision_date,
            "top_k": args.top_k if args.top_k is not None else cfg.top_k,
            "notional_per_order_usd": notional,
        }
        if midcap_cfg is not None:
            smoke_kwargs["midcap_config"] = midcap_cfg
        if sp500_cfg is not None:
            smoke_kwargs["sp500_config"] = sp500_cfg
        result = smoke_fn(**smoke_kwargs)

    verified = verify_fn(
        Path(result["snapshot_dir"]),
        expected_bundle_manifest_sha256=str(result["bundle_manifest_sha256"]),
    )
    summary: dict[str, Any] = {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "mode": args.mode,
        "run_config_sha256": cfg.config_sha256(),
        "research_only": True,
        "actionable": False,
        "observation_mode": SHADOW_OBSERVATION_MODE,
        "verified": bool(verified["verified"]),
        "decision_date": result["decision_date"],
        "intended_entry_date": result["intended_entry_date"],
        "bundle_manifest_sha256": result["bundle_manifest_sha256"],
        "snapshot_dir": result["snapshot_dir"],
        "snapshot_manifest_sha256": verified["snapshot_manifest_sha256"],
        "candidate_counts": verified["candidate_counts"],
        "has_live_scores": bool(verified.get("has_live_scores", False)),
        "fillability_guard_admitted": bool(result["fillability_guard"]["admitted"]),
    }
    if "policy_provenance" in verified:
        summary["policy_provenance"] = verified["policy_provenance"]
    if "macro_regime_summary" in result:
        summary["macro_regime_summary"] = result["macro_regime_summary"]
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True, allow_nan=False))
    return 0


__all__ = ["main"]
