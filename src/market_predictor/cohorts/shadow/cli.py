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
    verify_snapshot: Callable[..., dict[str, Any]] | None = None,
) -> int:
    """CLI entry point to record and verify an immutable three-cohort shadow snapshot."""
    parser = argparse.ArgumentParser(
        description=(
            "Record and verify an immutable pre-entry three-cohort shadow snapshot "
            "(always research_only=True, actionable=False)."
        )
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
        help="Optional ISO YYYY-MM-DD decision date (defaults to latest common date across all three cohorts).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum number of ranked shadow candidates to record per cohort (default: 15).",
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
        help="Optional MidcapLiquidRunConfig TOML (e.g. configs/runs/midcap_liquid.toml) for macro shield and FINRA DTC guard provenance.",
    )
    parser.add_argument(
        "--sp500-config",
        type=Path,
        default=None,
        help="Optional Sp500TwoSignalRunConfig TOML (e.g. configs/runs/sp500_two_signal.toml) for defensive asset provenance.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_run_config(args.config, ShadowDailyRunConfig) if args.config is not None else ShadowDailyRunConfig()
    midcap_cfg = load_run_config(args.midcap_config, MidcapLiquidRunConfig) if args.midcap_config is not None else None
    sp500_cfg = load_run_config(args.sp500_config, Sp500TwoSignalRunConfig) if args.sp500_config is not None else None

    smoke_fn = run_smoke_check or run_shadow_smoke_check_from_bundle
    verify_fn = verify_snapshot or verify_shadow_snapshot

    smoke_kwargs: dict[str, Any] = {
        "bundle_dir": args.bundle_dir if args.bundle_dir is not None else cfg.bundle_dir,
        "output_dir": args.output_dir if args.output_dir is not None else cfg.output_dir,
        "decision_date": args.decision_date if args.decision_date is not None else cfg.decision_date,
        "top_k": args.top_k if args.top_k is not None else cfg.top_k,
        "notional_per_order_usd": (
            args.notional_per_order_usd
            if args.notional_per_order_usd is not None
            else cfg.notional_per_order_usd
        ),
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
        "fillability_guard_admitted": bool(result["fillability_guard"]["admitted"]),
    }
    if "policy_provenance" in verified:
        summary["policy_provenance"] = verified["policy_provenance"]
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True, allow_nan=False))
    return 0


__all__ = ["main"]
