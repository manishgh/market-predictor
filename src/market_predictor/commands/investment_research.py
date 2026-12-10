"""Thin command surfaces for immutable investment source and research artifacts."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from market_predictor.collection.ictax import collect_ictax_archive, verify_ictax_archive
from market_predictor.config import get_settings
from market_predictor.core.errors import DataReadinessError, MemoryBudgetError
from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError
from market_predictor.investment.dividend_resolution import resolve_investment_dividends
from market_predictor.investment.raw_acquisition import (
    collect_investment_raw_acquisition,
    publish_investment_raw_acquisition_plan,
    verify_investment_raw_acquisition,
)
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.swing.contracts.holding_materialization import SourcePin
from market_predictor.swing.datasets.history_archive import AlpacaSwingDailyPageSource


def _run(action: Callable[[], dict[str, Any]]) -> None:
    try:
        result = action()
    except HeavyJobBusyError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=HEAVY_JOB_BUSY_EXIT_CODE) from error
    except (DataReadinessError, MemoryBudgetError, OSError, ValueError, RuntimeError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo(json.dumps(result, sort_keys=True, allow_nan=False))


def register_investment_collection_commands(app: typer.Typer) -> None:
    @app.command("collect-investment-raw-candles")
    def collect_raw_candles(root: Path = typer.Option(...), request: Path = typer.Option(...),
                            plan: Path = typer.Option(...), plan_authority_sha256: str = typer.Option(...),
                            output: Path = typer.Option(...)) -> None:
        """Resume exact missing raw SIP candles; preserve missing units and unreviewed stock identities."""
        _run(lambda: collect_investment_raw_acquisition(root, request, plan, output,
            expected_plan_authority_sha256=plan_authority_sha256,
            source_factory=lambda: AlpacaSwingDailyPageSource(AlpacaSource(get_settings()))))

    @app.command("collect-ictax-distributions")
    def collect_tax_distributions(root: Path = typer.Option(...), request: Path = typer.Option(...),
                                  request_sha256: str = typer.Option(...), output: Path = typer.Option(...)) -> None:
        """Archive official fund distribution responses with resumable source checkpoints."""
        _run(lambda: collect_ictax_archive(root=root, request=request, request_sha256=request_sha256, output=output))


def register_investment_research_commands(app: typer.Typer) -> None:
    @app.command("resolve-investment-dividends")
    def resolve_dividends(root: Path = typer.Option(...), request: Path = typer.Option(...),
                          request_sha256: str = typer.Option(...), output: Path = typer.Option(...)) -> None:
        """Resolve exact required cash events from retained sources and report local evidence gaps."""
        _run(lambda: resolve_investment_dividends(root=root,
            request=SourcePin(path=request.as_posix(), sha256=request_sha256), output=output))

    @app.command("plan-investment-raw-candles")
    def plan_raw_candles(root: Path = typer.Option(...), request: Path = typer.Option(...),
                        output: Path = typer.Option(...)) -> None:
        """Reconstruct exact missing sessions from pinned roster and retained sources."""
        _run(lambda: publish_investment_raw_acquisition_plan(root, request, output))

    @app.command("verify-investment-raw-candles")
    def verify_raw_candles(root: Path = typer.Option(...), request: Path = typer.Option(...),
                          plan: Path = typer.Option(...), plan_authority_sha256: str = typer.Option(...),
                          archive: Path = typer.Option(...)) -> None:
        """Replay raw transport and report observations, missing sessions and identity quarantine."""
        _run(lambda: verify_investment_raw_acquisition(root, request, plan, archive,
            expected_plan_authority_sha256=plan_authority_sha256))

    @app.command("verify-ictax-distributions")
    def verify_tax_distributions(root: Path = typer.Option(...), manifest: Path = typer.Option(...),
                                 manifest_sha256: str = typer.Option(...)) -> None:
        """Replay archived fund-year source bytes and receipts without admitting training data."""
        _run(lambda: verify_ictax_archive(root=root, manifest=manifest, manifest_sha256=manifest_sha256))
