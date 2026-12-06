"""Thin command surface for active research-lane collection, validated beta-neutral SEC models, and forward scoring."""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import typer

from market_predictor.core.errors import ArtifactIntegrityError, DataReadinessError, MemoryBudgetError
from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError
from market_predictor.research_lane.beta_neutral import collect_wider_sec_catalysts
from market_predictor.research_lane.forward_evaluate import evaluate_forward_scores
from market_predictor.research_lane.forward_record import FORWARD_RECORD_DIRECTORY, record_forward_scores
from market_predictor.research_lane.free_backfill import BACKFILL_DIRECTORY, collect_free_sp500_backfill
from market_predictor.research_lane.live_cohort import refresh_live_mid_small_authorities
from market_predictor.research_lane.panel import DEFAULT_DEVELOPMENT_END, PANEL_DIRECTORY
from market_predictor.research_lane.prospective_contracts import RecordMode
from market_predictor.research_lane.run import score_wider_beta_neutral_models
from market_predictor.research_lane.sealed_holdout import SEALED_EXTENSION_DIR, evaluate_sealed_holdout_2024_2026
from market_predictor.research_lane.sec_catalyst_model import (
    DEFAULT_SEC_MODEL_BUNDLE_DIR,
    train_and_persist_sec_catalyst_model,
)
from market_predictor.research_lane.vol_regime import CBOE_DIRECTORY, collect_cboe_vol_indices
from market_predictor.research_lane.wider_universe import (
    WIDER_UNIVERSE_DIRECTORY,
    UniverseSubset,
    collect_wider_us_universe,
)


def _invoke(function: Callable[..., dict[str, Any]], **arguments: Any) -> None:
    try:
        result = function(**arguments)
    except HeavyJobBusyError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=HEAVY_JOB_BUSY_EXIT_CODE) from error
    except (ArtifactIntegrityError, DataReadinessError, MemoryBudgetError, OSError, ValueError, RuntimeError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=2) from error
    typer.echo(json.dumps(result, sort_keys=True, allow_nan=False))


def register_research_lane_commands(app: typer.Typer) -> None:
    @app.command("compare-spy-direction")
    def compare_spy_direction(root: Path = typer.Option(...), output_dir: Path = typer.Option(...)) -> None:
        """Evaluate price, VIX and index-options models on a frozen SPY direction holdout."""
        from market_predictor.research_lane.spy_direction import run_spy_direction

        _invoke(run_spy_direction, root=root, output_dir=output_dir)

    @app.command("collect-research-lane-free-sp500")
    def collect_free_sp500(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        development_end: datetime = typer.Option(
            DEFAULT_DEVELOPMENT_END.isoformat(),
            formats=["%Y-%m-%d"],
            help="Last session and filing day read; sealed rows never requested.",
        ),
        panel: Path = typer.Option(PANEL_DIRECTORY),
        output: Path = typer.Option(BACKFILL_DIRECTORY),
    ) -> None:
        """Resumably collect free SEC company_facts, 2016-2019 daily SIP bars, and pre-2019 8-K releases."""
        _invoke(
            collect_free_sp500_backfill,
            root=root,
            development_end=development_end.date(),
            data_root=data_root,
            panel=panel,
            output=output,
        )

    @app.command("record-forward-research-scores")
    def record_forward(
        root: Path = typer.Option(...),
        as_of_date: str = typer.Option(
            "latest",
            help="Decision date YYYY-MM-DD to score prospectively, or 'latest' for latest completed session.",
        ),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        panel: Path = typer.Option(PANEL_DIRECTORY),
        output_dir: Path = typer.Option(
            FORWARD_RECORD_DIRECTORY,
            help="Snapshot output directory (use a separate path for retrospective_replay).",
        ),
        sec_model_bundle: Path = typer.Option(
            DEFAULT_SEC_MODEL_BUNDLE_DIR,
            help="Persisted Stage-2 SEC Catalyst XGBoost bundle directory scored when present.",
        ),
        live_prospective: bool = typer.Option(False, help="Fetch trailing live Alpaca SIP bars (> 2026-07-08)."),
        record_mode: str | None = typer.Option(
            None,
            help="Explicit 'prospective' or 'retrospective_replay' mode (defaults from --live-prospective).",
        ),
        include_live_catalysts: bool = typer.Option(
            True, help="Capture live Finviz Elite, Alpaca, and SEC catalysts in live_prospective mode."
        ),
        include_live_options: bool = typer.Option(
            True, help="Capture zero-fit OPRA option straddle, 25d IV skew, and SPY/QQQ term structure."
        ),
        catalyst_top_k: int = typer.Option(100, help="Top-ranked stocks queried for per-symbol live catalysts/options."),
        skip_existing: bool = typer.Option(
            False, "--skip-existing", help="Return existing snapshot cleanly instead of raising FileExistsError."
        ),
        unseal_final_test_period: bool = typer.Option(False),
    ) -> None:
        """Publish one append-only dated forward research score snapshot without reading future outcomes."""
        raw_day = as_of_date.strip()
        if raw_day.lower() == "latest":
            parsed_day: date | None = None
        else:
            try:
                parsed_day = date.fromisoformat(raw_day)
            except ValueError as err:
                raise typer.BadParameter(f"expected YYYY-MM-DD or 'latest', got {as_of_date!r}") from err
        parsed_mode: RecordMode | None = None
        if record_mode is not None:
            clean_mode = record_mode.strip().lower()
            if clean_mode not in ("prospective", "retrospective_replay"):
                raise typer.BadParameter(
                    f"expected 'prospective' or 'retrospective_replay', got {record_mode!r}"
                )
            parsed_mode = cast(RecordMode, clean_mode)
        _invoke(
            record_forward_scores,
            root=root,
            as_of_date=parsed_day,
            data_root=data_root,
            panel=panel,
            output_parent=output_dir,
            sec_model_bundle=sec_model_bundle,
            live_prospective=live_prospective,
            record_mode=parsed_mode,
            include_live_catalysts=include_live_catalysts,
            include_live_options=include_live_options,
            catalyst_top_k=catalyst_top_k,
            skip_existing=skip_existing,
            unseal_final_test_period=unseal_final_test_period,
        )

    @app.command("evaluate-forward-research-scores")
    def evaluate_forward(
        root: Path = typer.Option(...),
        as_of_date: str = typer.Option(
            "latest",
            help="Market date YYYY-MM-DD through which to evaluate, capped at the current time. 'latest' uses the current time.",
        ),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        forward_dir: Path = typer.Option(FORWARD_RECORD_DIRECTORY),
        output: Path | None = typer.Option(None),
        allow_retrospective_replay: bool = typer.Option(
            False, help="Explicitly evaluate retrospective_replay snapshots in diagnostic replay mode."
        ),
        unseal_final_test_period: bool = typer.Option(False),
    ) -> None:
        """Evaluate recorded prospective forward snapshots against matured outcomes and SPY."""
        raw_day = as_of_date.strip()
        if raw_day.lower() == "latest":
            parsed_day: date | None = None
        else:
            try:
                parsed_day = date.fromisoformat(raw_day)
            except ValueError as err:
                raise typer.BadParameter(f"expected YYYY-MM-DD or 'latest', got {as_of_date!r}") from err
        _invoke(
            evaluate_forward_scores,
            root=root,
            as_of_date=parsed_day,
            data_root=data_root,
            forward_dir=forward_dir,
            output=output,
            allow_retrospective_replay=allow_retrospective_replay,
            unseal_final_test_period=unseal_final_test_period,
        )

    @app.command("refresh-live-research-authorities")
    def refresh_live_authorities(
        root: Path = typer.Option(...),
        as_of_date: str = typer.Option(
            "latest",
            help="Decision date YYYY-MM-DD through which live S&P 500 & SEC roster authorities must reach, or 'latest'.",
        ),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        refresh_facts_max_age_days: int = typer.Option(
            14, help="Refresh active non-S&P 500 company_facts.json files older than this many days."
        ),
        maximum_spglobal_pages: int = typer.Option(
            10, help="Maximum S&P Global press release archive pages fetched during observed membership refresh."
        ),
    ) -> None:
        """Refresh observed S&P 500 membership, live SEC roster_spans, and stale company_facts through as_of_date."""
        raw_day = as_of_date.strip()
        if raw_day.lower() == "latest":
            parsed_day: date | None = None
        else:
            try:
                parsed_day = date.fromisoformat(raw_day)
            except ValueError as err:
                raise typer.BadParameter(f"expected YYYY-MM-DD or 'latest', got {as_of_date!r}") from err
        _invoke(
            refresh_live_mid_small_authorities,
            root=root,
            as_of_date=parsed_day,
            data_root=data_root,
            refresh_facts_max_age_days=refresh_facts_max_age_days,
            maximum_spglobal_pages=maximum_spglobal_pages,
        )

    @app.command("collect-research-lane-wider-universe")
    def collect_wider(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        development_end: datetime = typer.Option(DEFAULT_DEVELOPMENT_END.isoformat(), formats=["%Y-%m-%d"]),
        panel: Path = typer.Option(PANEL_DIRECTORY),
        sp500_backfill: Path = typer.Option(BACKFILL_DIRECTORY),
        output: Path = typer.Option(WIDER_UNIVERSE_DIRECTORY),
    ) -> None:
        """Resumably collect the $0 survivorship-checked wider US common-stock universe (<= development_end)."""
        _invoke(
            collect_wider_us_universe,
            root=root,
            development_end=development_end.date(),
            data_root=data_root,
            panel=panel,
            sp500_backfill=sp500_backfill,
            output=output,
        )

    @app.command("collect-research-lane-sec-catalysts")
    def collect_sec_catalysts(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        development_end: datetime = typer.Option(DEFAULT_DEVELOPMENT_END.isoformat(), formats=["%Y-%m-%d"]),
        wider_dir: Path = typer.Option(WIDER_UNIVERSE_DIRECTORY),
    ) -> None:
        """Resumably collect $0 SEC SC 13D/A, S-3/424B, and NT 10-K/Q catalysts (<= development_end)."""
        _invoke(
            collect_wider_sec_catalysts,
            root=root,
            development_end=development_end.date(),
            data_root=data_root,
            wider_dir=wider_dir,
        )

    @app.command("score-wider-beta-neutral-models")
    def score_wider_beta_neutral(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        development_end: datetime = typer.Option(DEFAULT_DEVELOPMENT_END.isoformat(), formats=["%Y-%m-%d"]),
        subset: UniverseSubset = typer.Option("mid_small_ex_sp500", help="mid_small_ex_sp500 or all_top1200."),
        output: Path | None = typer.Option(None),
        panel: Path = typer.Option(PANEL_DIRECTORY),
        sp500_backfill_dir: Path = typer.Option(BACKFILL_DIRECTORY),
        wider_dir: Path = typer.Option(WIDER_UNIVERSE_DIRECTORY),
        unseal_final_test_period: bool = typer.Option(False),
    ) -> None:
        """Score Step 5c beta/vol/sector-neutral Stage-1 + precise SEC catalyst Stage-2 models."""
        _invoke(
            score_wider_beta_neutral_models,
            root=root,
            output=output,
            development_end=development_end.date(),
            subset=subset,
            data_root=data_root,
            panel=panel,
            sp500_backfill_dir=sp500_backfill_dir,
            wider_dir=wider_dir,
            unseal_final_test_period=unseal_final_test_period,
        )

    @app.command("collect-research-lane-cboe-term-structure")
    def collect_cboe_term(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        development_end: datetime = typer.Option(DEFAULT_DEVELOPMENT_END.isoformat(), formats=["%Y-%m-%d"]),
        output: Path = typer.Option(CBOE_DIRECTORY),
        unseal_final_test_period: bool = typer.Option(False),
    ) -> None:
        """Collect $0 public CBOE VIX/VIX3M/VIX9D/VXN/SKEW daily history truncated <= development_end."""
        _invoke(
            collect_cboe_vol_indices,
            root=root,
            development_end=development_end.date(),
            data_root=data_root,
            output=output,
            unseal_final_test_period=unseal_final_test_period,
        )

    @app.command("evaluate-sealed-holdout-2024-2026")
    def evaluate_sealed_holdout(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        output: Path | None = typer.Option(None),
        panel: Path = typer.Option(PANEL_DIRECTORY),
        sp500_backfill_dir: Path = typer.Option(BACKFILL_DIRECTORY),
        wider_dir: Path = typer.Option(WIDER_UNIVERSE_DIRECTORY),
        ext_dir: Path = typer.Option(SEALED_EXTENSION_DIR),
        unseal_final_test_period: bool = typer.Option(
            False, help="Explicit authorization required to run the 2024-05-29..2026-07-08 holdout evaluation."
        ),
    ) -> None:
        """Execute Step 6 one-time governed 2024-05-29..2026-07-08 holdout test on frozen R1/R2 candidates."""
        _invoke(
            evaluate_sealed_holdout_2024_2026,
            root=root,
            output=output,
            data_root=data_root,
            panel=panel,
            sp500_backfill_dir=sp500_backfill_dir,
            wider_dir=wider_dir,
            ext_dir=ext_dir,
            unseal_final_test_period=unseal_final_test_period,
        )

    @app.command("train-research-lane-sec-catalyst-model")
    def train_sec_catalyst_model(
        root: Path = typer.Option(...),
        data_root: Path | None = typer.Option(None, help="Directory containing the relocated data namespaces."),
        output: Path = typer.Option(DEFAULT_SEC_MODEL_BUNDLE_DIR),
        panel: Path = typer.Option(PANEL_DIRECTORY),
        sp500_backfill_dir: Path = typer.Option(BACKFILL_DIRECTORY),
        wider_dir: Path = typer.Option(WIDER_UNIVERSE_DIRECTORY),
        ext_dir: Path = typer.Option(SEALED_EXTENSION_DIR),
        overwrite: bool = typer.Option(False, "--overwrite", help="Replace existing model bundle atomically."),
        unseal_final_test_period: bool = typer.Option(
            False, help="Explicit authorization required to train through 2026-07-08."
        ),
    ) -> None:
        """Train & persist the surviving mid_small_beta_neutral_sec Stage-2 XGBoost bundle (2019-07-09..2026-07-08)."""
        _invoke(
            train_and_persist_sec_catalyst_model,
            root=root,
            output=output,
            data_root=data_root,
            panel=panel,
            sp500_backfill_dir=sp500_backfill_dir,
            wider_dir=wider_dir,
            ext_dir=ext_dir,
            overwrite=overwrite,
            unseal_final_test_period=unseal_final_test_period,
        )
