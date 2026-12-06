"""Lazy-loaded Market Predictor research CLI commands for Catalyst Model Lab."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import typer


def _resolve_mp_root(root: Path | None) -> Path:
    if root is not None:
        return root.resolve()
    env_mp = os.environ.get("MARKET_PREDICTOR_ROOT")
    if env_mp:
        return Path(env_mp).resolve()
    return Path(__file__).resolve().parents[3]


def _resolve_tf_root(root: Path, trading_flow_root: Path | None) -> Path:
    if trading_flow_root is not None:
        return trading_flow_root.resolve()
    env_tf = os.environ.get("TRADING_FLOW_ROOT")
    if env_tf:
        return Path(env_tf).resolve()
    return (root.resolve().parent / "trading_flow").resolve()


def register_catalyst_model_lab_commands(app: typer.Typer) -> None:
    """Register Catalyst Model Lab research workflows without importing modeling libraries."""

    @app.command("check-catalyst-lab-preclose-roster")
    def check_catalyst_lab_preclose_roster(
        entry_session_date: str = typer.Option(..., help="Target XNYS entry session date (YYYY-MM-DD)."),
        output_dir: Path = typer.Option(..., help="Dedicated directory for measurements and attempt evidence."),
        root: Path | None = typer.Option(None, help="Market Predictor root containing the retained August parents."),
        trading_flow_root: Path | None = typer.Option(None, help="TradingFlow repository root."),
        maximum_pages: int = typer.Option(12, min=1, max=20, help="Maximum S&P release search pages."),
    ) -> None:
        """Check a fresh S&P 500 roster against the target entry session's pre-close D2 freeze."""
        from market_predictor.catalyst_model_lab.preclose_roster import check_preclose_roster

        payload: dict[str, Any]
        try:
            entry_date = date.fromisoformat(entry_session_date)
            if entry_date.isoformat() != entry_session_date:
                raise ValueError("Use YYYY-MM-DD for --entry-session-date.")
        except ValueError as error:
            payload = {"status": "BLOCKED_INVALID_SESSION", "reason": str(error), "eligible_for_live_capture": False}
        else:
            mp_root = _resolve_mp_root(root)
            try:
                payload = check_preclose_roster(
                    entry_session_date=entry_date,
                    mp_root=mp_root,
                    tf_root=_resolve_tf_root(mp_root, trading_flow_root),
                    output_dir=output_dir,
                    maximum_pages=maximum_pages,
                )
            except OSError as error:
                payload = {"status": "BLOCKED_OUTPUT_IO", "reason": str(error), "eligible_for_live_capture": False}
        payload.setdefault("scope", "d2_roster_only")
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        if payload["eligible_for_live_capture"] is not True:
            raise typer.Exit(code=2)

    @app.command("audit-catalyst-lab-coverage")
    def audit_catalyst_lab_coverage(
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        output_dir: Path = typer.Option(
            Path("data/reports/catalyst_model_lab/milestone1"),
            help="Output directory for Milestone 1 archive coverage audit artifacts.",
        ),
        option_quote_root: list[Path] | None = typer.Option(
            None, help="Optional explicit directory root(s) to survey for raw option quote archives."
        ),
    ) -> None:
        """Run strictly read-only offline archive coverage audit for Catalyst Model Lab."""
        from market_predictor.catalyst_model_lab.archive_audit import run_offline_archive_audit
        from market_predictor.catalyst_model_lab.hashing import json_sha256

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        try:
            report = run_offline_archive_audit(
                mp_root=mp_root,
                tf_root=tf_root,
                option_quote_roots=option_quote_root or None,
                output_dir=output_dir,
            )
        except (OSError, ValueError, RuntimeError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        summary = {
            "output_dir": str(output_dir),
            "config_sha256": report["config_sha256"],
            "quote_cohort_status": report["quote_cohort_assessment"]["quote_cohort_status"],
            "raw_two_sided_option_quote_archives_found": report["quote_cohort_assessment"]["raw_two_sided_option_quote_archives_found"],
            "combined_intersections": report["combined"]["intersections"],
            "cohorts": {k: v["intersections"] for k, v in report["cohorts"].items()},
            "report_sha256": json_sha256(report),
        }
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))

    @app.command("verify-catalyst-lab-fixtures")
    def verify_catalyst_lab_fixtures(
        output: Path | None = typer.Option(None, help="Optional JSON output path."),
    ) -> None:
        """Run the 21 deterministic synthetic Catalyst Model Lab acceptance fixtures."""
        from market_predictor.catalyst_model_lab.fixtures import build_codex_acceptance_cases
        from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes
        from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row

        cases = build_codex_acceptance_cases()
        results: list[dict[str, Any]] = []
        for case in cases:
            row = build_event_feature_row(
                case.event,
                prior_bar=case.prior_bar,
                entry_bar=case.entry_bar,
                option_quotes=case.option_quotes,
                spot_observations=case.spot_observations,
                corporate_actions=case.corporate_actions,
                vix_observation=case.vix_observation,
                config=case.config,
            )
            results.append({"case_name": case.name, "description": case.description, "row": row.to_dict()})

        payload = {"fixture_count": len(results), "results": results}
        digest = bytes_sha256(canonical_json_bytes(payload))
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(json.dumps({"output_sha256": digest, **payload}, indent=2, sort_keys=True).encode("utf-8") + b"\n")
        typer.echo(json.dumps({"fixture_count": len(results), "output_sha256": digest}, indent=2, sort_keys=True))

    @app.command("build-catalyst-lab-features")
    def build_catalyst_lab_features(
        input_path: Path = typer.Option(..., "--input", help="Path to offline JSON input bundle."),
        output: Path | None = typer.Option(None, help="Optional JSONL output path."),
    ) -> None:
        """Build deterministic straddle, overnight gap, and VIX feature JSONL from an offline bundle."""
        from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes
        from market_predictor.catalyst_model_lab.schemas import (
            CorporateAction,
            EarningsEvent,
            FeatureConfig,
            OptionQuoteSnapshot,
            UnderlyingBar,
            UnderlyingSpotObservation,
            VixObservation,
        )
        from market_predictor.catalyst_model_lab.straddle_features import build_feature_rows

        try:
            raw_bytes = input_path.read_bytes()
            input_sha = bytes_sha256(raw_bytes)
            bundle = json.loads(raw_bytes.decode("utf-8"))
            cfg = FeatureConfig(**bundle["config"]) if "config" in bundle else FeatureConfig()
            events = [EarningsEvent.from_dict(e) for e in bundle.get("events", [])]
            bars: dict[tuple[str, date], UnderlyingBar] = {}
            for b_raw in bundle.get("bars", []):
                bar = UnderlyingBar.from_dict(b_raw)
                bars[(bar.ticker.upper(), bar.session_date)] = bar
            quotes_by_event = {
                str(ev_id): [OptionQuoteSnapshot.from_dict(q) for q in q_list]
                for ev_id, q_list in bundle.get("option_quotes_by_event", {}).items()
            }
            spots_by_event = {
                str(ev_id): [UnderlyingSpotObservation.from_dict(s) for s in s_list]
                for ev_id, s_list in bundle.get("spot_observations_by_event", {}).items()
            }
            corp_actions = [CorporateAction.from_dict(ca) for ca in bundle.get("corporate_actions", [])]
            vix_by_date = {v.session_date: v for v in (VixObservation.from_dict(vr) for vr in bundle.get("vix_observations", []))}
            rows = build_feature_rows(
                events,
                bars_by_ticker_date=bars,
                option_quotes_by_event=quotes_by_event,
                spot_observations_by_event=spots_by_event,
                corporate_actions=corp_actions,
                vix_by_date=vix_by_date,
                config=cfg,
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        lines = [canonical_json_bytes(r.to_dict()) for r in rows]
        out_bytes = b"\n".join(lines) + (b"\n" if lines else b"")
        out_sha = bytes_sha256(out_bytes)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(out_bytes)
        typer.echo(
            json.dumps(
                {"input_path": str(input_path), "input_sha256": input_sha, "row_count": len(rows), "output_sha256": out_sha},
                indent=2,
                sort_keys=True,
            )
        )

    @app.command("reconcile-catalyst-lab-historical")
    def reconcile_catalyst_lab_historical(
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        output_dir: Path = typer.Option(
            Path("data/reports/catalyst_model_lab/historical_dev"),
            help="Output directory for historical cohort reconciliation artifacts.",
        ),
    ) -> None:
        """Reproduce the 3,545 / 696-session historical 8-K Item 2.02 cohort and exclusion waterfall."""
        from market_predictor.catalyst_model_lab.historical_cohort import build_reconciled_historical_cohort

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        try:
            bundle = build_reconciled_historical_cohort(mp_root=mp_root, tf_root=tf_root, output_dir=output_dir)
        except (OSError, ValueError, RuntimeError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        rep = bundle["report"]
        summary = {
            "output_dir": str(output_dir),
            "reproduced_candidate_episodes": rep["upstream_funnel_to_3545"]["reproduced_candidate_episodes"],
            "reproduced_candidate_entry_sessions": rep["upstream_funnel_to_3545"]["reproduced_candidate_entry_sessions"],
            "decision_eligible_episodes": rep["clean_survivor_summary"]["decision_eligible_episodes"],
            "decision_eligible_entry_sessions": rep["clean_survivor_summary"]["decision_eligible_entry_sessions"],
            "clean_surviving_episodes": rep["clean_survivor_summary"]["surviving_episodes"],
            "clean_surviving_entry_sessions": rep["clean_survivor_summary"]["surviving_entry_sessions"],
            "episodes_jsonl_sha256": rep["episodes_jsonl_sha256"],
            "report_sha256": rep["report_sha256"],
        }
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))

    @app.command("compare-catalyst-lab-four-way")
    def compare_catalyst_lab_four_way(
        input_path: Path = typer.Option(..., "--input", help="Path to the local four-way evidence manifest."),
        universe_path: Path | None = typer.Option(None, "--universe", help="Frozen historical universe manifest for archived replay."),
        output_dir: Path = typer.Option(..., help="New directory for the four-way report and JSONL ledgers."),
    ) -> None:
        """Compare market, stock-options and VIX rankings on matched offline cohorts."""
        from market_predictor.catalyst_model_lab.four_way import run_four_way_comparison
        from market_predictor.catalyst_model_lab.four_way_inputs import load_universe_inputs
        from market_predictor.core.errors import MarketPredictorError
        from market_predictor.core.runtime_memory import guard
        from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError, heavy_job_lease

        try:
            with heavy_job_lease("compare-catalyst-lab-four-way", config_path=input_path):
                guard(stage="offline catalyst comparisons")
                panel, sessions, metadata, universe = load_universe_inputs(input_path, universe_path)
                report = run_four_way_comparison(panel, sessions, metadata=metadata, output_dir=output_dir, universe=universe)
        except HeavyJobBusyError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=HEAVY_JOB_BUSY_EXIT_CODE) from error
        except (OSError, ValueError, RuntimeError, MarketPredictorError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        summary = {
            "output_dir": str(output_dir),
            "status": report["status"],
            "input_mode": metadata["mode"],
            "options_result_status": report["options_result_status"],
            "options_coverage": report["universe_coverage"]["options_covered"],
            "oof_ranked_candidate_rows": report["oof_ranked_candidate_rows"],
            "membership_swap_rows": report["membership_swap_rows"],
            "report_sha256": report["report_sha256"],
        }
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))

    @app.command("compare-catalyst-lab-historical-vix")
    def compare_catalyst_lab_historical_vix(
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        output_dir: Path = typer.Option(
            Path("data/reports/catalyst_model_lab/historical_dev"),
            help="Output directory for historical Arm A vs Arm C comparison artifacts.",
        ),
    ) -> None:
        """Run development-only Arm A vs Arm C walk-forward comparison and moving-block bootstrap."""
        from market_predictor.catalyst_model_lab.historical_cohort import build_reconciled_historical_cohort
        from market_predictor.catalyst_model_lab.historical_comparison import run_historical_vix_comparison

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        try:
            bundle = build_reconciled_historical_cohort(mp_root=mp_root, tf_root=tf_root, output_dir=output_dir)
            comp = run_historical_vix_comparison(
                mp_root=mp_root,
                tf_root=tf_root,
                output_dir=output_dir,
                cohort_bundle=bundle,
            )
        except (OSError, ValueError, RuntimeError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        summary = {
            "output_dir": str(output_dir),
            "cohort_report_sha256": comp["cohort_report_sha256"],
            "common_cohort_episodes": comp["common_cohort_episodes"],
            "common_cohort_active_sessions": comp["common_cohort_active_sessions"],
            "oof_predictions_jsonl_sha256": comp["oof_predictions_jsonl_sha256"],
            "comparison_report_sha256": comp["report_sha256"],
        }
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))

    @app.command("build-catalyst-lab-sp500-manifest")
    def build_catalyst_lab_sp500_manifest(
        entry_session_date: str = typer.Option(..., help="Target XNYS entry session date (YYYY-MM-DD)."),
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        constituent_changes: Path | None = typer.Option(None, help="Published D2 session decision JSON or decision directory."),
        output: Path | None = typer.Option(None, help="Optional JSON output path."),
    ) -> None:
        """Build a dated point-in-time S&P 500 + permanent SEC CIK manifest frozen before close."""
        from market_predictor.catalyst_model_lab.prospective_manifest import build_sp500_prospective_manifest

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        try:
            entry_d = date.fromisoformat(entry_session_date.strip())
            manifest = build_sp500_prospective_manifest(
                entry_session_date=entry_d,
                mp_root=mp_root,
                tf_root=tf_root,
                constituent_changes_path=constituent_changes,
                output_path=output,
            )
        except (OSError, ValueError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        summary = {
            "entry_session_date": manifest.entry_session_date,
            "manifest_status": manifest.manifest_status,
            "eligible_for_live_capture": manifest.eligible_for_live_capture,
            "constituent_issuer_count": manifest.constituent_issuer_count,
            "total_active_share_lines": manifest.total_active_share_lines,
            "constituents_sha256": manifest.constituents_sha256,
            "manifest_sha256": manifest.manifest_sha256,
            "status_reason": manifest.status_reason,
        }
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))
        if not manifest.eligible_for_live_capture:
            raise typer.Exit(code=2)

    @app.command("replay-catalyst-lab-prospective")
    def replay_catalyst_lab_prospective(
        input_path: Path = typer.Option(..., "--input", help="Path to offline prospective capture bundle JSON."),
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        entry_session_date: str | None = typer.Option(None, help="Optional terminal XNYS entry session date assertion (YYYY-MM-DD)."),
        expected_sessions: int = typer.Option(
            20, help="Required contiguous XNYS decision session count (defaults to 20; pass 1 for N=1 check)."
        ),
        constituent_changes: Path | None = typer.Option(None, help="Optional D2 decision directory or single-session decision JSON."),
        output_dir: Path | None = typer.Option(None, help="Optional directory to write prospective coverage report."),
    ) -> None:
        """Run broker-disabled offline prospective capture replay & outcome-blind D2 coverage check."""
        from market_predictor.catalyst_model_lab.prospective_collector import evaluate_prospective_capture_check

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        try:
            bundle = json.loads(input_path.read_text(encoding="utf-8"))
            report = evaluate_prospective_capture_check(
                bundle=bundle,
                mp_root=mp_root,
                tf_root=tf_root,
                constituent_changes_path=constituent_changes,
                expected_session_count=expected_sessions if expected_sessions > 0 else None,
                output_dir=output_dir,
            )
            if entry_session_date is not None:
                entry_d = date.fromisoformat(entry_session_date.strip())
                last_ds = report["decision_session_summary"]["last_decision_session"]
                if last_ds != entry_d.isoformat():
                    raise ValueError(
                        f"--entry-session-date {entry_d.isoformat()} disagrees with bundle terminal decision session {last_ds}"
                    )
        except (OSError, ValueError, PermissionError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        summary = {
            "manifest_sha256": report["manifest_sha256"],
            "outcomes_read": report["outcomes_read"],
            "broker_enabled": report["broker_enabled"],
            "total_decision_sessions": report["decision_session_summary"]["total_decision_sessions"],
            "total_scheduled_events": report["event_denominator_and_quote_coverage"]["total_scheduled_and_captured_events"],
            "usable_straddle_events": report["event_denominator_and_quote_coverage"]["events_with_usable_straddle_quotes"],
            "confirmed_usable_straddle_events": report["event_denominator_and_quote_coverage"][
                "confirmed_events_with_usable_straddle_quotes"
            ],
            "sessions_ge_5_arm_b_options": report["decision_session_summary"]["sessions_ge_5_eligible_arm_b_options"],
            "feature_rows_jsonl_sha256": report["feature_rows_jsonl_sha256"],
            "report_sha256": report["report_sha256"],
        }
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))

    @app.command("build-catalyst-lab-sp500-deltas")
    def build_catalyst_lab_sp500_deltas(
        entry_session_date: list[str] = typer.Option(..., "--entry-session-date", help="Target XNYS entry session date(s) (YYYY-MM-DD)."),
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        observed_root: Path | None = typer.Option(None, help="Optional override directory for sp500_observed snapshots."),
        timely_proof: Path | None = typer.Option(None, help="Optional proof index matching retained source digests and observation times."),
        delta_output_dir: Path = typer.Option(
            Path("data/research/research_lane/live_cohort_authorities/catalyst_sp500_deltas"),
            help="Output directory for dated authoritative decisions and immutable audit generations.",
        ),
        verified_roster_dir: Path | None = typer.Option(
            None, help="Optional historical export directory for manifests from eligible generations."
        ),
    ) -> None:
        """Publish D2 S&P 500 session decisions and report their audit artifacts."""
        from market_predictor.catalyst_model_lab.d2_roster_adapter import build_proposed_sp500_session_delta

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        results_summary: list[dict[str, Any]] = []
        any_blocked = False
        try:
            for ds_raw in entry_session_date:
                res = build_proposed_sp500_session_delta(
                    entry_session_date=date.fromisoformat(ds_raw.strip()),
                    mp_root=mp_root,
                    tf_root=tf_root,
                    observed_root=observed_root,
                    timely_proof_path=timely_proof,
                    delta_output_dir=delta_output_dir,
                    verified_roster_output_dir=verified_roster_dir,
                )
                if not res.manifest.eligible_for_live_capture:
                    any_blocked = True
                results_summary.append(
                    {
                        "entry_session_date": res.entry_session_date,
                        "freeze_cutoff_utc": res.freeze_cutoff_utc,
                        "decision_path": str(res.decision_path),
                        "delta_path": str(res.delta_path),
                        "delta_sha256": res.delta_sha256,
                        "verified_at_utc": res.delta_document["verified_at_utc"],
                        "manifest_status": res.manifest.manifest_status,
                        "eligible_for_live_capture": res.manifest.eligible_for_live_capture,
                        "constituent_issuer_count": res.manifest.constituent_issuer_count,
                        "total_active_share_lines": res.manifest.total_active_share_lines,
                        "status_reason": res.manifest.status_reason,
                        "verified_roster_path": str(res.verified_roster_path) if res.verified_roster_path else None,
                    }
                )
        except (OSError, ValueError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        typer.echo(json.dumps({"sessions": results_summary}, indent=2, sort_keys=True))
        if any_blocked:
            raise typer.Exit(code=2)

    @app.command("dry-run-catalyst-lab-collector")
    def dry_run_catalyst_lab_collector(
        input_path: Path = typer.Option(..., "--input", help="Path to offline collector dry-run fixture JSON."),
        root: Path | None = typer.Option(
            None, help="Market Predictor repository root (defaults to MARKET_PREDICTOR_ROOT or checkout root)."
        ),
        trading_flow_root: Path | None = typer.Option(
            None, help="Explicit path to TradingFlow repository root (defaults to ../trading_flow)."
        ),
        constituent_changes: Path | None = typer.Option(None, help="Optional D2 decision directory or single-session decision JSON."),
        expected_sessions: int = typer.Option(1, help="Expected contiguous XNYS sessions in dry-run fixture."),
        output_dir: Path = typer.Option(
            Path("data/reports/catalyst_model_lab/collector_dry_run"),
            help="Dedicated output directory for collector dry-run report.",
        ),
        lease_path: Path = typer.Option(
            Path("data/runtime/catalyst_lab_collector/collector.lease.lock"),
            help="Dedicated single-writer collector lease path (disjoint from heavy_job_lease).",
        ),
    ) -> None:
        """Execute broker-disabled closing-window collector dry-run with isolated single-writer lease."""
        from market_predictor.catalyst_model_lab.prospective_live_collector import (
            CollectorLeaseBusyError,
            run_closing_window_collector_dry_run,
        )
        from market_predictor.catalyst_model_lab.prospective_manifest import build_sp500_prospective_manifests_for_sessions

        mp_root = _resolve_mp_root(root)
        tf_root = _resolve_tf_root(mp_root, trading_flow_root)
        try:
            fixture = json.loads(input_path.read_text(encoding="utf-8"))
            sess_dates = [date.fromisoformat(str(s)) for s in fixture.get("decision_sessions", [])]
            manifests = build_sp500_prospective_manifests_for_sessions(
                session_dates=sess_dates,
                mp_root=mp_root,
                tf_root=tf_root,
                constituent_changes_path=constituent_changes,
            )
            rep = run_closing_window_collector_dry_run(
                dry_run_fixture=fixture,
                manifests_by_session=manifests,
                output_dir=output_dir,
                lease_path=lease_path,
                expected_session_count=expected_sessions,
            )
        except CollectorLeaseBusyError as busy:
            typer.echo(str(busy), err=True)
            raise typer.Exit(code=75) from busy
        except (OSError, ValueError, RuntimeError, PermissionError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from error

        typer.echo(json.dumps(rep, indent=2, sort_keys=True))
