"""Deterministic offline CLI entry point for Catalyst Model Lab Milestone 1."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from market_predictor.catalyst_model_lab.archive_audit import resolve_default_mp_root, resolve_default_tf_root
from market_predictor.catalyst_model_lab.fixtures import build_codex_acceptance_cases
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.schemas import (
    CorporateAction,
    EarningsEvent,
    FeatureConfig,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row, build_feature_rows


def _cmd_audit(args: argparse.Namespace) -> int:
    from market_predictor.catalyst_model_lab.archive_audit import run_offline_archive_audit

    out_dir = Path(args.output_dir)
    quote_roots = [Path(p) for p in args.option_quote_root] if args.option_quote_root else None
    report = run_offline_archive_audit(
        mp_root=Path(args.market_predictor_root),
        tf_root=Path(args.trading_flow_root),
        option_quote_roots=quote_roots,
        output_dir=out_dir,
    )
    summary = {
        "output_dir": str(out_dir),
        "config_sha256": report["config_sha256"],
        "quote_cohort_status": report["quote_cohort_assessment"]["quote_cohort_status"],
        "raw_option_quote_archives_found": report["quote_cohort_assessment"]["raw_two_sided_option_quote_archives_found"],
        "combined_intersections": report["combined"]["intersections"],
        "cohorts": {k: v["intersections"] for k, v in report["cohorts"].items()},
        "report_sha256": json_sha256(report),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_verify_fixtures(args: argparse.Namespace) -> int:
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
        results.append(
            {
                "case_name": case.name,
                "description": case.description,
                "row": row.to_dict(),
            }
        )

    payload = {
        "fixture_count": len(results),
        "results": results,
    }
    raw_bytes = canonical_json_bytes(payload)
    digest = bytes_sha256(raw_bytes)
    payload_with_hash = {
        "output_sha256": digest,
        **payload,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(json.dumps(payload_with_hash, indent=2, sort_keys=True).encode("utf-8") + b"\n")

    print(json.dumps({"fixture_count": len(results), "output_sha256": digest}, indent=2, sort_keys=True))
    return 0


def _cmd_build_features(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    raw_bytes = in_path.read_bytes()
    input_sha = bytes_sha256(raw_bytes)
    bundle = json.loads(raw_bytes.decode("utf-8"))

    cfg = FeatureConfig(**bundle["config"]) if "config" in bundle else FeatureConfig()
    events = [EarningsEvent.from_dict(e) for e in bundle.get("events", [])]
    bars: dict[tuple[str, date], UnderlyingBar] = {}
    for b_raw in bundle.get("bars", []):
        bar = UnderlyingBar.from_dict(b_raw)
        bars[(bar.ticker.upper(), bar.session_date)] = bar

    quotes_by_event: dict[str, list[OptionQuoteSnapshot]] = {}
    for ev_id, q_list in bundle.get("option_quotes_by_event", {}).items():
        quotes_by_event[str(ev_id)] = [OptionQuoteSnapshot.from_dict(q) for q in q_list]

    spots_by_event: dict[str, list[UnderlyingSpotObservation]] = {}
    for ev_id, s_list in bundle.get("spot_observations_by_event", {}).items():
        spots_by_event[str(ev_id)] = [UnderlyingSpotObservation.from_dict(s) for s in s_list]

    corp_actions = [CorporateAction.from_dict(ca) for ca in bundle.get("corporate_actions", [])]

    vix_by_date: dict[date, VixObservation] = {}
    for v_raw in bundle.get("vix_observations", []):
        v = VixObservation.from_dict(v_raw)
        vix_by_date[v.session_date] = v

    rows = build_feature_rows(
        events,
        bars_by_ticker_date=bars,
        option_quotes_by_event=quotes_by_event,
        spot_observations_by_event=spots_by_event,
        corporate_actions=corp_actions,
        vix_by_date=vix_by_date,
        config=cfg,
    )

    lines = [canonical_json_bytes(r.to_dict()) for r in rows]
    out_bytes = b"\n".join(lines) + (b"\n" if lines else b"")
    out_sha = bytes_sha256(out_bytes)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(out_bytes)

    summary = {
        "input_path": str(in_path),
        "input_sha256": input_sha,
        "row_count": len(rows),
        "output_sha256": out_sha,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_reconcile_historical(args: argparse.Namespace) -> int:
    from market_predictor.catalyst_model_lab.historical_cohort import build_reconciled_historical_cohort

    out_dir = Path(args.output_dir)
    bundle = build_reconciled_historical_cohort(
        mp_root=Path(args.market_predictor_root),
        tf_root=Path(args.trading_flow_root),
        output_dir=out_dir,
    )
    rep = bundle["report"]
    summary = {
        "output_dir": str(out_dir),
        "reproduced_candidate_episodes": rep["upstream_funnel_to_3545"]["reproduced_candidate_episodes"],
        "reproduced_candidate_entry_sessions": rep["upstream_funnel_to_3545"]["reproduced_candidate_entry_sessions"],
        "clean_surviving_episodes": rep["clean_survivor_summary"]["surviving_episodes"],
        "clean_surviving_entry_sessions": rep["clean_survivor_summary"]["surviving_entry_sessions"],
        "episodes_jsonl_sha256": rep["episodes_jsonl_sha256"],
        "report_sha256": rep["report_sha256"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_compare_historical_vix(args: argparse.Namespace) -> int:
    from market_predictor.catalyst_model_lab.historical_cohort import build_reconciled_historical_cohort
    from market_predictor.catalyst_model_lab.historical_comparison import run_historical_vix_comparison

    out_dir = Path(args.output_dir)
    bundle = build_reconciled_historical_cohort(
        mp_root=Path(args.market_predictor_root),
        tf_root=Path(args.trading_flow_root),
        output_dir=out_dir,
    )
    comp = run_historical_vix_comparison(
        mp_root=Path(args.market_predictor_root),
        tf_root=Path(args.trading_flow_root),
        output_dir=out_dir,
        cohort_bundle=bundle,
    )
    summary = {
        "output_dir": str(out_dir),
        "cohort_report_sha256": comp["cohort_report_sha256"],
        "common_cohort_episodes": comp["common_cohort_episodes"],
        "common_cohort_active_sessions": comp["common_cohort_active_sessions"],
        "oof_predictions_jsonl_sha256": comp["oof_predictions_jsonl_sha256"],
        "comparison_report_sha256": comp["report_sha256"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_build_sp500_manifest(args: argparse.Namespace) -> int:
    from market_predictor.catalyst_model_lab.prospective_manifest import build_sp500_prospective_manifest

    entry_d = date.fromisoformat(str(args.entry_session_date))
    delta_p = Path(args.constituent_changes) if args.constituent_changes else None
    out_p = Path(args.output) if args.output else None
    manifest = build_sp500_prospective_manifest(
        entry_session_date=entry_d,
        mp_root=Path(args.market_predictor_root),
        tf_root=Path(args.trading_flow_root),
        constituent_changes_path=delta_p,
        output_path=out_p,
    )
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
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if manifest.eligible_for_live_capture else 2


def _cmd_replay_prospective(args: argparse.Namespace) -> int:
    from market_predictor.catalyst_model_lab.prospective_collector import evaluate_prospective_capture_check

    bundle = json.loads(Path(args.input).read_text(encoding="utf-8"))
    delta_p = Path(args.constituent_changes) if args.constituent_changes else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    expected_n = int(args.expected_sessions) if args.expected_sessions is not None else 20

    report = evaluate_prospective_capture_check(
        bundle=bundle,
        mp_root=Path(args.market_predictor_root),
        tf_root=Path(args.trading_flow_root),
        constituent_changes_path=delta_p,
        expected_session_count=expected_n if expected_n > 0 else None,
        output_dir=out_dir,
    )
    if args.entry_session_date is not None:
        entry_d = date.fromisoformat(str(args.entry_session_date))
        last_ds = report["decision_session_summary"]["last_decision_session"]
        if last_ds != entry_d.isoformat():
            raise ValueError(f"--entry-session-date {entry_d.isoformat()} disagrees with bundle terminal decision session {last_ds}")

    summary = {
        "manifest_sha256": report["manifest_sha256"],
        "outcomes_read": report["outcomes_read"],
        "broker_enabled": report["broker_enabled"],
        "total_decision_sessions": report["decision_session_summary"]["total_decision_sessions"],
        "total_scheduled_events": report["event_denominator_and_quote_coverage"]["total_scheduled_and_captured_events"],
        "usable_straddle_events": report["event_denominator_and_quote_coverage"]["events_with_usable_straddle_quotes"],
        "confirmed_usable_straddle_events": report["event_denominator_and_quote_coverage"]["confirmed_events_with_usable_straddle_quotes"],
        "sessions_ge_5_arm_b_options": report["decision_session_summary"]["sessions_ge_5_eligible_arm_b_options"],
        "feature_rows_jsonl_sha256": report["feature_rows_jsonl_sha256"],
        "report_sha256": report["report_sha256"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    default_mp = resolve_default_mp_root()
    default_tf = resolve_default_tf_root(default_mp)
    parser = argparse.ArgumentParser(
        prog="catalyst-lab",
        description="Deterministic offline Milestone 1 coverage audit and as-of feature builder.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run strictly read-only offline local archive coverage audit.")
    p_audit.add_argument(
        "--market-predictor-root",
        default=str(default_mp),
        help="Read-only path to Market Predictor repository.",
    )
    p_audit.add_argument(
        "--trading-flow-root",
        default=str(default_tf),
        help="Read-only path to TradingFlow repository.",
    )
    p_audit.add_argument(
        "--output-dir",
        default=str(Path("outputs") / "milestone1"),
        help="Output directory for Milestone 1 coverage audit artifacts.",
    )
    p_audit.add_argument(
        "--option-quote-root",
        action="append",
        default=None,
        help="Optional explicit root(s) to survey for option quote archives.",
    )
    p_audit.set_defaults(func=_cmd_audit)

    p_fx = sub.add_parser("verify-fixtures", help="Run Codex synthetic acceptance fixtures deterministically.")
    p_fx.add_argument("--output", default=None, help="Optional JSON output path.")
    p_fx.set_defaults(func=_cmd_verify_fixtures)

    p_bf = sub.add_parser("build-features", help="Build deterministic feature JSONL from an offline JSON bundle.")
    p_bf.add_argument("--input", required=True, help="Path to offline JSON input bundle.")
    p_bf.add_argument("--output", default=None, help="Optional JSONL output path.")
    p_bf.set_defaults(func=_cmd_build_features)

    p_rh = sub.add_parser(
        "reconcile-historical",
        help="Reproduce the 3,545 / 696-session historical 8-K Item 2.02 cohort and reconciled exclusion table (W2-W3).",
    )
    p_rh.add_argument("--market-predictor-root", default=str(default_mp))
    p_rh.add_argument("--trading-flow-root", default=str(default_tf))
    p_rh.add_argument("--output-dir", default=str(Path("outputs") / "historical_dev"))
    p_rh.set_defaults(func=_cmd_reconcile_historical)

    p_ch = sub.add_parser(
        "compare-historical-vix",
        help="Run development-only Arm A vs Arm C walk-forward comparison, block bootstrap, and sample-size plan (W2-W4).",
    )
    p_ch.add_argument("--market-predictor-root", default=str(default_mp))
    p_ch.add_argument("--trading-flow-root", default=str(default_tf))
    p_ch.add_argument("--output-dir", default=str(Path("outputs") / "historical_dev"))
    p_ch.set_defaults(func=_cmd_compare_historical_vix)

    p_mf = sub.add_parser(
        "build-sp500-manifest",
        help="Build dated point-in-time S&P 500 + permanent SEC CIK manifest frozen before closing window (W5a / D2).",
    )
    p_mf.add_argument("--entry-session-date", required=True, help="Target XNYS entry session date (YYYY-MM-DD).")
    p_mf.add_argument("--market-predictor-root", default=str(default_mp))
    p_mf.add_argument("--trading-flow-root", default=str(default_tf))
    p_mf.add_argument("--constituent-changes", default=None, help="Dated constituent delta JSON for dates > 2026-07-08.")
    p_mf.add_argument("--output", default=None, help="Optional JSON output path.")
    p_mf.set_defaults(func=_cmd_build_sp500_manifest)

    p_rp = sub.add_parser(
        "replay-prospective",
        help="Run broker-disabled offline prospective capture replay & outcome-blind D2 coverage check (W5b).",
    )
    p_rp.add_argument("--input", required=True, help="Path to offline prospective capture bundle JSON.")
    p_rp.add_argument(
        "--entry-session-date",
        default=None,
        help="Optional terminal XNYS entry session date assertion (YYYY-MM-DD).",
    )
    p_rp.add_argument(
        "--expected-sessions",
        type=int,
        default=20,
        help="Required contiguous XNYS decision session count (defaults to 20 for D2 check; pass 1 for N=1 check).",
    )
    p_rp.add_argument("--market-predictor-root", default=str(default_mp))
    p_rp.add_argument("--trading-flow-root", default=str(default_tf))
    p_rp.add_argument("--constituent-changes", default=None, help="Optional dated constituent delta JSON.")
    p_rp.add_argument("--output-dir", default=None, help="Optional directory to write prospective coverage report.")
    p_rp.set_defaults(func=_cmd_replay_prospective)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
