"""Verify retained four-way results and summarize matched stock comparisons offline."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from market_predictor.catalyst_model_lab.four_way_inputs import TARGET
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.stock_forward import evaluate_forward_stock_manifest

_CONTRASTS = (
    ("options_covered", "A", "B"),
    ("common_intersection", "C", "D"),
)


def _ledger(directory: Path, filename: str, expected_digest: str) -> list[dict[str, Any]]:
    raw = (directory / filename).read_bytes()
    if bytes_sha256(raw) != expected_digest:
        raise ValueError(f"{filename} does not match the comparison report digest")
    return [json.loads(line) for line in raw.splitlines()]


def _pick_state(row: dict[str, Any], execution_comparable: bool) -> str:
    if not execution_comparable:
        return "daily_bar_diagnostic_only"
    state = row["fill_state"]
    if state == "filled":
        return "matched_filled" if row[TARGET] is not None else "filled_without_matched_spy"
    return str(state)


def _arm_result(rows: list[dict[str, Any]], execution_comparable: bool) -> dict[str, Any]:
    states = Counter(_pick_state(row, execution_comparable) for row in rows)
    excess = [row[TARGET] for row in rows if _pick_state(row, execution_comparable) == "matched_filled"]
    return {
        "selected_pick_count": len(rows),
        "pick_states": dict(sorted(states.items())),
        "matched_filled_pick_count": len(excess),
        "matched_picks_beating_spy": sum(value > 0 for value in excess),
        "mean_after_cost_pick_return_minus_matched_spy": mean(excess) if excess else None,
    }


def _comparison(
    rows: list[dict[str, Any]],
    swaps: list[dict[str, Any]],
    sessions: list[list[Any]],
    base: str,
    options: str,
    *,
    execution_comparable: bool,
) -> dict[str, Any]:
    picks: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["selected"]:
            picks[row["fold"], row["entry_session_date"], row["arm"]].append(row)
    by_arm: dict[str, list[dict[str, Any]]] = {base: [], options: []}
    paired_means: dict[str, tuple[float, float]] = {}
    session_states: Counter[str] = Counter()
    for fold, day in sessions:
        states_by_arm: dict[str, set[str]] = {}
        values_by_arm: dict[str, list[float]] = {}
        for arm in by_arm:
            rows_for_arm = picks[fold, day, arm]
            by_arm[arm].extend(rows_for_arm)
            states_by_arm[arm] = {_pick_state(row, execution_comparable) for row in rows_for_arm}
            values_by_arm[arm] = [
                row[TARGET] for row in rows_for_arm if _pick_state(row, execution_comparable) == "matched_filled"
            ]
        states = states_by_arm[base] | states_by_arm[options]
        if states - {"matched_filled", "no_fill"}:
            session_states["pending" if "pending" in states else "incomplete"] += 1
        elif all(values_by_arm.values()):
            paired_means[day] = (mean(values_by_arm[base]), mean(values_by_arm[options]))
            session_states["matched_in_both_arms"] += 1
        else:
            session_states["no_matched_fill_in_one_or_both_arms"] += 1

    resolved_swaps = [row for row in swaps if row["portfolio_contribution_diff"] is not None]
    return {
        "scored_session_count": len(sessions),
        "session_states": dict(sorted(session_states.items())),
        "without_options": _arm_result(by_arm[base], execution_comparable),
        "with_options": _arm_result(by_arm[options], execution_comparable),
        "paired_decision_session_comparison": {
            "decision_session_count": len(paired_means),
            "last_matched_decision_session": max(paired_means, default=None),
            "without_options_mean_after_cost_pick_excess": mean(pair[0] for pair in paired_means.values()) if paired_means else None,
            "with_options_mean_after_cost_pick_excess": mean(pair[1] for pair in paired_means.values()) if paired_means else None,
            "mean_options_minus_no_options": mean(right - left for left, right in paired_means.values()) if paired_means else None,
        },
        "swap_pair_count": len(swaps),
        "resolved_swap_pair_count": len(resolved_swaps),
        "unresolved_swap_pair_count": len(swaps) - len(resolved_swaps),
        "mean_resolved_swap_pair_contribution": (
            mean(row["portfolio_contribution_diff"] for row in resolved_swaps) if resolved_swaps else None
        ),
        "swap_pairs": swaps,
    }


def build_stock_monitor(comparison_dir: Path) -> dict[str, Any]:
    """Summarize a digest-verified four-way result without fitting or making predictions."""
    report = json.loads((comparison_dir / "four_way_report.json").read_bytes())
    report_digest = report.pop("report_sha256", None)
    if report.get("schema_version") != "catalyst_model_lab.offline_four_way.v1" or report_digest != json_sha256(report):
        raise ValueError("Four-way report has an unsupported schema or mismatched digest")
    census = _ledger(comparison_dir, "universe_candidates.jsonl", report["universe_candidates_jsonl_sha256"])
    ranks = _ledger(comparison_dir, "four_way_oof_rankings.jsonl", report["oof_rankings_jsonl_sha256"])
    swaps = _ledger(comparison_dir, "four_way_membership_swaps.jsonl", report["membership_swap_jsonl_sha256"])
    if (
        len(census) != report["decision_window"]["eligible_candidate_rows"]
        or len(ranks) != report["oof_ranked_candidate_rows"]
        or len(swaps) != report["membership_swap_rows"]
    ):
        raise ValueError("Comparison ledger counts do not match the report")
    mode = report["input"]["mode"]
    if mode not in {"reconciled_historical", "archived_replay", "synthetic_fixture"}:
        raise ValueError("Unknown four-way evidence mode")
    execution_comparable = mode != "reconciled_historical"
    comparisons = {}
    for cohort_name, base, options in _CONTRASTS:
        cohort = report["cohorts"][cohort_name]
        contrast = f"{options}_minus_{base}"
        comparisons[contrast] = {
            "cohort": cohort_name,
            "status": cohort["status"],
            "covered_candidate_rows": cohort["covered_candidate_rows"],
            "learners": {
                learner: _comparison(
                    [row for row in ranks if row["cohort"] == cohort_name and row["learner_family"] == learner],
                    [
                        row for row in swaps
                        if row["cohort"] == cohort_name and row["learner_family"] == learner and row["contrast"] == contrast
                    ],
                    cohort["scored_sessions"],
                    base,
                    options,
                    execution_comparable=execution_comparable,
                )
                for learner in cohort["learners"]
            },
        }
    return {
        "schema_version": "catalyst_model_lab.stock_monitor.v1",
        "source_report_sha256": report_digest,
        "offline_evidence_mode": mode,
        "universe_coverage": {key: value for key, value in report["universe_coverage"].items() if key != "sessions"},
        "decision_window": report["decision_window"],
        "decision_timing": "09:35 America/New_York after the overnight release; option inputs are pre-release",
        "prospective": {
            "status": "AWAITING_FROZEN_PAIRED_MODELS_AND_FORWARD_RANKINGS",
            "required_evidence": (
                "Timestamped 09:35 selections from frozen paired models on the full eligible point-in-time "
                "S&P 500 event cohort, followed by after-cost stock outcomes and SPY over the same execution intervals."
            ),
        },
        "return_basis": (
            "After-cost stock return minus SPY over each stock's execution interval. Paired session means "
            "average matched filled picks within each arm and require resolved picks and at least one matched fill "
            "in both arms. Empty slots and confirmed no-fills have no matched stock interval. "
            "These statistics are independent of the fixed-capital stock-only swap attribution."
        ),
        "options_comparisons": comparisons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", required=True, type=Path)
    parser.add_argument("--forward-manifest", type=Path)
    parser.add_argument("--forward-manifest-sha256")
    args = parser.parse_args(argv)
    if bool(args.forward_manifest) != bool(args.forward_manifest_sha256):
        parser.error("--forward-manifest and --forward-manifest-sha256 are required together")
    try:
        report = build_stock_monitor(args.comparison_dir)
        if args.forward_manifest:
            report["prospective"] = evaluate_forward_stock_manifest(args.forward_manifest, args.forward_manifest_sha256)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
