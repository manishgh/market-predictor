"""Paired offline, calendar-grouped catalyst rankings."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import resolve_overnight_window
from market_predictor.catalyst_model_lab.four_way_inputs import TARGET, TOP_SLOTS
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.historical_comparison import (
    ARM_A_FEATURES,
    ARM_C_FEATURES,
    DEFAULT_EMBARGO_SESSIONS,
    DEFAULT_MIN_TRAIN_SESSIONS,
    DEFAULT_N_SPLITS,
    LEARNER_FAMILIES,
    assert_unexposed_sessions,
    build_date_grouped_walk_forward_folds,
    historical_learner_parameters,
)
from market_predictor.catalyst_model_lab.universe_coverage import universe_coverage
from market_predictor.swing.training.return_estimators import fit_return_regressor, predict_return
from market_predictor.swing.training.return_validation import date_balanced_weights

OPTIONS_FEATURES: Final = ("implied_move", "gap_in_implied_moves")
FEATURES: Final = {
    "A": ARM_A_FEATURES,
    "B": (*ARM_A_FEATURES, *OPTIONS_FEATURES),
    "C": ARM_C_FEATURES,
    "D": (*ARM_C_FEATURES, *OPTIONS_FEATURES),
}
COHORTS: Final = {
    "options_covered": (("A", "B"), (("A", "B"),)),
    "vix_covered": (("A", "C"), (("A", "C"),)),
    "common_intersection": (("A", "B", "C", "D"), (("A", "B"), ("A", "C"), ("A", "D"), ("C", "D"))),
}


def _rank_fold(test: pd.DataFrame, scores: Sequence[float]) -> list[dict[str, Any]]:
    # Ordering consults the score and decision-time identifiers only.
    ordered = test[["entry_session_date", "issuer_id", "ticker", "episode_id"]].assign(score=scores)
    ordered = ordered.sort_values(
        ["entry_session_date", "score", "issuer_id", "ticker", "episode_id"],
        ascending=[True, False, True, True, True],
    )
    ranks = ordered.groupby("entry_session_date", sort=False).cumcount().add(1)
    rows = []
    for index, row in ordered.iterrows():
        rank = int(ranks[index])
        rows.append({
            **row.to_dict(),
            "rank": rank,
            "selected": rank <= TOP_SLOTS and row["score"] > 0,
        })
    return rows


def _fit_scores(family: str, arm: str, train: pd.DataFrame, score: pd.DataFrame) -> list[float]:
    columns = list(FEATURES[arm])
    model = fit_return_regressor(
        family,
        train[columns],
        train[TARGET].to_numpy(dtype=float),
        date_balanced_weights(train["entry_session_date"]),
        historical_learner_parameters(family),
    )
    return [float(value) for value in predict_return(model, score[columns])]


def _paired_rank_ic(rows: list[dict[str, Any]], base: str, challenger: str) -> dict[str, Any]:
    # Compare identical labeled issuer episodes and sessions across both arms.
    by_arm = {
        arm: pd.DataFrame.from_records(
            (row for row in rows if row["arm"] == arm and row[TARGET] is not None),
            columns=["entry_session_date", "episode_id", TARGET, "score"],
        ).set_index(["entry_session_date", "episode_id"])
        for arm in (base, challenger)
    }
    joined = by_arm[base].join(by_arm[challenger][["score"]], how="inner", rsuffix="_challenger")
    correlations: list[tuple[float, float]] = []
    for _, group in joined.groupby(level="entry_session_date"):
        columns = [TARGET, "score", "score_challenger"]
        if len(group) < 2 or group[columns].nunique().min() < 2:
            continue
        ranks = group[columns].rank()
        correlations.append((float(ranks[TARGET].corr(ranks["score"])), float(ranks[TARGET].corr(ranks["score_challenger"]))))
    count = len(correlations)
    return {
        "common_matured_issuer_episode_rows": len(joined),
        "sessions_with_defined_rank_ic_in_both_arms": count,
        "base_mean_session_rank_ic": sum(left for left, _ in correlations) / count if count else None,
        "challenger_mean_session_rank_ic": sum(right for _, right in correlations) / count if count else None,
        "paired_mean_session_rank_ic_delta": sum(right - left for left, right in correlations) / count if count else None,
    }


def _cohort_walk_forward(
    cohort: str,
    panel: pd.DataFrame,
    sessions: list[date],
    *,
    n_splits: int,
    min_train_sessions: int,
    slot_capital: float,
    complete_sessions: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    arms, pairs = COHORTS[cohort]
    summary: dict[str, Any] = {
        "arms": list(arms),
        "covered_candidate_rows": len(panel),
        "sessions_with_covered_candidates": panel["entry_session_date"].nunique(),
        "folds": [],
        "scored_sessions": [],
        "learners": {},
    }
    panel = panel.drop_duplicates(["entry_session_date", "issuer_id"])
    summary["unique_issuer_session_candidates"] = len(panel)
    if panel.empty:
        summary["status"] = "NO_COMMON_COVERAGE"
        return summary, []
    if len(sessions) < min_train_sessions + DEFAULT_EMBARGO_SESSIONS + n_splits:
        summary["status"] = "INSUFFICIENT_CALENDAR_SESSIONS"
        return summary, []

    folds = build_date_grouped_walk_forward_folds(
        sessions, n_splits=n_splits, min_train_sessions=min_train_sessions,
    )
    ranked: list[dict[str, Any]] = []
    scored_sessions: list[tuple[int, str]] = []
    for fold in folds:
        score = panel.loc[panel["entry_session_date"].isin(fold.test_sessions)]
        cutoff = pd.Timestamp(resolve_overnight_window(date.fromisoformat(fold.test_sessions[0])).decision_cutoff_utc)
        prior_labels = panel.loc[panel["entry_session_date"].isin(fold.train_sessions) & panel[TARGET].notna()]
        train = prior_labels.loc[prior_labels["label_available_at"].lt(cutoff)]
        audit = {
            **fold.to_dict(),
            "fit_cutoff": cutoff.isoformat(),
            "candidate_rows": len(score),
            "training_rows": len(train),
            "training_sessions_with_labels": train["entry_session_date"].nunique(),
            "rows_purged_for_maturity": len(prior_labels) - len(train),
            "latest_training_label_available_at": (
                train["label_available_at"].max().isoformat() if not train.empty else None
            ),
        }
        summary["folds"].append(audit)
        if audit["training_sessions_with_labels"] < 2 or train[TARGET].nunique() < 2:
            audit["status"] = "INSUFFICIENT_MATURED_TRAINING_LABELS"
            continue
        scored_sessions.extend((fold.fold, session) for session in fold.test_sessions if session in complete_sessions)
        audit["incomplete_feature_sessions"] = sum(session not in complete_sessions for session in fold.test_sessions)
        audit["status"] = "SCORED" if not score.empty else "NO_RANKED_CANDIDATES"
        if score.empty:
            continue
        for family in LEARNER_FAMILIES:
            for arm in arms:
                scores = _fit_scores(family, arm, train, score)
                ranked.extend(
                    {"cohort": cohort, "learner_family": family, "arm": arm, "fold": fold.fold, **row}
                    for row in _rank_fold(score, scores)
                )

    summary["scored_sessions"] = scored_sessions
    summary["status"] = "RANKED" if ranked else "NO_ESTIMABLE_RANKINGS"
    if not scored_sessions:
        return summary, ranked

    # Join realized outcomes only after every arm's top five is fixed.
    outcome_keys = ["fill_state", "net_return", "slot_return", "entry_at", "exit_at", TARGET, *OPTIONS_FEATURES, FEATURES["C"][-1]]
    outcome_table = panel.set_index("episode_id")[outcome_keys]
    outcomes = {
        episode: {
            key: (value.isoformat() if key in ("entry_at", "exit_at") else value) if pd.notna(value) else None
            for key, value in outcome.items()
        }
        for episode, outcome in outcome_table.to_dict(orient="index").items()
    }
    for row in ranked:
        row.update(outcomes[row["episode_id"]])
    # TARGET on a filled archive row is the after-cost security return minus matched-interval SPY.
    # Historical daily-bar labels have unknown fill state and cannot enter this statistic.
    for family in LEARNER_FAMILIES:
        selected_by_arm = {}
        for arm in arms:
            picks = [r for r in ranked if r["learner_family"] == family and r["arm"] == arm and r["selected"]]
            matched = [r[TARGET] for r in picks if r["fill_state"] == "filled" and r[TARGET] is not None]
            selected_by_arm[arm] = {
                "selected_pick_count": len(picks),
                "matched_filled_pick_count": len(matched),
                "picks_beating_spy": sum(value > 0 for value in matched),
                "mean_after_cost_security_return_minus_spy": sum(matched) / len(matched) if matched else None,
            }
        summary.setdefault("selected_pick_outcomes", {})[family] = selected_by_arm
    from market_predictor.catalyst_model_lab.four_way_swaps import build_swap_report

    for family in LEARNER_FAMILIES:
        family_rows = [row for row in ranked if row["learner_family"] == family]
        comparisons = {}
        for reference, challenger in pairs:
            pair_rows = [row for row in family_rows if row["arm"] in (reference, challenger)]
            comparisons[f"{challenger}_minus_{reference}"] = {
                "rank_ic": _paired_rank_ic(pair_rows, reference, challenger),
                "swaps": build_swap_report(
                    pair_rows,
                    base_arm=reference,
                    comparison_arm=challenger,
                    scored_sessions=scored_sessions,
                    slot_capital=slot_capital,
                ),
            }
        summary["learners"][family] = comparisons
    return summary, ranked


def run_four_way_comparison(
    panel: pd.DataFrame,
    sessions: Sequence[date],
    *,
    metadata: dict[str, Any],
    output_dir: Path,
    universe: pd.DataFrame | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    min_train_sessions: int = DEFAULT_MIN_TRAIN_SESSIONS,
) -> dict[str, Any]:
    """Evaluate validated offline inputs with the same folds and policy in each arm."""
    if n_splits < 2 or min_train_sessions < 2:
        raise ValueError("Four-way comparison requires at least two splits and two training calendar sessions")
    if output_dir.exists():
        raise ValueError("Four-way comparison requires a new output directory")
    assert_unexposed_sessions([day.isoformat() for day in sessions])
    panel = panel.sort_values(["entry_session_date", "issuer_id", "ticker", "episode_id"]).reset_index(drop=True)
    if metadata.get("mode") == "archived_replay" and universe is None:
        raise ValueError("Archived options testing requires an independent eligible universe")
    census, complete, coverage = universe_coverage(panel if universe is None else universe, panel, sessions)
    census_bytes = b"".join(canonical_json_bytes(row) + b"\n" for row in census.to_dict("records"))
    report: dict[str, Any] = {
        "schema_version": "catalyst_model_lab.offline_four_way.v1",
        "input": metadata,
        "universe_coverage": coverage,
        "universe_candidates_jsonl_sha256": bytes_sha256(census_bytes),
        "baseline": "frozen seven-feature historical development baseline",
        "arm_features": {arm: list(columns) for arm, columns in FEATURES.items()},
        "learner_parameters": {family: historical_learner_parameters(family) for family in LEARNER_FAMILIES},
        "training_target": TARGET,
        "slot_capital": metadata.get("slot_capital", 10_000),
        "training_weighting": "equal total weight per labeled training session",
        "imputation": "training-fold median and missingness indicator",
        "split_count": n_splits,
        "minimum_train_calendar_sessions": min_train_sessions,
        "embargo_calendar_sessions": DEFAULT_EMBARGO_SESSIONS,
        "max_picks_per_session": TOP_SLOTS,
        "selection_score_strictly_greater_than": 0.0,
        "issuer_representative": "lexicographic ticker and episode within the covered issuer and session",
        "decision_window": {
            "calendar_sessions": len(sessions),
            "first_session": sessions[0].isoformat(),
            "last_session": sessions[-1].isoformat(),
            "eligible_candidate_rows": coverage["eligible_episodes"],
        },
        "cohorts": {},
    }
    ranked = []
    for cohort, complete_sessions in complete.items():
        summary, rows = _cohort_walk_forward(
            cohort,
            panel.loc[panel["entry_session_date"].isin(complete_sessions)],
            list(sessions),
            n_splits=n_splits,
            min_train_sessions=min_train_sessions,
            slot_capital=report["slot_capital"],
            complete_sessions=complete_sessions,
        )
        report["cohorts"][cohort] = summary
        ranked.extend(rows)
    report["options_result_status"] = report["cohorts"]["options_covered"]["status"]
    report["status"] = "OFFLINE_RANKINGS" if report["options_result_status"] == "RANKED" else "COVERAGE_ONLY"
    oof = b"".join(canonical_json_bytes(row) + b"\n" for row in ranked)
    swap_rows = []
    for cohort, summary in report["cohorts"].items():
        for family, comparisons in summary["learners"].items():
            for contrast, comparison in comparisons.items():
                for session in comparison["swaps"]["sessions"]:
                    for pair in session["swaps"]:
                        swap_rows.append({
                            "cohort": cohort,
                            "learner_family": family,
                            "contrast": contrast,
                            "fold": session["fold"],
                            "entry_session_date": session["entry_session_date"],
                            **pair,
                        })
    swaps = b"".join(canonical_json_bytes(row) + b"\n" for row in swap_rows)
    report["oof_ranked_candidate_rows"] = len(ranked)
    report["oof_rankings_jsonl_sha256"] = bytes_sha256(oof)
    report["membership_swap_rows"] = len(swap_rows)
    report["membership_swap_jsonl_sha256"] = bytes_sha256(swaps)
    report["report_sha256"] = json_sha256(report)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".four-way-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "comparison"
        staged.mkdir()
        (staged / "universe_candidates.jsonl").write_bytes(census_bytes)
        (staged / "four_way_oof_rankings.jsonl").write_bytes(oof)
        (staged / "four_way_membership_swaps.jsonl").write_bytes(swaps)
        (staged / "four_way_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
        if output_dir.exists():
            raise ValueError("Four-way comparison requires a new output directory")
        staged.rename(output_dir)
    return report
