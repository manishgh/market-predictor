from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import pandas as pd
import pytest

from market_predictor.catalyst_model_lab import four_way
from market_predictor.catalyst_model_lab.hashing import bytes_sha256


def _panel() -> tuple[pd.DataFrame, tuple[date, ...]]:
    calendar = xcals.get_calendar("XNYS")
    sessions = tuple(day.date() for day in calendar.sessions_in_range("2020-01-02", "2020-02-20")[:16])
    rows = []
    for position, day in enumerate(sessions):
        if position == 15:
            continue
        decision = pd.Timestamp(f"{day} 09:35", tz="America/New_York").tz_convert("UTC")
        for issuer in range(7):
            ticker = f"C{issuer}"
            options_covered = not (position == 13 and issuer == 1)
            vix_covered = not (position == 13 and issuer == 2)
            rows.append({
                **{name: float(issuer) for name in four_way.FEATURES["A"]},
                "episode_id": f"{day}-{ticker}",
                "entry_session_date": day.isoformat(),
                "issuer_id": str(issuer),
                "ticker": ticker,
                "decision_at": decision,
                "label_available_at": (
                    pd.Timestamp(f"{sessions[13]} 09:35", tz="America/New_York").tz_convert("UTC")
                    if position == 2 else decision + pd.Timedelta(days=1)
                ),
                "implied_move": 0.02 + issuer / 100 if options_covered else None,
                "gap_in_implied_moves": float(issuer) if options_covered else None,
                "signed_gap_x_vix_term_ratio": float(issuer) if vix_covered else None,
                "options_covered": options_covered,
                "vix_covered": vix_covered,
                "training_target": issuer / 100.0,
                "fill_state": "filled",
                "net_return": issuer / 100.0,
                "slot_return": issuer / 100.0,
                "entry_at": decision + pd.Timedelta(seconds=1),
                "exit_at": decision + pd.Timedelta(days=14),
            })
    rows.append({**rows[-1], "episode_id": "different-share-class", "ticker": "Z"})
    return pd.DataFrame(rows), sessions


def _fit_test_scores(_family: str, arm: str, _train: pd.DataFrame, score: pd.DataFrame) -> list[float]:
    # Force opposite rankings only when the options features are present.
    values = 7 - score["signed_gap"] if arm in ("B", "D") else score["signed_gap"] + 1
    return [float(value) for value in values]


def _run(panel: pd.DataFrame, sessions: tuple[date, ...], path: Path) -> dict[str, Any]:
    return four_way.run_four_way_comparison(
        panel,
        sessions,
        metadata={"evidence_mode": "synthetic"},
        output_dir=path,
        n_splits=2,
        min_train_sessions=3,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_common_cohorts_repeatable_rankings_and_outcome_blind_picks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    panel, sessions = _panel()
    monkeypatch.setattr(four_way, "_fit_scores", _fit_test_scores)
    primary = tmp_path / "primary"
    report = _run(panel, sessions, primary)
    file_name = "four_way_oof_rankings.jsonl"
    ranked = _read_jsonl(primary / file_name)
    assert ranked
    assert {row["arm"] for row in ranked if row["cohort"] == "common_intersection"} == {"A", "B", "C", "D"}
    assert all(row["episode_id"] != "different-share-class" for row in ranked)
    for cohort, summary in report["cohorts"].items():
        fold = summary["folds"][0]
        assert fold["rows_purged_for_maturity"] >= 5
        assert fold["embargo_session_count"] == 10
        assert pd.Timestamp(fold["latest_training_label_available_at"]) < pd.Timestamp(fold["fit_cutoff"])
        assert (2, sessions[-1].isoformat()) in summary["scored_sessions"]
        rows = [row for row in ranked if row["cohort"] == cohort]
        assert all(row["entry_session_date"] != sessions[13].isoformat() for row in rows)
        assert all(session != sessions[13].isoformat() for _, session in summary["scored_sessions"])
        assert {row["issuer_id"] for row in rows} == {str(i) for i in range(7)}
        for family, arms in summary["selected_pick_outcomes"].items():
            for arm, result in arms.items():
                picks = [r for r in rows if r["learner_family"] == family and r["arm"] == arm and r["selected"]]
                assert result["matched_filled_pick_count"] == result["selected_pick_count"] == len(picks)
                assert result["mean_after_cost_security_return_minus_spy"] == pytest.approx(
                    sum(r["training_target"] for r in picks) / len(picks)
                )

    repeat = tmp_path / "repeat"
    repeated = _run(panel.sample(frac=1, random_state=7), sessions, repeat)
    assert report == repeated
    assert (primary / file_name).read_bytes() == (repeat / file_name).read_bytes()
    swaps_file = primary / "four_way_membership_swaps.jsonl"
    assert report["membership_swap_jsonl_sha256"] == bytes_sha256(swaps_file.read_bytes())
    assert report["membership_swap_rows"] > 0
    for pair in _read_jsonl(swaps_file):
        for stock in (pair["entered"], pair["displaced"]):
            assert pd.Timestamp(stock["entry_at"]) < pd.Timestamp(stock["exit_at"])
            if pair["cohort"] == "common_intersection":
                assert stock["signed_gap_x_vix_term_ratio"] is not None
    with pytest.raises(ValueError, match="new output directory"):
        _run(panel, sessions, primary)

    poisoned = panel["entry_session_date"].ge(sessions[13].isoformat())
    panel.loc[poisoned, ["training_target", "net_return", "slot_return"]] = None
    panel.loc[poisoned, ["entry_at", "exit_at"]] = pd.NaT
    panel.loc[poisoned, "fill_state"] = "pending"
    other = tmp_path / "other"
    _run(panel, sessions, other)
    keys = ["cohort", "learner_family", "arm", "fold", "episode_id", "score", "rank", "selected"]
    poisoned_ranked = _read_jsonl(other / file_name)
    assert all(row["entry_at"] is None and row["exit_at"] is None for row in poisoned_ranked)
    assert [[row[key] for key in keys] for row in ranked] == [[row[key] for key in keys] for row in poisoned_ranked]


def test_no_options_or_mature_labels_cannot_generate_ranks(tmp_path: Path) -> None:
    panel, sessions = _panel()
    panel["options_covered"] = False
    panel["training_target"] = None
    report = _run(panel, sessions, tmp_path / "coverage")
    assert report["status"] == "COVERAGE_ONLY"
    assert report["options_result_status"] == "NO_COMMON_COVERAGE"
    assert report["cohorts"]["vix_covered"]["status"] == "NO_ESTIMABLE_RANKINGS"
    assert report["oof_ranked_candidate_rows"] == 0
    assert report["membership_swap_rows"] == 0


def test_single_ticker_archive_cannot_stand_in_for_universe(tmp_path: Path) -> None:
    panel, sessions = _panel()
    observed = panel[panel["ticker"].eq("C0")]
    report = four_way.run_four_way_comparison(
        observed, sessions, universe=panel, metadata={"mode": "archived_replay"}, output_dir=tmp_path / "subset",
        n_splits=2, min_train_sessions=3,
    )
    coverage = report["universe_coverage"]
    assert coverage["eligible_episodes"] == len(panel)
    assert coverage["distinct_issuers"] == 7
    assert coverage["missing_candidate_records"] == len(panel) - len(observed)
    assert coverage["options_covered"]["partial_event_sessions"] == 15
    assert coverage["options_covered"]["complete_event_sessions"] == 0
    assert report["oof_ranked_candidate_rows"] == report["membership_swap_rows"] == 0
    ledger = _read_jsonl(tmp_path / "subset" / "universe_candidates.jsonl")
    assert {row["episode_id"] for row in ledger} == set(panel["episode_id"])
    with pytest.raises(ValueError, match="independent eligible universe"):
        four_way.run_four_way_comparison(observed, sessions, metadata={"mode": "archived_replay"}, output_dir=tmp_path / "no-universe")
    with pytest.raises(ValueError, match="identity or session"):
        four_way.run_four_way_comparison(
            observed.assign(ticker="WRONG"), sessions, universe=panel,
            metadata={"mode": "archived_replay"}, output_dir=tmp_path / "wrong-identity",
        )
