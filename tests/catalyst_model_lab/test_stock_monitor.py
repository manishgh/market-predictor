from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from market_predictor.catalyst_model_lab import four_way
from market_predictor.catalyst_model_lab.stock_monitor import build_stock_monitor
from tests.catalyst_model_lab.test_four_way import _fit_test_scores, _panel


def _result(path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> dict[str, Any]:
    panel, sessions = _panel()
    monkeypatch.setattr(four_way, "_fit_scores", _fit_test_scores)
    complete = panel["entry_session_date"].eq(sessions[13].isoformat())
    panel.loc[complete, ["options_covered", "vix_covered"]] = True
    panel.loc[complete, ["implied_move", "gap_in_implied_moves", "signed_gap_x_vix_term_ratio"]] = 0.02
    day = sessions[14].isoformat()
    pending = panel["entry_session_date"].eq(day) & panel["ticker"].eq("C0")
    panel.loc[pending, ["training_target", "net_return", "slot_return"]] = None
    panel.loc[pending, "fill_state"] = "pending"
    unmatched = panel["entry_session_date"].eq(day) & panel["ticker"].eq("C1")
    panel.loc[unmatched, "training_target"] = None
    return four_way.run_four_way_comparison(
        panel,
        sessions,
        metadata={"mode": mode},
        output_dir=path,
        n_splits=2,
        min_train_sessions=3,
    )


def test_matched_sessions_exclude_pending_and_unmatched_picks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = tmp_path / "offline"
    report = _result(result, monkeypatch, "synthetic_fixture")
    monitor = build_stock_monitor(result)
    assert monitor["source_report_sha256"] == report["report_sha256"]
    assert monitor["offline_evidence_mode"] == "synthetic_fixture"
    assert monitor["prospective"]["status"] == "AWAITING_FROZEN_PAIRED_MODELS_AND_FORWARD_RANKINGS"
    for contrast in ("B_minus_A", "D_minus_C"):
        for learner in monitor["options_comparisons"][contrast]["learners"].values():
            assert learner["session_states"]["pending"] == 1
            assert learner["with_options"]["pick_states"]["pending"] == 1
            assert learner["with_options"]["pick_states"]["filled_without_matched_spy"] == 1
            assert learner["paired_decision_session_comparison"]["decision_session_count"] == 1
            assert learner["paired_decision_session_comparison"]["mean_options_minus_no_options"] == pytest.approx(-0.02)
            assert learner["unresolved_swap_pair_count"] == 1
            assert any(row["entered"]["ticker"] == "C0" for row in learner["swap_pairs"])


def test_diagnostic_labels_are_excluded_and_changed_ledger_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = tmp_path / "offline"
    _result(result, monkeypatch, "reconciled_historical")
    monitor = build_stock_monitor(result)
    for learner in monitor["options_comparisons"]["B_minus_A"]["learners"].values():
        assert learner["without_options"]["selected_pick_count"] > 0
        assert learner["without_options"]["matched_filled_pick_count"] == 0
        assert learner["without_options"]["mean_after_cost_pick_return_minus_matched_spy"] is None
    path = result / "four_way_oof_rankings.jsonl"
    row = json.loads(path.read_bytes().splitlines()[0])
    path.write_text(json.dumps({**row, "ticker": "TAMPERED"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rankings.jsonl does not match"):
        build_stock_monitor(result)

def test_forward_matures_with_matched_cost_and_cash(tmp_path: Path) -> None:
    from datetime import timedelta

    import pandas as pd

    from market_predictor.catalyst_model_lab.calendar_clock import get_xnys_calendar, resolve_overnight_window
    from market_predictor.catalyst_model_lab.fixtures import build_codex_acceptance_cases
    from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
    from market_predictor.catalyst_model_lab.stock_forward import evaluate_forward_stock_manifest

    def write(name: str, payload: Any) -> dict[str, str]:
        raw = canonical_json_bytes(payload)
        (tmp_path / name).write_bytes(raw)
        return {"path": name, "sha256": bytes_sha256(raw)}

    case = next(c for c in build_codex_acceptance_cases() if c.name == "valid_prospective_local_receipt_control")
    event = case.event
    prior_bar, entry_bar, vix = case.prior_bar, case.entry_bar, case.vix_observation
    assert prior_bar and entry_bar and vix
    day = event.entry_session_date.isoformat()
    cutoff = resolve_overnight_window(event.entry_session_date).decision_cutoff_utc
    cal = get_xnys_calendar()
    exit_at = cal.session_close(cal.session_offset(pd.Timestamp(day), 10)).to_pydatetime()
    identity = {"episode_id": event.event_id, "issuer_id": event.issuer_id, "ticker": event.ticker}
    bundle = write("features.json", {
        "config": case.config.to_dict(), "events": [event.to_dict()],
        "bars": [prior_bar.to_dict(), entry_bar.to_dict()],
        "option_quotes_by_event": {event.event_id: [quote.to_dict() for quote in case.option_quotes]},
        "spot_observations_by_event": {event.event_id: [spot.to_dict() for spot in case.spot_observations]},
        "vix_observations": [vix.to_dict()],
    })
    approval = write("approval.json", {
        "without_options": "A", "with_options": "B", "slot_capital": 10_000,
        "frozen_at": cutoff - timedelta(days=1),
        "models": {arm: write(f"frozen-{arm}.json", {"test_model": arm}) for arm in ("A", "B")},
    })
    members = [{"issuer_id": event.issuer_id, "primary_ticker": event.ticker, "secondary_tickers": []}]
    roster = {
        "schema_version": "catalyst_model_lab.sp500_prospective_manifest.v1", "eligible_for_live_capture": True,
        "entry_session_date": day, "decision_cutoff_utc": cutoff, "freeze_cutoff_utc": cutoff - timedelta(days=1),
        "constituents": members, "constituent_issuer_count": 1, "total_active_share_lines": 1,
        "constituents_sha256": json_sha256(members),
    }
    membership = write("roster.json", {**roster, "manifest_sha256": json_sha256(roster)})
    universe = write("universe.json", {
        "entry_session_date": day, "observed_at": cutoff, "coverage": "complete",
        "eligible_episodes": [identity], "membership": membership,
    })
    decision = {
        "entry_session_date": day, "decision_at": cutoff, "published_at": cutoff + timedelta(seconds=2),
        "approval_sha256": approval["sha256"], "universe_sha256": universe["sha256"], "native_feature_bundle": bundle,
        "arms": {"A": [{**identity, "score": 0.1}], "B": [{**identity, "score": -0.1}]},
    }
    rankings = write("rankings.json", decision)
    session: dict[str, Any] = {"entry_session_date": day, "rankings": rankings, "universe": universe}
    manifest = {
        "schema_version": "catalyst_model_lab.stock_forward.v1", "approval": approval,
        "first_session": day, "last_session": day, "sessions": [session],
    }

    def evaluate(observed_until: Any) -> dict[str, Any]:
        ref = write("manifest.json", {**manifest, "observed_until": observed_until})
        return evaluate_forward_stock_manifest(tmp_path / ref["path"], ref["sha256"])

    pending = evaluate(cutoff + timedelta(minutes=5))
    assert pending["session_states"] == {"pending": 1}
    assert pending["mean_matured_options_incremental_after_cost_excess"] is None
    incomplete = evaluate(exit_at)
    assert incomplete["session_states"] == {"incomplete": 1}

    entry = cutoff + timedelta(minutes=1)
    outcome = {
        "episode_id": event.event_id, "outcome": {
            "state": "filled", "available_at": exit_at, "entry_at": entry, "exit_at": exit_at,
            "shares": 50, "entry_ask": 100, "exit_bid": 110,
            "entry_displayed_shares": 50, "exit_displayed_shares": 50, "entry_fee": 1, "exit_fee": 1,
            "spy_entry_at": entry, "spy_exit_at": exit_at, "spy_return": 0.02,
        },
    }
    session["outcomes"] = write("outcomes.json", {
        "rankings_sha256": rankings["sha256"], "outcomes": [outcome],
    })
    assert evaluate(exit_at)["session_states"] == {"incomplete": 1}
    session["outcomes"] = write("outcomes.json", {
        "rankings_sha256": rankings["sha256"],
        "outcomes": [{**outcome, "spy_outcome": {
            "state": "filled", "available_at": exit_at, "entry_at": entry, "exit_at": exit_at,
            "shares": 10, "entry_ask": 500, "exit_bid": 510,
            "entry_displayed_shares": 10, "exit_displayed_shares": 10, "entry_fee": 1, "exit_fee": 1,
        }}],
    })
    mature = evaluate(exit_at)
    assert mature["last_matured_decision_session"] == day
    assert mature["session_states"] == {"matured": 1}
    assert mature["mean_matured_options_incremental_after_cost_excess"] == pytest.approx(-0.008)
    result = mature["sessions"][0]
    assert result["rankings_sha256"] == rankings["sha256"]
    assert result["arms"]["A"]["after_cost_stock_portfolio_return"] == pytest.approx(0.00996)
    assert result["arms"]["A"]["matched_spy_portfolio_return"] == pytest.approx(0.00196)
    assert result["arms"]["B"]["empty_slots"] == 5
    assert result["arms"]["B"]["after_cost_stock_portfolio_return"] == 0
    assert result["displaced_by_options"][0]["episode_id"] == event.event_id

    window = resolve_overnight_window(event.entry_session_date)
    close = window.prior_session_close_utc
    observation = close - timedelta(seconds=30)
    selection = {
        "implied_move": 0.05, "observation_anchor_utc": close,
        "call_quote_utc": observation, "put_quote_utc": observation, "spot_utc": observation,
        "call_receipt_utc": observation, "put_receipt_utc": observation, "spot_receipt_utc": observation,
    }
    qualification = {
        "issuer_id": event.issuer_id, "ticker": event.ticker, "event_ids": [event.event_id],
        "status": "valid", "market_quotes_qualified": True, "verified_reference_contracts": 2,
        "malformed_quote_pages": 0, "selection": selection,
    }
    derived = {
        "schema_version": "catalyst_model_lab.closing_market_transport.v1",
        "capture_mode": "derived", "transport_only": True, "raw_retention_enabled": False,
        "formal_w6_raw_evidence": False, "broker_enabled": False,
        "entry_session_date": day, "prior_session_date": window.prior_session_date.isoformat(),
        "prior_session_close_utc": close, "closing_capture_start_utc": window.option_window_start_utc,
        "closing_anchor_earliest_utc": close - timedelta(minutes=1), "clock_finished_utc": close,
        "d2_decision_sha256": "a" * 64, "calendar_rows_sha256": "b" * 64,
        "manifest_sha256": json_sha256(roster),
    }
    sec = {
        "revision_id": "test-item-202", "source": "sec_edgar_8k_item_2_02",
        "headline": "SEC Form 8-K Item 2.02", "confirms_earnings_release": True,
        "published_at_utc": event.first_public_release_utc, "local_receipt_utc": event.local_receipt_utc,
    }

    def derived_decision(quote_rows: list[dict[str, Any]], revision: dict[str, Any]) -> None:
        retained = {**derived, "market_quote_qualification": quote_rows}
        capture = write("derived.json", {**retained, "coverage_sha256": json_sha256(retained)})
        market = write("opening.json", {
            "config": case.config.to_dict(), "events": [{**event.to_dict(), "revisions": [revision]}],
            "bars": [prior_bar.to_dict(), entry_bar.to_dict()],
            "vix_observations": [vix.to_dict()],
        })
        session["derived_capture"] = capture
        session["rankings"] = write("rankings.json", {
            **decision, "derived_capture_sha256": capture["sha256"], "native_feature_bundle": market,
        })
        session.pop("outcomes", None)

    derived_decision([qualification], sec)
    derived_result = evaluate(cutoff + timedelta(minutes=5))["sessions"][0]
    assert derived_result["options_evidence_type"] == "derived_collector_receipt"
    assert derived_result["state"] == "pending"
    values = derived_result["derived_features"][event.event_id]
    assert values["implied_move"] == 0.05
    assert entry_bar.open_price is not None and prior_bar.close_price is not None
    assert values["gap_in_implied_moves"] == pytest.approx((entry_bar.open_price / prior_bar.close_price - 1) / 0.05)

    derived_decision([], sec)
    with pytest.raises(ValueError, match="complete qualified issuer coverage"):
        evaluate(exit_at)
    derived_decision([qualification], {**sec, "local_receipt_utc": cutoff + timedelta(seconds=1)})
    with pytest.raises(ValueError, match="timely SEC Item"):
        evaluate(exit_at)
    derived_decision([{**qualification, "selection": {**selection, "call_quote_utc": close}}], sec)
    with pytest.raises(ValueError, match="unsynchronized derived"):
        evaluate(exit_at)

    session.pop("derived_capture")
    session["rankings"] = write("rankings.json", {
        **decision, "arms": {"A": [{**identity, "score": -0.1}], "B": [{**identity, "score": -0.1}]},
    })
    cash = evaluate(exit_at)
    assert cash["paired_matured_decision_count"] == 1
    assert cash["mean_matured_after_cost_excess_by_arm"] == {"A": 0.0, "B": 0.0}

    session["rankings"] = write("rankings.json", {**decision, "published_at": cutoff + timedelta(minutes=2)})
    with pytest.raises(ValueError, match="complete decision-time census"):
        evaluate(exit_at)

    substituted_universe = write("universe.json", {
        "entry_session_date": day, "observed_at": cutoff, "coverage": "complete",
        "eligible_episodes": [{**identity, "ticker": "OTHER"}], "membership": membership,
    })
    session["universe"] = substituted_universe
    session["rankings"] = write("rankings.json", {**decision, "universe_sha256": substituted_universe["sha256"]})
    with pytest.raises(ValueError, match="point-in-time membership roster"):
        evaluate(exit_at)
