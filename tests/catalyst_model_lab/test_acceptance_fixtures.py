"""Codex acceptance fixtures and byte-level determinism tests (PLAN.md Section 1)."""

from __future__ import annotations

import math

import pytest

from market_predictor.catalyst_model_lab.fixtures import build_codex_acceptance_cases
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes
from market_predictor.catalyst_model_lab.schemas import EventFeatureRow
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row, build_feature_rows


def _run_case_map() -> dict[str, EventFeatureRow]:
    out = {}
    for case in build_codex_acceptance_cases():
        out[case.name] = build_event_feature_row(
            case.event,
            prior_bar=case.prior_bar,
            entry_bar=case.entry_bar,
            option_quotes=case.option_quotes,
            spot_observations=case.spot_observations,
            corporate_actions=case.corporate_actions,
            vix_observation=case.vix_observation,
            config=case.config,
        )
    return out


def _assert_close(actual: float | None, expected: float) -> None:
    assert actual is not None
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)


def test_codex_numeric_positive_and_negative_gaps() -> None:
    rows = _run_case_map()

    pos = rows["positive_gap_1p50"]
    assert pos.event_status == "eligible_window"
    assert pos.gap_status == "valid"
    assert pos.options_status == "valid"
    assert pos.vix_status == "valid"
    assert pos.row_status == "complete_all_arms"
    assert pos.eligible_arm_a and pos.eligible_arm_b and pos.eligible_arm_c and pos.eligible_arm_d
    assert pos.straddle_proxy_label == "straddle_implied_move_proxy"
    _assert_close(pos.implied_move, 0.06)
    _assert_close(pos.signed_gap, 0.09)
    _assert_close(pos.gap_in_implied_moves, 1.50)
    _assert_close(pos.vix_term_ratio, 0.90)
    _assert_close(pos.signed_gap_x_vix_term_ratio, 0.081)
    assert pos.call_quote_utc is not None and pos.put_quote_utc is not None

    neg = rows["negative_gap_neg0p50"]
    assert neg.row_status == "complete_all_arms"
    _assert_close(neg.implied_move, 0.06)
    _assert_close(neg.signed_gap, -0.03)
    _assert_close(neg.gap_in_implied_moves, -0.50)


def test_codex_all_rejection_and_edge_cases() -> None:
    rows = _run_case_map()

    assert rows["timestamp_equality_at_release"].options_status == "quote_timestamp_equals_release"
    assert not rows["timestamp_equality_at_release"].eligible_arm_b

    assert rows["delayed_receipt_after_cutoff"].event_status == "delayed_receipt_after_cutoff"
    assert not rows["delayed_receipt_after_cutoff"].eligible_arm_a

    assert rows["post_release_quote"].options_status == "post_release_quote"
    assert not rows["post_release_quote"].eligible_arm_b

    assert rows["wrong_expiry"].options_status == "no_qualifying_expiry"
    assert rows["wrong_multiplier_or_adjusted"].options_status == "non_standard_or_adjusted_contract"
    assert rows["mismatched_strikes"].options_status == "mismatched_strikes"
    assert rows["stale_quote_outside_window"].options_status == "stale_quote_outside_closing_window"
    assert rows["crossed_market"].options_status == "crossed_market"
    assert rows["missing_put_leg"].options_status == "missing_put_leg"
    assert rows["zero_proxy"].options_status == "zero_implied_move_proxy"

    # Split-adjusted share units reconciled across 2:1 split -> +9% gap, +1.50 gap_in_implied_moves
    split_row = rows["split_reconciled_raw_units"]
    assert split_row.row_status == "complete_all_arms"
    _assert_close(split_row.prior_close_reconciled, 50.0)
    _assert_close(split_row.signed_gap, 0.09)
    _assert_close(split_row.gap_in_implied_moves, 1.50)

    # Early close (Black Friday 2026-11-27 -> Monday 2026-11-30)
    early_row = rows["early_close_black_friday_to_monday"]
    assert early_row.prior_session_date == "2026-11-27"
    assert early_row.prior_session_is_early_close is True
    assert early_row.prior_close_utc == "2026-11-27T18:00:00+00:00"
    assert early_row.predetermined_close_anchor_utc == "2026-11-27T18:00:00+00:00"
    assert early_row.observation_anchor_utc == "2026-11-27T18:00:00+00:00"
    assert early_row.row_status == "complete_all_arms"

    # Revised headline confirming after cutoff is excluded (never backdated)
    rev_row = rows["revised_headline_after_cutoff"]
    assert rev_row.event_status == "delayed_receipt_after_cutoff"
    assert rev_row.revision_count == 2
    assert not rev_row.eligible_arm_a

    # Deterministic tie-breaking: equidistant strikes 100 and 105 around spot=102.5 -> lower strike 100
    tie_row = rows["deterministic_tie_break_lower_strike"]
    assert tie_row.options_status == "valid"
    assert tie_row.selected_strike == 100.0

    # Codex review finding (1): 4 minutes before close (19:56 for 20:00 close) rejected against predetermined anchor
    stale_4m = rows["stale_four_minutes_before_close_anchor"]
    assert stale_4m.predetermined_close_anchor_utc == "2026-10-14T20:00:00+00:00"
    assert stale_4m.options_status == "stale_relative_to_observation_anchor"
    assert not stale_4m.eligible_arm_b
    assert stale_4m.implied_move is None

    # Codex review finding (2): Genuine valid prospective local receipt control passes all arms
    prosp_ok = rows["valid_prospective_local_receipt_control"]
    assert prosp_ok.row_status == "complete_all_arms"
    assert prosp_ok.eligible_arm_d is True
    assert prosp_ok.call_receipt_utc == "2026-10-14T19:59:31+00:00"
    assert prosp_ok.put_receipt_utc == "2026-10-14T19:59:31+00:00"
    assert prosp_ok.spot_receipt_utc == "2026-10-14T19:59:41+00:00"

    # Codex review finding (4): Missing/expired membership and non-confirming headline rejected from executable arms
    miss_mem = rows["missing_membership_mapping"]
    assert miss_mem.event_status == "unverified_membership"
    assert not miss_mem.eligible_arm_a
    assert miss_mem.diagnostic_gap_and_vix_covered is True

    exp_mem = rows["expired_membership_mapping"]
    assert exp_mem.event_status == "expired_membership_span"
    assert not exp_mem.eligible_arm_a

    non_conf = rows["non_confirming_earnings_headline"]
    assert non_conf.event_status == "non_confirming_earnings_headline"
    assert not non_conf.eligible_arm_a


def test_repeating_input_bytes_and_shuffled_order_reproduce_identical_output() -> None:
    cases = build_codex_acceptance_cases()
    bars = {}
    quotes_by_event = {}
    spots_by_event = {}
    vix_by_date = {}
    corp_actions = []

    # Use distinct tickers per case to avoid bar key collisions in batch test
    batch_events = []
    for idx, c in enumerate(cases):
        tkr = f"T{idx:02d}"
        # Rebuild cleanly via from_dict so serialization round-trip is also tested
        ev_dict = c.event.to_dict()
        ev_dict["ticker"] = tkr
        ev_obj = c.event.from_dict(ev_dict)
        batch_events.append(ev_obj)

        if c.prior_bar:
            pb_d = c.prior_bar.to_dict()
            pb_d["ticker"] = tkr
            pb_obj = c.prior_bar.from_dict(pb_d)
            bars[(tkr, pb_obj.session_date)] = pb_obj
        if c.entry_bar:
            eb_d = c.entry_bar.to_dict()
            eb_d["ticker"] = tkr
            eb_obj = c.entry_bar.from_dict(eb_d)
            bars[(tkr, eb_obj.session_date)] = eb_obj
        quotes_by_event[ev_obj.event_id] = [
            q.from_dict({**q.to_dict(), "contract": {**q.contract.to_dict(), "underlying_ticker": tkr}}) for q in c.option_quotes
        ]
        spots_by_event[ev_obj.event_id] = [s.from_dict({**s.to_dict(), "ticker": tkr}) for s in c.spot_observations]
        for ca in c.corporate_actions:
            corp_actions.append(ca.from_dict({**ca.to_dict(), "ticker": tkr}))
        if c.vix_observation:
            vix_by_date[c.vix_observation.session_date] = c.vix_observation

    rows_1 = build_feature_rows(
        batch_events,
        bars_by_ticker_date=bars,
        option_quotes_by_event=quotes_by_event,
        spot_observations_by_event=spots_by_event,
        corporate_actions=corp_actions,
        vix_by_date=vix_by_date,
    )
    # Reverse both event order and per-event quote order
    reversed_quotes = {k: list(reversed(v)) for k, v in quotes_by_event.items()}
    rows_2 = build_feature_rows(
        list(reversed(batch_events)),
        bars_by_ticker_date=bars,
        option_quotes_by_event=reversed_quotes,
        spot_observations_by_event=spots_by_event,
        corporate_actions=list(reversed(corp_actions)),
        vix_by_date=vix_by_date,
    )

    assert len(rows_1) == len(batch_events)
    assert len({r.event_id for r in rows_1}) == len(batch_events)
    assert all(bool(r.row_status) for r in rows_1)

    b1 = canonical_json_bytes([r.to_dict() for r in rows_1])
    b2 = canonical_json_bytes([r.to_dict() for r in rows_2])
    assert b1 == b2
    assert bytes_sha256(b1) == bytes_sha256(b2)


def test_duplicate_event_id_raises() -> None:
    cases = build_codex_acceptance_cases()[:1]
    ev = cases[0].event
    with pytest.raises(ValueError, match="Duplicate event_id"):
        build_feature_rows([ev, ev], bars_by_ticker_date={})
