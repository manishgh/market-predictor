"""Tests for straddle proxy expiry, strike, spread, synchronization, and non-quote rejection."""

from __future__ import annotations

import itertools
import math
from datetime import UTC, date, datetime

import pytest

from market_predictor.catalyst_model_lab.fixtures import _std_pair
from market_predictor.catalyst_model_lab.hashing import canonical_json_bytes
from market_predictor.catalyst_model_lab.schemas import (
    EarningsEvent,
    FeatureConfig,
    HeadlineRevision,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def _base_event() -> tuple[EarningsEvent, UnderlyingBar, UnderlyingBar]:
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    ev = EarningsEvent(
        event_id="straddle_test",
        issuer_id="cik:10",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
    )
    return ev, UnderlyingBar("ACME", prior_day, 99.0, 100.0), UnderlyingBar("ACME", entry_day, 109.0, 110.0)


def test_nearest_expiry_within_1_to_14_calendar_days_selected() -> None:
    ev, pb, eb = _base_event()
    q_ts = _dt("2026-10-14T19:59:30Z")
    spot = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:30Z"), 100.0)

    # Expiry on entry day (0 DTE) ignored; +1 DTE (2026-10-16) preferred over +8 DTE (2026-10-23)
    quotes = (
        *_std_pair("ACME", date(2026, 10, 15), 100.0, q_ts, call_bid=1.0, call_ask=1.0, put_bid=1.0, put_ask=1.0, quote_id_prefix="d0"),
        *_std_pair("ACME", date(2026, 10, 23), 100.0, q_ts, call_bid=4.0, call_ask=4.0, put_bid=4.0, put_ask=4.0, quote_id_prefix="d8"),
        *_std_pair("ACME", date(2026, 10, 16), 100.0, q_ts, call_bid=2.9, call_ask=3.1, put_bid=2.9, put_ask=3.1, quote_id_prefix="d1"),
    )
    row = build_event_feature_row(ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(spot,))
    assert row.options_status == "valid"
    assert row.selected_expiry_date == "2026-10-16"
    assert row.selected_dte_calendar_days == 1
    assert row.implied_move is not None
    assert math.isclose(row.implied_move, 0.06, abs_tol=1e-12)


def test_relative_spread_20_percent_boundary_and_displayed_size() -> None:
    ev, pb, eb = _base_event()
    q_ts = _dt("2026-10-14T19:59:30Z")
    spot = UnderlyingSpotObservation("ACME", q_ts, 100.0)
    exp = date(2026, 10, 23)

    # Exact 20%: bid=2.70, ask=3.30 -> mid=3.00, spread=0.60/3.00 = 0.20 -> ACCEPTED
    row_ok = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", exp, 100.0, q_ts, call_bid=2.70, call_ask=3.30, put_bid=2.70, put_ask=3.30),
        spot_observations=(spot,),
    )
    assert row_ok.options_status == "valid"
    assert row_ok.call_relative_spread is not None
    assert math.isclose(row_ok.call_relative_spread, 0.20, abs_tol=1e-12)

    # 20.67%: bid=2.69, ask=3.31 -> spread=0.62/3.00 > 0.20 -> REJECTED
    row_wide = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", exp, 100.0, q_ts, call_bid=2.69, call_ask=3.31, put_bid=2.70, put_ask=3.30),
        spot_observations=(spot,),
    )
    assert row_wide.options_status == "missing_call_leg"  # call rejected for wide spread, only put remains

    # Both legs wide -> excessive_spread
    row_both_wide = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", exp, 100.0, q_ts, call_bid=2.69, call_ask=3.31, put_bid=2.69, put_ask=3.31),
        spot_observations=(spot,),
    )
    assert row_both_wide.options_status == "excessive_spread"

    # Zero displayed size -> rejected
    row_nosize = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", exp, 100.0, q_ts, bid_size=0, ask_size=10),
        spot_observations=(spot,),
    )
    assert row_nosize.options_status == "non_positive_quote_or_size"


def test_60_second_sync_and_latest_qualifying_snapshot_selection() -> None:
    ev, pb, eb = _base_event()
    exp = date(2026, 10, 23)

    # Leg skew 65 seconds inside a frozen predetermined anchor (close - 60s = 19:59:00Z via FeatureConfig)
    cfg_mid_anchor = FeatureConfig(closing_anchor_offset_seconds=60.0)
    ev_mid_anchor = EarningsEvent(
        event_id="straddle_leg_skew",
        issuer_id="cik:10",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
    )
    c_old = _std_pair("ACME", exp, 100.0, _dt("2026-10-14T19:58:25Z"), quote_id_prefix="c1")[0]
    p_new = _std_pair("ACME", exp, 100.0, _dt("2026-10-14T19:59:30Z"), quote_id_prefix="p1")[1]
    spot = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:00Z"), 100.0)
    row_leg_skew = build_event_feature_row(
        ev_mid_anchor,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=(c_old, p_new),
        spot_observations=(spot,),
        config=cfg_mid_anchor,
    )
    assert row_leg_skew.options_status == "stale_or_unsynchronized_legs"

    # Spot skew 65 seconds relative to quotes (both within 60s of 19:59:00Z configured anchor, 65s apart from each other)
    q_sync = _std_pair("ACME", exp, 100.0, _dt("2026-10-14T19:59:35Z"))
    spot_stale = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:58:30Z"), 100.0)
    row_spot_skew = build_event_feature_row(
        ev_mid_anchor,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=q_sync,
        spot_observations=(spot_stale,),
        config=cfg_mid_anchor,
    )
    assert row_spot_skew.options_status == "unsynchronized_underlying_spot"

    # Two valid snapshots both within 60s of predetermined 20:00Z close anchor (19:59:10Z and 19:59:40Z) -> latest wins!
    q_early = _std_pair(
        "ACME", exp, 100.0, _dt("2026-10-14T19:59:10Z"), call_bid=1.9, call_ask=2.1, put_bid=1.9, put_ask=2.1, quote_id_prefix="e"
    )
    q_late = _std_pair(
        "ACME", exp, 100.0, _dt("2026-10-14T19:59:40Z"), call_bid=2.9, call_ask=3.1, put_bid=2.9, put_ask=3.1, quote_id_prefix="l"
    )
    spots = (
        UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:15Z"), 100.0),
        UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:45Z"), 100.0),
    )
    row_latest = build_event_feature_row(ev, prior_bar=pb, entry_bar=eb, option_quotes=(*q_early, *q_late), spot_observations=spots)
    assert row_latest.options_status == "valid"
    assert row_latest.observation_anchor_utc == "2026-10-14T20:00:00+00:00"
    assert row_latest.call_quote_utc == "2026-10-14T19:59:40+00:00"
    assert row_latest.put_quote_utc == "2026-10-14T19:59:40+00:00"
    assert row_latest.spot_utc == "2026-10-14T19:59:45+00:00"
    assert row_latest.implied_move is not None
    assert math.isclose(row_latest.implied_move, 0.06, abs_tol=1e-12)


@pytest.mark.parametrize(
    "bad_source",
    ["daily_option_vwap", "option_trade_bar", "undated_iv_estimate", "retrospective_download_quote"],
)
def test_non_quote_sources_are_strictly_prohibited(bad_source: str) -> None:
    ev, pb, eb = _base_event()
    q_ts = _dt("2026-10-14T19:59:30Z")
    row = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", date(2026, 10, 23), 100.0, q_ts, source_type=bad_source),
        spot_observations=(UnderlyingSpotObservation("ACME", q_ts, 100.0),),
    )
    assert row.options_status == "non_quote_source_prohibited"
    assert not row.eligible_arm_b


def test_conflicting_spot_observations_fail_closed_and_order_invariant() -> None:
    """Codex P2 (straddle_features.py:661-662): resolve conflicting spot observations deterministically."""
    ev, pb, eb = _base_event()
    exp = date(2026, 10, 23)
    q_ts = _dt("2026-10-14T19:59:40Z")
    quotes = _std_pair("ACME", exp, 100.0, q_ts, call_bid=2.9, call_ask=3.1, put_bid=2.9, put_ask=3.1)

    # 1. Same timestamp with conflicting prices (100.0 vs 105.0) -> fails closed in BOTH orders!
    s_100 = UnderlyingSpotObservation("ACME", q_ts, 100.0)
    s_105 = UnderlyingSpotObservation("ACME", q_ts, 105.0)
    row_ab = build_event_feature_row(ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(s_100, s_105))
    row_ba = build_event_feature_row(ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(s_105, s_100))
    assert row_ab.options_status == "conflicting_underlying_spot"
    assert row_ba.options_status == "conflicting_underlying_spot"
    assert row_ab.eligible_arm_b is False and row_ba.eligible_arm_b is False
    assert row_ab.gap_status == "valid" and row_ab.eligible_arm_a is True
    assert row_ab.to_dict() == row_ba.to_dict()

    # 2. Earlier clean spot (19:59:15Z) + later conflicted spot (19:59:45Z) -> fails closed (cannot mask latest conflict)
    s_early_clean = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:15Z"), 100.0)
    s_late_1 = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:45Z"), 100.0)
    s_late_2 = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:45Z"), 105.0)
    row_late_conf = build_event_feature_row(
        ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(s_early_clean, s_late_1, s_late_2)
    )
    assert row_late_conf.options_status == "conflicting_underlying_spot"
    assert row_late_conf.eligible_arm_b is False

    # 3. Earlier conflicted spot (19:59:15Z) superseded by strictly newer clean spot (19:59:45Z) -> valid!
    s_early_c1 = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:15Z"), 100.0)
    s_early_c2 = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:15Z"), 105.0)
    s_late_clean = UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:45Z"), 100.0)
    row_superseded = build_event_feature_row(
        ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(s_early_c1, s_early_c2, s_late_clean)
    )
    assert row_superseded.options_status == "valid"
    assert row_superseded.spot_utc == "2026-10-14T19:59:45+00:00"
    assert row_superseded.eligible_arm_b is True

    # 4. Benign exact duplicate spot price with different receipts -> deterministic earliest receipt in BOTH orders!
    dup_r_late = UnderlyingSpotObservation("ACME", q_ts, 100.0, local_receipt_utc=_dt("2026-10-14T19:59:45Z"))
    dup_r_early = UnderlyingSpotObservation("ACME", q_ts, 100.0, local_receipt_utc=_dt("2026-10-14T19:59:41Z"))
    row_d1 = build_event_feature_row(ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(dup_r_late, dup_r_early))
    row_d2 = build_event_feature_row(ev, prior_bar=pb, entry_bar=eb, option_quotes=quotes, spot_observations=(dup_r_early, dup_r_late))
    assert row_d1.options_status == "valid" and row_d2.options_status == "valid"
    assert row_d1.spot_receipt_utc == "2026-10-14T19:59:41+00:00"
    assert row_d1.to_dict() == row_d2.to_dict()


def test_duplicate_call_and_put_quotes_select_earliest_valid_receipt_order_invariantly() -> None:
    """Codex P2 (straddle_features.py:745): select earliest valid receipt for duplicate call and put quotes."""
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    exp = date(2026, 10, 23)
    q_ts = _dt("2026-10-14T19:59:30Z")
    spot_ts = _dt("2026-10-14T19:59:40Z")

    cfg_prosp = FeatureConfig(require_prospective_local_receipt=True)
    ev_prosp = EarningsEvent(
        event_id="dup_quote_prosp",
        issuer_id="cik:10",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="sec_8k",
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T20:06:01Z"),
        revisions=(
            HeadlineRevision(
                revision_id="rev1",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:05:02Z"),
                confirms_earnings_release=True,
                source="sec_8k",
            ),
        ),
    )
    pb_prosp = UnderlyingBar(
        "ACME",
        prior_day,
        99.0,
        100.0,
        clock_semantics="prospective_local_receipt",
        close_available_at_utc=_dt("2026-10-14T20:01:00Z"),
    )
    eb_prosp = UnderlyingBar(
        "ACME",
        entry_day,
        109.0,
        110.0,
        clock_semantics="prospective_local_receipt",
        open_available_at_utc=_dt("2026-10-15T13:31:00Z"),
    )
    spot_prosp = UnderlyingSpotObservation(
        "ACME",
        spot_ts,
        100.0,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:41Z"),
    )

    call_spec = OptionContractSpec(
        contract_symbol="ACME261023C00100000",
        underlying_ticker="ACME",
        expiration_date=exp,
        option_type="call",
        strike=100.0,
        underlying_issuer_id="cik:10",
    )
    put_spec = OptionContractSpec(
        contract_symbol="ACME261023P00100000",
        underlying_ticker="ACME",
        expiration_date=exp,
        option_type="put",
        strike=100.0,
        underlying_issuer_id="cik:10",
    )

    # 1. Separate CALL duplicate case (prospective): reversing input order preserves byte-identical row & earliest receipt
    c_early = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:31Z"),
        quote_id="c_dup",
    )
    c_late = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:36Z"),
        quote_id="c_dup",
    )
    p_single = OptionQuoteSnapshot(
        contract=put_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:31Z"),
        quote_id="p_ok",
    )
    row_call_a = build_event_feature_row(
        ev_prosp,
        prior_bar=pb_prosp,
        entry_bar=eb_prosp,
        option_quotes=(c_early, c_late, p_single),
        spot_observations=(spot_prosp,),
        config=cfg_prosp,
    )
    row_call_b = build_event_feature_row(
        ev_prosp,
        prior_bar=pb_prosp,
        entry_bar=eb_prosp,
        option_quotes=(c_late, c_early, p_single),
        spot_observations=(spot_prosp,),
        config=cfg_prosp,
    )
    assert row_call_a.options_status == "valid" and row_call_b.options_status == "valid"
    assert row_call_a.eligible_arm_b is True and row_call_b.eligible_arm_b is True
    assert row_call_a.call_receipt_utc == "2026-10-14T19:59:31+00:00"
    assert canonical_json_bytes(row_call_a.to_dict()) == canonical_json_bytes(row_call_b.to_dict())

    # 2. Separate PUT duplicate case (prospective): reversing input order preserves byte-identical row & earliest receipt
    p_early = OptionQuoteSnapshot(
        contract=put_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:32Z"),
        quote_id="p_dup",
    )
    p_late = OptionQuoteSnapshot(
        contract=put_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:38Z"),
        quote_id="p_dup",
    )
    row_put_a = build_event_feature_row(
        ev_prosp,
        prior_bar=pb_prosp,
        entry_bar=eb_prosp,
        option_quotes=(c_early, p_early, p_late),
        spot_observations=(spot_prosp,),
        config=cfg_prosp,
    )
    row_put_b = build_event_feature_row(
        ev_prosp,
        prior_bar=pb_prosp,
        entry_bar=eb_prosp,
        option_quotes=(c_early, p_late, p_early),
        spot_observations=(spot_prosp,),
        config=cfg_prosp,
    )
    assert row_put_a.options_status == "valid" and row_put_b.options_status == "valid"
    assert row_put_a.eligible_arm_b is True and row_put_b.eligible_arm_b is True
    assert row_put_a.put_receipt_utc == "2026-10-14T19:59:32+00:00"
    assert canonical_json_bytes(row_put_a.to_dict()) == canonical_json_bytes(row_put_b.to_dict())

    # 3. Diagnostic mode: premature receipt rejected in Stage 1; valid receipt beats None across all 6 permutations
    ev_diag, pb_diag, eb_diag = _base_event()
    spot_diag = UnderlyingSpotObservation("ACME", spot_ts, 100.0)
    c_premature = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        local_receipt_utc=_dt("2026-10-14T19:59:29Z"),
        quote_id="c_diag_dup",
    )
    c_none = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        local_receipt_utc=None,
        quote_id="c_diag_dup",
    )
    c_valid = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        local_receipt_utc=_dt("2026-10-14T19:59:33Z"),
        quote_id="c_diag_dup",
    )
    p_diag = OptionQuoteSnapshot(
        contract=put_spec,
        quote_timestamp_utc=q_ts,
        bid=2.90,
        ask=3.10,
        bid_size=20,
        ask_size=20,
        local_receipt_utc=_dt("2026-10-14T19:59:31Z"),
        quote_id="p_diag",
    )
    perm_bytes: list[bytes] = []
    for perm in itertools.permutations((c_premature, c_none, c_valid)):
        row_perm = build_event_feature_row(
            ev_diag,
            prior_bar=pb_diag,
            entry_bar=eb_diag,
            option_quotes=(*perm, p_diag),
            spot_observations=(spot_diag,),
        )
        assert row_perm.options_status == "valid"
        assert row_perm.call_receipt_utc == "2026-10-14T19:59:33+00:00"
        perm_bytes.append(canonical_json_bytes(row_perm.to_dict()))
    assert len(set(perm_bytes)) == 1

    # 4. Conflicting duplicate option quote (same contract/timestamp/quote_id, different bid/ask) fails closed
    c_conf_1 = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=2.80,
        ask=3.00,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:31Z"),
        quote_id="c_dup",
    )
    c_conf_2 = OptionQuoteSnapshot(
        contract=call_spec,
        quote_timestamp_utc=q_ts,
        bid=3.00,
        ask=3.20,
        bid_size=20,
        ask_size=20,
        clock_semantics="prospective_local_receipt",
        local_receipt_utc=_dt("2026-10-14T19:59:36Z"),
        quote_id="c_dup",
    )
    row_conf_a = build_event_feature_row(
        ev_prosp,
        prior_bar=pb_prosp,
        entry_bar=eb_prosp,
        option_quotes=(c_conf_1, c_conf_2, p_single),
        spot_observations=(spot_prosp,),
        config=cfg_prosp,
    )
    row_conf_b = build_event_feature_row(
        ev_prosp,
        prior_bar=pb_prosp,
        entry_bar=eb_prosp,
        option_quotes=(c_conf_2, c_conf_1, p_single),
        spot_observations=(spot_prosp,),
        config=cfg_prosp,
    )
    assert row_conf_a.options_status == "conflicting_option_quote"
    assert row_conf_b.options_status == "conflicting_option_quote"
    assert row_conf_a.eligible_arm_b is False
    assert canonical_json_bytes(row_conf_a.to_dict()) == canonical_json_bytes(row_conf_b.to_dict())
