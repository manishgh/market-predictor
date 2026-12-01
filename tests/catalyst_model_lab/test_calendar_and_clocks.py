"""Tests for XNYS holidays, early closes, strict pre-release clocks, receipts, and revised headlines."""

from __future__ import annotations

from datetime import UTC, date, datetime

from market_predictor.catalyst_model_lab.calendar_clock import (
    is_xnys_session,
    map_release_timestamp_to_entry_session,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.fixtures import _std_pair
from market_predictor.catalyst_model_lab.schemas import (
    EarningsEvent,
    EventFeatureRow,
    FeatureConfig,
    HeadlineRevision,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def test_thanksgiving_holiday_and_black_friday_early_close_calendar() -> None:
    # 2026-11-26 is US Thanksgiving (XNYS closed)
    assert not is_xnys_session(date(2026, 11, 26))
    assert is_xnys_session(date(2026, 11, 27))

    # Entry on Black Friday 2026-11-27 -> prior session skips holiday to Wed 2026-11-25
    win_bf = resolve_overnight_window(date(2026, 11, 27))
    assert win_bf.prior_session_date == date(2026, 11, 25)
    assert win_bf.prior_session_is_early_close is False
    assert win_bf.prior_session_close_utc == _dt("2026-11-25T21:00:00Z")  # 16:00 EST

    # Entry on Mon 2026-11-30 -> prior session is Black Friday 2026-11-27 (13:00 EST = 18:00 UTC early close)
    win_mon = resolve_overnight_window(date(2026, 11, 30))
    assert win_mon.prior_session_date == date(2026, 11, 27)
    assert win_mon.prior_session_is_early_close is True
    assert win_mon.prior_session_close_utc == _dt("2026-11-27T18:00:00Z")
    assert win_mon.option_window_start_utc == _dt("2026-11-27T17:55:00Z")
    assert win_mon.entry_session_open_utc == _dt("2026-11-30T14:30:00Z")
    assert win_mon.decision_cutoff_utc == _dt("2026-11-30T14:35:00Z")

    # Holiday release on Thanksgiving maps cleanly to Black Friday entry session
    mapped_day, tag = map_release_timestamp_to_entry_session(_dt("2026-11-26T15:00:00Z"))
    assert mapped_day == date(2026, 11, 27)
    assert tag == "overnight_non_trading_day"


def test_invalid_xnys_session_returns_known_excluded_status() -> None:
    ev = EarningsEvent(
        event_id="hol_invalid",
        issuer_id="cik:1",
        ticker="ACME",
        entry_session_date=date(2026, 11, 26),  # Thanksgiving holiday
        first_public_release_utc=_dt("2026-11-25T21:10:00Z"),
        issuer_confirmation_utc=_dt("2026-11-25T21:11:00Z"),
        catalyst_source="test",
    )
    row = build_event_feature_row(ev, prior_bar=None, entry_bar=None)
    assert row.event_status == "invalid_xnys_session"
    assert row.row_status == "excluded_event:invalid_xnys_session"
    assert not row.eligible_arm_a


def test_release_coinciding_with_close_requires_strict_pre_release_quote_and_spot() -> None:
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    expiry = date(2026, 10, 23)
    close_ts = _dt("2026-10-14T20:00:00Z")

    ev = EarningsEvent(
        event_id="eq_release_strict",
        issuer_id="cik:2",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=close_ts,
        issuer_confirmation_utc=_dt("2026-10-14T20:01:00Z"),
        catalyst_source="test",
    )
    pb = UnderlyingBar("ACME", prior_day, 99.0, 100.0)
    eb = UnderlyingBar("ACME", entry_day, 109.0, 110.0)

    # Quote at 19:59:59Z (strictly before 20:00:00Z) + spot at 19:59:59Z -> ACCEPTED
    row_ok = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", expiry, 100.0, _dt("2026-10-14T19:59:59Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:59Z"), 100.0),),
    )
    assert row_ok.options_status == "valid"

    # Spot at exact 20:00:00Z == release -> REJECTED
    row_spot_eq = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=_std_pair("ACME", expiry, 100.0, _dt("2026-10-14T19:59:59Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", close_ts, 100.0),),
    )
    assert row_spot_eq.options_status == "spot_timestamp_equals_release"


def test_prospective_receipt_policy_and_retrospective_timestamp_rejection() -> None:
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    expiry = date(2026, 10, 23)
    pb = UnderlyingBar("ACME", prior_day, 99.0, 100.0)
    eb = UnderlyingBar("ACME", entry_day, 109.0, 110.0)

    ev_diag = EarningsEvent(
        event_id="diag_clock",
        issuer_id="cik:3",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
        clock_semantics="historical_exchange_time_diagnostic",
    )
    row_req = build_event_feature_row(
        ev_diag,
        prior_bar=pb,
        entry_bar=eb,
        config=FeatureConfig(require_prospective_local_receipt=True),
    )
    assert row_req.event_status == "missing_prospective_local_receipt"

    ev_retro = EarningsEvent(
        event_id="retro_clock",
        issuer_id="cik:4",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
        clock_semantics="retrospective_download_timestamp",
    )
    row_retro = build_event_feature_row(ev_retro, prior_bar=pb, entry_bar=eb)
    assert row_retro.event_status == "retrospective_timestamp_prohibited"

    # Retrospective download timestamp on option quote is always rejected
    q_retro = _std_pair(
        "ACME",
        expiry,
        100.0,
        _dt("2026-10-14T19:59:30Z"),
        clock_semantics="retrospective_download_timestamp",
    )
    row_q_retro = build_event_feature_row(
        ev_diag,
        prior_bar=pb,
        entry_bar=eb,
        option_quotes=q_retro,
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:30Z"), 100.0),),
    )
    assert row_q_retro.options_status == "retrospective_timestamp_prohibited"


def test_revised_headline_earliest_release_pins_pre_release_barrier() -> None:
    """An earlier initial headline at 19:58Z blocks a quote at 19:59Z even if revised at 20:05Z."""
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    expiry = date(2026, 10, 23)
    ev = EarningsEvent(
        event_id="rev_leak_guard",
        issuer_id="cik:5",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:05:00Z"),
        catalyst_source="test",
        revisions=(
            HeadlineRevision(
                revision_id="early_leak",
                published_at_utc=_dt("2026-10-14T19:58:00Z"),
                confirms_earnings_release=False,
                headline="Preliminary numbers leaked before close",
            ),
            HeadlineRevision(
                revision_id="revised_after_close",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                confirms_earnings_release=True,
                headline="Official Q3 earnings release",
            ),
        ),
    )
    row = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", entry_day, 109.0, 110.0),
        option_quotes=_std_pair("ACME", expiry, 100.0, _dt("2026-10-14T19:59:00Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:59:00Z"), 100.0),),
    )
    # Earliest public release was 19:58Z (< 20:00Z prior close) -> not an overnight release AND quote is post-release!
    assert row.event_status == "release_before_prior_close"
    assert row.options_status == "post_release_quote"


def test_predetermined_close_anchor_rejects_4min_before_regular_and_early_close() -> None:
    """Codex finding (1): with no supplied anchor, close-4min quotes & spot MUST be rejected (>60s from close)."""
    # Regular session: 2026-10-14 closes 20:00Z -> 19:56Z is 240s before predetermined close anchor
    ev_reg = EarningsEvent(
        event_id="anchor_reg_4m",
        issuer_id="cik:100",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
    )
    row_reg = build_event_feature_row(
        ev_reg,
        prior_bar=UnderlyingBar("ACME", date(2026, 10, 14), 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", date(2026, 10, 15), 109.0, 110.0),
        option_quotes=_std_pair("ACME", date(2026, 10, 23), 100.0, _dt("2026-10-14T19:56:00Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:56:00Z"), 100.0),),
    )
    assert row_reg.predetermined_close_anchor_utc == "2026-10-14T20:00:00+00:00"
    assert row_reg.options_status == "stale_relative_to_observation_anchor"
    assert not row_reg.eligible_arm_b

    # Early close: Black Friday 2026-11-27 closes 18:00Z -> 17:56Z is 240s before predetermined close anchor
    ev_early = EarningsEvent(
        event_id="anchor_early_4m",
        issuer_id="cik:101",
        ticker="ACME",
        entry_session_date=date(2026, 11, 30),
        first_public_release_utc=_dt("2026-11-27T18:10:00Z"),
        issuer_confirmation_utc=_dt("2026-11-27T18:11:00Z"),
        catalyst_source="test",
    )
    row_early = build_event_feature_row(
        ev_early,
        prior_bar=UnderlyingBar("ACME", date(2026, 11, 27), 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", date(2026, 11, 30), 109.0, 110.0),
        option_quotes=_std_pair("ACME", date(2026, 12, 4), 100.0, _dt("2026-11-27T17:56:00Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-11-27T17:56:00Z"), 100.0),),
    )
    assert row_early.predetermined_close_anchor_utc == "2026-11-27T18:00:00+00:00"
    assert row_early.options_status == "stale_relative_to_observation_anchor"
    assert not row_early.eligible_arm_b

    # Exact-close release (20:00:00Z) with quotes at 19:58:59Z (61s before anchor) -> rejected
    ev_exact_stale = EarningsEvent(
        event_id="exact_close_61s",
        issuer_id="cik:102",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=_dt("2026-10-14T20:00:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:01:00Z"),
        catalyst_source="test",
    )
    row_exact_61 = build_event_feature_row(
        ev_exact_stale,
        prior_bar=UnderlyingBar("ACME", date(2026, 10, 14), 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", date(2026, 10, 15), 109.0, 110.0),
        option_quotes=_std_pair("ACME", date(2026, 10, 23), 100.0, _dt("2026-10-14T19:58:59Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:58:59Z"), 100.0),),
    )
    assert row_exact_61.options_status == "stale_relative_to_observation_anchor"


def test_prospective_local_receipt_null_late_inverted_and_valid_control() -> None:
    """Codex finding (2): prospective_local_receipt with null or late actual receipts MUST fail closed."""
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    expiry = date(2026, 10, 23)
    cfg = FeatureConfig(require_prospective_local_receipt=True)
    q_ts = _dt("2026-10-14T19:59:30Z")
    s_ts = _dt("2026-10-14T19:59:40Z")

    def mk_inputs(
        *,
        ev_rcpt: datetime | None = _dt("2026-10-14T20:06:02Z"),
        call_rcpt: datetime | None = _dt("2026-10-14T19:59:31Z"),
        put_rcpt: datetime | None = _dt("2026-10-14T19:59:31Z"),
        spot_rcpt: datetime | None = _dt("2026-10-14T19:59:41Z"),
        pb_avail: datetime | None = _dt("2026-10-14T20:01:00Z"),
        eb_avail: datetime | None = _dt("2026-10-15T13:30:05Z"),
        vix_avail: datetime | None = _dt("2026-10-14T20:30:00Z"),
    ) -> EventFeatureRow:
        ev = EarningsEvent(
            event_id="prosp_case",
            issuer_id="cik:200",
            ticker="ACME",
            entry_session_date=entry_day,
            first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
            issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
            local_receipt_utc=ev_rcpt,
            clock_semantics="prospective_local_receipt",
            catalyst_source="stream",
        )
        pb = UnderlyingBar(
            "ACME",
            prior_day,
            99.0,
            100.0,
            close_available_at_utc=pb_avail,
            clock_semantics="prospective_local_receipt",
            issuer_id="cik:200",
        )
        eb = UnderlyingBar(
            "ACME",
            entry_day,
            109.0,
            110.0,
            open_available_at_utc=eb_avail,
            clock_semantics="prospective_local_receipt",
            issuer_id="cik:200",
        )
        c_q = _std_pair("ACME", expiry, 100.0, q_ts, clock_semantics="prospective_local_receipt", local_receipt_utc=call_rcpt)[0]
        p_q = _std_pair("ACME", expiry, 100.0, q_ts, clock_semantics="prospective_local_receipt", local_receipt_utc=put_rcpt)[1]
        spot = UnderlyingSpotObservation(
            "ACME",
            s_ts,
            100.0,
            clock_semantics="prospective_local_receipt",
            local_receipt_utc=spot_rcpt,
            issuer_id="cik:200",
        )
        vix = VixObservation(
            prior_day,
            18.0,
            20.0,
            available_at_utc=vix_avail,
            clock_semantics="prospective_local_receipt",
        )
        return build_event_feature_row(
            ev, prior_bar=pb, entry_bar=eb, option_quotes=(c_q, p_q), spot_observations=(spot,), vix_observation=vix, config=cfg
        )

    # 1. Genuine valid prospective control -> passes all arms
    ok = mk_inputs()
    assert ok.row_status == "complete_all_arms"
    assert ok.eligible_arm_a and ok.eligible_arm_b and ok.eligible_arm_c and ok.eligible_arm_d

    # 2. All null actual receipts (exact bug from Codex finding 2) -> FAILS CLOSED on every input!
    all_null = mk_inputs(ev_rcpt=None, call_rcpt=None, put_rcpt=None, spot_rcpt=None, pb_avail=None, eb_avail=None, vix_avail=None)
    assert all_null.event_status == "missing_prospective_local_receipt"
    assert all_null.gap_status == "missing_prospective_bar_availability"
    assert all_null.options_status == "missing_prospective_local_receipt"
    assert all_null.vix_status == "missing_prospective_vix_availability"
    assert not all_null.eligible_arm_a and not all_null.eligible_arm_b and not all_null.eligible_arm_c

    # 3. Null receipt on only call leg -> fails options
    null_call = mk_inputs(call_rcpt=None)
    assert null_call.options_status == "missing_call_leg"
    assert not null_call.eligible_arm_b

    # 4. Null receipt on spot -> fails options
    null_spot = mk_inputs(spot_rcpt=None)
    assert null_spot.options_status == "missing_prospective_local_receipt"
    assert not null_spot.eligible_arm_b

    # 5. Late quote receipt (> 13:35:00Z decision cutoff) -> delayed_quote_receipt
    late_q = mk_inputs(call_rcpt=_dt("2026-10-15T13:36:00Z"), put_rcpt=_dt("2026-10-15T13:36:00Z"))
    assert late_q.options_status == "delayed_quote_receipt"
    assert not late_q.eligible_arm_b

    # 6. Late spot receipt (> cutoff) -> delayed_spot_receipt
    late_s = mk_inputs(spot_rcpt=_dt("2026-10-15T13:36:00Z"))
    assert late_s.options_status == "delayed_spot_receipt"
    assert not late_s.eligible_arm_b

    # 7. Inverted receipt clock (receipt earlier than quote timestamp) -> invalid_quote_receipt_clock
    inv_q = mk_inputs(call_rcpt=_dt("2026-10-14T19:59:00Z"), put_rcpt=_dt("2026-10-14T19:59:00Z"))
    assert inv_q.options_status == "invalid_quote_receipt_clock"
    assert not inv_q.eligible_arm_b

    # 8. Late VIX availability -> vix_unavailable_at_cutoff
    late_vix = mk_inputs(vix_avail=_dt("2026-10-15T13:36:00Z"))
    assert late_vix.vix_status == "vix_unavailable_at_cutoff"
    assert not late_vix.eligible_arm_c


def test_predetermined_close_anchor_rejects_stale_override_on_regular_and_early_closes() -> None:
    """Codex residual (1): event.observation_anchor_utc cannot override the frozen calendar close anchor."""
    # Regular session (2026-10-14 closes 20:00Z): stale override at close - 4m (19:56Z) MUST fail closed
    ev_reg_override = EarningsEvent(
        event_id="anchor_reg_override_4m",
        issuer_id="cik:110",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
        observation_anchor_utc=_dt("2026-10-14T19:56:00Z"),
    )
    row_reg = build_event_feature_row(
        ev_reg_override,
        prior_bar=UnderlyingBar("ACME", date(2026, 10, 14), 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", date(2026, 10, 15), 109.0, 110.0),
        option_quotes=_std_pair("ACME", date(2026, 10, 23), 100.0, _dt("2026-10-14T19:56:00Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-10-14T19:56:00Z"), 100.0),),
    )
    assert row_reg.predetermined_close_anchor_utc == "2026-10-14T20:00:00+00:00"
    assert row_reg.options_status == "mismatched_observation_anchor"
    assert row_reg.eligible_arm_b is False

    # Early close (Black Friday 2026-11-27 closes 18:00Z): stale override at close - 4m (17:56Z) MUST fail closed
    ev_early_override = EarningsEvent(
        event_id="anchor_early_override_4m",
        issuer_id="cik:111",
        ticker="ACME",
        entry_session_date=date(2026, 11, 30),
        first_public_release_utc=_dt("2026-11-27T18:10:00Z"),
        issuer_confirmation_utc=_dt("2026-11-27T18:11:00Z"),
        catalyst_source="test",
        observation_anchor_utc=_dt("2026-11-27T17:56:00Z"),
    )
    row_early = build_event_feature_row(
        ev_early_override,
        prior_bar=UnderlyingBar("ACME", date(2026, 11, 27), 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", date(2026, 11, 30), 109.0, 110.0),
        option_quotes=_std_pair("ACME", date(2026, 12, 4), 100.0, _dt("2026-11-27T17:56:00Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-11-27T17:56:00Z"), 100.0),),
    )
    assert row_early.predetermined_close_anchor_utc == "2026-11-27T18:00:00+00:00"
    assert row_early.options_status == "mismatched_observation_anchor"
    assert row_early.eligible_arm_b is False

    # Explicit matching anchor on early close (18:00Z) with fresh quotes -> accepted
    ev_early_match = EarningsEvent(
        event_id="anchor_early_match",
        issuer_id="cik:112",
        ticker="ACME",
        entry_session_date=date(2026, 11, 30),
        first_public_release_utc=_dt("2026-11-27T18:10:00Z"),
        issuer_confirmation_utc=_dt("2026-11-27T18:11:00Z"),
        catalyst_source="test",
        observation_anchor_utc=_dt("2026-11-27T18:00:00Z"),
    )
    row_early_ok = build_event_feature_row(
        ev_early_match,
        prior_bar=UnderlyingBar("ACME", date(2026, 11, 27), 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", date(2026, 11, 30), 109.0, 110.0),
        option_quotes=_std_pair("ACME", date(2026, 12, 4), 100.0, _dt("2026-11-27T17:59:30Z")),
        spot_observations=(UnderlyingSpotObservation("ACME", _dt("2026-11-27T17:59:40Z"), 100.0),),
    )
    assert row_early_ok.options_status == "valid"
    assert row_early_ok.eligible_arm_b is True


def test_revision_level_causal_confirmation_lineage() -> None:
    """Codex residual (2): strict revision-level receipt causality, no event-receipt fallback, censor late/invalid revisions."""
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    pb = UnderlyingBar(
        "ACME",
        prior_day,
        99.0,
        100.0,
        close_available_at_utc=_dt("2026-10-14T20:01:00Z"),
        clock_semantics="prospective_local_receipt",
        issuer_id="cik:210",
    )
    eb = UnderlyingBar(
        "ACME",
        entry_day,
        109.0,
        110.0,
        open_available_at_utc=_dt("2026-10-15T13:30:05Z"),
        clock_semantics="prospective_local_receipt",
        issuer_id="cik:210",
    )
    cfg = FeatureConfig(require_prospective_local_receipt=True)

    # 1. Exact Codex probe: revision pub 20:05, upd 20:20, rcpt 20:05 (< upd!) + event local_receipt after cutoff (13:40)
    ev_codex_probe = EarningsEvent(
        event_id="rev_codex_probe",
        issuer_id="cik:210",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:05:00Z"),
        local_receipt_utc=_dt("2026-10-15T13:40:00Z"),
        clock_semantics="prospective_local_receipt",
        catalyst_source="stream",
        revisions=(
            HeadlineRevision(
                revision_id="r_inv",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                updated_at_utc=_dt("2026-10-14T20:20:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:05:00Z"),
                confirms_earnings_release=True,
            ),
        ),
    )
    row_probe = build_event_feature_row(ev_codex_probe, prior_bar=pb, entry_bar=eb, config=cfg)
    assert row_probe.event_status == "invalid_event_receipt_clock"
    assert row_probe.eligible_arm_a is False

    # 2. Invalid-only revision (rcpt < upd) without event receipt
    ev_inv_only = EarningsEvent(
        event_id="rev_invalid_only",
        issuer_id="cik:210",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=None,
        local_receipt_utc=None,
        clock_semantics="prospective_local_receipt",
        catalyst_source="stream",
        revisions=(
            HeadlineRevision(
                revision_id="r_inv_only",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                updated_at_utc=_dt("2026-10-14T20:20:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:10:00Z"),
                confirms_earnings_release=True,
            ),
        ),
    )
    row_inv = build_event_feature_row(ev_inv_only, prior_bar=pb, entry_bar=eb, config=cfg)
    assert row_inv.event_status == "invalid_event_receipt_clock"
    assert row_inv.eligible_arm_a is False

    # 3. Missing revision receipt: generic earlier event.local_receipt_utc CANNOT confer knowledge of later revision!
    ev_no_rev_rcpt = EarningsEvent(
        event_id="rev_missing_rcpt",
        issuer_id="cik:210",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:20:00Z"),
        local_receipt_utc=_dt("2026-10-14T20:06:00Z"),
        clock_semantics="prospective_local_receipt",
        catalyst_source="stream",
        revisions=(
            HeadlineRevision(
                revision_id="r_no_rcpt",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                updated_at_utc=_dt("2026-10-14T20:20:00Z"),
                local_receipt_utc=None,
                confirms_earnings_release=True,
            ),
        ),
    )
    row_no_rcpt = build_event_feature_row(ev_no_rev_rcpt, prior_bar=pb, entry_bar=eb, config=cfg)
    assert row_no_rcpt.event_status == "missing_prospective_local_receipt"
    assert row_no_rcpt.eligible_arm_a is False

    # 4. Genuine valid earlier confirming revision + later INVALID revision -> earlier valid confirmation survives!
    ev_valid_plus_invalid = EarningsEvent(
        event_id="rev_valid_then_invalid",
        issuer_id="cik:210",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=None,
        local_receipt_utc=_dt("2026-10-14T20:06:00Z"),
        clock_semantics="prospective_local_receipt",
        catalyst_source="stream",
        revisions=(
            HeadlineRevision(
                revision_id="r_valid_1",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:06:00Z"),
                confirms_earnings_release=True,
            ),
            HeadlineRevision(
                revision_id="r_invalid_2",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                updated_at_utc=_dt("2026-10-14T20:20:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:05:00Z"),
                confirms_earnings_release=True,
            ),
        ),
    )
    row_v_inv = build_event_feature_row(ev_valid_plus_invalid, prior_bar=pb, entry_bar=eb, config=cfg)
    assert row_v_inv.event_status == "eligible_window"
    assert row_v_inv.confirmation_available_utc == "2026-10-14T20:06:00+00:00"
    assert row_v_inv.eligible_arm_a is True

    # 5. Genuine valid earlier confirming revision + later LATE revision (> decision cutoff) -> earlier survives!
    ev_valid_plus_late = EarningsEvent(
        event_id="rev_valid_then_late",
        issuer_id="cik:210",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=None,
        local_receipt_utc=None,
        clock_semantics="prospective_local_receipt",
        catalyst_source="stream",
        revisions=(
            HeadlineRevision(
                revision_id="r_valid_1",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:06:00Z"),
                confirms_earnings_release=True,
            ),
            HeadlineRevision(
                revision_id="r_late_2",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                updated_at_utc=_dt("2026-10-15T13:40:00Z"),
                local_receipt_utc=_dt("2026-10-15T13:40:05Z"),
                confirms_earnings_release=True,
            ),
        ),
    )
    row_v_late = build_event_feature_row(ev_valid_plus_late, prior_bar=pb, entry_bar=eb, config=cfg)
    assert row_v_late.event_status == "eligible_window"
    assert row_v_late.confirmation_available_utc == "2026-10-14T20:06:00+00:00"
    assert row_v_late.eligible_arm_a is True

    # 6. Event-level envelope receipt strictly after decision cutoff rejects even if a revision is earlier
    ev_late_envelope = EarningsEvent(
        event_id="rev_late_envelope",
        issuer_id="cik:210",
        ticker="ACME",
        entry_session_date=entry_day,
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=None,
        local_receipt_utc=_dt("2026-10-15T13:40:00Z"),
        clock_semantics="prospective_local_receipt",
        catalyst_source="stream",
        revisions=(
            HeadlineRevision(
                revision_id="r_valid_1",
                published_at_utc=_dt("2026-10-14T20:05:00Z"),
                local_receipt_utc=_dt("2026-10-14T20:06:00Z"),
                confirms_earnings_release=True,
            ),
        ),
    )
    row_env = build_event_feature_row(ev_late_envelope, prior_bar=pb, entry_bar=eb, config=cfg)
    assert row_env.event_status == "delayed_receipt_after_cutoff"
    assert row_env.eligible_arm_a is False
