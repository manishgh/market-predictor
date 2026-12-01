"""Tests for share-unit reconciliation, corporate actions, open availability, and VIX/VIX3M context."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

from market_predictor.catalyst_model_lab.fixtures import _std_pair
from market_predictor.catalyst_model_lab.schemas import (
    CorporateAction,
    EarningsEvent,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def _ev() -> EarningsEvent:
    return EarningsEvent(
        event_id="ca_vix_test",
        issuer_id="cik:99",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
        issuer_confirmation_utc=_dt("2026-10-14T20:06:00Z"),
        catalyst_source="test",
    )


def test_unreconciled_corporate_action_and_price_basis_mismatch_abort() -> None:
    ev = _ev()
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)

    # Mixed raw and split_adjusted bars -> abort
    row_mixed = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0, price_basis="raw_as_traded"),
        entry_bar=UnderlyingBar("ACME", entry_day, 54.5, 55.0, price_basis="split_adjusted"),
    )
    assert row_mixed.gap_status == "unreconciled_price_basis"
    assert row_mixed.signed_gap is None
    assert not row_mixed.eligible_arm_a

    # Unreconciled spin-off intervening between prior_close and entry_open -> abort
    row_spinoff = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0, price_basis="raw_as_traded"),
        entry_bar=UnderlyingBar("ACME", entry_day, 95.0, 96.0, price_basis="raw_as_traded"),
        corporate_actions=(
            CorporateAction(
                ticker="ACME",
                ex_date=entry_day,
                action_type="spin_off",
                reconciled=False,
            ),
        ),
    )
    assert row_spinoff.gap_status == "intervening_corporate_action_unreconciled"
    assert row_spinoff.signed_gap is None

    # Option raw quotes paired with retroactively split-adjusted spot -> abort options
    q_ts = _dt("2026-10-14T19:59:30Z")
    row_unit_mismatch = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0, price_basis="raw_as_traded"),
        entry_bar=UnderlyingBar("ACME", entry_day, 109.0, 110.0, price_basis="raw_as_traded"),
        option_quotes=_std_pair("ACME", date(2026, 10, 23), 100.0, q_ts, share_unit_basis="raw_as_traded"),
        spot_observations=(UnderlyingSpotObservation("ACME", q_ts, 50.0, price_basis="split_adjusted"),),
    )
    assert row_unit_mismatch.options_status == "option_spot_share_unit_mismatch"
    assert row_unit_mismatch.implied_move is None


def test_entry_open_unavailable_at_cutoff_rejected() -> None:
    ev = _ev()
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)

    # Open price arrives at 09:36 NY (after 09:35 NY cutoff) -> rejected
    row_late = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0),
        entry_bar=UnderlyingBar(
            "ACME",
            entry_day,
            109.0,
            110.0,
            open_available_at_utc=_dt("2026-10-15T13:36:00Z"),
        ),
    )
    assert row_late.gap_status == "entry_open_unavailable_at_cutoff"
    assert not row_late.eligible_arm_a

    # Claimed open availability BEFORE market open (09:29 NY) -> invalid clock
    row_early = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0),
        entry_bar=UnderlyingBar(
            "ACME",
            entry_day,
            109.0,
            110.0,
            open_available_at_utc=_dt("2026-10-15T13:29:00Z"),
        ),
    )
    assert row_early.gap_status == "invalid_open_availability_clock"


def test_vix_independent_missingness_and_prior_session_alignment() -> None:
    ev = _ev()
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    pb = UnderlyingBar("ACME", prior_day, 99.0, 100.0)
    eb = UnderlyingBar("ACME", entry_day, 109.0, 110.0)

    # Valid VIX/VIX3M with NO options -> eligible for Arm A & Arm C, NOT Arm B/D
    row_c_only = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        vix_observation=VixObservation(prior_day, vix_close=22.0, vix3m_close=20.0),
        no_quotes_reason="blocked_no_raw_quote_archive",
    )
    assert row_c_only.eligible_arm_a is True
    assert row_c_only.eligible_arm_b is False
    assert row_c_only.eligible_arm_c is True
    assert row_c_only.eligible_arm_d is False
    assert row_c_only.options_status == "blocked_no_raw_quote_archive"
    assert row_c_only.vix_status == "valid"
    assert row_c_only.row_status == "eligible_arms_ac_only"
    assert row_c_only.vix_term_ratio is not None
    assert row_c_only.signed_gap_x_vix_term_ratio is not None
    assert math.isclose(row_c_only.vix_term_ratio, 1.10, abs_tol=1e-12)
    assert math.isclose(row_c_only.signed_gap_x_vix_term_ratio, 0.099, abs_tol=1e-12)

    # Misaligned VIX session date (same day as entry = lookahead!) -> rejected
    row_lookahead = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        vix_observation=VixObservation(entry_day, vix_close=22.0, vix3m_close=20.0),
    )
    assert row_lookahead.vix_status == "misaligned_vix_session_date"
    assert row_lookahead.vix_term_ratio is None
    assert not row_lookahead.eligible_arm_c

    # Separate missingness: missing VIX only vs missing VIX3M only
    row_no_vix = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        vix_observation=VixObservation(prior_day, vix_close=None, vix3m_close=20.0),
    )
    assert row_no_vix.vix_status == "missing_vix"

    row_no_vix3m = build_event_feature_row(
        ev,
        prior_bar=pb,
        entry_bar=eb,
        vix_observation=VixObservation(prior_day, vix_close=20.0, vix3m_close=None),
    )
    assert row_no_vix3m.vix_status == "missing_vix3m"


def test_bar_ticker_and_issuer_identity_mismatches_rejected() -> None:
    """Codex finding (3): both prior_bar and entry_bar identity must match the event."""
    ev = _ev()
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    q_ts = _dt("2026-10-14T19:59:30Z")
    quotes = _std_pair("ACME", date(2026, 10, 23), 100.0, q_ts)
    spots = (UnderlyingSpotObservation("ACME", q_ts, 100.0),)

    # Change ONLY entry_bar.ticker to OTHER -> rejected
    row_bad_entry_tkr = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0),
        entry_bar=UnderlyingBar("OTHER", entry_day, 109.0, 110.0),
        option_quotes=quotes,
        spot_observations=spots,
    )
    assert row_bad_entry_tkr.gap_status == "entry_bar_ticker_mismatch"
    assert row_bad_entry_tkr.signed_gap is None
    assert not row_bad_entry_tkr.eligible_arm_a
    assert not row_bad_entry_tkr.eligible_arm_b

    # Change ONLY prior_bar.ticker to OTHER -> rejected
    row_bad_prior_tkr = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("OTHER", prior_day, 99.0, 100.0),
        entry_bar=UnderlyingBar("ACME", entry_day, 109.0, 110.0),
        option_quotes=quotes,
        spot_observations=spots,
    )
    assert row_bad_prior_tkr.gap_status == "prior_bar_ticker_mismatch"
    assert row_bad_prior_tkr.signed_gap is None
    assert not row_bad_prior_tkr.eligible_arm_a
    assert not row_bad_prior_tkr.eligible_arm_b

    # Issuer ID mismatch on prior_bar and entry_bar -> rejected
    row_bad_prior_id = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0, issuer_id="cik:WRONG"),
        entry_bar=UnderlyingBar("ACME", entry_day, 109.0, 110.0, issuer_id="cik:99"),
        option_quotes=quotes,
        spot_observations=spots,
    )
    assert row_bad_prior_id.gap_status == "prior_bar_issuer_mismatch"
    assert not row_bad_prior_id.eligible_arm_a

    row_bad_entry_id = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", prior_day, 99.0, 100.0, issuer_id="cik:99"),
        entry_bar=UnderlyingBar("ACME", entry_day, 109.0, 110.0, issuer_id="cik:WRONG"),
        option_quotes=quotes,
        spot_observations=spots,
    )
    assert row_bad_entry_id.gap_status == "entry_bar_issuer_mismatch"
    assert not row_bad_entry_id.eligible_arm_a
