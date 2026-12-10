"""Canonical synthetic acceptance and regression fixtures matching PLAN.md Section 1."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from market_predictor.catalyst_model_lab.schemas import (
    CorporateAction,
    EarningsEvent,
    FeatureConfig,
    HeadlineRevision,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)


@dataclass(frozen=True, slots=True)
class SyntheticCase:
    """One self-contained synthetic acceptance/regression test case."""

    name: str
    description: str
    event: EarningsEvent
    prior_bar: UnderlyingBar | None
    entry_bar: UnderlyingBar | None
    option_quotes: tuple[OptionQuoteSnapshot, ...]
    spot_observations: tuple[UnderlyingSpotObservation, ...]
    corporate_actions: tuple[CorporateAction, ...]
    vix_observation: VixObservation | None
    config: FeatureConfig = FeatureConfig()


def _dt(iso_str: str) -> datetime:
    return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(UTC)


def _std_pair(
    ticker: str,
    expiry: date,
    strike: float,
    quote_utc: datetime,
    *,
    call_bid: float = 2.90,
    call_ask: float = 3.10,
    put_bid: float = 2.90,
    put_ask: float = 3.10,
    bid_size: int = 25,
    ask_size: int = 25,
    multiplier: int = 100,
    is_standard: bool = True,
    is_adjusted: bool = False,
    share_unit_basis: str = "raw_as_traded",
    source_type: str = "raw_two_sided_quote",
    clock_semantics: str = "historical_exchange_time_diagnostic",
    local_receipt_utc: datetime | None = None,
    quote_id_prefix: str = "q",
) -> tuple[OptionQuoteSnapshot, OptionQuoteSnapshot]:
    exp_tag = expiry.strftime("%y%m%d")
    k_tag = f"{int(round(strike * 1000)):08d}"
    call_spec = OptionContractSpec(
        contract_symbol=f"{ticker}{exp_tag}C{k_tag}",
        underlying_ticker=ticker,
        expiration_date=expiry,
        option_type="call",
        strike=strike,
        multiplier=multiplier,
        is_standard=is_standard,
        is_adjusted=is_adjusted,
        share_unit_basis=share_unit_basis,  # type: ignore[arg-type]
    )
    put_spec = OptionContractSpec(
        contract_symbol=f"{ticker}{exp_tag}P{k_tag}",
        underlying_ticker=ticker,
        expiration_date=expiry,
        option_type="put",
        strike=strike,
        multiplier=multiplier,
        is_standard=is_standard,
        is_adjusted=is_adjusted,
        share_unit_basis=share_unit_basis,  # type: ignore[arg-type]
    )
    return (
        OptionQuoteSnapshot(
            contract=call_spec,
            quote_timestamp_utc=quote_utc,
            bid=call_bid,
            ask=call_ask,
            bid_size=bid_size,
            ask_size=ask_size,
            source_type=source_type,  # type: ignore[arg-type]
            clock_semantics=clock_semantics,  # type: ignore[arg-type]
            local_receipt_utc=local_receipt_utc,
            quote_id=f"{quote_id_prefix}_c",
        ),
        OptionQuoteSnapshot(
            contract=put_spec,
            quote_timestamp_utc=quote_utc,
            bid=put_bid,
            ask=put_ask,
            bid_size=bid_size,
            ask_size=ask_size,
            source_type=source_type,  # type: ignore[arg-type]
            clock_semantics=clock_semantics,  # type: ignore[arg-type]
            local_receipt_utc=local_receipt_utc,
            quote_id=f"{quote_id_prefix}_p",
        ),
    )


def build_codex_acceptance_cases() -> list[SyntheticCase]:
    """Build the complete frozen suite of Codex acceptance fixtures from PLAN.md Section 1.

    Note: 2026-10-14 (Wed) -> 2026-10-15 (Thu) is EDT (UTC-4):
      - prior close 2026-10-14 16:00 NY = 2026-10-14T20:00:00Z
      - closing 5m window = 2026-10-14T19:55:00Z .. 2026-10-14T20:00:00Z
      - entry open 2026-10-15 09:30 NY = 2026-10-15T13:30:00Z
      - decision cutoff 2026-10-15 09:35 NY = 2026-10-15T13:35:00Z
    """
    prior_day = date(2026, 10, 14)
    entry_day = date(2026, 10, 15)
    valid_expiry = date(2026, 10, 23)  # 8 calendar days after entry_day
    base_quote_ts = _dt("2026-10-14T19:59:30Z")
    base_release_ts = _dt("2026-10-14T20:05:00Z")
    base_confirm_ts = _dt("2026-10-14T20:06:00Z")

    def base_bars(open_px: float = 109.0, close_px: float = 100.0) -> tuple[UnderlyingBar, UnderlyingBar]:
        return (
            UnderlyingBar(
                ticker="ACME",
                session_date=prior_day,
                open_price=99.5,
                close_price=close_px,
                price_basis="raw_as_traded",
                price_feed="sip",
                close_available_at_utc=_dt("2026-10-14T20:01:00Z"),
            ),
            UnderlyingBar(
                ticker="ACME",
                session_date=entry_day,
                open_price=open_px,
                close_price=open_px + 1.0,
                price_basis="raw_as_traded",
                price_feed="sip",
                open_available_at_utc=_dt("2026-10-15T13:30:05Z"),
            ),
        )

    base_vix = VixObservation(
        session_date=prior_day,
        vix_close=18.0,
        vix3m_close=20.0,
        available_at_utc=_dt("2026-10-14T20:30:00Z"),
    )
    base_spot = UnderlyingSpotObservation(
        ticker="ACME",
        spot_timestamp_utc=_dt("2026-10-14T19:59:40Z"),
        spot_price=100.0,
        price_basis="raw_as_traded",
    )

    c1, p1 = _std_pair("ACME", valid_expiry, 100.0, base_quote_ts)
    pb_pos, eb_pos = base_bars(open_px=109.0)
    pb_neg, eb_neg = base_bars(open_px=97.0)

    cases: list[SyntheticCase] = [
        # 1. Exact numeric acceptance: +9% gap / 6% straddle = +1.50
        SyntheticCase(
            name="positive_gap_1p50",
            description="Spot=100, prior_close=100, call_mid=3, put_mid=3, open=109 -> 6%, +9%, +1.50.",
            event=EarningsEvent(
                event_id="fx_pos_1p50",
                issuer_id="cik:0000000001",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
                liquidity_bucket="large_cap",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 2. Exact numeric acceptance: -3% gap / 6% straddle = -0.50
        SyntheticCase(
            name="negative_gap_neg0p50",
            description="Spot=100, prior_close=100, call_mid=3, put_mid=3, open=97 -> 6%, -3%, -0.50.",
            event=EarningsEvent(
                event_id="fx_neg_0p50",
                issuer_id="cik:0000000001",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
                liquidity_bucket="large_cap",
            ),
            prior_bar=pb_neg,
            entry_bar=eb_neg,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 3. Timestamp equality at release (release coincides with close; quote at close rejected)
        SyntheticCase(
            name="timestamp_equality_at_release",
            description="Release at exact 16:00 NY close; quote at exact 16:00 NY close must be rejected.",
            event=EarningsEvent(
                event_id="fx_ts_eq",
                issuer_id="cik:0000000002",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=_dt("2026-10-14T20:00:00Z"),
                issuer_confirmation_utc=_dt("2026-10-14T20:01:00Z"),
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=_std_pair("ACME", valid_expiry, 100.0, _dt("2026-10-14T20:00:00Z")),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 4. Delayed receipt after open + 5m decision cutoff
        SyntheticCase(
            name="delayed_receipt_after_cutoff",
            description="Release overnight, but local receipt arrives at 09:36 NY (> 09:35 cutoff).",
            event=EarningsEvent(
                event_id="fx_delayed_receipt",
                issuer_id="cik:0000000003",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                local_receipt_utc=_dt("2026-10-15T13:36:00Z"),
                clock_semantics="prospective_local_receipt",
                catalyst_source="synthetic_stream",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 5. Post-release option quote
        SyntheticCase(
            name="post_release_quote",
            description="Option quote timestamp is strictly after first_public_release_utc.",
            event=EarningsEvent(
                event_id="fx_post_release_quote",
                issuer_id="cik:0000000004",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=_dt("2026-10-14T20:00:00Z"),
                issuer_confirmation_utc=_dt("2026-10-14T20:01:00Z"),
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=_std_pair("ACME", valid_expiry, 100.0, _dt("2026-10-14T20:00:01Z")),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 6. Wrong expiry (same day as entry or >14 calendar days)
        SyntheticCase(
            name="wrong_expiry",
            description="Only expiries on entry_date (0 DTE) and +21 days exist -> rejected.",
            event=EarningsEvent(
                event_id="fx_wrong_expiry",
                issuer_id="cik:0000000005",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(
                *_std_pair("ACME", entry_day, 100.0, base_quote_ts, quote_id_prefix="q0"),
                *_std_pair("ACME", date(2026, 11, 6), 100.0, base_quote_ts, quote_id_prefix="q21"),
            ),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 7. Wrong multiplier / adjusted contract
        SyntheticCase(
            name="wrong_multiplier_or_adjusted",
            description="Mini (multiplier=10) and adjusted contracts must be rejected.",
            event=EarningsEvent(
                event_id="fx_wrong_mult",
                issuer_id="cik:0000000006",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(
                *_std_pair("ACME", valid_expiry, 100.0, base_quote_ts, multiplier=10, quote_id_prefix="qm"),
                *_std_pair("ACME", valid_expiry, 100.0, base_quote_ts, is_adjusted=True, quote_id_prefix="qa"),
            ),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 8. Mismatched strikes (call at 100, put at 105)
        SyntheticCase(
            name="mismatched_strikes",
            description="Call exists only at 100 and put exists only at 105 -> rejected.",
            event=EarningsEvent(
                event_id="fx_mismatch_strike",
                issuer_id="cik:0000000007",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(
                _std_pair("ACME", valid_expiry, 100.0, base_quote_ts, quote_id_prefix="q100")[0],
                _std_pair("ACME", valid_expiry, 105.0, base_quote_ts, quote_id_prefix="q105")[1],
            ),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 9. Stale quote (outside 5m closing window) & crossed market
        SyntheticCase(
            name="stale_quote_outside_window",
            description="Option quotes at 15:50 NY (10 min before close) -> rejected as stale.",
            event=EarningsEvent(
                event_id="fx_stale_window",
                issuer_id="cik:0000000008",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=_std_pair("ACME", valid_expiry, 100.0, _dt("2026-10-14T19:50:00Z")),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        SyntheticCase(
            name="crossed_market",
            description="Bid > Ask on call leg -> rejected as crossed market.",
            event=EarningsEvent(
                event_id="fx_crossed",
                issuer_id="cik:0000000009",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=_std_pair(
                "ACME",
                valid_expiry,
                100.0,
                base_quote_ts,
                call_bid=3.20,
                call_ask=2.80,
                put_bid=3.20,
                put_ask=2.80,
            ),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 10. Missing put leg
        SyntheticCase(
            name="missing_put_leg",
            description="Only call leg quoted -> rejected as missing_put_leg.",
            event=EarningsEvent(
                event_id="fx_missing_put",
                issuer_id="cik:0000000010",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1,),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 11. Zero proxy
        SyntheticCase(
            name="zero_proxy",
            description="Zero bid/ask option quotes -> zero implied move proxy rejected.",
            event=EarningsEvent(
                event_id="fx_zero_proxy",
                issuer_id="cik:0000000011",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=_std_pair(
                "ACME",
                valid_expiry,
                100.0,
                base_quote_ts,
                call_bid=0.0,
                call_ask=0.0,
                put_bid=0.0,
                put_ask=0.0,
            ),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 12. Split-adjusted share units (2-for-1 split reconciled on raw bars)
        SyntheticCase(
            name="split_reconciled_raw_units",
            description="2-for-1 split ex on entry_day: prior raw close 100 -> reconciled 50; open 54.50 -> +9% gap.",
            event=EarningsEvent(
                event_id="fx_split_reconciled",
                issuer_id="cik:0000000012",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=UnderlyingBar(
                ticker="ACME",
                session_date=prior_day,
                open_price=99.0,
                close_price=100.0,
                price_basis="raw_as_traded",
                price_feed="sip",
            ),
            entry_bar=UnderlyingBar(
                ticker="ACME",
                session_date=entry_day,
                open_price=54.50,
                close_price=55.0,
                price_basis="raw_as_traded",
                price_feed="sip",
                open_available_at_utc=_dt("2026-10-15T13:30:05Z"),
            ),
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(
                CorporateAction(
                    ticker="ACME",
                    ex_date=entry_day,
                    action_type="split",
                    split_ratio=2.0,
                    reconciled=True,
                    description="2-for-1 forward stock split",
                ),
            ),
            vix_observation=base_vix,
        ),
        # 13. Holiday + Early Close (Day after Thanksgiving 2026-11-27 closes 13:00 NY = 18:00 UTC -> Mon 2026-11-30)
        SyntheticCase(
            name="early_close_black_friday_to_monday",
            description=(
                "2026-11-27 early close (13:00 NY / 18:00 UTC); option snapshot at 17:59:30 UTC "
                "(within 60s of predetermined 18:00 UTC anchor) accepted."
            ),
            event=EarningsEvent(
                event_id="fx_early_close",
                issuer_id="cik:0000000013",
                ticker="ACME",
                entry_session_date=date(2026, 11, 30),
                first_public_release_utc=_dt("2026-11-27T18:10:00Z"),
                issuer_confirmation_utc=_dt("2026-11-27T18:12:00Z"),
                catalyst_source="synthetic_wire",
            ),
            prior_bar=UnderlyingBar(
                ticker="ACME",
                session_date=date(2026, 11, 27),
                open_price=99.0,
                close_price=100.0,
                price_basis="raw_as_traded",
                price_feed="sip",
            ),
            entry_bar=UnderlyingBar(
                ticker="ACME",
                session_date=date(2026, 11, 30),
                open_price=109.0,
                close_price=110.0,
                price_basis="raw_as_traded",
                price_feed="sip",
                open_available_at_utc=_dt("2026-11-30T14:30:05Z"),
            ),
            option_quotes=_std_pair("ACME", date(2026, 12, 4), 100.0, _dt("2026-11-27T17:59:30Z")),
            spot_observations=(
                UnderlyingSpotObservation(
                    ticker="ACME",
                    spot_timestamp_utc=_dt("2026-11-27T17:59:40Z"),
                    spot_price=100.0,
                    price_basis="raw_as_traded",
                ),
            ),
            corporate_actions=(),
            vix_observation=VixObservation(
                session_date=date(2026, 11, 27),
                vix_close=15.0,
                vix3m_close=18.0,
            ),
        ),
        # 14. Revised headline (first unconfirmed headline at 20:05Z; confirming revision arrives AFTER cutoff)
        SyntheticCase(
            name="revised_headline_after_cutoff",
            description="Initial unconfirmed alert overnight; confirming revision arrives after 09:35 NY -> excluded.",
            event=EarningsEvent(
                event_id="fx_revised_late",
                issuer_id="cik:0000000014",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=_dt("2026-10-14T20:05:00Z"),
                issuer_confirmation_utc=None,
                catalyst_source="synthetic_wire",
                revisions=(
                    HeadlineRevision(
                        revision_id="rev1",
                        published_at_utc=_dt("2026-10-14T20:05:00Z"),
                        confirms_earnings_release=False,
                        headline="ACME shares volatile after close",
                    ),
                    HeadlineRevision(
                        revision_id="rev2",
                        published_at_utc=_dt("2026-10-14T20:05:00Z"),
                        updated_at_utc=_dt("2026-10-15T13:37:00Z"),
                        confirms_earnings_release=True,
                        headline="CORRECTED: ACME Q3 EPS $2.10 beats $1.90 estimate",
                    ),
                ),
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 15. Deterministic strike tie-breaking (spot=102.5, equidistant strikes 100 and 105 -> picks lower strike 100)
        SyntheticCase(
            name="deterministic_tie_break_lower_strike",
            description="Spot=102.5 with shared strikes 100 and 105 -> must choose lower strike 100.",
            event=EarningsEvent(
                event_id="fx_tie_break",
                issuer_id="cik:0000000015",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(
                *_std_pair(
                    "ACME", valid_expiry, 105.0, base_quote_ts, call_bid=2.4, call_ask=2.6, put_bid=4.9, put_ask=5.1, quote_id_prefix="q105"
                ),
                *_std_pair(
                    "ACME", valid_expiry, 100.0, base_quote_ts, call_bid=3.9, call_ask=4.1, put_bid=1.9, put_ask=2.1, quote_id_prefix="q100"
                ),
            ),
            spot_observations=(
                UnderlyingSpotObservation(
                    ticker="ACME",
                    spot_timestamp_utc=_dt("2026-10-14T19:59:40Z"),
                    spot_price=102.5,
                    price_basis="raw_as_traded",
                ),
            ),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 16. Stale relative to predetermined calendar close anchor (4 minutes before 20:00Z close -> rejected)
        SyntheticCase(
            name="stale_four_minutes_before_close_anchor",
            description=(
                "Legs and spot mutually synced at 19:56:00Z (4m before 20:00Z close) -> "
                "rejected (>60s from predetermined close anchor)."
            ),
            event=EarningsEvent(
                event_id="fx_stale_anchor_4m",
                issuer_id="cik:0000000016",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=_std_pair("ACME", valid_expiry, 100.0, _dt("2026-10-14T19:56:00Z")),
            spot_observations=(
                UnderlyingSpotObservation(
                    ticker="ACME",
                    spot_timestamp_utc=_dt("2026-10-14T19:56:00Z"),
                    spot_price=100.0,
                    price_basis="raw_as_traded",
                ),
            ),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 17. Genuine valid prospective local receipt control (all receipts non-null and <= cutoff)
        SyntheticCase(
            name="valid_prospective_local_receipt_control",
            description=(
                "Strict require_prospective_local_receipt=True with verified non-null local receipts "
                "on all inputs -> complete_all_arms."
            ),
            event=EarningsEvent(
                event_id="fx_prospective_ok",
                issuer_id="cik:0000000017",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                local_receipt_utc=_dt("2026-10-14T20:06:02Z"),
                clock_semantics="prospective_local_receipt",
                catalyst_source="synthetic_stream",
            ),
            prior_bar=UnderlyingBar(
                ticker="ACME",
                session_date=prior_day,
                open_price=99.5,
                close_price=100.0,
                price_basis="raw_as_traded",
                price_feed="sip",
                close_available_at_utc=_dt("2026-10-14T20:01:00Z"),
                clock_semantics="prospective_local_receipt",
                issuer_id="cik:0000000017",
            ),
            entry_bar=UnderlyingBar(
                ticker="ACME",
                session_date=entry_day,
                open_price=109.0,
                close_price=110.0,
                price_basis="raw_as_traded",
                price_feed="sip",
                open_available_at_utc=_dt("2026-10-15T13:30:05Z"),
                clock_semantics="prospective_local_receipt",
                issuer_id="cik:0000000017",
            ),
            option_quotes=_std_pair(
                "ACME",
                valid_expiry,
                100.0,
                base_quote_ts,
                clock_semantics="prospective_local_receipt",
                local_receipt_utc=_dt("2026-10-14T19:59:31Z"),
                quote_id_prefix="qprosp",
            ),
            spot_observations=(
                UnderlyingSpotObservation(
                    ticker="ACME",
                    spot_timestamp_utc=_dt("2026-10-14T19:59:40Z"),
                    spot_price=100.0,
                    price_basis="raw_as_traded",
                    clock_semantics="prospective_local_receipt",
                    local_receipt_utc=_dt("2026-10-14T19:59:41Z"),
                    issuer_id="cik:0000000017",
                ),
            ),
            corporate_actions=(),
            vix_observation=VixObservation(
                session_date=prior_day,
                vix_close=18.0,
                vix3m_close=20.0,
                available_at_utc=_dt("2026-10-14T20:30:00Z"),
                clock_semantics="prospective_local_receipt",
            ),
            config=FeatureConfig(require_prospective_local_receipt=True),
        ),
        # 18. Missing membership mapping
        SyntheticCase(
            name="missing_membership_mapping",
            description="Missing dated membership span -> excluded as unverified_membership.",
            event=EarningsEvent(
                event_id="fx_missing_membership",
                issuer_id="cik:0000000018",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
                membership_status="unverified_membership",
                is_xnys_member=False,
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 19. Expired membership span
        SyntheticCase(
            name="expired_membership_mapping",
            description="Expired dated membership span -> excluded as expired_membership_span.",
            event=EarningsEvent(
                event_id="fx_expired_membership",
                issuer_id="cik:0000000019",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=base_confirm_ts,
                catalyst_source="synthetic_wire",
                membership_status="expired_membership_span",
                is_xnys_member=False,
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
        # 20. Non-confirming earnings headline (preview / recap / scheduled-date headline)
        SyntheticCase(
            name="non_confirming_earnings_headline",
            description="Earnings preview/recap headline that does not confirm actual release -> rejected.",
            event=EarningsEvent(
                event_id="fx_non_confirming_headline",
                issuer_id="cik:0000000020",
                ticker="ACME",
                entry_session_date=entry_day,
                first_public_release_utc=base_release_ts,
                issuer_confirmation_utc=None,
                catalyst_source="synthetic_wire",
                is_confirmed_release=False,
                release_confirmation_basis="non_confirming_headline",
                revisions=(
                    HeadlineRevision(
                        revision_id="preview_1",
                        published_at_utc=base_release_ts,
                        confirms_earnings_release=False,
                        headline="Earnings Preview: What to Expect from ACME Q3 Results",
                    ),
                ),
            ),
            prior_bar=pb_pos,
            entry_bar=eb_pos,
            option_quotes=(c1, p1),
            spot_observations=(base_spot,),
            corporate_actions=(),
            vix_observation=base_vix,
        ),
    ]
    return cases


def serialize_synthetic_bundle(cases: list[SyntheticCase]) -> dict[str, Any]:
    """Serialize a list of SyntheticCase objects into a deterministic JSON-ready bundle."""
    return {
        "cases": [
            {
                "name": c.name,
                "description": c.description,
                "event": c.event.to_dict(),
                "prior_bar": c.prior_bar.to_dict() if c.prior_bar else None,
                "entry_bar": c.entry_bar.to_dict() if c.entry_bar else None,
                "option_quotes": [q.to_dict() for q in c.option_quotes],
                "spot_observations": [s.to_dict() for s in c.spot_observations],
                "corporate_actions": [a.to_dict() for a in c.corporate_actions],
                "vix_observation": c.vix_observation.to_dict() if c.vix_observation else None,
                "config": c.config.to_dict(),
            }
            for c in cases
        ]
    }
