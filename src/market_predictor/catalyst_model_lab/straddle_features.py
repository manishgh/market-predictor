"""Deterministic as-of pre-release straddle proxy, overnight gap, and VIX regime feature builder.

Implements PLAN.md Section 1 (items 2-6) and Codex acceptance/review criteria:
- Predetermined XNYS calendar close anchor (including early closes and exact-close release handling).
- Strict non-null prospective local receipt & decision-availability validation across all required inputs.
- Strict prior/entry bar ticker and issuer identity validation against the event.
- Explicit separation of verified membership/identity/confirmation from unverified proxies and
  diagnostic gap/VIX coverage from evidence-qualified executable arms.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

from market_predictor.catalyst_model_lab.calendar_clock import (
    OvernightEventWindow,
    is_xnys_session,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.hashing import json_sha256
from market_predictor.catalyst_model_lab.schemas import (
    SUPPORTED_SPOT_SOURCE_TYPES,
    CorporateAction,
    EarningsEvent,
    EventFeatureRow,
    FeatureConfig,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)


def _is_finite_positive(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0.0


def _effective_membership_status(event: EarningsEvent) -> str:
    if not event.is_xnys_member and event.membership_status == "verified_member":
        return "not_member"
    return event.membership_status


def _evaluate_event_timing(
    event: EarningsEvent,
    window: OvernightEventWindow,
    config: FeatureConfig,
) -> tuple[str, datetime, datetime | None, bool]:
    """Resolve earliest public release, revision-level causal confirmation lineage, and event eligibility.

    Role of `event.local_receipt_utc` vs `HeadlineRevision.local_receipt_utc`:
    - When `event.revisions` is empty, `event.local_receipt_utc` is the event's sole local receipt timestamp
      (required non-null and `>= max(first_release, issuer_confirmation_utc)` in prospective mode).
    - When `event.revisions` is non-empty, confirmation is evaluated causally at the revision level:
      * Each confirming revision `r` has content timestamp `max(r.published_at_utc, r.updated_at_utc)`.
      * A revision's `local_receipt_utc` cannot precede its own publication or update timestamp.
      * A generic earlier `event.local_receipt_utc` NEVER substitutes for a missing `r.local_receipt_utc`.
      * Unusable confirming revisions (missing receipt in prospective mode, inverted clock, or late after
        decision cutoff) are censored without discarding an earlier valid confirming revision.
      * If `event.local_receipt_utc` is also provided alongside revisions, it acts strictly as an
        event-envelope receipt floor (must be `>= first_release` and `<= decision_cutoff_utc`).
    """
    first_release = event.first_public_release_utc
    if event.revisions:
        earliest_rev_pub = min(r.published_at_utc for r in event.revisions)
        if earliest_rev_pub < first_release:
            first_release = earliest_rev_pub

    diagnostic_overnight_window = window.prior_session_close_utc <= first_release < window.entry_session_open_utc

    enforce_prospective = config.require_prospective_local_receipt or (event.clock_semantics == "prospective_local_receipt")

    # 1. Prohibited retrospective clock or missing prospective declaration
    if event.clock_semantics == "retrospective_download_timestamp":
        return "retrospective_timestamp_prohibited", first_release, None, diagnostic_overnight_window

    if config.require_prospective_local_receipt and event.clock_semantics != "prospective_local_receipt":
        return "missing_prospective_local_receipt", first_release, None, diagnostic_overnight_window

    # 2. Event window bounds
    if first_release < window.prior_session_close_utc:
        return "release_before_prior_close", first_release, None, diagnostic_overnight_window

    if first_release >= window.entry_session_open_utc:
        return "release_at_or_after_entry_open", first_release, None, diagnostic_overnight_window

    # 3. Verified dated membership and permanent issuer identity
    eff_mem = _effective_membership_status(event)
    if config.require_verified_identity_and_membership:
        if eff_mem == "not_member":
            return "not_xnys_member", first_release, None, diagnostic_overnight_window
        if eff_mem == "expired_membership_span":
            return "expired_membership_span", first_release, None, diagnostic_overnight_window
        if eff_mem != "verified_member":
            return "unverified_membership", first_release, None, diagnostic_overnight_window
        if event.issuer_id_status == "expired_identity_mapping":
            return "expired_identity_mapping", first_release, None, diagnostic_overnight_window
        if event.issuer_id_status != "verified_permanent_id":
            return "unverified_issuer_identity", first_release, None, diagnostic_overnight_window

    # 4. Release confirmation basis (strict allowlist: only explicit independent_issuer_confirmation qualifies)
    if config.require_independent_release_confirmation:
        if event.release_confirmation_basis == "non_confirming_headline":
            return "non_confirming_earnings_headline", first_release, None, diagnostic_overnight_window
        if event.release_confirmation_basis == "calendar_only_unconfirmed":
            return "unconfirmed_release", first_release, None, diagnostic_overnight_window
        if event.release_confirmation_basis == "news_proxy_only":
            return "unverified_news_proxy_only", first_release, None, diagnostic_overnight_window
        if event.release_confirmation_basis != "independent_issuer_confirmation":
            return "unverified_release_confirmation_basis", first_release, None, diagnostic_overnight_window

    # 5. Revision-level vs event-level causal receipt & decision cutoff evaluation
    if event.revisions:
        confirmed_revs = [r for r in event.revisions if r.confirms_earnings_release]
        if not confirmed_revs:
            return "non_confirming_earnings_headline", first_release, None, diagnostic_overnight_window

        if not event.is_confirmed_release:
            return "unconfirmed_release", first_release, None, diagnostic_overnight_window

        if event.local_receipt_utc is not None and event.local_receipt_utc < first_release:
            return "invalid_event_receipt_clock", first_release, None, diagnostic_overnight_window

        usable_confirm_times: list[datetime] = []
        censored_reasons: list[str] = []
        for r in confirmed_revs:
            if r.updated_at_utc is not None and r.updated_at_utc < r.published_at_utc:
                censored_reasons.append("invalid_event_receipt_clock")
                continue
            content_ts = max(r.published_at_utc, r.updated_at_utc) if r.updated_at_utc is not None else r.published_at_utc

            # Revision receipt MUST belong to this revision; generic event.local_receipt_utc never substitutes
            if enforce_prospective and r.local_receipt_utc is None:
                censored_reasons.append("missing_prospective_local_receipt")
                continue
            if r.local_receipt_utc is not None and r.local_receipt_utc < content_ts:
                censored_reasons.append("invalid_event_receipt_clock")
                continue

            usable_at = max(content_ts, r.local_receipt_utc) if r.local_receipt_utc is not None else content_ts
            if usable_at > window.decision_cutoff_utc:
                censored_reasons.append("delayed_receipt_after_cutoff")
                continue
            usable_confirm_times.append(usable_at)

        if not usable_confirm_times:
            for priority in (
                "invalid_event_receipt_clock",
                "missing_prospective_local_receipt",
                "delayed_receipt_after_cutoff",
            ):
                if priority in censored_reasons:
                    return priority, first_release, None, diagnostic_overnight_window
            return "unconfirmed_release", first_release, None, diagnostic_overnight_window

        confirmation_available = min(usable_confirm_times)
        if event.local_receipt_utc is not None:
            confirmation_available = max(confirmation_available, event.local_receipt_utc)
        if confirmation_available > window.decision_cutoff_utc:
            return "delayed_receipt_after_cutoff", first_release, confirmation_available, diagnostic_overnight_window
        return "eligible_window", first_release, confirmation_available, diagnostic_overnight_window

    # Single-record event (no per-revision lineage): event.local_receipt_utc is the authoritative local receipt
    if not event.is_confirmed_release or event.issuer_confirmation_utc is None:
        return "unconfirmed_release", first_release, None, diagnostic_overnight_window

    content_ts = max(first_release, event.issuer_confirmation_utc)
    if enforce_prospective and event.local_receipt_utc is None:
        return "missing_prospective_local_receipt", first_release, None, diagnostic_overnight_window
    if event.local_receipt_utc is not None and event.local_receipt_utc < content_ts:
        return "invalid_event_receipt_clock", first_release, None, diagnostic_overnight_window

    confirmation_available = max(content_ts, event.local_receipt_utc) if event.local_receipt_utc is not None else content_ts
    if confirmation_available > window.decision_cutoff_utc:
        return "delayed_receipt_after_cutoff", first_release, confirmation_available, diagnostic_overnight_window

    return "eligible_window", first_release, confirmation_available, diagnostic_overnight_window


def _evaluate_underlying_gap(
    event: EarningsEvent,
    window: OvernightEventWindow,
    prior_bar: UnderlyingBar | None,
    entry_bar: UnderlyingBar | None,
    corporate_actions: Sequence[CorporateAction],
    config: FeatureConfig,
) -> tuple[str, float | None, float | None, float | None, str | None, float | None]:
    """Compute share-unit-reconciled overnight signed_gap = (entry_open - prior_close) / prior_close."""
    if prior_bar is None:
        return "missing_prior_close", None, None, None, None, None
    if entry_bar is None:
        return "missing_entry_open", prior_bar.close_price, None, None, None, None

    # Validate bar ticker and optional permanent issuer identity against event
    event_ticker_up = event.ticker.upper()
    if prior_bar.ticker.upper() != event_ticker_up:
        return "prior_bar_ticker_mismatch", None, None, None, None, None
    if entry_bar.ticker.upper() != event_ticker_up:
        return "entry_bar_ticker_mismatch", prior_bar.close_price, None, None, None, None
    if prior_bar.issuer_id is not None and prior_bar.issuer_id != event.issuer_id:
        return "prior_bar_issuer_mismatch", None, None, None, None, None
    if entry_bar.issuer_id is not None and entry_bar.issuer_id != event.issuer_id:
        return "entry_bar_issuer_mismatch", prior_bar.close_price, None, None, None, None

    if prior_bar.session_date != window.prior_session_date:
        return "misaligned_prior_bar_date", prior_bar.close_price, None, entry_bar.open_price, None, None
    if entry_bar.session_date != window.entry_session_date:
        return "misaligned_entry_bar_date", prior_bar.close_price, None, entry_bar.open_price, None, None

    if prior_bar.price_feed.lower() != "sip" or entry_bar.price_feed.lower() != "sip":
        return "non_sip_underlying_feed", prior_bar.close_price, None, entry_bar.open_price, None, None

    if prior_bar.clock_semantics == "retrospective_download_timestamp" or entry_bar.clock_semantics == "retrospective_download_timestamp":
        return "retrospective_timestamp_prohibited", prior_bar.close_price, None, entry_bar.open_price, None, None

    if not _is_finite_positive(prior_bar.close_price):
        return "missing_prior_close", prior_bar.close_price, None, entry_bar.open_price, None, None
    if not _is_finite_positive(entry_bar.open_price):
        return "missing_entry_open", prior_bar.close_price, None, entry_bar.open_price, None, None

    # Prospective availability validation for both prior close and entry open
    enforce_pb = config.require_prospective_local_receipt or (prior_bar.clock_semantics == "prospective_local_receipt")
    enforce_eb = config.require_prospective_local_receipt or (entry_bar.clock_semantics == "prospective_local_receipt")
    if config.require_prospective_local_receipt:
        if prior_bar.clock_semantics != "prospective_local_receipt":
            return "missing_prospective_bar_availability", prior_bar.close_price, None, entry_bar.open_price, None, None
        if entry_bar.clock_semantics != "prospective_local_receipt":
            return "missing_prospective_bar_availability", prior_bar.close_price, None, entry_bar.open_price, None, None

    if enforce_pb and prior_bar.close_available_at_utc is None:
        return "missing_prospective_bar_availability", prior_bar.close_price, None, entry_bar.open_price, None, None
    if enforce_eb and entry_bar.open_available_at_utc is None:
        return "missing_prospective_bar_availability", prior_bar.close_price, None, entry_bar.open_price, None, None

    if prior_bar.close_available_at_utc is not None:
        if prior_bar.close_available_at_utc < window.prior_session_close_utc:
            return "invalid_close_availability_clock", prior_bar.close_price, None, entry_bar.open_price, None, None
        if prior_bar.close_available_at_utc > window.decision_cutoff_utc:
            return "prior_close_unavailable_at_cutoff", prior_bar.close_price, None, entry_bar.open_price, None, None

    if entry_bar.open_available_at_utc is not None:
        if entry_bar.open_available_at_utc < window.entry_session_open_utc:
            return "invalid_open_availability_clock", prior_bar.close_price, None, entry_bar.open_price, None, None
        if entry_bar.open_available_at_utc > window.decision_cutoff_utc:
            return "entry_open_unavailable_at_cutoff", prior_bar.close_price, None, entry_bar.open_price, None, None

    if prior_bar.price_basis == "unknown" or entry_bar.price_basis == "unknown":
        return "unreconciled_price_basis", prior_bar.close_price, None, entry_bar.open_price, None, None

    if prior_bar.price_basis != entry_bar.price_basis:
        return "unreconciled_price_basis", prior_bar.close_price, None, entry_bar.open_price, None, None

    intervening = [
        ca
        for ca in corporate_actions
        if ca.ticker.upper() == event_ticker_up and window.prior_session_date < ca.ex_date <= window.entry_session_date
    ]

    assert prior_bar.close_price is not None and entry_bar.open_price is not None
    prior_close_raw = float(prior_bar.close_price)
    entry_open = float(entry_bar.open_price)

    if intervening:
        cumulative_split_ratio = 1.0
        for ca in intervening:
            if not ca.reconciled or ca.action_type not in ("split", "reverse_split") or not _is_finite_positive(ca.split_ratio):
                return (
                    "intervening_corporate_action_unreconciled",
                    prior_close_raw,
                    None,
                    entry_open,
                    None,
                    None,
                )
            assert ca.split_ratio is not None
            cumulative_split_ratio *= float(ca.split_ratio)

        if prior_bar.price_basis == "raw_as_traded":
            prior_close_reconciled = prior_close_raw / cumulative_split_ratio
            reconciliation_note = f"raw_adjusted_by_split_ratio_{cumulative_split_ratio:.6g}"
        else:
            prior_close_reconciled = prior_close_raw
            reconciliation_note = f"matched_{prior_bar.price_basis}_with_reconciled_split_{cumulative_split_ratio:.6g}"
    else:
        prior_close_reconciled = prior_close_raw
        reconciliation_note = f"matched_{prior_bar.price_basis}"

    if not _is_finite_positive(prior_close_reconciled):
        return "unreconciled_price_basis", prior_close_raw, None, entry_open, None, None

    signed_gap = (entry_open - prior_close_reconciled) / prior_close_reconciled
    if not math.isfinite(signed_gap):
        return "unreconciled_price_basis", prior_close_raw, None, entry_open, None, None

    return "valid", prior_close_raw, prior_close_reconciled, entry_open, reconciliation_note, signed_gap


def evaluate_straddle_quotes(
    window: OvernightEventWindow,
    quote_cutoff_utc: datetime,
    option_quotes: Sequence[OptionQuoteSnapshot],
    spot_observations: Sequence[UnderlyingSpotObservation],
    config: FeatureConfig,
    *,
    ticker: str,
    issuer_id: str,
    observation_anchor_utc: datetime | None = None,
    no_quotes_reason: str = "no_option_quotes",
) -> tuple[str, dict[str, Any]]:
    """Select the predeclared pre-release straddle-implied move proxy against the predetermined close anchor."""
    empty_fields: dict[str, Any] = {
        "selected_expiry_date": None,
        "selected_dte_calendar_days": None,
        "selected_strike": None,
        "call_contract_symbol": None,
        "put_contract_symbol": None,
        "call_quote_utc": None,
        "put_quote_utc": None,
        "spot_utc": None,
        "call_receipt_utc": None,
        "put_receipt_utc": None,
        "spot_receipt_utc": None,
        "observation_anchor_utc": None,
        "call_mid": None,
        "put_mid": None,
        "call_relative_spread": None,
        "put_relative_spread": None,
        "synchronized_spot": None,
        "implied_move": None,
    }

    # Authoritative predetermined closing observation anchor derived strictly from XNYS calendar + frozen config.
    # A per-event observation_anchor_utc may only confirm agreement; any mismatch fails closed.
    anchor_utc = window.predetermined_close_anchor_utc
    if observation_anchor_utc is not None and observation_anchor_utc != anchor_utc:
        return "mismatched_observation_anchor", empty_fields
    if anchor_utc < window.option_window_start_utc or anchor_utc > window.option_window_end_utc:
        return "invalid_observation_anchor", empty_fields

    ticker_up = ticker.upper()
    ticker_quotes = [
        q
        for q in option_quotes
        if q.contract.underlying_ticker.upper() == ticker_up
        and (q.contract.underlying_issuer_id is None or q.contract.underlying_issuer_id == issuer_id)
    ]
    if not ticker_quotes:
        return no_quotes_reason, empty_fields

    # Stage 1: Raw quote provenance, prospective local receipts, and clock semantics
    stage_reasons: list[str] = []
    source_valid: list[OptionQuoteSnapshot] = []
    for q in ticker_quotes:
        if q.source_type != "raw_two_sided_quote":
            stage_reasons.append("non_quote_source_prohibited")
            continue
        if q.clock_semantics == "retrospective_download_timestamp":
            stage_reasons.append("retrospective_timestamp_prohibited")
            continue
        enforce_q_prospective = config.require_prospective_local_receipt or (q.clock_semantics == "prospective_local_receipt")
        if config.require_prospective_local_receipt and q.clock_semantics != "prospective_local_receipt":
            stage_reasons.append("missing_prospective_local_receipt")
            continue
        if enforce_q_prospective and q.local_receipt_utc is None:
            stage_reasons.append("missing_prospective_local_receipt")
            continue
        if q.local_receipt_utc is not None:
            if q.local_receipt_utc < q.quote_timestamp_utc:
                stage_reasons.append("invalid_quote_receipt_clock")
                continue
            if q.local_receipt_utc > window.decision_cutoff_utc:
                stage_reasons.append("delayed_quote_receipt")
                continue
        source_valid.append(q)
    if not source_valid:
        for priority in (
            "non_quote_source_prohibited",
            "retrospective_timestamp_prohibited",
            "invalid_quote_receipt_clock",
            "delayed_quote_receipt",
            "missing_prospective_local_receipt",
        ):
            if priority in stage_reasons:
                return priority, empty_fields
        return stage_reasons[0], empty_fields

    # Stage 2: Explicit option_type ('call' or 'put'), standard / unadjusted / 100-share multiplier
    stage_reasons = []
    contract_valid: list[OptionQuoteSnapshot] = []
    for q in source_valid:
        c = q.contract
        if c.option_type not in ("call", "put"):
            stage_reasons.append("invalid_option_type")
            continue
        if not c.is_standard or c.is_adjusted or c.multiplier != config.required_multiplier:
            stage_reasons.append("non_standard_or_adjusted_contract")
            continue
        if not _is_finite_positive(c.strike):
            stage_reasons.append("invalid_contract_strike")
            continue
        contract_valid.append(q)
    if not contract_valid:
        for priority in (
            "invalid_option_type",
            "non_standard_or_adjusted_contract",
            "invalid_contract_strike",
        ):
            if priority in stage_reasons:
                return priority, empty_fields
        return stage_reasons[0], empty_fields

    # Stage 3: Expiry window strictly after entry_session_date and within 14 calendar days
    expiry_valid: list[OptionQuoteSnapshot] = []
    for q in contract_valid:
        dte = (q.contract.expiration_date - window.entry_session_date).days
        if config.min_dte_calendar_days <= dte <= config.max_dte_calendar_days:
            expiry_valid.append(q)
    if not expiry_valid:
        return "no_qualifying_expiry", empty_fields

    # Stage 4: Strict pre-release, closing 5m window, and <=60s distance from predetermined close anchor
    stage_reasons = []
    time_valid: list[OptionQuoteSnapshot] = []
    for q in expiry_valid:
        qts = q.quote_timestamp_utc
        if qts == quote_cutoff_utc:
            stage_reasons.append("quote_timestamp_equals_release")
            continue
        if qts > quote_cutoff_utc:
            stage_reasons.append("post_release_quote")
            continue
        if qts < window.option_window_start_utc or qts > window.option_window_end_utc:
            stage_reasons.append("stale_quote_outside_closing_window")
            continue
        if abs((qts - anchor_utc).total_seconds()) > config.max_leg_skew_seconds:
            stage_reasons.append("stale_relative_to_observation_anchor")
            continue
        time_valid.append(q)
    if not time_valid:
        for priority in (
            "quote_timestamp_equals_release",
            "post_release_quote",
            "stale_relative_to_observation_anchor",
            "stale_quote_outside_closing_window",
        ):
            if priority in stage_reasons:
                return priority, empty_fields
        return stage_reasons[0], empty_fields

    # Stage 5: Two-sided positive, uncrossed, displayed size, and <=20% relative spread
    stage_reasons = []
    quality_valid: list[tuple[OptionQuoteSnapshot, float, float]] = []
    for q in time_valid:
        if not (math.isfinite(q.bid) and math.isfinite(q.ask)):
            stage_reasons.append("non_positive_quote_or_size")
            continue
        if q.bid > q.ask:
            stage_reasons.append("crossed_market")
            continue
        if q.bid == 0.0 and q.ask == 0.0:
            stage_reasons.append("zero_implied_move_proxy")
            continue
        if q.bid <= 0.0 or q.ask <= 0.0 or q.bid_size <= 0 or q.ask_size <= 0:
            stage_reasons.append("non_positive_quote_or_size")
            continue
        mid = 0.5 * (q.bid + q.ask)
        if mid <= 0.0:
            stage_reasons.append("zero_implied_move_proxy")
            continue
        rel_spread = (q.ask - q.bid) / mid
        if rel_spread > config.max_relative_spread + config.spread_epsilon:
            stage_reasons.append("excessive_spread")
            continue
        quality_valid.append((q, mid, rel_spread))
    if not quality_valid:
        for priority in (
            "crossed_market",
            "zero_implied_move_proxy",
            "non_positive_quote_or_size",
            "excessive_spread",
        ):
            if priority in stage_reasons:
                return priority, empty_fields
        return stage_reasons[0], empty_fields

    # Deduplicate benign duplicate option quotes (selecting earliest valid receipt) and detect same-key conflicts
    quotes_by_identity: dict[
        tuple[str, str, date, str, float, datetime, str],
        list[tuple[OptionQuoteSnapshot, float, float]],
    ] = {}
    for q, mid, rel_spread in quality_valid:
        q_key: tuple[str, str, date, str, float, datetime, str] = (
            q.contract.contract_symbol,
            q.contract.underlying_ticker.upper(),
            q.contract.expiration_date,
            q.contract.option_type,
            q.contract.strike,
            q.quote_timestamp_utc,
            q.quote_id,
        )
        quotes_by_identity.setdefault(q_key, []).append((q, mid, rel_spread))

    deduped_quality_valid: list[tuple[OptionQuoteSnapshot, float, float]] = []
    conflicted_option_legs: dict[tuple[date, str, float], list[datetime]] = {}
    for q_key in sorted(quotes_by_identity.keys()):
        q_group = quotes_by_identity[q_key]
        distinct_payloads = {
            (
                item[0].bid,
                item[0].ask,
                item[0].bid_size,
                item[0].ask_size,
                item[0].contract.multiplier,
                item[0].contract.is_standard,
                item[0].contract.is_adjusted,
                item[0].contract.share_unit_basis,
                item[0].contract.underlying_issuer_id,
                item[0].source_type,
            )
            for item in q_group
        }
        if len(distinct_payloads) > 1:
            _, _, exp_d, opt_t, strike_px, q_ts, _ = q_key
            conflicted_option_legs.setdefault((exp_d, opt_t, strike_px), []).append(q_ts)
        else:
            canonical_quote_item = min(
                q_group,
                key=lambda item: (
                    item[0].local_receipt_utc is None,
                    item[0].local_receipt_utc or item[0].quote_timestamp_utc,
                    item[0].clock_semantics,
                ),
            )
            deduped_quality_valid.append(canonical_quote_item)

    if not deduped_quality_valid and conflicted_option_legs:
        return "conflicting_option_quote", empty_fields

    # Stage 6: Filter synchronized underlying spot observations against predetermined anchor & prospective receipts
    ticker_spots = [
        s for s in spot_observations if s.ticker.upper() == ticker_up and (s.issuer_id is None or s.issuer_id == issuer_id)
    ]
    if not ticker_spots:
        return "missing_underlying_spot", empty_fields

    spot_reasons: list[str] = []
    valid_spots: list[UnderlyingSpotObservation] = []
    for s in ticker_spots:
        if s.source_type not in SUPPORTED_SPOT_SOURCE_TYPES:
            spot_reasons.append("unsupported_spot_source")
            continue
        if s.clock_semantics == "retrospective_download_timestamp":
            spot_reasons.append("retrospective_timestamp_prohibited")
            continue
        enforce_s_prospective = config.require_prospective_local_receipt or (s.clock_semantics == "prospective_local_receipt")
        if config.require_prospective_local_receipt and s.clock_semantics != "prospective_local_receipt":
            spot_reasons.append("missing_prospective_local_receipt")
            continue
        if enforce_s_prospective and s.local_receipt_utc is None:
            spot_reasons.append("missing_prospective_local_receipt")
            continue
        if s.local_receipt_utc is not None:
            if s.local_receipt_utc < s.spot_timestamp_utc:
                spot_reasons.append("invalid_spot_receipt_clock")
                continue
            if s.local_receipt_utc > window.decision_cutoff_utc:
                spot_reasons.append("delayed_spot_receipt")
                continue
        if not _is_finite_positive(s.spot_price):
            spot_reasons.append("non_positive_spot")
            continue
        sts = s.spot_timestamp_utc
        if sts == quote_cutoff_utc:
            spot_reasons.append("spot_timestamp_equals_release")
            continue
        if sts > quote_cutoff_utc:
            spot_reasons.append("post_release_spot")
            continue
        if sts < window.option_window_start_utc or sts > window.option_window_end_utc:
            spot_reasons.append("stale_spot_outside_closing_window")
            continue
        if abs((sts - anchor_utc).total_seconds()) > config.max_spot_skew_seconds:
            spot_reasons.append("stale_spot_relative_to_anchor")
            continue
        valid_spots.append(s)
    if not valid_spots:
        for priority in (
            "unsupported_spot_source",
            "spot_timestamp_equals_release",
            "post_release_spot",
            "retrospective_timestamp_prohibited",
            "invalid_spot_receipt_clock",
            "delayed_spot_receipt",
            "missing_prospective_local_receipt",
            "stale_spot_relative_to_anchor",
            "stale_spot_outside_closing_window",
            "non_positive_spot",
        ):
            if priority in spot_reasons:
                return priority, empty_fields
        return spot_reasons[0], empty_fields

    # Deduplicate benign duplicate spot observations by timestamp and detect same-timestamp conflicts
    spots_by_ts: dict[datetime, list[UnderlyingSpotObservation]] = {}
    for s in valid_spots:
        spots_by_ts.setdefault(s.spot_timestamp_utc, []).append(s)

    clean_spots: list[UnderlyingSpotObservation] = []
    conflicted_spot_timestamps: set[datetime] = set()
    for ts in sorted(spots_by_ts.keys()):
        ts_group = spots_by_ts[ts]
        distinct_vals = {(s.spot_price, s.price_basis) for s in ts_group}
        if len(distinct_vals) > 1:
            conflicted_spot_timestamps.add(ts)
        else:
            canonical_spot = sorted(
                ts_group,
                key=lambda item: (
                    item.local_receipt_utc is None,
                    item.local_receipt_utc or item.spot_timestamp_utc,
                    item.clock_semantics,
                    item.source_type,
                ),
            )[0]
            clean_spots.append(canonical_spot)

    if not clean_spots and conflicted_spot_timestamps:
        return "conflicting_underlying_spot", empty_fields

    # Stage 7: Nearest qualifying expiry -> shared call/put strike closest to synchronized spot (ties -> lower strike)
    by_expiry: dict[date, list[tuple[OptionQuoteSnapshot, float, float]]] = {}
    for item in deduped_quality_valid:
        by_expiry.setdefault(item[0].contract.expiration_date, []).append(item)

    all_expiries = sorted(set(by_expiry.keys()) | {k[0] for k in conflicted_option_legs.keys()})
    pairing_reasons: list[str] = []
    for expiry in all_expiries:
        exp_quotes = by_expiry.get(expiry, [])
        exp_conflicted_calls = {
            strike_px: max(ts_list)
            for (exp_d, opt_t, strike_px), ts_list in conflicted_option_legs.items()
            if exp_d == expiry and opt_t == "call"
        }
        exp_conflicted_puts = {
            strike_px: max(ts_list)
            for (exp_d, opt_t, strike_px), ts_list in conflicted_option_legs.items()
            if exp_d == expiry and opt_t == "put"
        }

        calls_by_strike: dict[float, list[tuple[OptionQuoteSnapshot, float, float]]] = {}
        puts_by_strike: dict[float, list[tuple[OptionQuoteSnapshot, float, float]]] = {}
        for q, mid, rel_spread in exp_quotes:
            if q.contract.option_type == "call":
                max_c_conf = exp_conflicted_calls.get(q.contract.strike)
                if max_c_conf is not None and q.quote_timestamp_utc <= max_c_conf:
                    pairing_reasons.append("conflicting_option_quote")
                    continue
                calls_by_strike.setdefault(q.contract.strike, []).append((q, mid, rel_spread))
            elif q.contract.option_type == "put":
                max_p_conf = exp_conflicted_puts.get(q.contract.strike)
                if max_p_conf is not None and q.quote_timestamp_utc <= max_p_conf:
                    pairing_reasons.append("conflicting_option_quote")
                    continue
                puts_by_strike.setdefault(q.contract.strike, []).append((q, mid, rel_spread))

        for conf_strike in set(exp_conflicted_calls.keys()) - set(calls_by_strike.keys()):
            _ = conf_strike
            pairing_reasons.append("conflicting_option_quote")
        for conf_strike in set(exp_conflicted_puts.keys()) - set(puts_by_strike.keys()):
            _ = conf_strike
            pairing_reasons.append("conflicting_option_quote")

        if calls_by_strike and not puts_by_strike:
            pairing_reasons.append("missing_put_leg")
            continue
        if puts_by_strike and not calls_by_strike:
            pairing_reasons.append("missing_call_leg")
            continue
        if not calls_by_strike and not puts_by_strike:
            continue

        shared_strikes = sorted(set(calls_by_strike.keys()) & set(puts_by_strike.keys()))
        if not shared_strikes:
            pairing_reasons.append("mismatched_strikes")
            continue

        best_per_strike: list[
            tuple[
                float,  # strike
                OptionQuoteSnapshot,  # call
                float,  # call_mid
                float,  # call_rel_spread
                OptionQuoteSnapshot,  # put
                float,  # put_mid
                float,  # put_rel_spread
                UnderlyingSpotObservation,  # spot
            ]
        ] = []

        for strike in shared_strikes:
            strike_candidates: list[
                tuple[
                    tuple[datetime, datetime, datetime, datetime, datetime, str, str],
                    OptionQuoteSnapshot,
                    float,
                    float,
                    OptionQuoteSnapshot,
                    float,
                    float,
                    UnderlyingSpotObservation,
                ]
            ] = []
            for c_q, c_mid, c_spread in calls_by_strike[strike]:
                for p_q, p_mid, p_spread in puts_by_strike[strike]:
                    leg_skew = abs((c_q.quote_timestamp_utc - p_q.quote_timestamp_utc).total_seconds())
                    if leg_skew > config.max_leg_skew_seconds:
                        pairing_reasons.append("stale_or_unsynchronized_legs")
                        continue
                    if c_q.contract.share_unit_basis == "unknown" or c_q.contract.share_unit_basis != p_q.contract.share_unit_basis:
                        pairing_reasons.append("option_spot_share_unit_mismatch")
                        continue

                    sync_conflicted_ts = [
                        cts
                        for cts in conflicted_spot_timestamps
                        if abs((c_q.quote_timestamp_utc - cts).total_seconds()) <= config.max_spot_skew_seconds
                        and abs((p_q.quote_timestamp_utc - cts).total_seconds()) <= config.max_spot_skew_seconds
                    ]
                    max_conflicted_ts = max(sync_conflicted_ts) if sync_conflicted_ts else None

                    pair_spots: list[UnderlyingSpotObservation] = []
                    for spot_obs in clean_spots:
                        c_spot_skew = abs((c_q.quote_timestamp_utc - spot_obs.spot_timestamp_utc).total_seconds())
                        p_spot_skew = abs((p_q.quote_timestamp_utc - spot_obs.spot_timestamp_utc).total_seconds())
                        if c_spot_skew > config.max_spot_skew_seconds or p_spot_skew > config.max_spot_skew_seconds:
                            pairing_reasons.append("unsynchronized_underlying_spot")
                            continue
                        if spot_obs.price_basis == "unknown" or spot_obs.price_basis != c_q.contract.share_unit_basis:
                            pairing_reasons.append("option_spot_share_unit_mismatch")
                            continue
                        pair_spots.append(spot_obs)

                    if max_conflicted_ts is not None:
                        latest_clean_ts = max((s.spot_timestamp_utc for s in pair_spots), default=None)
                        if latest_clean_ts is None or latest_clean_ts <= max_conflicted_ts:
                            pairing_reasons.append("conflicting_underlying_spot")
                            continue

                    for spot_obs in pair_spots:
                        if max_conflicted_ts is not None and spot_obs.spot_timestamp_utc <= max_conflicted_ts:
                            continue
                        recency_key = (
                            max(c_q.quote_timestamp_utc, p_q.quote_timestamp_utc, spot_obs.spot_timestamp_utc),
                            min(c_q.quote_timestamp_utc, p_q.quote_timestamp_utc),
                            c_q.quote_timestamp_utc,
                            p_q.quote_timestamp_utc,
                            spot_obs.spot_timestamp_utc,
                            c_q.quote_id,
                            p_q.quote_id,
                        )
                        strike_candidates.append(
                            (
                                recency_key,
                                c_q,
                                c_mid,
                                c_spread,
                                p_q,
                                p_mid,
                                p_spread,
                                spot_obs,
                            )
                        )
            if strike_candidates:
                strike_candidates.sort(key=lambda item: item[0], reverse=True)
                top_key = strike_candidates[0][0]
                tied_top = [item for item in strike_candidates if item[0] == top_key]
                if (
                    len(
                        {
                            (
                                item[1].contract.contract_symbol,
                                item[1].bid,
                                item[1].ask,
                                item[1].bid_size,
                                item[1].ask_size,
                                item[4].contract.contract_symbol,
                                item[4].bid,
                                item[4].ask,
                                item[4].bid_size,
                                item[4].ask_size,
                            )
                            for item in tied_top
                        }
                    )
                    > 1
                ):
                    pairing_reasons.append("conflicting_option_quote")
                    continue
                if (
                    len(
                        {
                            (
                                item[7].spot_price,
                                item[7].price_basis,
                            )
                            for item in tied_top
                        }
                    )
                    > 1
                ):
                    pairing_reasons.append("conflicting_underlying_spot")
                    continue
                tied_top.sort(
                    key=lambda item: (
                        item[1].local_receipt_utc is None,
                        item[1].local_receipt_utc or item[1].quote_timestamp_utc,
                        item[4].local_receipt_utc is None,
                        item[4].local_receipt_utc or item[4].quote_timestamp_utc,
                        item[7].local_receipt_utc is None,
                        item[7].local_receipt_utc or item[7].spot_timestamp_utc,
                    )
                )
                _, c_q, c_mid, c_spread, p_q, p_mid, p_spread, spot_obs = tied_top[0]
                best_per_strike.append((strike, c_q, c_mid, c_spread, p_q, p_mid, p_spread, spot_obs))

        if best_per_strike:
            best_per_strike.sort(key=lambda row: (round(abs(row[0] - row[7].spot_price), 12), row[0]))
            strike, c_q, c_mid, c_spread, p_q, p_mid, p_spread, spot_obs = best_per_strike[0]
            implied_move = (c_mid + p_mid) / spot_obs.spot_price
            if not _is_finite_positive(implied_move):
                return "zero_implied_move_proxy", empty_fields
            return "valid", {
                "selected_expiry_date": expiry.isoformat(),
                "selected_dte_calendar_days": (expiry - window.entry_session_date).days,
                "selected_strike": float(strike),
                "call_contract_symbol": c_q.contract.contract_symbol,
                "put_contract_symbol": p_q.contract.contract_symbol,
                "call_quote_utc": c_q.quote_timestamp_utc.isoformat(),
                "put_quote_utc": p_q.quote_timestamp_utc.isoformat(),
                "spot_utc": spot_obs.spot_timestamp_utc.isoformat(),
                "call_receipt_utc": c_q.local_receipt_utc.isoformat() if c_q.local_receipt_utc else None,
                "put_receipt_utc": p_q.local_receipt_utc.isoformat() if p_q.local_receipt_utc else None,
                "spot_receipt_utc": spot_obs.local_receipt_utc.isoformat() if spot_obs.local_receipt_utc else None,
                "observation_anchor_utc": anchor_utc.isoformat(),
                "call_mid": float(c_mid),
                "put_mid": float(p_mid),
                "call_relative_spread": float(c_spread),
                "put_relative_spread": float(p_spread),
                "synchronized_spot": float(spot_obs.spot_price),
                "implied_move": float(implied_move),
            }

    for priority in (
        "conflicting_option_quote",
        "conflicting_underlying_spot",
        "option_spot_share_unit_mismatch",
        "unsynchronized_underlying_spot",
        "stale_or_unsynchronized_legs",
        "mismatched_strikes",
        "missing_put_leg",
        "missing_call_leg",
    ):
        if priority in pairing_reasons:
            return priority, empty_fields
    return "no_qualifying_straddle", empty_fields


def _evaluate_vix_context(
    window: OvernightEventWindow,
    vix_obs: VixObservation | None,
    signed_gap: float | None,
    config: FeatureConfig,
) -> tuple[str, str | None, float | None, float | None, float | None, float | None]:
    """Compute prior-session aligned VIX / VIX3M and its interaction with signed_gap."""
    if vix_obs is None:
        return "missing_vix_and_vix3m", None, None, None, None, None

    if vix_obs.session_date != window.prior_session_date:
        return (
            "misaligned_vix_session_date",
            vix_obs.session_date.isoformat(),
            vix_obs.vix_close,
            vix_obs.vix3m_close,
            None,
            None,
        )

    if vix_obs.clock_semantics == "retrospective_download_timestamp":
        return (
            "retrospective_timestamp_prohibited",
            vix_obs.session_date.isoformat(),
            vix_obs.vix_close,
            vix_obs.vix3m_close,
            None,
            None,
        )

    enforce_vix_prospective = config.require_prospective_local_receipt or (vix_obs.clock_semantics == "prospective_local_receipt")
    if config.require_prospective_local_receipt and vix_obs.clock_semantics != "prospective_local_receipt":
        return (
            "missing_prospective_vix_availability",
            vix_obs.session_date.isoformat(),
            vix_obs.vix_close,
            vix_obs.vix3m_close,
            None,
            None,
        )
    if enforce_vix_prospective and vix_obs.available_at_utc is None:
        return (
            "missing_prospective_vix_availability",
            vix_obs.session_date.isoformat(),
            vix_obs.vix_close,
            vix_obs.vix3m_close,
            None,
            None,
        )

    if vix_obs.available_at_utc is not None:
        if vix_obs.available_at_utc < window.prior_session_close_utc:
            return (
                "invalid_vix_availability_clock",
                vix_obs.session_date.isoformat(),
                vix_obs.vix_close,
                vix_obs.vix3m_close,
                None,
                None,
            )
        if vix_obs.available_at_utc > window.decision_cutoff_utc:
            return (
                "vix_unavailable_at_cutoff",
                vix_obs.session_date.isoformat(),
                vix_obs.vix_close,
                vix_obs.vix3m_close,
                None,
                None,
            )

    vix_missing = vix_obs.vix_close is None or not math.isfinite(vix_obs.vix_close)
    vix3m_missing = vix_obs.vix3m_close is None or not math.isfinite(vix_obs.vix3m_close)
    if vix_missing and vix3m_missing:
        return "missing_vix_and_vix3m", vix_obs.session_date.isoformat(), None, None, None, None
    if vix_missing:
        return "missing_vix", vix_obs.session_date.isoformat(), None, vix_obs.vix3m_close, None, None
    if vix3m_missing:
        return "missing_vix3m", vix_obs.session_date.isoformat(), vix_obs.vix_close, None, None, None

    assert vix_obs.vix_close is not None and vix_obs.vix3m_close is not None
    if vix_obs.vix_close <= 0.0 or vix_obs.vix3m_close <= 0.0:
        return (
            "non_positive_vix_or_vix3m",
            vix_obs.session_date.isoformat(),
            vix_obs.vix_close,
            vix_obs.vix3m_close,
            None,
            None,
        )

    ratio = float(vix_obs.vix_close) / float(vix_obs.vix3m_close)
    interaction = float(signed_gap * ratio) if signed_gap is not None else None
    return (
        "valid",
        vix_obs.session_date.isoformat(),
        float(vix_obs.vix_close),
        float(vix_obs.vix3m_close),
        ratio,
        interaction,
    )


def build_event_feature_row(
    event: EarningsEvent,
    *,
    prior_bar: UnderlyingBar | None,
    entry_bar: UnderlyingBar | None,
    option_quotes: Sequence[OptionQuoteSnapshot] = (),
    spot_observations: Sequence[UnderlyingSpotObservation] = (),
    corporate_actions: Sequence[CorporateAction] = (),
    vix_observation: VixObservation | None = None,
    config: FeatureConfig | None = None,
    no_quotes_reason: str = "no_option_quotes",
) -> EventFeatureRow:
    """Build one deterministic, audit-complete feature row for an earnings event."""
    cfg = config or FeatureConfig()
    cfg_sha = json_sha256(cfg.to_dict())
    prov_sha = event.input_provenance_sha256 or json_sha256(event.to_dict())
    eff_mem = _effective_membership_status(event)

    if not is_xnys_session(event.entry_session_date):
        return EventFeatureRow(
            event_id=event.event_id,
            issuer_id=event.issuer_id,
            issuer_id_status=event.issuer_id_status,
            membership_status=eff_mem,
            release_confirmation_basis=event.release_confirmation_basis,
            ticker=event.ticker,
            catalyst_source=event.catalyst_source,
            liquidity_bucket=event.liquidity_bucket,
            clock_semantics=event.clock_semantics,
            input_provenance_sha256=prov_sha,
            config_sha256=cfg_sha,
            entry_session_date=event.entry_session_date.isoformat(),
            prior_session_date=None,
            prior_session_is_early_close=None,
            prior_close_utc=None,
            predetermined_close_anchor_utc=None,
            entry_open_utc=None,
            decision_cutoff_utc=None,
            first_public_release_utc=event.first_public_release_utc.isoformat(),
            confirmation_available_utc=(event.issuer_confirmation_utc.isoformat() if event.issuer_confirmation_utc else None),
            revision_count=len(event.revisions),
            event_status="invalid_xnys_session",
            gap_status="skipped_invalid_session",
            options_status="skipped_invalid_session",
            vix_status="skipped_invalid_session",
            row_status="excluded_event:invalid_xnys_session",
            exclusion_reasons=("event:invalid_xnys_session",),
            schema_version=cfg.schema_version,
        )

    window = resolve_overnight_window(
        event.entry_session_date,
        option_window_minutes=cfg.option_window_minutes,
        decision_cutoff_offset_minutes=cfg.decision_cutoff_offset_minutes,
        closing_anchor_offset_seconds=cfg.closing_anchor_offset_seconds,
    )

    event_status, first_release_utc, confirmation_available_utc, diag_overnight = _evaluate_event_timing(event, window, cfg)

    (
        gap_status,
        prior_close_raw,
        prior_close_reconciled,
        entry_session_open,
        price_basis_reconciliation,
        signed_gap,
    ) = _evaluate_underlying_gap(event, window, prior_bar, entry_bar, corporate_actions, cfg)

    options_status, opt = evaluate_straddle_quotes(
        window,
        first_release_utc,
        option_quotes,
        spot_observations,
        cfg,
        ticker=event.ticker,
        issuer_id=event.issuer_id,
        observation_anchor_utc=event.observation_anchor_utc,
        no_quotes_reason=no_quotes_reason,
    )

    (
        vix_status,
        vix_session_date,
        vix_close,
        vix3m_close,
        vix_term_ratio,
        signed_gap_x_vix_term_ratio,
    ) = _evaluate_vix_context(window, vix_observation, signed_gap, cfg)

    gap_in_implied_moves: float | None = None
    if (
        gap_status == "valid"
        and options_status == "valid"
        and signed_gap is not None
        and opt["implied_move"] is not None
        and opt["implied_move"] > 0.0
    ):
        gap_in_implied_moves = float(signed_gap / opt["implied_move"])

    diag_gap_cov = diag_overnight and gap_status == "valid"
    diag_vix_cov = diag_overnight and vix_status == "valid"
    diag_gap_vix_cov = diag_gap_cov and diag_vix_cov

    eligible_arm_a = event_status == "eligible_window" and gap_status == "valid"
    eligible_arm_b = eligible_arm_a and options_status == "valid"
    eligible_arm_c = eligible_arm_a and vix_status == "valid"
    eligible_arm_d = eligible_arm_b and eligible_arm_c

    reasons: list[str] = []
    if event_status != "eligible_window":
        reasons.append(f"event:{event_status}")
    if gap_status != "valid":
        reasons.append(f"gap:{gap_status}")
    if options_status != "valid":
        reasons.append(f"options:{options_status}")
    if vix_status != "valid":
        reasons.append(f"vix:{vix_status}")

    if eligible_arm_d:
        row_status = "complete_all_arms"
    elif eligible_arm_b:
        row_status = "eligible_arms_ab_only"
    elif eligible_arm_c:
        row_status = "eligible_arms_ac_only"
    elif eligible_arm_a:
        row_status = "eligible_arm_a_only"
    elif event_status != "eligible_window":
        row_status = f"excluded_event:{event_status}"
    else:
        row_status = f"excluded_gap:{gap_status}"

    return EventFeatureRow(
        event_id=event.event_id,
        issuer_id=event.issuer_id,
        issuer_id_status=event.issuer_id_status,
        membership_status=eff_mem,
        release_confirmation_basis=event.release_confirmation_basis,
        ticker=event.ticker,
        catalyst_source=event.catalyst_source,
        liquidity_bucket=event.liquidity_bucket,
        clock_semantics=event.clock_semantics,
        input_provenance_sha256=prov_sha,
        config_sha256=cfg_sha,
        entry_session_date=window.entry_session_date.isoformat(),
        prior_session_date=window.prior_session_date.isoformat(),
        prior_session_is_early_close=window.prior_session_is_early_close,
        prior_close_utc=window.prior_session_close_utc.isoformat(),
        predetermined_close_anchor_utc=window.predetermined_close_anchor_utc.isoformat(),
        entry_open_utc=window.entry_session_open_utc.isoformat(),
        decision_cutoff_utc=window.decision_cutoff_utc.isoformat(),
        first_public_release_utc=first_release_utc.isoformat(),
        confirmation_available_utc=(confirmation_available_utc.isoformat() if confirmation_available_utc else None),
        revision_count=len(event.revisions),
        event_status=event_status,
        gap_status=gap_status,
        options_status=options_status,
        vix_status=vix_status,
        row_status=row_status,
        exclusion_reasons=tuple(reasons),
        diagnostic_overnight_window=diag_overnight,
        diagnostic_gap_covered=diag_gap_cov,
        diagnostic_vix_covered=diag_vix_cov,
        diagnostic_gap_and_vix_covered=diag_gap_vix_cov,
        eligible_arm_a=eligible_arm_a,
        eligible_arm_b=eligible_arm_b,
        eligible_arm_c=eligible_arm_c,
        eligible_arm_d=eligible_arm_d,
        prior_close_raw=prior_close_raw,
        prior_close_reconciled=prior_close_reconciled,
        entry_session_open=entry_session_open,
        price_basis_reconciliation=price_basis_reconciliation,
        signed_gap=signed_gap,
        selected_expiry_date=opt["selected_expiry_date"],
        selected_dte_calendar_days=opt["selected_dte_calendar_days"],
        selected_strike=opt["selected_strike"],
        call_contract_symbol=opt["call_contract_symbol"],
        put_contract_symbol=opt["put_contract_symbol"],
        call_quote_utc=opt["call_quote_utc"],
        put_quote_utc=opt["put_quote_utc"],
        spot_utc=opt["spot_utc"],
        call_receipt_utc=opt["call_receipt_utc"],
        put_receipt_utc=opt["put_receipt_utc"],
        spot_receipt_utc=opt["spot_receipt_utc"],
        observation_anchor_utc=opt["observation_anchor_utc"],
        call_mid=opt["call_mid"],
        put_mid=opt["put_mid"],
        call_relative_spread=opt["call_relative_spread"],
        put_relative_spread=opt["put_relative_spread"],
        synchronized_spot=opt["synchronized_spot"],
        implied_move=opt["implied_move"],
        gap_in_implied_moves=gap_in_implied_moves,
        vix_session_date=vix_session_date,
        vix_close=vix_close,
        vix3m_close=vix3m_close,
        vix_term_ratio=vix_term_ratio,
        signed_gap_x_vix_term_ratio=signed_gap_x_vix_term_ratio,
        schema_version=cfg.schema_version,
    )


def build_feature_rows(
    events: Sequence[EarningsEvent],
    *,
    bars_by_ticker_date: Mapping[tuple[str, date], UnderlyingBar],
    option_quotes_by_event: Mapping[str, Sequence[OptionQuoteSnapshot]] | None = None,
    spot_observations_by_event: Mapping[str, Sequence[UnderlyingSpotObservation]] | None = None,
    corporate_actions: Sequence[CorporateAction] = (),
    vix_by_date: Mapping[date, VixObservation] | None = None,
    config: FeatureConfig | None = None,
    no_quotes_reason: str = "no_option_quotes",
) -> list[EventFeatureRow]:
    """Deterministically build one feature row per unique event, sorted by (entry_date, issuer_id, event_id)."""
    seen_ids: set[str] = set()
    for ev in events:
        if ev.event_id in seen_ids:
            raise ValueError(f"Duplicate event_id detected: {ev.event_id}")
        seen_ids.add(ev.event_id)

    ordered_events = sorted(
        events,
        key=lambda e: (e.entry_session_date, e.issuer_id, e.event_id),
    )
    opt_map = option_quotes_by_event or {}
    spot_map = spot_observations_by_event or {}
    vix_map = vix_by_date or {}

    rows: list[EventFeatureRow] = []
    for ev in ordered_events:
        if is_xnys_session(ev.entry_session_date):
            win = resolve_overnight_window(ev.entry_session_date)
            prior_bar = bars_by_ticker_date.get((ev.ticker.upper(), win.prior_session_date))
            entry_bar = bars_by_ticker_date.get((ev.ticker.upper(), win.entry_session_date))
            vix_obs = vix_map.get(win.prior_session_date)
        else:
            prior_bar = None
            entry_bar = None
            vix_obs = None

        rows.append(
            build_event_feature_row(
                ev,
                prior_bar=prior_bar,
                entry_bar=entry_bar,
                option_quotes=opt_map.get(ev.event_id, ()),
                spot_observations=spot_map.get(ev.event_id, ()),
                corporate_actions=corporate_actions,
                vix_observation=vix_obs,
                config=config,
                no_quotes_reason=no_quotes_reason,
            )
        )
    return rows
