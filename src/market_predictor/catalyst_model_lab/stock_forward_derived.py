"""Validate closing derived receipts with independently retained 09:35 event evidence."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

from market_predictor.catalyst_model_lab.calendar_clock import OvernightEventWindow
from market_predictor.catalyst_model_lab.four_way_inputs import _number, _object, _timestamp
from market_predictor.catalyst_model_lab.hashing import json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import _parse_sec_8k_item_202
from market_predictor.catalyst_model_lab.schemas import EarningsEvent, EventFeatureRow, FeatureConfig

_SELECTION_FIELDS = frozenset({
    "implied_move", "observation_anchor_utc", "call_quote_utc", "put_quote_utc", "spot_utc",
    "call_receipt_utc", "put_receipt_utc", "spot_receipt_utc",
})
_TRANSPORT_SCHEMA = "catalyst_model_lab.closing_market_transport.v1"
_CONFIG = FeatureConfig(require_prospective_local_receipt=True)


def _confirmed_sec_by_cutoff(event: EarningsEvent, window: OvernightEventWindow) -> bool:
    prefix = "SEC Form 8-K Item "
    return any(
        revision.source == "sec_edgar_8k_item_2_02"
        and revision.confirms_earnings_release
        and revision.headline.startswith(prefix)
        and _parse_sec_8k_item_202({"form_type": "8-K", "item_codes": revision.headline.removeprefix(prefix)})[0]
        and revision.local_receipt_utc is not None
        and window.prior_session_close_utc <= revision.published_at_utc
        <= (revision.updated_at_utc or revision.published_at_utc)
        <= revision.local_receipt_utc <= window.decision_cutoff_utc
        for revision in event.revisions
    )


def qualify_derived_stock_features(
    receipt: dict[str, Any],
    market_bundle: dict[str, Any],
    features: dict[str, EventFeatureRow],
    window: OvernightEventWindow,
    *,
    membership_manifest_digest: str,
    require_vix: bool,
) -> dict[str, dict[str, float]]:
    """Match every eligible event to a qualified live closing selection and causal open."""
    finished = _timestamp(receipt["clock_finished_utc"])
    if (
        receipt.get("coverage_sha256") != json_sha256({k: v for k, v in receipt.items() if k != "coverage_sha256"})
        or receipt.get("schema_version") != _TRANSPORT_SCHEMA
        or receipt.get("capture_mode") != "derived"
        or receipt.get("transport_only") is not True
        or any(receipt.get(key) is not False for key in ("raw_retention_enabled", "formal_w6_raw_evidence", "broker_enabled"))
        or receipt.get("manifest_sha256") != membership_manifest_digest
        or not all(
            re.fullmatch(r"[a-f0-9]{64}", str(receipt.get(key)))
            for key in ("d2_decision_sha256", "calendar_rows_sha256")
        )
        or receipt.get("entry_session_date") != window.entry_session_date.isoformat()
        or receipt.get("prior_session_date") != window.prior_session_date.isoformat()
        or _timestamp(receipt["prior_session_close_utc"]) != window.prior_session_close_utc
        or _timestamp(receipt["closing_capture_start_utc"]) != window.option_window_start_utc
        or _timestamp(receipt["closing_anchor_earliest_utc"]) != window.prior_session_close_utc - timedelta(minutes=1)
        or not window.prior_session_open_utc <= finished < window.entry_session_open_utc
    ):
        raise ValueError("Invalid live derived options capture receipt")
    if market_bundle.get("option_quotes_by_event") or market_bundle.get("spot_observations_by_event"):
        raise ValueError("Derived market bundle must contain opening and release evidence without closing raw data")
    parsed_events = (EarningsEvent.from_dict(row) for row in market_bundle["events"])
    events = {event.event_id: event for event in parsed_events}
    qualifications = receipt.get("market_quote_qualification")
    if not isinstance(qualifications, list):
        raise ValueError("Derived receipt must contain its market quote qualification list")
    by_episode = {}
    for item in qualifications:
        qualification = _object(item)
        event_ids = qualification.get("event_ids")
        if (
            not isinstance(event_ids, list) or not event_ids
            or any(not isinstance(episode, str) or not episode.strip() for episode in event_ids)
        ):
            raise ValueError("Malformed event identities in derived options receipt")
        for episode in event_ids:
            if episode in by_episode:
                raise ValueError("Duplicate event in derived options receipt")
            by_episode[episode] = qualification

    output = {}
    for episode, market in features.items():
        row = by_episode.get(episode)
        if (
            row is None
            or row.get("issuer_id") != market.issuer_id
            or str(row.get("ticker")).replace(".", "-") != market.ticker.replace(".", "-")
            or row.get("market_quotes_qualified") is not True or row.get("status") != "valid"
            or type(row.get("malformed_quote_pages")) is not int or row["malformed_quote_pages"] != 0
            or type(row.get("verified_reference_contracts")) is not int or row["verified_reference_contracts"] <= 0
            or not (market.eligible_arm_c if require_vix else market.eligible_arm_a)
            or not _confirmed_sec_by_cutoff(events[episode], window)
            or market.signed_gap is None
        ):
            raise ValueError("Derived forward options require timely SEC Item 2.02 and complete qualified issuer coverage")
        selection = _object(row["selection"])
        if selection.keys() != _SELECTION_FIELDS:
            raise ValueError("Derived selection fields do not match the live receipt contract")
        implied = _number(selection["implied_move"])
        anchor = _timestamp(selection["observation_anchor_utc"])
        release = _timestamp(market.first_public_release_utc)
        call = _timestamp(selection["call_quote_utc"])
        put = _timestamp(selection["put_quote_utc"])
        spot = _timestamp(selection["spot_utc"])
        if (
            implied <= 0 or anchor != window.predetermined_close_anchor_utc
            or any(
                not window.option_window_start_utc <= timestamp < min(window.prior_session_close_utc, release)
                or not timestamp <= _timestamp(selection[key]) <= finished
                for key, timestamp in (("call_receipt_utc", call), ("put_receipt_utc", put), ("spot_receipt_utc", spot))
            )
            or any(
                abs((right - left).total_seconds()) > limit
                for left, right, limit in (
                    (anchor, call, _CONFIG.max_leg_skew_seconds), (anchor, put, _CONFIG.max_leg_skew_seconds),
                    (call, put, _CONFIG.max_leg_skew_seconds), (anchor, spot, _CONFIG.max_spot_skew_seconds),
                    (call, spot, _CONFIG.max_spot_skew_seconds), (put, spot, _CONFIG.max_spot_skew_seconds),
                )
            )
        ):
            raise ValueError("Stale, post-release or unsynchronized derived options selection")
        output[episode] = {
            "signed_gap": market.signed_gap,
            "implied_move": implied,
            "gap_in_implied_moves": _number(market.signed_gap / implied),
        }
    return output
