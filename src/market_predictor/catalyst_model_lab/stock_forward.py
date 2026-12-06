"""Grade timestamped prospective catalyst rankings against matched SPY exposure."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, timedelta
from math import isclose
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import get_xnys_calendar, resolve_overnight_window
from market_predictor.catalyst_model_lab.four_way_inputs import (
    HOLDING_SESSIONS,
    TOP_SLOTS,
    _bound_file,
    _checked_fill,
    _feature_evidence,
    _identity,
    _number,
    _object,
    _timestamp,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.prospective_manifest import PROSPECTIVE_MANIFEST_SCHEMA_VERSION
from market_predictor.catalyst_model_lab.stock_forward_derived import qualify_derived_stock_features

_SCHEMA = "catalyst_model_lab.stock_forward.v1"
_ARMS = {"A": "B", "C": "D"}
_CLOCK_MINUTE = timedelta(minutes=1)


def _records(document: dict[str, Any], key: str) -> list[dict[str, Any]]:
    rows = document[key]
    if not isinstance(rows, list):
        raise ValueError(f"{key} must be a list")
    return [_object(row) for row in rows]


def _load(root: Path, ref: Any) -> tuple[dict[str, Any], str]:
    raw, digest = _bound_file(root, ref)
    return _object(json.loads(raw)), digest


def _index(rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    by_episode = {}
    for row in rows:
        episode, issuer, ticker = _identity(row)
        if episode in by_episode:
            raise ValueError("Duplicate episode in the decision universe")
        by_episode[episode] = issuer, ticker
    return by_episode


def _rank(
    input_rows: list[dict[str, Any]],
    universe: dict[str, tuple[str, str]],
) -> list[dict[str, Any]]:
    if _index(input_rows) != universe:
        raise ValueError("Both ranking arms must cover all eligible issuer representatives")
    sorted_rows = sorted(
        input_rows, key=lambda row: (-_number(row["score"]), row["issuer_id"], row["ticker"], row["episode_id"])
    )
    return [
        {**row, "rank": rank, "selected": rank <= TOP_SLOTS and row["score"] > 0}
        for rank, row in enumerate(sorted_rows, start=1)
    ]


def _session(
    root: Path,
    item: dict[str, Any],
    decision_day: date,
    approval: dict[str, Any],
    approval_digest: str,
    observed_until: datetime,
) -> dict[str, Any]:
    window = resolve_overnight_window(decision_day)
    decision = window.decision_cutoff_utc
    cal = get_xnys_calendar()
    exit_day = cal.session_offset(pd.Timestamp(decision_day), HOLDING_SESSIONS)
    exit_close = pd.Timestamp(cal.session_close(exit_day)).to_pydatetime()
    if decision > observed_until:
        raise ValueError("Forward session extends past the evidence observation cutoff")
    result: dict[str, Any] = {
        "entry_session_date": decision_day.isoformat(),
        "decision_at": decision.isoformat(),
        "scheduled_exit_at": exit_close.isoformat(),
    }
    if item.get("rankings") is None:
        if item.get("outcomes") is not None:
            raise ValueError("Forward outcomes require a frozen ranking pair")
        return {**result, "state": "missing_rankings"}
    ranking, ranking_digest = _load(root, item["rankings"])
    universe_doc, universe_digest = _load(root, item["universe"])
    membership, membership_digest = _load(root, universe_doc["membership"])
    published = _timestamp(ranking["published_at"])
    if (
        ranking["entry_session_date"] != decision_day.isoformat()
        or _timestamp(ranking["decision_at"]) != decision
        or not decision <= published < decision + _CLOCK_MINUTE
        or published > observed_until
        or ranking["approval_sha256"] != approval_digest
        or ranking["universe_sha256"] != universe_digest
        or _timestamp(approval["frozen_at"]) >= decision
        or universe_doc["entry_session_date"] != decision_day.isoformat()
        or _timestamp(universe_doc["observed_at"]) > decision
        or universe_doc["coverage"] != "complete"
    ):
        raise ValueError("Forward rankings must bind the pre-decision model approval and complete decision-time census")

    episodes = _index(_records(universe_doc, "eligible_episodes"))
    members = _records(membership, "constituents")
    member_pairs = {
        (member["issuer_id"], ticker.replace(".", "-"))
        for member in members
        for ticker in (member["primary_ticker"], *member["secondary_tickers"])
    }
    membership_manifest_digest = membership.pop("manifest_sha256")
    if (
        membership_manifest_digest != json_sha256(membership)
        or membership["schema_version"] != PROSPECTIVE_MANIFEST_SCHEMA_VERSION
        or membership["eligible_for_live_capture"] is not True
        or membership["entry_session_date"] != decision_day.isoformat()
        or _timestamp(membership["decision_cutoff_utc"]) != decision
        or _timestamp(membership["freeze_cutoff_utc"]) >= decision
        or membership["constituents_sha256"] != json_sha256(members)
        or membership["constituent_issuer_count"] != len({member["issuer_id"] for member in members})
        or membership["constituent_issuer_count"] != len(members)
        or membership["total_active_share_lines"] != len(member_pairs)
        or not members
        or any((issuer, ticker.replace(".", "-")) not in member_pairs for issuer, ticker in episodes.values())
    ):
        raise ValueError("Forward census does not reconcile with the verified point-in-time membership roster")
    base, options = approval["without_options"], approval["with_options"]
    bundle, feature_digest = _load(root, ranking["native_feature_bundle"])
    features = _feature_evidence(bundle)
    if features.keys() != episodes.keys() or any(
        feature.entry_session_date != decision_day.isoformat()
        or (feature.issuer_id, feature.ticker) != episodes[episode]
        for episode, feature in features.items()
    ):
        raise ValueError("Forward features must match the full eligible census")
    evidence: dict[str, Any] = {"options_evidence_type": "raw_quote_and_spot_replay"}
    if item.get("derived_capture") is not None:
        receipt, capture_digest = _load(root, item["derived_capture"])
        if capture_digest != ranking.get("derived_capture_sha256"):
            raise ValueError("Rankings are not bound to the independently pinned derived capture")
        evidence = {
            "options_evidence_type": "derived_collector_receipt",
            "derived_capture_sha256": capture_digest,
            "derived_features": qualify_derived_stock_features(
                receipt, bundle, features, window,
                membership_manifest_digest=membership_manifest_digest, require_vix=options == "D",
            ),
        }
    elif ranking.get("derived_capture_sha256") is not None or any(
        not (feature.eligible_arm_b if options == "B" else feature.eligible_arm_d)
        for feature in features.values()
    ):
        raise ValueError("Both ranking arms require complete native feature coverage for the full eligible census")

    seen = set()
    representatives = {}
    for episode, (issuer, ticker) in sorted(episodes.items(), key=lambda entry: (entry[1], entry[0])):
        if issuer not in seen:
            representatives[episode] = issuer, ticker
            seen.add(issuer)

    base, options = approval["without_options"], approval["with_options"]
    decisions = _object(ranking["arms"])
    if set(decisions) != {base, options}:
        raise ValueError("Forward rankings must include the approved options contrast")
    ranks = {arm: _rank(_records(decisions, arm), representatives) for arm in (base, options)}
    selected = {row["episode_id"] for rows in ranks.values() for row in rows if row["selected"]}
    outcomes = {}
    outcome_digest = None
    if item.get("outcomes") is not None:
        evidence, outcome_digest = _load(root, item["outcomes"])
        if evidence["rankings_sha256"] != ranking_digest:
            raise ValueError("Forward outcomes are bound to different rankings")
        for record in _records(evidence, "outcomes"):
            episode = record["episode_id"]
            if episode in outcomes or episode not in selected:
                raise ValueError("Forward outcome has a duplicate or unselected episode")
            outcomes[episode] = _checked_fill(
                record, decision, exit_close, observed_until, approval["slot_capital"]
            )
            stock_fill = outcomes[episode]
            if stock_fill.get("entry_at") is not None and stock_fill["entry_at"] <= published:
                raise ValueError("A forward fill cannot precede publication of the rankings")
            spy_record = record.get("spy_outcome")
            if stock_fill["fill_state"] == "filled" and spy_record is not None:
                deployed = stock_fill["entry_cost"]
                spy_fill = _checked_fill({"outcome": spy_record}, decision, exit_close, observed_until, deployed)
                if spy_fill["fill_state"] == "filled":
                    if (
                        (spy_fill["entry_at"], spy_fill["exit_at"]) != (stock_fill["entry_at"], stock_fill["exit_at"])
                        or not isclose(spy_fill["entry_cost"], deployed, rel_tol=1e-12)
                    ):
                        raise ValueError("Executable SPY evidence must match the stock clocks and deployed capital")
                    stock_fill["spy_slot_return"] = _number(spy_fill["net_return"] * deployed / approval["slot_capital"])
    arms: dict[str, dict[str, Any]] = {}
    state_counts: Counter[str] = Counter()
    for arm, ranked in ranks.items():
        picks = []
        for row in ranked:
            if not row["selected"]:
                continue
            outcome = outcomes.get(row["episode_id"], {})
            fill_state = outcome.get("fill_state", "unknown")
            stock = outcome.get("slot_return")
            spy = 0.0 if fill_state == "no_fill" else outcome.get("spy_slot_return")
            state = "matched" if stock is not None and spy is not None else (
                "pending" if observed_until < exit_close else "incomplete"
            )
            state_counts[state] += 1
            picks.append({
                "episode_id": row["episode_id"], "issuer_id": row["issuer_id"], "ticker": row["ticker"],
                "rank": row["rank"], "score": row["score"], "state": state, "fill_state": fill_state,
                "after_cost_stock_slot_return": stock, "matched_spy_slot_return": spy,
            })
        resolved = all(row["state"] == "matched" for row in picks)
        stock_total = sum(row["after_cost_stock_slot_return"] for row in picks) / TOP_SLOTS if resolved else None
        spy_total = sum(row["matched_spy_slot_return"] for row in picks) / TOP_SLOTS if resolved else None
        arms[arm] = {
            "picks": picks,
            "empty_slots": TOP_SLOTS - len(picks),
            "after_cost_stock_portfolio_return": stock_total,
            "matched_spy_portfolio_return": spy_total,
            "after_cost_excess_return": stock_total - spy_total if stock_total is not None and spy_total is not None else None,
        }
    state = "incomplete" if state_counts["incomplete"] else ("pending" if state_counts["pending"] else "matured")
    left, right = (arms[arm]["after_cost_excess_return"] for arm in (base, options))
    base_picks = {row["episode_id"] for row in arms[base]["picks"]}
    options_picks = {row["episode_id"] for row in arms[options]["picks"]}
    return {
        **result,
        "state": state, "published_at": published.isoformat(), "eligible_episode_count": len(episodes),
        "eligible_issuer_count": len(representatives), "universe_sha256": universe_digest,
        "rankings_sha256": ranking_digest, "outcomes_sha256": outcome_digest,
        "native_feature_bundle_sha256": feature_digest, "membership_sha256": membership_digest,
        **evidence,
        "arms": arms,
        "entered_with_options": [row for row in arms[options]["picks"] if row["episode_id"] not in base_picks],
        "displaced_by_options": [row for row in arms[base]["picks"] if row["episode_id"] not in options_picks],
        "options_incremental_after_cost_excess": right - left if right is not None and left is not None else None,
    }


def evaluate_forward_stock_manifest(path: Path, expected_digest: str) -> dict[str, Any]:
    """Evaluate offline evidence pinned by an operator-approved manifest digest."""
    raw = path.read_bytes()
    if bytes_sha256(raw) != expected_digest:
        raise ValueError("Forward manifest does not match the independently supplied SHA-256")
    manifest = _object(json.loads(raw))
    if manifest["schema_version"] != _SCHEMA:
        raise ValueError("Unknown forward stock manifest schema")
    root = path.parent
    approval, approval_digest = _load(root, manifest["approval"])
    base, options = approval["without_options"], approval["with_options"]
    if _ARMS.get(base) != options or _number(approval["slot_capital"]) <= 0:
        raise ValueError("Frozen approval must identify A/B or C/D and a positive fixed slot size")
    model_digests = {arm: _bound_file(root, approval["models"][arm])[1] for arm in (base, options)}
    if model_digests[base] == model_digests[options]:
        raise ValueError("The frozen options contrast requires distinct model artifacts")
    observed_until = _timestamp(manifest["observed_until"])
    cal = get_xnys_calendar()
    start, end = (date.fromisoformat(manifest[key]) for key in ("first_session", "last_session"))
    sessions = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    rows = _records(manifest, "sessions")
    if (
        len(sessions) == 0 or sessions[0].date() != start or sessions[-1].date() != end
        or [day.date().isoformat() for day in sessions] != [row["entry_session_date"] for row in rows]
    ):
        raise ValueError("Forward manifest must account for every XNYS session in order")
    results = [
        _session(root, row, day.date(), approval, approval_digest, observed_until)
        for day, row in zip(sessions, rows, strict=True)
    ]
    completed = [row for row in results if row["state"] == "matured"]
    return {
        "status": "FORWARD_EVIDENCE_AVAILABLE",
        "manifest_sha256": expected_digest,
        "approval_sha256": approval_digest,
        "model_sha256": model_digests,
        "observed_until": observed_until.isoformat(),
        "return_basis": (
            "Five fixed slots. The SPY sleeve matches each stock's execution interval and initial deployed cost. "
            "Unused capital and confirmed no-fills stay in cash. Each decision is an independent basket."
        ),
        "session_states": dict(Counter(row["state"] for row in results)),
        "last_matured_decision_session": completed[-1]["entry_session_date"] if completed else None,
        "paired_matured_decision_count": len(completed),
        "mean_matured_after_cost_excess_by_arm": {
            arm: mean(row["arms"][arm]["after_cost_excess_return"] for row in completed) if completed else None
            for arm in (base, options)
        },
        "mean_matured_options_incremental_after_cost_excess": (
            mean(row["options_incremental_after_cost_excess"] for row in completed) if completed else None
        ),
        "sessions": results,
    }
