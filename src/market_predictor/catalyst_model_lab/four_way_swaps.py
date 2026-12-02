"""Attribute matched out-of-fold stock selections with fixed-capital return accounting."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from market_predictor.catalyst_model_lab.four_way_inputs import TOP_SLOTS


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _sum_known(values: Iterable[float | None]) -> float | None:
    values = tuple(values)
    return None if any(v is None for v in values) else sum(v for v in values if v is not None)


def _observed_summary(values: Iterable[float | None]) -> dict[str, int | float | None]:
    observed = [value for value in values if value is not None]
    return {"observed_count": len(observed), "mean": sum(observed) / len(observed) if observed else None}


def _delta(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else left - right


def _outcome(row: dict[str, Any]) -> dict[str, Any]:
    state = row["fill_state"]
    net_return = _finite(row["net_return"])
    slot_return = _finite(row["slot_return"])
    if state == "filled":
        if net_return is None or slot_return is None:
            raise ValueError("Filled selection lacks earned returns")
    elif state == "no_fill":
        if net_return is not None or slot_return != 0:
            raise ValueError("Unfilled slot must earn zero with no security return")
    elif state not in {"partial", "pending", "unknown"} or net_return is not None or slot_return is not None:
        raise ValueError("Unresolved selection has an invalid fill state or a reported return")
    return {
        "fill_state": state,
        "entry_at": row.get("entry_at"),
        "exit_at": row.get("exit_at"),
        "security_net_return": net_return,
        "slot_net_return": slot_return,
    }


def _per_stock(base: dict[str, Any], comparison: dict[str, Any], slot_capital: float) -> dict[str, Any]:
    common = ("episode_id", "issuer_id", "ticker", "fill_state")
    if any(base[key] != comparison[key] for key in common):
        raise ValueError("Paired scores disagree about security identity or fill provenance")
    outcome = _outcome(base)
    if outcome != _outcome(comparison):
        raise ValueError("Paired scores disagree about their observed outcomes")
    base_selected = base["selected"]
    comparison_selected = comparison["selected"]
    slot_return = outcome["slot_net_return"]
    base_contribution = None if base_selected and slot_return is None else (slot_return / TOP_SLOTS if base_selected else 0.0)
    comparison_contribution = (
        None if comparison_selected and slot_return is None else (slot_return / TOP_SLOTS if comparison_selected else 0.0)
    )
    delta: float | None
    if base_selected and comparison_selected:
        membership = "retained"
        delta = 0.0  # Identical slot and outcome cancel even if the outcome is unresolved.
    else:
        membership = "entered" if comparison_selected else "displaced"
        delta = _delta(comparison_contribution, base_contribution)
    return {
        **{key: base[key] for key in common},
        **outcome,
        "change": membership,
        "base_score": _finite(base["score"]),
        "comparison_score": _finite(comparison["score"]),
        "base_rank": base["rank"],
        "comparison_rank": comparison["rank"],
        "implied_move": _finite(comparison.get("implied_move")),
        "gap_in_implied_moves": _finite(comparison.get("gap_in_implied_moves")),
        "signed_gap_x_vix_term_ratio": _finite(comparison.get("signed_gap_x_vix_term_ratio")),
        "selected_in_base": base_selected,
        "selected_in_comparison": comparison_selected,
        "base_portfolio_contribution": base_contribution,
        "comparison_portfolio_contribution": comparison_contribution,
        "portfolio_contribution_diff": delta,
        "net_pnl_diff_dollars": None if delta is None else delta * TOP_SLOTS * slot_capital,
    }


def _day_report(
    key: tuple[int, str],
    base: dict[str, dict[str, Any]],
    comparison: dict[str, dict[str, Any]],
    slot_capital: float,
) -> dict[str, Any]:
    if base.keys() != comparison.keys():
        raise ValueError("Stock swaps require identical scored candidates in both arms")
    base_selected = {episode for episode, row in base.items() if row["selected"]}
    comparison_selected = {episode for episode, row in comparison.items() if row["selected"]}
    for index, selected in ((base, base_selected), (comparison, comparison_selected)):
        if len(selected) > TOP_SLOTS or len({index[e]["issuer_id"] for e in selected}) != len(selected):
            raise ValueError("Invalid top-five issuer selection")
    stocks = {
        episode: _per_stock(base[episode], comparison[episode], slot_capital) for episode in sorted(base_selected | comparison_selected)
    }
    for episode in base.keys() - stocks.keys():
        if any(base[episode][key] != comparison[episode][key] for key in ("issuer_id", "ticker")):
            raise ValueError("Paired scores disagree about unselected security identity")
    entered = sorted(
        (stocks[episode] for episode in comparison_selected - base_selected),
        key=lambda row: (row["comparison_rank"], row["ticker"], row["episode_id"]),
    )
    displaced = sorted(
        (stocks[episode] for episode in base_selected - comparison_selected),
        key=lambda row: (row["base_rank"], row["ticker"], row["episode_id"]),
    )
    swaps: list[dict[str, Any]] = []
    for order in range(max(len(entered), len(displaced))):
        incoming = entered[order] if order < len(entered) else None
        outgoing = displaced[order] if order < len(displaced) else None
        pnl = _sum_known(item["net_pnl_diff_dollars"] for item in (incoming, outgoing) if item is not None)
        swaps.append(
            {
                "pair_ordinal": order + 1,
                "entered": incoming,
                "displaced": outgoing,
                "net_pnl_diff_dollars": pnl,
                "portfolio_contribution_diff": None if pnl is None else pnl / (TOP_SLOTS * slot_capital),
            }
        )
    base_total = _sum_known(row["base_portfolio_contribution"] for row in stocks.values())
    comparison_total = _sum_known(row["comparison_portfolio_contribution"] for row in stocks.values())
    return {
        "fold": key[0],
        "entry_session_date": key[1],
        "candidate_episodes": len(base),
        "base_selected": len(base_selected),
        "comparison_selected": len(comparison_selected),
        "base_empty_slots": TOP_SLOTS - len(base_selected),
        "comparison_empty_slots": TOP_SLOTS - len(comparison_selected),
        "base_unfilled_slots": sum(stocks[ep]["fill_state"] == "no_fill" for ep in base_selected),
        "comparison_unfilled_slots": sum(stocks[ep]["fill_state"] == "no_fill" for ep in comparison_selected),
        "base_portfolio_return": base_total,
        "comparison_portfolio_return": comparison_total,
        "observed_portfolio_return_diff": _delta(comparison_total, base_total),
        "swap_portfolio_contribution_diff": _sum_known(row["portfolio_contribution_diff"] for row in swaps),
        "stocks": list(stocks.values()),
        "swaps": swaps,
    }


def build_swap_report(
    scored_rows: Iterable[dict[str, Any]],
    *,
    scored_sessions: Iterable[tuple[int, str]],
    base_arm: str,
    comparison_arm: str,
    slot_capital: float = 10_000.0,
) -> dict[str, Any]:
    """Report every scored session and every selected name on a common five-slot basis."""
    if not math.isfinite(slot_capital) or slot_capital <= 0 or base_arm == comparison_arm:
        raise ValueError("Swap report requires distinct arms and positive finite slot capital")
    sessions = tuple(scored_sessions)
    if len(set(sessions)) != len(sessions):
        raise ValueError("Duplicate out-of-fold session")
    session_set = set(sessions)
    grouped: dict[tuple[int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in scored_rows:
        arm = row["arm"]
        if arm not in (base_arm, comparison_arm):
            continue
        key = (row["fold"], row["entry_session_date"])
        if key not in session_set:
            raise ValueError("Out-of-fold row has no matching session")
        if _finite(row["score"]) is None or not isinstance(row["selected"], bool):
            raise ValueError("Score and selection decision must be recorded")
        cell = grouped[(*key, arm)]
        if row["episode_id"] in cell:
            raise ValueError("Duplicate out-of-fold episode in one arm")
        cell[row["episode_id"]] = row
    days = [_day_report(key, grouped[(*key, base_arm)], grouped[(*key, comparison_arm)], slot_capital) for key in sorted(sessions)]
    fill_counts = Counter(row["fill_state"] for day in days for row in day["stocks"] if row["change"] != "retained")
    pair_contributions = [swap["portfolio_contribution_diff"] for day in days for swap in day["swaps"]]
    return {
        "base_arm": base_arm,
        "comparison_arm": comparison_arm,
        "fixed_portfolio_capital": TOP_SLOTS * slot_capital,
        "fixed_slot_capital": slot_capital,
        "return_basis": "net earned P&L divided by five fixed slots; empty and expired unfilled slots earn zero",
        "aggregation": "independent entry-session baskets; no compounded NAV or overlapping funding claim",
        "pairing": "entered and displaced names paired ordinally by own-arm rank; null means cash",
        "scored_session_count": len(days),
        "changed_session_count": sum(bool(day["swaps"]) for day in days),
        "changed_stock_fill_states": dict(sorted(fill_counts.items())),
        "swap_pair_count": len(pair_contributions),
        "unresolved_swap_pair_count": pair_contributions.count(None),
        "resolved_swap_pair_count": len(pair_contributions) - pair_contributions.count(None),
        "observed_swap_pair_contribution": _observed_summary(pair_contributions),
        "observed_changed_session_swap_contribution": _observed_summary(
            day["swap_portfolio_contribution_diff"] for day in days if day["swaps"]
        ),
        "observed_full_basket_difference": _observed_summary(day["observed_portfolio_return_diff"] for day in days),
        "unresolved_full_basket_count": sum(day["observed_portfolio_return_diff"] is None for day in days),
        "sessions": days,
    }
