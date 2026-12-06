"""Reconcile feature evidence against the decision-time candidate census before ranking."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

import pandas as pd

IDENTITY = ["entry_session_date", "issuer_id", "ticker", "episode_id"]


def universe_coverage(
    universe: pd.DataFrame, observed: pd.DataFrame, sessions: Sequence[date],
) -> tuple[pd.DataFrame, dict[str, set[str]], dict[str, Any]]:
    expected = universe[IDENTITY].sort_values(IDENTITY)
    evidence = observed[[*IDENTITY, "options_covered", "vix_covered"]]
    if expected["episode_id"].duplicated().any() or evidence["episode_id"].duplicated().any():
        raise ValueError("Duplicate episode in the universe or evidence")
    census = expected.merge(evidence, how="outer", on=IDENTITY, validate="one_to_one", indicator=True)
    if census["_merge"].eq("right_only").any():
        raise ValueError("Evidence contains a candidate identity or session outside the frozen universe")
    census["candidate_evidence_present"] = census.pop("_merge").eq("both")
    for column in ("options_covered", "vix_covered"):
        census[column] = census[column].eq(True)
    census["common_intersection"] = census["options_covered"] & census["vix_covered"]
    census = census.sort_values(IDENTITY).reset_index(drop=True)
    grid = [s.isoformat() for s in sessions]
    if not census["entry_session_date"].isin(grid).all():
        raise ValueError("Universe contains a candidate outside the decision calendar")
    grouped = census.groupby("entry_session_date")
    counts = grouped.size().reindex(grid, fill_value=0).to_frame("eligible")
    counts["eligible_issuers"] = grouped["issuer_id"].nunique().reindex(grid, fill_value=0)
    complete = {}
    summary: dict[str, Any] = {
        "eligible_episodes": len(census),
        "distinct_issuers": int(census["issuer_id"].nunique()),
        "distinct_tickers": int(census["ticker"].nunique()),
        "event_sessions": int(counts["eligible"].gt(0).sum()),
        "sessions_with_six_or_more_issuers": int(counts["eligible_issuers"].ge(6).sum()),
        "missing_candidate_records": int((~census["candidate_evidence_present"]).sum()),
    }
    for name in ("options_covered", "vix_covered", "common_intersection"):
        counts[name] = grouped[name].sum().reindex(grid, fill_value=0)
        full = counts[name].eq(counts["eligible"])
        complete[name] = set(counts.index[full])
        summary[name] = {
            "covered_episodes": int(census[name].sum()),
            "missing_episodes": int((~census[name]).sum()),
            "complete_event_sessions": int((full & counts["eligible"].gt(0)).sum()),
            "complete_sessions_with_six_or_more_issuers": int((full & counts["eligible_issuers"].ge(6)).sum()),
            "partial_event_sessions": int((~full & counts[name].gt(0)).sum()),
        }
    summary["sessions"] = counts.rename_axis("entry_session_date").reset_index().to_dict("records")
    return census, complete, summary
