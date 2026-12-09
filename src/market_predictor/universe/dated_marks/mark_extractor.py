"""Rename-safe daily mark extraction for entry/exit holding returns and daily NAV paths."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from market_predictor.universe.dated_marks.bar_bridge import (
    compute_cross_ticker_bridge,
    extract_bars_map,
    index_ticker_bars,
)
from market_predictor.universe.dated_marks.contracts import (
    DEFAULT_SEC_IDENTITY_PATH,
    BarPoint,
    HoldingMarkResolution,
    MarkResolutionStatus,
    coerce_session_date,
    unresolved_holding_mark,
)
from market_predictor.universe.dated_marks.series_extractor import (
    resolve_holding_mark_series,
)
from market_predictor.universe.dated_marks.span_resolver import (
    load_identity_spans,
    resolve_dated_ticker,
)


def resolve_entry_exit_marks(
    security_id: str,
    entry_date: date | datetime | str,
    exit_date: date | datetime | str,
    *,
    identity_spans: pd.DataFrame | None = None,
    identity_path: Path = DEFAULT_SEC_IDENTITY_PATH,
    bars_root: Path | None = None,
    bars_by_ticker: Mapping[str, pd.DataFrame] | None = None,
    bars_df: pd.DataFrame | None = None,
    verify_hashes: bool = True,
    require_consistent_adjustment_basis: bool = True,
    volume_match_tolerance: float = 0.01,
) -> HoldingMarkResolution:
    """Resolve entry and exit daily close marks and gross return for ``security_id`` across renames."""
    d_entry = coerce_session_date(entry_date)
    d_exit = coerce_session_date(exit_date)
    if d_entry > d_exit:
        return unresolved_holding_mark(
            status="invalid_date_order",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            detail=f"entry_date {d_entry.isoformat()} is after exit_date {d_exit.isoformat()}",
        )

    spans = identity_spans if identity_spans is not None else load_identity_spans(identity_path)
    entry_res = resolve_dated_ticker(security_id, d_entry, spans)
    if entry_res.status != "resolved" or entry_res.ticker is None:
        fail_status: MarkResolutionStatus = (
            "invalid_security_id"
            if entry_res.status == "invalid_security_id"
            else (
                "ambiguous_entry_identity_span"
                if entry_res.status == "ambiguous_identity_span"
                else "missing_entry_identity_span"
            )
        )
        return unresolved_holding_mark(
            status=fail_status,
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            detail=entry_res.detail,
        )

    exit_res = resolve_dated_ticker(security_id, d_exit, spans)
    if exit_res.status != "resolved" or exit_res.ticker is None:
        fail_status_exit: MarkResolutionStatus = (
            "ambiguous_exit_identity_span"
            if exit_res.status == "ambiguous_identity_span"
            else "missing_exit_identity_span"
        )
        return unresolved_holding_mark(
            status=fail_status_exit,
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_res.ticker,
            detail=exit_res.detail,
        )

    entry_tkr = entry_res.ticker
    exit_tkr = exit_res.ticker
    renamed = entry_tkr != exit_tkr
    matched_sids = tuple(
        s for s in (entry_res.matched_security_id, exit_res.matched_security_id) if s is not None
    )

    bars_map = extract_bars_map(
        tickers=(entry_tkr, exit_tkr),
        security_ids=matched_sids,
        bars_root=bars_root,
        bars_by_ticker=bars_by_ticker,
        bars_df=bars_df,
        verify_hashes=verify_hashes,
    )

    entry_points, entry_adj, entry_msg = index_ticker_bars(bars_map.get(entry_tkr, pd.DataFrame()), ticker=entry_tkr)
    if entry_points is None:
        return unresolved_holding_mark(
            status="conflicting_bars",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            detail=entry_msg,
        )

    exit_points: dict[date, BarPoint]
    if exit_tkr == entry_tkr:
        exit_points, exit_adj = entry_points, entry_adj
    else:
        raw_exit_points, exit_adj, exit_msg = index_ticker_bars(bars_map.get(exit_tkr, pd.DataFrame()), ticker=exit_tkr)
        if raw_exit_points is None:
            return unresolved_holding_mark(
                status="conflicting_bars",
                security_id_query=security_id,
                entry_date=d_entry,
                exit_date=d_exit,
                entry_ticker=entry_tkr,
                exit_ticker=exit_tkr,
                renamed_during_holding=renamed,
                detail=exit_msg,
            )
        exit_points = raw_exit_points

    entry_pt = entry_points.get(d_entry)
    if entry_pt is None:
        return unresolved_holding_mark(
            status="missing_entry_bar",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            detail=f"Missing entry close bar for {entry_tkr} on {d_entry.isoformat()}",
        )
    if not math.isfinite(entry_pt.close) or entry_pt.close <= 0.0:
        return unresolved_holding_mark(
            status="invalid_entry_price",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close_observed=entry_pt.close,
            detail=f"Non-positive or non-finite entry close for {entry_tkr} on {d_entry.isoformat()}: {entry_pt.close}",
        )

    exit_pt = exit_points.get(d_exit)
    if exit_pt is None:
        return unresolved_holding_mark(
            status="missing_exit_bar",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close_observed=entry_pt.close,
            detail=f"Missing exit close bar for {exit_tkr} on {d_exit.isoformat()}",
        )
    if not math.isfinite(exit_pt.close) or exit_pt.close <= 0.0:
        return unresolved_holding_mark(
            status="invalid_exit_price",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close_observed=entry_pt.close,
            detail=f"Non-positive or non-finite exit close for {exit_tkr} on {d_exit.isoformat()}: {exit_pt.close}",
        )

    if not renamed:
        gross_ret = exit_pt.close / entry_pt.close - 1.0
        return HoldingMarkResolution(
            status="resolved",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=False,
            entry_close=entry_pt.close,
            exit_close=exit_pt.close,
            entry_close_observed=entry_pt.close,
            adjustment_bridge_factor=1.0,
            bridge_link_date=None,
            gross_return=gross_ret,
            price_basis="same_ticker_series",
            detail=f"Resolved single-ticker holding {entry_tkr} ({d_entry.isoformat()}..{d_exit.isoformat()})",
        )

    bridge_status, price_basis, bridge_factor, link_date, bridge_detail = compute_cross_ticker_bridge(
        entry_ticker=entry_tkr,
        exit_ticker=exit_tkr,
        entry_date=d_entry,
        exit_date=d_exit,
        entry_points=entry_points,
        exit_points=exit_points,
        entry_adj=entry_adj,
        exit_adj=exit_adj,
        require_consistent_adjustment_basis=require_consistent_adjustment_basis,
        volume_match_tolerance=volume_match_tolerance,
    )
    if bridge_status != "resolved" or bridge_factor is None:
        return unresolved_holding_mark(
            status=bridge_status,
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=True,
            exit_close=exit_pt.close,
            entry_close_observed=entry_pt.close,
            bridge_link_date=link_date,
            detail=bridge_detail,
        )

    rebased_entry = (
        exit_points[d_entry].close
        if price_basis == "rebased_via_continuous_exit_adjusted_series"
        else entry_pt.close * bridge_factor
    )
    gross_ret = exit_pt.close / rebased_entry - 1.0
    return HoldingMarkResolution(
        status="resolved",
        security_id_query=security_id,
        entry_date=d_entry,
        exit_date=d_exit,
        entry_ticker=entry_tkr,
        exit_ticker=exit_tkr,
        renamed_during_holding=True,
        entry_close=rebased_entry,
        exit_close=exit_pt.close,
        entry_close_observed=entry_pt.close,
        adjustment_bridge_factor=bridge_factor,
        bridge_link_date=link_date,
        gross_return=gross_ret,
        price_basis=price_basis,
        detail=bridge_detail,
    )


__all__ = ["resolve_entry_exit_marks", "resolve_holding_mark_series"]

