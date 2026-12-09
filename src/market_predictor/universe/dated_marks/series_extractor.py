"""Rename-safe daily close mark series extraction for multi-day NAV replays."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
    HoldingSeriesResolution,
    MarkResolutionStatus,
    PriceBasis,
    coerce_session_date,
    unresolved_holding_series,
)
from market_predictor.universe.dated_marks.span_resolver import (
    load_identity_spans,
    resolve_dated_ticker,
)


def resolve_holding_mark_series(
    security_id: str,
    session_dates: Sequence[date | datetime | str],
    *,
    identity_spans: pd.DataFrame | None = None,
    identity_path: Path = DEFAULT_SEC_IDENTITY_PATH,
    bars_root: Path | None = None,
    bars_by_ticker: Mapping[str, pd.DataFrame] | None = None,
    bars_df: pd.DataFrame | None = None,
    verify_hashes: bool = True,
    require_consistent_adjustment_basis: bool = True,
    volume_match_tolerance: float = 0.01,
) -> HoldingSeriesResolution:
    """Resolve a daily close series over ``session_dates`` on one consistent adjustment basis."""
    dates = tuple(coerce_session_date(d) for d in session_dates)
    if not dates:
        return unresolved_holding_series(
            status="invalid_date_order",
            security_id_query=security_id,
            dates=(),
            detail="session_dates must be non-empty",
        )
    if any(dates[i] > dates[i + 1] for i in range(len(dates) - 1)):
        return unresolved_holding_series(
            status="invalid_date_order",
            security_id_query=security_id,
            dates=dates,
            detail="session_dates must be sorted ascending",
        )

    spans = identity_spans if identity_spans is not None else load_identity_spans(identity_path)
    resolutions = [resolve_dated_ticker(security_id, d, spans) for d in dates]
    for res in resolutions:
        if res.status != "resolved" or res.ticker is None:
            fail_st: MarkResolutionStatus = (
                "invalid_security_id"
                if res.status == "invalid_security_id"
                else (
                    "ambiguous_identity_span"
                    if res.status == "ambiguous_identity_span"
                    else "missing_identity_span"
                )
            )
            return unresolved_holding_series(
                status=fail_st,
                security_id_query=security_id,
                dates=dates,
                detail=res.detail,
            )

    tickers = tuple(res.ticker for res in resolutions if res.ticker is not None)
    unique_tickers = tuple(dict.fromkeys(tickers))
    matched_sids = tuple(
        dict.fromkeys(res.matched_security_id for res in resolutions if res.matched_security_id is not None)
    )
    bars_map = extract_bars_map(
        tickers=unique_tickers,
        security_ids=matched_sids,
        bars_root=bars_root,
        bars_by_ticker=bars_by_ticker,
        bars_df=bars_df,
        verify_hashes=verify_hashes,
    )

    indexed: dict[str, dict[date, BarPoint]] = {}
    adj_by_tkr: dict[str, str | None] = {}
    for tkr in unique_tickers:
        pts, adj, msg = index_ticker_bars(bars_map.get(tkr, pd.DataFrame()), ticker=tkr)
        if pts is None:
            return unresolved_holding_series(
                status="conflicting_bars",
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                detail=msg,
            )
        indexed[tkr] = pts
        adj_by_tkr[tkr] = adj

    if len(unique_tickers) == 1:
        tkr = unique_tickers[0]
        single_pts = indexed[tkr]
        closes_single: list[float] = []
        for d in dates:
            pt = single_pts.get(d)
            if pt is None:
                return unresolved_holding_series(
                    status="missing_bar",
                    security_id_query=security_id,
                    dates=dates,
                    tickers=tickers,
                    detail=f"Missing close bar for {tkr} on {d.isoformat()}",
                )
            if not math.isfinite(pt.close) or pt.close <= 0.0:
                return unresolved_holding_series(
                    status="invalid_price",
                    security_id_query=security_id,
                    dates=dates,
                    tickers=tickers,
                    detail=f"Invalid close price for {tkr} on {d.isoformat()}: {pt.close}",
                )
            closes_single.append(pt.close)
        return HoldingSeriesResolution(
            status="resolved",
            security_id_query=security_id,
            dates=dates,
            tickers=tickers,
            closes=tuple(closes_single),
            gross_return=closes_single[-1] / closes_single[0] - 1.0,
            price_basis="same_ticker_series",
            adjustment_bridge_factor=1.0,
            bridge_link_date=None,
            detail=f"Resolved {len(dates)} daily marks for {tkr}",
        )

    terminal_tkr = tickers[-1]
    terminal_pts = indexed[terminal_tkr]
    terminal_adj = adj_by_tkr[terminal_tkr]
    bridge_by_tkr: dict[str, float] = {terminal_tkr: 1.0}
    chosen_basis: PriceBasis = "same_ticker_series"
    chosen_link_date: date | None = None
    first_bridge: float | None = None

    for tkr in unique_tickers:
        if tkr == terminal_tkr:
            continue
        tkr_dates = [d for d, tk in zip(dates, tickers, strict=True) if tk == tkr]
        st, basis, factor, link_d, detail = compute_cross_ticker_bridge(
            entry_ticker=tkr,
            exit_ticker=terminal_tkr,
            entry_date=tkr_dates[0],
            exit_date=dates[-1],
            entry_points=indexed[tkr],
            exit_points=terminal_pts,
            entry_adj=adj_by_tkr[tkr],
            exit_adj=terminal_adj,
            require_consistent_adjustment_basis=require_consistent_adjustment_basis,
            volume_match_tolerance=volume_match_tolerance,
        )
        if st != "resolved" or factor is None:
            return unresolved_holding_series(
                status=st,
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                bridge_link_date=link_d,
                detail=detail,
            )
        bridge_by_tkr[tkr] = factor
        if first_bridge is None:
            first_bridge = factor
            chosen_basis = basis
            chosen_link_date = link_d

    closes_multi: list[float] = []
    for d, tkr in zip(dates, tickers, strict=True):
        pt = indexed[tkr].get(d)
        if pt is None:
            return unresolved_holding_series(
                status="missing_bar",
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                bridge_link_date=chosen_link_date,
                detail=f"Missing close bar for {tkr} on {d.isoformat()}",
            )
        if not math.isfinite(pt.close) or pt.close <= 0.0:
            return unresolved_holding_series(
                status="invalid_price",
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                bridge_link_date=chosen_link_date,
                detail=f"Invalid close price for {tkr} on {d.isoformat()}: {pt.close}",
            )
        if (
            tkr != terminal_tkr
            and chosen_basis == "rebased_via_continuous_exit_adjusted_series"
            and d in terminal_pts
            and math.isfinite(terminal_pts[d].close)
            and terminal_pts[d].close > 0.0
        ):
            closes_multi.append(terminal_pts[d].close)
        else:
            closes_multi.append(pt.close * bridge_by_tkr[tkr])

    return HoldingSeriesResolution(
        status="resolved",
        security_id_query=security_id,
        dates=dates,
        tickers=tickers,
        closes=tuple(closes_multi),
        gross_return=closes_multi[-1] / closes_multi[0] - 1.0,
        price_basis=chosen_basis,
        adjustment_bridge_factor=first_bridge,
        bridge_link_date=chosen_link_date,
        detail=f"Resolved {len(dates)} daily marks across rename {' -> '.join(unique_tickers)}",
    )


__all__ = ["resolve_holding_mark_series"]
