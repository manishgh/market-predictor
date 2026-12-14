"""Input validation, daily-close drawdown, and calendar-year performance attribution."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from market_predictor.modeling.portfolio.contracts import (
    SESSIONS_PER_YEAR,
    CalendarYearReturn,
    FloatArray,
    PortfolioSimulationResult,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    _LedgerState,
    _validate_iso_date,
)
from market_predictor.modeling.portfolio.cost_model import CostModel
from market_predictor.modeling.portfolio.settlement_ledger import DocumentarySettlement


def _is_valid_price(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _compute_max_drawdown(nav: FloatArray) -> float:
    if nav.size == 0:
        return 0.0
    running_peak = np.maximum.accumulate(nav)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(running_peak > 0.0, nav / running_peak - 1.0, 0.0)
    return float(np.min(drawdowns))


def _compute_calendar_year_returns(
    sessions: tuple[str, ...],
    daily_nav_usd: FloatArray,
    spy_buy_hold_nav_usd: FloatArray,
    initial_capital_usd: float,
) -> tuple[tuple[CalendarYearReturn, ...], float]:
    n_sessions = len(sessions)
    if n_sessions == 0:
        return (), 0.0

    results: list[CalendarYearReturn] = []
    start_idx = 0
    while start_idx < n_sessions:
        year = int(sessions[start_idx][:4])
        end_idx = start_idx
        while end_idx + 1 < n_sessions and int(sessions[end_idx + 1][:4]) == year:
            end_idx += 1

        if start_idx == 0:
            port_base = initial_capital_usd
            spy_base = initial_capital_usd
        else:
            port_base = float(daily_nav_usd[start_idx - 1])
            spy_base = float(spy_buy_hold_nav_usd[start_idx - 1])

        port_end = float(daily_nav_usd[end_idx])
        spy_end = float(spy_buy_hold_nav_usd[end_idx])
        port_ret = (port_end / port_base - 1.0) if port_base > 0.0 else 0.0
        spy_ret = (spy_end / spy_base - 1.0) if spy_base > 0.0 else 0.0
        results.append(
            CalendarYearReturn(
                year=year,
                sessions_count=end_idx - start_idx + 1,
                portfolio_return=float(port_ret),
                spy_return=float(spy_ret),
                excess_return=float(port_ret - spy_ret),
            )
        )
        start_idx = end_idx + 1

    positive_years = sum(1 for item in results if item.excess_return > 0.0)
    positive_share = float(positive_years / len(results)) if results else 0.0
    return tuple(results), positive_share


def _validate_inputs(
    sessions: Sequence[str],
    spy_close: FloatArray,
    security_ids: Sequence[str],
    close_prices: FloatArray,
    candidates: Sequence[ScheduledPosition],
    settlements: Sequence[DocumentarySettlement],
    *,
    open_prices: FloatArray | None = None,
    spy_open: FloatArray | None = None,
    unadjusted_prices: FloatArray | None = None,
) -> tuple[
    tuple[str, ...],
    FloatArray,
    FloatArray,
    dict[str, int],
    FloatArray,
    FloatArray,
    FloatArray | None,
    dict[str, list[ScheduledPosition]],
    dict[str, list[DocumentarySettlement]],
]:
    if len(sessions) == 0:
        raise ValueError("sessions must be non-empty")

    session_tuple = tuple(sessions)
    prev_session: str | None = None
    for idx, sess in enumerate(session_tuple):
        _validate_iso_date(sess, f"sessions[{idx}]")
        if prev_session is not None and sess <= prev_session:
            raise ValueError(
                f"sessions must be strictly increasing and unique; "
                f"sessions[{idx - 1}]={prev_session!r} >= sessions[{idx}]={sess!r}"
            )
        prev_session = sess

    spy_arr = np.asarray(spy_close, dtype=np.float64)
    if spy_arr.ndim != 1 or spy_arr.shape != (len(session_tuple),):
        raise ValueError(
            f"spy_close must be 1D of shape {(len(session_tuple),)}, got {spy_arr.shape}"
        )
    if not np.all(np.isfinite(spy_arr)) or not np.all(spy_arr > 0.0):
        raise ValueError("spy_close must contain strictly finite positive prices")

    if spy_open is not None:
        spy_exec_arr = np.asarray(spy_open, dtype=np.float64)
        if spy_exec_arr.ndim != 1 or spy_exec_arr.shape != (len(session_tuple),):
            raise ValueError(
                f"spy_open must be 1D of shape {(len(session_tuple),)}, got {spy_exec_arr.shape}"
            )
        if not np.all(np.isfinite(spy_exec_arr)) or not np.all(spy_exec_arr > 0.0):
            raise ValueError("spy_open must contain strictly finite positive prices")
    else:
        spy_exec_arr = spy_arr

    sec_to_col: dict[str, int] = {}
    for col_idx, sid in enumerate(security_ids):
        if not sid.strip():
            raise ValueError(f"security_ids[{col_idx}] must be non-empty")
        if sid in sec_to_col:
            raise ValueError(f"duplicate security_id {sid!r} in security_ids")
        sec_to_col[sid] = col_idx

    close_arr = np.asarray(close_prices, dtype=np.float64)
    expected_shape = (len(session_tuple), len(security_ids))
    if close_arr.ndim != 2 or close_arr.shape != expected_shape:
        raise ValueError(
            f"close_prices shape {close_arr.shape} != expected {expected_shape}"
        )

    if open_prices is not None:
        exec_arr = np.asarray(open_prices, dtype=np.float64)
        if exec_arr.ndim != 2 or exec_arr.shape != expected_shape:
            raise ValueError(
                f"open_prices shape {exec_arr.shape} != expected {expected_shape}"
            )
    else:
        exec_arr = close_arr

    unadj_arr: FloatArray | None = None
    if unadjusted_prices is not None:
        unadj_arr = np.asarray(unadjusted_prices, dtype=np.float64)
        if unadj_arr.ndim != 2 or unadj_arr.shape != expected_shape:
            raise ValueError(
                f"unadjusted_prices shape {unadj_arr.shape} != expected {expected_shape}"
            )

    session_set = set(session_tuple)
    candidates_by_entry: dict[str, list[ScheduledPosition]] = {}
    seen_candidate_keys: set[tuple[str, str]] = set()
    for cand in candidates:
        key = (cand.entry_date, cand.security_id)
        if key in seen_candidate_keys:
            raise ValueError(
                f"duplicate ScheduledPosition for entry_date={cand.entry_date!r}, "
                f"security_id={cand.security_id!r}"
            )
        seen_candidate_keys.add(key)
        if cand.entry_date in session_set:
            if cand.security_id not in sec_to_col:
                raise ValueError(
                    f"candidate security_id={cand.security_id!r} on {cand.entry_date!r} "
                    "not found in security_ids"
                )
            candidates_by_entry.setdefault(cand.entry_date, []).append(cand)

    settlements_by_sid: dict[str, list[DocumentarySettlement]] = {}
    seen_settlement_keys: set[tuple[str, str]] = set()
    for rec in settlements:
        rec.validate()
        s_key = (rec.security_id, rec.effective_date)
        if s_key in seen_settlement_keys:
            raise ValueError(f"duplicate documentary settlement for {s_key!r}")
        seen_settlement_keys.add(s_key)
        settlements_by_sid.setdefault(rec.security_id, []).append(rec)

    return (
        session_tuple,
        spy_arr,
        spy_exec_arr,
        sec_to_col,
        close_arr,
        exec_arr,
        unadj_arr,
        candidates_by_entry,
        settlements_by_sid,
    )


def _build_simulation_result(
    *,
    session_tuple: tuple[str, ...],
    spy_arr: FloatArray,
    state: _LedgerState,
    daily_nav_usd: FloatArray,
    daily_stock_weight: FloatArray,
    daily_spy_weight: FloatArray,
    daily_cash_weight: FloatArray,
    config: SleeveConfig,
    cost_model: CostModel,
    excluded_security_ids: frozenset[str],
    spy_entry_px: float | None = None,
) -> PortfolioSimulationResult:
    """Finalize unrealized P&L attribution, SPY benchmark comparison, and summary metrics."""
    issuer_pnl_usd: dict[str, float] = dict(state.realized_pnl_by_sid)
    for lot in state.open_lots:
        if lot.mark_is_stale:
            raise UnresolvedExitError(
                lot.security_id,
                lot.entry_date,
                lot.exit_date,
                reason=(
                    f"open position has missing/non-positive price on final session "
                    f"{session_tuple[-1]!r} and no unique verified DocumentarySettlement"
                ),
            )
        unrealized_pnl = (
            lot.shares * lot.last_valid_price - lot.entry_notional_usd - lot.entry_cost_usd
        )
        issuer_pnl_usd[lot.security_id] = (
            issuer_pnl_usd.get(lot.security_id, 0.0) + unrealized_pnl
        )

    n_sessions = len(session_tuple)
    spy_rate = cost_model.one_way_rate("spy")
    final_nav = float(daily_nav_usd[-1])
    total_return = float(final_nav / config.initial_capital_usd - 1.0)
    if final_nav <= 0.0:
        annualized_return = -1.0
    elif n_sessions <= 1:
        annualized_return = total_return
    else:
        years = float(n_sessions) / SESSIONS_PER_YEAR if spy_entry_px is not None else float(n_sessions - 1) / SESSIONS_PER_YEAR
        annualized_return = float((final_nav / config.initial_capital_usd) ** (1.0 / years) - 1.0)

    spy_base_px = float(spy_entry_px) if (spy_entry_px is not None and spy_entry_px > 0.0) else float(spy_arr[0])
    daily_close_max_drawdown = _compute_max_drawdown(daily_nav_usd)
    spy_buy_hold_nav_usd = config.initial_capital_usd * (spy_arr / spy_base_px)
    spy_buy_hold_gross_return = float(spy_arr[-1] / spy_base_px - 1.0)
    spy_buy_hold_net_return = float((spy_arr[-1] / spy_base_px) / (1.0 + spy_rate) - 1.0)
    spy_buy_hold_max_drawdown = _compute_max_drawdown(spy_buy_hold_nav_usd)
    excess_return_vs_spy = float(total_return - spy_buy_hold_gross_return)

    calendar_year_returns, positive_excess_year_share = _compute_calendar_year_returns(
        sessions=session_tuple,
        daily_nav_usd=daily_nav_usd,
        spy_buy_hold_nav_usd=spy_buy_hold_nav_usd,
        initial_capital_usd=config.initial_capital_usd,
    )

    sorted_desc = sorted(issuer_pnl_usd.items(), key=lambda kv: (-kv[1], kv[0]))
    sorted_asc = sorted(issuer_pnl_usd.items(), key=lambda kv: (kv[1], kv[0]))
    return PortfolioSimulationResult(
        sessions=session_tuple,
        daily_nav_usd=daily_nav_usd,
        daily_stock_weight=daily_stock_weight,
        daily_spy_weight=daily_spy_weight,
        daily_cash_weight=daily_cash_weight,
        total_return=total_return,
        annualized_return=annualized_return,
        daily_close_max_drawdown=daily_close_max_drawdown,
        spy_buy_hold_nav_usd=spy_buy_hold_nav_usd,
        spy_buy_hold_gross_return=spy_buy_hold_gross_return,
        spy_buy_hold_net_return=spy_buy_hold_net_return,
        spy_buy_hold_return=spy_buy_hold_gross_return,
        spy_buy_hold_max_drawdown=spy_buy_hold_max_drawdown,
        excess_return_vs_spy=excess_return_vs_spy,
        total_transaction_costs_usd=float(state.total_transaction_costs_usd),
        total_turnover_notional_usd=float(state.total_turnover_notional_usd),
        average_stock_weight=float(np.mean(daily_stock_weight)),
        average_spy_weight=float(np.mean(daily_spy_weight)),
        average_cash_weight=float(np.mean(daily_cash_weight)),
        calendar_year_returns=calendar_year_returns,
        positive_excess_year_share=positive_excess_year_share,
        issuer_pnl_usd=issuer_pnl_usd,
        top_contributors=tuple(sorted_desc[:10]),
        bottom_contributors=tuple(sorted_asc[:10]),
        total_trades=state.total_trades,
        settlement_events_applied=state.settlement_events_applied,
        config=config,
        cost_model=cost_model,
        excluded_security_ids=excluded_security_ids,
    )


__all__ = [
    "_build_simulation_result",
    "_compute_calendar_year_returns",
    "_compute_max_drawdown",
    "_is_valid_price",
    "_validate_inputs",
]
