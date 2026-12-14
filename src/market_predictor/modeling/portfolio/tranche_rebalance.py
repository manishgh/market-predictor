"""Standard overlapping-tranche entries and end-of-session idle/Core-SPY rebalance sweeps."""

from __future__ import annotations

from collections.abc import Sequence

from market_predictor.modeling.portfolio.contracts import (
    _ZERO_TOL,
    FloatArray,
    ScheduledPosition,
    SleeveConfig,
    _LedgerState,
    _OpenLot,
)
from market_predictor.modeling.portfolio.cost_model import CostModel
from market_predictor.modeling.portfolio.hysteresis_rebalance import _liquidate_spy_for_cash_need
from market_predictor.modeling.portfolio.performance_metrics import _is_valid_price


def _execute_tranche_entries(
    *,
    state: _LedgerState,
    t_idx: int,
    spy_px: float,
    spy_rate: float,
    close_arr: FloatArray,
    sec_to_col: dict[str, int],
    day_candidates: Sequence[ScheduledPosition] | None,
    is_parked: bool,
    config: SleeveConfig,
    cost_model: CostModel,
    excluded_security_ids: frozenset[str],
) -> float:
    """Mark pre-entry equity and allocate one scheduled entry tranche within sleeve & cap bounds."""
    locked_cash = sum(s_lot.proceeds_usd for s_lot in state.settled_lots)
    current_open_stock_value = sum(lot.shares * lot.last_valid_price for lot in state.open_lots)
    current_spy_value = state.spy_shares * spy_px
    current_nav = state.cash + locked_cash + current_spy_value + current_open_stock_value

    if is_parked or not day_candidates or current_nav <= _ZERO_TOL:
        return locked_cash

    max_sleeve_dollars = current_nav * (1.0 - config.core_spy_weight)
    available_sleeve_capacity = max(0.0, max_sleeve_dollars - current_open_stock_value - locked_cash)
    tranche_budget = min(
        max_sleeve_dollars / float(config.overlapping_tranches),
        available_sleeve_capacity,
    )
    if tranche_budget <= _ZERO_TOL:
        return locked_cash

    existing_name_value: dict[str, float] = {}
    existing_biotech_value = 0.0
    for lot in state.open_lots:
        lot_val = lot.shares * lot.last_valid_price
        existing_name_value[lot.security_id] = existing_name_value.get(lot.security_id, 0.0) + lot_val
        if lot.binary_biotech:
            existing_biotech_value += lot_val

    max_single_name_dollars = current_nav * config.max_single_name_weight
    remaining_biotech_dollars = max(
        0.0,
        current_nav * config.max_binary_biotech_weight - existing_biotech_value,
    )

    eligible: list[tuple[ScheduledPosition, int, float, float]] = []
    for cand in day_candidates:
        if cand.security_id in excluded_security_ids:
            continue
        if cand.binary_biotech and (
            config.max_binary_biotech_weight == 0.0 or remaining_biotech_dollars <= _ZERO_TOL
        ):
            continue
        col_idx = sec_to_col[cand.security_id]
        entry_px = float(close_arr[t_idx, col_idx])
        if not _is_valid_price(entry_px):
            continue
        headroom = max(0.0, max_single_name_dollars - existing_name_value.get(cand.security_id, 0.0))
        if headroom <= _ZERO_TOL:
            continue
        eligible.append((cand, col_idx, entry_px, headroom))

    eligible.sort(key=lambda item: (-item[0].score, item[0].security_id))

    active_sids = set(existing_name_value.keys())
    selected: list[tuple[ScheduledPosition, int, float, float]] = []
    for item in eligible:
        if len(selected) >= config.max_names:
            break
        sid = item[0].security_id
        if sid not in active_sids and len(active_sids) >= config.max_names:
            continue
        active_sids.add(sid)
        selected.append(item)

    if not selected:
        return locked_cash

    equal_target = tranche_budget / float(len(selected))
    targets = [min(equal_target, item[3]) for item in selected]

    biotech_target_sum = sum(
        target
        for (cand, _, _, _), target in zip(selected, targets, strict=True)
        if cand.binary_biotech
    )
    if biotech_target_sum > remaining_biotech_dollars + _ZERO_TOL:
        bio_scale = remaining_biotech_dollars / biotech_target_sum
        targets = [
            (target * bio_scale if cand.binary_biotech else target)
            for (cand, _, _, _), target in zip(selected, targets, strict=True)
        ]

    planned_orders: list[tuple[ScheduledPosition, int, float, float, float]] = []
    for (cand, col_idx, entry_px, _), target in zip(selected, targets, strict=True):
        if target > _ZERO_TOL:
            buy_rate = cost_model.one_way_rate(cand.cohort)
            planned_orders.append((cand, col_idx, entry_px, target, buy_rate))

    if not planned_orders:
        return locked_cash

    cash_needed = sum(target * (1.0 + buy_rate) for _, _, _, target, buy_rate in planned_orders)
    _liquidate_spy_for_cash_need(state, cash_needed=cash_needed, spy_px=spy_px, spy_rate=spy_rate)

    if cash_needed > state.cash and cash_needed > 0.0:
        funding_scale = max(0.0, state.cash / cash_needed)
        planned_orders = [
            (cand, col_idx, entry_px, target * funding_scale, buy_rate)
            for cand, col_idx, entry_px, target, buy_rate in planned_orders
        ]

    for cand, col_idx, entry_px, buy_notional, buy_rate in planned_orders:
        if buy_notional <= _ZERO_TOL:
            continue
        buy_cost = buy_notional * buy_rate
        state.cash -= buy_notional + buy_cost
        shares_bought = buy_notional / entry_px
        state.total_transaction_costs_usd += buy_cost
        state.total_turnover_notional_usd += buy_notional
        state.total_trades += 1
        state.open_lots.append(
            _OpenLot(
                security_id=cand.security_id,
                ticker=cand.ticker,
                cohort=cand.cohort,
                col_idx=col_idx,
                entry_date=cand.entry_date,
                exit_date=cand.exit_date,
                shares=shares_bought,
                entry_notional_usd=buy_notional,
                entry_cost_usd=buy_cost,
                settlement_basis_notional_usd=buy_notional,
                entry_unadjusted_price_usd=cand.entry_unadjusted_price_usd,
                binary_biotech=cand.binary_biotech,
                last_valid_price=entry_px,
                score=cand.score,
                mark_is_stale=False,
                entry_exec_price=entry_px,
                entry_atr_14_pct=cand.entry_atr_14_pct,
            )
        )
    if -1e-9 < state.cash < 0.0:
        state.cash = 0.0
    return locked_cash


def _sweep_idle_and_core_spy(
    *,
    state: _LedgerState,
    locked_cash: float,
    spy_px: float,
    spy_rate: float,
    config: SleeveConfig,
) -> None:
    """Invest idle cash into SPY or rebalance Core-SPY allocation at end of session."""
    if config.idle_mode == "spy":
        if state.cash > _ZERO_TOL:
            spy_buy_notional = state.cash / (1.0 + spy_rate)
            spy_buy_cost = spy_buy_notional * spy_rate
            state.spy_shares += spy_buy_notional / spy_px
            state.cash = 0.0
            state.total_transaction_costs_usd += spy_buy_cost
            state.total_turnover_notional_usd += spy_buy_notional
            state.total_trades += 1
    elif config.core_spy_weight > 0.0:
        post_entry_stock_value = sum(lot.shares * lot.last_valid_price for lot in state.open_lots)
        post_entry_spy_value = state.spy_shares * spy_px
        post_entry_nav = state.cash + locked_cash + post_entry_spy_value + post_entry_stock_value
        target_spy_value = config.core_spy_weight * post_entry_nav
        delta_spy = target_spy_value - post_entry_spy_value

        if delta_spy > _ZERO_TOL and state.cash > _ZERO_TOL:
            max_spy_buy = state.cash / (1.0 + spy_rate)
            spy_buy_notional = min(delta_spy, max_spy_buy)
            if spy_buy_notional > _ZERO_TOL:
                spy_buy_cost = spy_buy_notional * spy_rate
                state.spy_shares += spy_buy_notional / spy_px
                state.cash -= spy_buy_notional + spy_buy_cost
                if -1e-9 < state.cash < 0.0:
                    state.cash = 0.0
                state.total_transaction_costs_usd += spy_buy_cost
                state.total_turnover_notional_usd += spy_buy_notional
                state.total_trades += 1
        elif delta_spy < -_ZERO_TOL and state.spy_shares > 0.0:
            spy_sell_notional = min(-delta_spy, post_entry_spy_value)
            if spy_sell_notional > _ZERO_TOL:
                spy_sell_cost = spy_sell_notional * spy_rate
                state.spy_shares = max(0.0, state.spy_shares - spy_sell_notional / spy_px)
                if state.spy_shares <= _ZERO_TOL:
                    state.spy_shares = 0.0
                state.cash += spy_sell_notional - spy_sell_cost
                state.total_transaction_costs_usd += spy_sell_cost
                state.total_turnover_notional_usd += spy_sell_notional
                state.total_trades += 1


__all__ = ["_execute_tranche_entries", "_sweep_idle_and_core_spy"]
