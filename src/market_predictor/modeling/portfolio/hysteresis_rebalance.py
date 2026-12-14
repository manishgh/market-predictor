"""Hysteresis-buffered rebalance engine trading only incremental weight deltas for retained holdings."""

from __future__ import annotations

from collections.abc import Sequence

from market_predictor.modeling.portfolio.contracts import (
    _ZERO_TOL,
    FloatArray,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    _LedgerState,
    _OpenLot,
)
from market_predictor.modeling.portfolio.cost_model import CostModel
from market_predictor.modeling.portfolio.performance_metrics import _is_valid_price


def _liquidate_spy_for_cash_need(
    state: _LedgerState,
    *,
    cash_needed: float,
    spy_px: float,
    spy_rate: float,
) -> None:
    if cash_needed > state.cash + _ZERO_TOL and state.spy_shares > 0.0:
        shortfall = cash_needed - state.cash
        max_spy_notional = state.spy_shares * spy_px
        gross_spy_needed = shortfall / (1.0 - spy_rate)
        spy_sell_notional = min(gross_spy_needed, max_spy_notional)
        if spy_sell_notional > _ZERO_TOL:
            spy_sell_cost = spy_sell_notional * spy_rate
            net_spy_proceeds = spy_sell_notional - spy_sell_cost
            shares_sold = spy_sell_notional / spy_px
            state.spy_shares = max(0.0, state.spy_shares - shares_sold)
            if state.spy_shares <= _ZERO_TOL:
                state.spy_shares = 0.0
            state.cash += net_spy_proceeds
            state.total_transaction_costs_usd += spy_sell_cost
            state.total_turnover_notional_usd += spy_sell_notional
            state.total_trades += 1


def _execute_hysteresis_rebalance(
    *,
    state: _LedgerState,
    t_idx: int,
    session: str,
    spy_px: float,
    spy_rate: float,
    close_arr: FloatArray,
    sec_to_col: dict[str, int],
    day_candidates: Sequence[ScheduledPosition],
    due_lots: list[_OpenLot],
    remaining_open: list[_OpenLot],
    hold_buffer: int,
    config: SleeveConfig,
    cost_model: CostModel,
    excluded_security_ids: frozenset[str],
) -> float:
    """Keep and roll due lots ranked inside ``1..hold_buffer``; trade only incremental deltas."""
    eligible_hyst: list[tuple[ScheduledPosition, int, float]] = []
    for cand in day_candidates:
        if cand.security_id in excluded_security_ids:
            continue
        if cand.binary_biotech and config.max_binary_biotech_weight == 0.0:
            continue
        col_idx = sec_to_col[cand.security_id]
        close_px = float(close_arr[t_idx, col_idx])
        if not _is_valid_price(close_px):
            continue
        eligible_hyst.append((cand, col_idx, close_px))

    eligible_hyst.sort(key=lambda item: (-item[0].score, item[0].security_id))

    due_by_sid: dict[str, list[_OpenLot]] = {}
    for lot in due_lots:
        due_by_sid.setdefault(lot.security_id, []).append(lot)

    non_due_lots = remaining_open
    active_sids: set[str] = {lot.security_id for lot in non_due_lots}
    kept_items: list[tuple[ScheduledPosition, int, float, list[_OpenLot]]] = []
    kept_sids: set[str] = set()
    for cand, col_idx, close_px in eligible_hyst[:hold_buffer]:
        sid = cand.security_id
        if sid not in due_by_sid:
            continue
        if sid not in active_sids and len(active_sids) >= config.max_names:
            continue
        active_sids.add(sid)
        kept_sids.add(sid)
        kept_items.append((cand, col_idx, close_px, due_by_sid[sid]))

    new_items: list[tuple[ScheduledPosition, int, float]] = []
    for cand, col_idx, close_px in eligible_hyst:
        if len(kept_items) + len(new_items) >= config.max_names:
            break
        sid = cand.security_id
        if sid in kept_sids:
            continue
        if sid not in active_sids and len(active_sids) >= config.max_names:
            continue
        active_sids.add(sid)
        new_items.append((cand, col_idx, close_px))

    for lot in due_lots:
        if lot.security_id in kept_sids:
            continue
        px = float(close_arr[t_idx, lot.col_idx])
        if not _is_valid_price(px):
            raise UnresolvedExitError(
                lot.security_id,
                lot.entry_date,
                lot.exit_date,
                reason=(
                    f"missing or non-positive exchange exit close ({px!r}) on {session} "
                    f"and no unique verified DocumentarySettlement in "
                    f"({lot.entry_date}, {lot.exit_date}]"
                ),
            )
        sell_notional = lot.shares * px
        sell_rate = cost_model.one_way_rate(lot.cohort)
        sell_cost = sell_notional * sell_rate
        net_proceeds = sell_notional - sell_cost

        state.cash += net_proceeds
        state.total_transaction_costs_usd += sell_cost
        state.total_turnover_notional_usd += sell_notional
        state.total_trades += 1
        lot_pnl = net_proceeds - lot.entry_notional_usd - lot.entry_cost_usd
        state.realized_pnl_by_sid[lot.security_id] = (
            state.realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
        )

    locked_cash = sum(s_lot.proceeds_usd for s_lot in state.settled_lots)
    non_due_name_value: dict[str, float] = {}
    non_due_biotech_value = 0.0
    non_due_stock_value = 0.0
    for lot in non_due_lots:
        lot_val = lot.shares * lot.last_valid_price
        non_due_stock_value += lot_val
        non_due_name_value[lot.security_id] = (
            non_due_name_value.get(lot.security_id, 0.0) + lot_val
        )
        if lot.binary_biotech:
            non_due_biotech_value += lot_val

    kept_stock_value = sum(
        lot.shares * close_px for _, _, close_px, lots in kept_items for lot in lots
    )
    current_spy_value = state.spy_shares * spy_px
    current_nav = (
        state.cash + locked_cash + current_spy_value + non_due_stock_value + kept_stock_value
    )

    state.open_lots = list(non_due_lots)
    n_selected = len(kept_items) + len(new_items)
    if n_selected > 0 and current_nav > _ZERO_TOL:
        max_sleeve_dollars = current_nav * (1.0 - config.core_spy_weight)
        available_sleeve_capacity = max(
            0.0,
            max_sleeve_dollars - non_due_stock_value - locked_cash,
        )
        max_single_name_dollars = current_nav * config.max_single_name_weight
        remaining_biotech_dollars = max(
            0.0,
            current_nav * config.max_binary_biotech_weight - non_due_biotech_value,
        )
        equal_target = available_sleeve_capacity / float(n_selected)

        all_selected_cands: list[ScheduledPosition] = [cand for cand, _, _, _ in kept_items] + [
            cand for cand, _, _ in new_items
        ]
        hyst_targets: list[float] = [
            min(
                equal_target,
                max(0.0, max_single_name_dollars - non_due_name_value.get(cand.security_id, 0.0)),
            )
            for cand in all_selected_cands
        ]
        biotech_target_sum = sum(
            target
            for cand, target in zip(all_selected_cands, hyst_targets, strict=True)
            if cand.binary_biotech
        )
        if biotech_target_sum > remaining_biotech_dollars + _ZERO_TOL:
            bio_scale = remaining_biotech_dollars / biotech_target_sum
            hyst_targets = [
                (target * bio_scale if cand.binary_biotech else target)
                for cand, target in zip(all_selected_cands, hyst_targets, strict=True)
            ]

        kept_targets = hyst_targets[: len(kept_items)]
        new_targets = hyst_targets[len(kept_items) :]

        planned_hyst_buys: list[
            tuple[ScheduledPosition, int, float, float, float, _OpenLot | None]
        ] = []

        for (cand, col_idx, close_px, lots), target_usd in zip(
            kept_items, kept_targets, strict=True
        ):
            if len(lots) == 1:
                lot = lots[0]
            else:
                lot = _OpenLot(
                    security_id=cand.security_id,
                    ticker=cand.ticker,
                    cohort=lots[0].cohort,
                    col_idx=col_idx,
                    entry_date=lots[0].entry_date,
                    exit_date=lots[0].exit_date,
                    shares=sum(x.shares for x in lots),
                    entry_notional_usd=sum(x.entry_notional_usd for x in lots),
                    entry_cost_usd=sum(x.entry_cost_usd for x in lots),
                    settlement_basis_notional_usd=sum(
                        x.settlement_basis_notional_usd for x in lots
                    ),
                    entry_unadjusted_price_usd=cand.entry_unadjusted_price_usd,
                    binary_biotech=cand.binary_biotech,
                    last_valid_price=close_px,
                    score=cand.score,
                    mark_is_stale=False,
                    entry_exec_price=close_px,
                    entry_atr_14_pct=cand.entry_atr_14_pct,
                )

            current_val = lot.shares * close_px
            if current_val > target_usd + _ZERO_TOL:
                trim_notional = current_val - target_usd
                trim_shares = min(lot.shares, trim_notional / close_px)
                trim_frac = trim_shares / lot.shares if lot.shares > 0.0 else 1.0
                sell_notional = trim_shares * close_px
                sell_rate = cost_model.one_way_rate(lot.cohort)
                sell_cost = sell_notional * sell_rate
                net_proceeds = sell_notional - sell_cost

                state.cash += net_proceeds
                state.total_transaction_costs_usd += sell_cost
                state.total_turnover_notional_usd += sell_notional
                state.total_trades += 1

                trimmed_entry_notional = lot.entry_notional_usd * trim_frac
                trimmed_entry_cost = lot.entry_cost_usd * trim_frac
                trimmed_pnl = net_proceeds - trimmed_entry_notional - trimmed_entry_cost
                state.realized_pnl_by_sid[lot.security_id] = (
                    state.realized_pnl_by_sid.get(lot.security_id, 0.0) + trimmed_pnl
                )

                lot.shares -= trim_shares
                lot.entry_notional_usd -= trimmed_entry_notional
                lot.entry_cost_usd -= trimmed_entry_cost

                if lot.shares > _ZERO_TOL:
                    lot.ticker = cand.ticker
                    lot.cohort = cand.cohort
                    lot.entry_date = session
                    lot.exit_date = cand.exit_date
                    lot.entry_unadjusted_price_usd = cand.entry_unadjusted_price_usd
                    lot.binary_biotech = cand.binary_biotech
                    lot.last_valid_price = close_px
                    lot.score = cand.score
                    lot.mark_is_stale = False
                    lot.entry_exec_price = close_px
                    lot.entry_atr_14_pct = cand.entry_atr_14_pct
                    lot.settlement_basis_notional_usd = lot.shares * close_px
                    state.open_lots.append(lot)
            elif current_val < target_usd - _ZERO_TOL:
                lot.ticker = cand.ticker
                lot.cohort = cand.cohort
                lot.entry_date = session
                lot.exit_date = cand.exit_date
                lot.entry_unadjusted_price_usd = cand.entry_unadjusted_price_usd
                lot.binary_biotech = cand.binary_biotech
                lot.last_valid_price = close_px
                lot.score = cand.score
                lot.mark_is_stale = False
                lot.entry_exec_price = close_px
                lot.entry_atr_14_pct = cand.entry_atr_14_pct
                lot.settlement_basis_notional_usd = lot.shares * close_px
                state.open_lots.append(lot)
                buy_shortfall = target_usd - current_val
                buy_rate = cost_model.one_way_rate(cand.cohort)
                planned_hyst_buys.append((cand, col_idx, close_px, buy_shortfall, buy_rate, lot))
            else:
                lot.ticker = cand.ticker
                lot.cohort = cand.cohort
                lot.entry_date = session
                lot.exit_date = cand.exit_date
                lot.entry_unadjusted_price_usd = cand.entry_unadjusted_price_usd
                lot.binary_biotech = cand.binary_biotech
                lot.last_valid_price = close_px
                lot.score = cand.score
                lot.mark_is_stale = False
                lot.entry_exec_price = close_px
                lot.entry_atr_14_pct = cand.entry_atr_14_pct
                lot.settlement_basis_notional_usd = lot.shares * close_px
                state.open_lots.append(lot)

        for (cand, col_idx, close_px), target_usd in zip(new_items, new_targets, strict=True):
            if target_usd > _ZERO_TOL:
                buy_rate = cost_model.one_way_rate(cand.cohort)
                planned_hyst_buys.append((cand, col_idx, close_px, target_usd, buy_rate, None))

        if planned_hyst_buys:
            cash_needed = sum(
                buy_notional * (1.0 + buy_rate)
                for _, _, _, buy_notional, buy_rate, _ in planned_hyst_buys
            )
            _liquidate_spy_for_cash_need(state, cash_needed=cash_needed, spy_px=spy_px, spy_rate=spy_rate)

            if cash_needed > state.cash and cash_needed > 0.0:
                funding_scale = max(0.0, state.cash / cash_needed)
                planned_hyst_buys = [
                    (cand, col_idx, entry_px, buy_notional * funding_scale, buy_rate, lot_ref)
                    for cand, col_idx, entry_px, buy_notional, buy_rate, lot_ref in planned_hyst_buys
                ]

            for cand, col_idx, entry_px, buy_notional, buy_rate, lot_ref in planned_hyst_buys:
                if buy_notional <= _ZERO_TOL:
                    continue
                buy_cost = buy_notional * buy_rate
                state.cash -= buy_notional + buy_cost
                shares_bought = buy_notional / entry_px
                state.total_transaction_costs_usd += buy_cost
                state.total_turnover_notional_usd += buy_notional
                state.total_trades += 1
                if lot_ref is not None:
                    lot_ref.shares += shares_bought
                    lot_ref.entry_notional_usd += buy_notional
                    lot_ref.entry_cost_usd += buy_cost
                    lot_ref.settlement_basis_notional_usd = lot_ref.shares * entry_px
                else:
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


__all__ = ["_execute_hysteresis_rebalance", "_liquidate_spy_for_cash_need"]
