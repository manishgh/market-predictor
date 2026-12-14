"""Funded cash-and-shares lot simulator (next-open or daily-close execution + daily-close NAV)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from market_predictor.modeling.portfolio.contracts import (
    _ZERO_TOL,
    ConcentrationSensitivityResult,
    FloatArray,
    PortfolioSimulationResult,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    _LedgerState,
    _OpenLot,
    _SettledLot,
    _validate_iso_date,
)
from market_predictor.modeling.portfolio.cost_model import DEFAULT_COST_MODEL, CostModel
from market_predictor.modeling.portfolio.hysteresis_rebalance import _execute_hysteresis_rebalance
from market_predictor.modeling.portfolio.intra_window_exits import _process_mid_tranche_risk_exits
from market_predictor.modeling.portfolio.performance_metrics import (
    _build_simulation_result,
    _is_valid_price,
    _validate_inputs,
)
from market_predictor.modeling.portfolio.settlement_ledger import DocumentarySettlement
from market_predictor.modeling.portfolio.tranche_rebalance import (
    _execute_tranche_entries,
    _sweep_idle_and_core_spy,
)


def _process_exits_and_settlements(
    *,
    state: _LedgerState,
    t_idx: int,
    session: str,
    exec_arr: FloatArray,
    unadj_arr: FloatArray | None,
    sec_to_col: dict[str, int],
    settlements_by_sid: dict[str, list[DocumentarySettlement]],
    use_hysteresis_rebalance: bool,
    cost_model: CostModel,
) -> tuple[list[_OpenLot], list[_OpenLot]]:
    """Release matured settlement cash, resolve due documentary settlements, and exit due lots at execution price."""
    still_settled: list[_SettledLot] = []
    for s_lot in state.settled_lots:
        if session >= s_lot.exit_date:
            state.cash += s_lot.proceeds_usd
        else:
            still_settled.append(s_lot)
    state.settled_lots = still_settled

    remaining_open: list[_OpenLot] = []
    due_lots: list[_OpenLot] = []
    for lot in state.open_lots:
        window_settlements = [
            rec
            for rec in settlements_by_sid.get(lot.security_id, ())
            if lot.entry_date < rec.effective_date <= lot.exit_date
        ]
        due_settlements = [rec for rec in window_settlements if rec.effective_date <= session]

        if len(window_settlements) > 1 and (
            len(due_settlements) > 0
            or (session >= lot.exit_date and not _is_valid_price(float(exec_arr[t_idx, lot.col_idx])))
        ):
            raise UnresolvedExitError(
                lot.security_id,
                lot.entry_date,
                lot.exit_date,
                reason=(
                    f"ambiguous documentary settlements ({len(window_settlements)} records) "
                    f"in ({lot.entry_date}, {lot.exit_date}]"
                ),
            )

        if len(window_settlements) == 1 and len(due_settlements) == 1:
            rec = due_settlements[0]
            if rec.action_type == "worthless_removal":
                proceeds = 0.0
            else:
                if lot.entry_unadjusted_price_usd is None or not _is_valid_price(lot.entry_unadjusted_price_usd):
                    raise UnresolvedExitError(
                        lot.security_id,
                        lot.entry_date,
                        lot.exit_date,
                        reason=(
                            "missing finite positive entry_unadjusted_price_usd required for "
                            f"{rec.action_type} documentary settlement"
                        ),
                    )
                obs_acq_px: float | None = None
                if rec.acquirer_security_id is not None and unadj_arr is not None:
                    acq_col = sec_to_col.get(rec.acquirer_security_id)
                    if acq_col is not None:
                        cand_px = float(unadj_arr[t_idx, acq_col])
                        if _is_valid_price(cand_px):
                            obs_acq_px = cand_px
                sell_rate = cost_model.one_way_rate(lot.cohort)
                resolved = rec.resolve_per_share_value_usd(
                    observed_acquirer_unadjusted_price_usd=obs_acq_px,
                    stock_liquidation_cost_rate=sell_rate,
                )
                if resolved is None:
                    raise UnresolvedExitError(
                        lot.security_id,
                        lot.entry_date,
                        lot.exit_date,
                        reason=f"missing verified acquirer unadjusted price for {rec.action_type}",
                    )
                net_per_share, stock_gross_per_share, stock_cost_per_share = resolved
                raw_shares = lot.settlement_basis_notional_usd / lot.entry_unadjusted_price_usd
                proceeds = raw_shares * net_per_share
                if stock_gross_per_share > 0.0:
                    state.total_transaction_costs_usd += raw_shares * stock_cost_per_share
                    state.total_turnover_notional_usd += raw_shares * stock_gross_per_share
                    state.total_trades += 1

            lot_pnl = proceeds - lot.entry_notional_usd - lot.entry_cost_usd
            state.realized_pnl_by_sid[lot.security_id] = state.realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
            state.settlement_events_applied += 1

            if session >= lot.exit_date:
                state.cash += proceeds
            else:
                state.settled_lots.append(
                    _SettledLot(
                        security_id=lot.security_id,
                        ticker=lot.ticker,
                        entry_date=lot.entry_date,
                        exit_date=lot.exit_date,
                        effective_date=rec.effective_date,
                        proceeds_usd=proceeds,
                    )
                )
            continue

        exec_px = float(exec_arr[t_idx, lot.col_idx])
        if session >= lot.exit_date:
            if use_hysteresis_rebalance:
                due_lots.append(lot)
                continue
            if not _is_valid_price(exec_px):
                raise UnresolvedExitError(
                    lot.security_id,
                    lot.entry_date,
                    lot.exit_date,
                    reason=(
                        f"missing or non-positive exchange exit price ({exec_px!r}) on {session} "
                        f"and no unique verified DocumentarySettlement in ({lot.entry_date}, {lot.exit_date}]"
                    ),
                )
            sell_notional = lot.shares * exec_px
            sell_rate = cost_model.one_way_rate(lot.cohort)
            sell_cost = sell_notional * sell_rate
            net_proceeds = sell_notional - sell_cost

            state.cash += net_proceeds
            state.total_transaction_costs_usd += sell_cost
            state.total_turnover_notional_usd += sell_notional
            state.total_trades += 1
            lot_pnl = net_proceeds - lot.entry_notional_usd - lot.entry_cost_usd
            state.realized_pnl_by_sid[lot.security_id] = state.realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
            continue

        if _is_valid_price(exec_px):
            lot.last_valid_price = exec_px
            lot.mark_is_stale = False
        else:
            lot.mark_is_stale = True
        remaining_open.append(lot)

    return remaining_open, due_lots


def simulate_funded_portfolio(
    *,
    sessions: Sequence[str],
    spy_close: FloatArray,
    security_ids: Sequence[str],
    close_prices: FloatArray,
    candidates: Sequence[ScheduledPosition],
    config: SleeveConfig,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    settlements: Sequence[DocumentarySettlement] = (),
    excluded_security_ids: frozenset[str] = frozenset(),
    regime_park_dates: frozenset[str] = frozenset(),
    open_prices: FloatArray | None = None,
    spy_open: FloatArray | None = None,
    unadjusted_prices: FloatArray | None = None,
    causal_daily_stress_dates: frozenset[str] = frozenset(),
    adverse_filing_exit_keys: frozenset[tuple[str, str]] = frozenset(),
) -> PortfolioSimulationResult:
    """Run exact cash-and-shares simulation (executing at open when ``open_prices`` provided, marking daily close)."""
    (
        session_tuple, spy_arr, spy_exec_arr, sec_to_col, close_arr, exec_arr, unadj_arr,
        candidates_by_entry, settlements_by_sid,
    ) = _validate_inputs(
        sessions=sessions, spy_close=spy_close, security_ids=security_ids, close_prices=close_prices,
        candidates=candidates, settlements=settlements, open_prices=open_prices, spy_open=spy_open,
        unadjusted_prices=unadjusted_prices,
    )
    for park_date in sorted(regime_park_dates):
        _validate_iso_date(park_date, "regime_park_dates")
    for stress_date in sorted(causal_daily_stress_dates):
        _validate_iso_date(stress_date, "causal_daily_stress_dates")

    n_sessions = len(session_tuple)
    spy_rate = cost_model.one_way_rate("spy")
    state = _LedgerState(cash=float(config.initial_capital_usd))

    daily_nav_usd = np.empty(n_sessions, dtype=np.float64)
    daily_stock_weight = np.empty(n_sessions, dtype=np.float64)
    daily_spy_weight = np.empty(n_sessions, dtype=np.float64)
    daily_cash_weight = np.empty(n_sessions, dtype=np.float64)

    for t_idx, session in enumerate(session_tuple):
        spy_exec_px = float(spy_exec_arr[t_idx])
        spy_close_px = float(spy_arr[t_idx])
        is_parked = session in regime_park_dates
        day_candidates = candidates_by_entry.get(session)
        hold_buffer = config.hold_rank_buffer
        use_hysteresis_rebalance = hold_buffer is not None and not is_parked and bool(day_candidates)

        remaining_open, due_lots = _process_exits_and_settlements(
            state=state, t_idx=t_idx, session=session, exec_arr=exec_arr, unadj_arr=unadj_arr,
            sec_to_col=sec_to_col, settlements_by_sid=settlements_by_sid,
            use_hysteresis_rebalance=use_hysteresis_rebalance, cost_model=cost_model,
        )
        remaining_open = _process_mid_tranche_risk_exits(
            state=state, open_lots=remaining_open, t_idx=t_idx, session=session,
            prev_session=session_tuple[t_idx - 1] if t_idx > 0 else session,
            close_arr=close_arr, exec_arr=exec_arr, config=config, cost_model=cost_model,
            is_rebalance_session=bool(day_candidates),
            causal_daily_stress_dates=causal_daily_stress_dates,
            adverse_filing_exit_keys=adverse_filing_exit_keys,
        )

        if use_hysteresis_rebalance and hold_buffer is not None and day_candidates is not None:
            locked_cash = _execute_hysteresis_rebalance(
                state=state,
                t_idx=t_idx,
                session=session,
                spy_px=spy_exec_px,
                spy_rate=spy_rate,
                close_arr=exec_arr,
                sec_to_col=sec_to_col,
                day_candidates=day_candidates,
                due_lots=due_lots,
                remaining_open=remaining_open,
                hold_buffer=hold_buffer,
                config=config,
                cost_model=cost_model,
                excluded_security_ids=excluded_security_ids,
            )
        else:
            state.open_lots = remaining_open
            locked_cash = _execute_tranche_entries(
                state=state,
                t_idx=t_idx,
                spy_px=spy_exec_px,
                spy_rate=spy_rate,
                close_arr=exec_arr,
                sec_to_col=sec_to_col,
                day_candidates=day_candidates,
                is_parked=is_parked,
                config=config,
                cost_model=cost_model,
                excluded_security_ids=excluded_security_ids,
            )

        _sweep_idle_and_core_spy(
            state=state,
            locked_cash=locked_cash,
            spy_px=spy_exec_px,
            spy_rate=spy_rate,
            config=config,
        )

        for lot in state.open_lots:
            c_px = float(close_arr[t_idx, lot.col_idx])
            if _is_valid_price(c_px):
                lot.last_valid_price = c_px
                lot.mark_is_stale = False
            else:
                lot.mark_is_stale = True

        eod_locked_cash = sum(s_lot.proceeds_usd for s_lot in state.settled_lots)
        eod_cash = state.cash + eod_locked_cash
        eod_spy = state.spy_shares * spy_close_px
        eod_stock = sum(lot.shares * lot.last_valid_price for lot in state.open_lots)
        eod_nav = eod_cash + eod_spy + eod_stock

        daily_nav_usd[t_idx] = eod_nav
        if eod_nav > _ZERO_TOL:
            daily_stock_weight[t_idx] = eod_stock / eod_nav
            daily_spy_weight[t_idx] = eod_spy / eod_nav
            daily_cash_weight[t_idx] = eod_cash / eod_nav
        else:
            daily_stock_weight[t_idx] = 0.0
            daily_spy_weight[t_idx] = 0.0
            daily_cash_weight[t_idx] = 0.0

    return _build_simulation_result(
        session_tuple=session_tuple,
        spy_arr=spy_arr,
        state=state,
        daily_nav_usd=daily_nav_usd,
        daily_stock_weight=daily_stock_weight,
        daily_spy_weight=daily_spy_weight,
        daily_cash_weight=daily_cash_weight,
        config=config,
        cost_model=cost_model,
        excluded_security_ids=excluded_security_ids,
        spy_entry_px=float(spy_exec_arr[0]) if spy_open is not None else None,
    )


def simulate_with_concentration_sensitivity(
    *,
    sessions: Sequence[str],
    spy_close: FloatArray,
    security_ids: Sequence[str],
    close_prices: FloatArray,
    candidates: Sequence[ScheduledPosition],
    config: SleeveConfig,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    settlements: Sequence[DocumentarySettlement] = (),
    excluded_security_ids: frozenset[str] = frozenset(),
    regime_park_dates: frozenset[str] = frozenset(),
    run_2x_cost_stress: bool = True,
    open_prices: FloatArray | None = None,
    spy_open: FloatArray | None = None,
    unadjusted_prices: FloatArray | None = None,
    causal_daily_stress_dates: frozenset[str] = frozenset(),
    adverse_filing_exit_keys: frozenset[tuple[str, str]] = frozenset(),
) -> ConcentrationSensitivityResult:
    """Run base simulation plus accounting-exact ex-top-1, ex-top-3, and optional 2x cost stress."""
    def _run_sim(excl: frozenset[str], cm: CostModel) -> PortfolioSimulationResult:
        return simulate_funded_portfolio(
            sessions=sessions, spy_close=spy_close, security_ids=security_ids, close_prices=close_prices,
            candidates=candidates, config=config, cost_model=cm, settlements=settlements,
            excluded_security_ids=excl, regime_park_dates=regime_park_dates,
            open_prices=open_prices, spy_open=spy_open, unadjusted_prices=unadjusted_prices,
            causal_daily_stress_dates=causal_daily_stress_dates,
            adverse_filing_exit_keys=adverse_filing_exit_keys,
        )

    base = _run_sim(excluded_security_ids, cost_model)
    positive_winners = [
        sid for sid, pnl in sorted(base.issuer_pnl_usd.items(), key=lambda kv: (-kv[1], kv[0])) if pnl > 0.0
    ]
    top_1_ids, top_3_ids = tuple(positive_winners[:1]), tuple(positive_winners[:3])
    ex_top_1 = _run_sim(excluded_security_ids | frozenset(top_1_ids), cost_model)
    ex_top_3 = _run_sim(excluded_security_ids | frozenset(top_3_ids), cost_model)
    cost_stress_2x = (
        _run_sim(excluded_security_ids, replace(cost_model, cost_multiplier=cost_model.cost_multiplier * 2.0))
        if run_2x_cost_stress
        else None
    )
    return ConcentrationSensitivityResult(
        base=base, ex_top_1=ex_top_1, ex_top_3=ex_top_3,
        top_1_excluded_ids=top_1_ids, top_3_excluded_ids=top_3_ids, cost_stress_2x=cost_stress_2x,
    )


__all__ = [
    "simulate_funded_portfolio",
    "simulate_with_concentration_sensitivity",
]
