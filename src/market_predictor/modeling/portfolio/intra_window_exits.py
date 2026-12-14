"""Strictly causal intra-window risk exits (ATR stop-loss, adverse SEC filings, and mid-tranche macro exit)."""

from __future__ import annotations

import numpy as np

from market_predictor.modeling.portfolio.contracts import (
    FloatArray,
    SleeveConfig,
    UnresolvedExitError,
    _LedgerState,
    _OpenLot,
)
from market_predictor.modeling.portfolio.cost_model import CostModel
from market_predictor.modeling.portfolio.performance_metrics import _is_valid_price


def compute_causal_atr14_pct_matrix(
    high: FloatArray,
    low: FloatArray,
    close: FloatArray,
    *,
    window: int = 14,
) -> FloatArray:
    """Compute strictly causal ``window``-session Average True Range divided by closing price ``[n_sess, n_sec]``."""
    if high.shape != close.shape or low.shape != close.shape or close.ndim != 2:
        raise ValueError("high, low, and close must share the same 2D (n_sessions, n_securities) shape")
    n_sess, n_sec = close.shape
    atr_pct = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    if n_sess < window or n_sec == 0:
        return atr_pct

    tr = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    valid0 = np.isfinite(high[0]) & np.isfinite(low[0]) & np.isfinite(close[0]) & (close[0] > 0.0) & (high[0] >= low[0])
    tr[0] = np.where(valid0, high[0] - low[0], np.nan)

    if n_sess > 1:
        prev_c = close[:-1]
        cur_h = high[1:]
        cur_l = low[1:]
        valid = (
            np.isfinite(cur_h)
            & np.isfinite(cur_l)
            & np.isfinite(prev_c)
            & (prev_c > 0.0)
            & (cur_h >= cur_l)
        )
        hl = cur_h - cur_l
        hpc = np.abs(cur_h - prev_c)
        lpc = np.abs(cur_l - prev_c)
        tr[1:] = np.where(valid, np.maximum(hl, np.maximum(hpc, lpc)), np.nan)

    tr_sum = np.cumsum(np.where(np.isfinite(tr), tr, 0.0), axis=0)
    tr_cnt = np.cumsum(np.isfinite(tr).astype(np.int32), axis=0)
    for t_idx in range(window - 1, n_sess):
        win_sum = tr_sum[t_idx] - (tr_sum[t_idx - window] if t_idx >= window else 0.0)
        win_cnt = tr_cnt[t_idx] - (tr_cnt[t_idx - window] if t_idx >= window else 0)
        ok = (win_cnt >= window) & np.isfinite(close[t_idx]) & (close[t_idx] > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            atr_pct[t_idx] = np.where(ok, (win_sum / float(window)) / close[t_idx], np.nan)
    return atr_pct


def _liquidate_lot_at_exec_price(
    *,
    state: _LedgerState,
    lot: _OpenLot,
    t_idx: int,
    session: str,
    exec_arr: FloatArray,
    cost_model: CostModel,
    trigger_reason: str,
) -> None:
    exec_px = float(exec_arr[t_idx, lot.col_idx])
    if not _is_valid_price(exec_px):
        raise UnresolvedExitError(
            lot.security_id,
            lot.entry_date,
            session,
            reason=(
                f"missing or non-positive exchange execution price ({exec_px!r}) on {session} "
                f"for {trigger_reason}"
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
    state.realized_pnl_by_sid[lot.security_id] = (
        state.realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
    )


def _process_mid_tranche_risk_exits(
    *,
    state: _LedgerState,
    open_lots: list[_OpenLot],
    t_idx: int,
    session: str,
    prev_session: str,
    close_arr: FloatArray,
    exec_arr: FloatArray,
    config: SleeveConfig,
    cost_model: CostModel,
    is_rebalance_session: bool,
    causal_daily_stress_dates: frozenset[str],
    adverse_filing_exit_keys: frozenset[tuple[str, str]],
) -> list[_OpenLot]:
    """Execute strictly causal ``t_idx - 1`` close triggers at ``t_idx`` morning execution price."""
    if is_rebalance_session or t_idx <= 0 or not open_lots:
        return open_lots
    if (
        not config.enable_mid_tranche_regime_exit
        and config.stop_loss_atr_multiple is None
        and not config.enable_mid_hold_adverse_filing_exit
    ):
        return open_lots

    macro_exit_all = config.enable_mid_tranche_regime_exit and (prev_session in causal_daily_stress_dates)
    kept: list[_OpenLot] = []
    for lot in open_lots:
        if lot.entry_date >= session:
            kept.append(lot)
            continue

        reason: str | None = None
        if macro_exit_all:
            reason = f"mid-tranche macro regime stress triggered on {prev_session}"
        elif config.enable_mid_hold_adverse_filing_exit and (lot.security_id, prev_session) in adverse_filing_exit_keys:
            reason = f"mid-hold adverse SEC filing observed by {prev_session} close"
        elif (
            config.stop_loss_atr_multiple is not None
            and lot.entry_atr_14_pct is not None
            and _is_valid_price(lot.entry_exec_price)
        ):
            prev_close = float(close_arr[t_idx - 1, lot.col_idx])
            stop_dist = config.stop_loss_atr_multiple * lot.entry_atr_14_pct
            if _is_valid_price(prev_close) and ((prev_close / lot.entry_exec_price) - 1.0) <= -stop_dist:
                reason = f"causal {config.stop_loss_atr_multiple:.2f}x ATR(14) stop breached on {prev_session} close"

        if reason is not None:
            _liquidate_lot_at_exec_price(
                state=state,
                lot=lot,
                t_idx=t_idx,
                session=session,
                exec_arr=exec_arr,
                cost_model=cost_model,
                trigger_reason=reason,
            )
        else:
            kept.append(lot)
    return kept


__all__ = [
    "_process_mid_tranche_risk_exits",
    "compute_causal_atr14_pct_matrix",
]
