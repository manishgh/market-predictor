"""Inputs of the outlook models. History and tonight go through the same functions, so they cannot drift apart."""

from __future__ import annotations

from datetime import datetime
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.cohorts.training.matrix_features import (
    _compute_trailing_median_dv_20d_matrix,
    _compute_trailing_realized_vol_20d_matrix,
)
from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.features.panel import FloatArray, ResearchPanel, SessionArray
from market_predictor.features.technical.predictors import compute_predictors

STOCK_INPUTS: Final = (
    "mom_12_1", "mom_6_1", "residual_mom_12_1", "sector_mom_6m", "high_52w_proximity", "reversal_5d", "reversal_21d",
    "idio_vol_60d", "beta_252d", "max_daily_return_21d", "amihud_illiquidity_60d", "volume_ratio_5_60",
    "volatility_20d", "log_dollar_volume_20d",
)
MARKET_INPUTS: Final = ("spy_return_21d", "spy_return_126d", "spy_volatility_20d")
PAST_REPORT_INPUTS: Final = (
    "past_reports", "past_size", "past_largest", "past_mean", "past_share_up", "last_move", "last_size", "past_size_spread",
)
RANK_INPUTS: Final = (*(f"rank_{name}" for name in STOCK_INPUTS), "sector")
RANGE_INPUTS: Final = (*STOCK_INPUTS, "sector", *MARKET_INPUTS)
EARNINGS_INPUTS: Final = (
    *PAST_REPORT_INPUTS, "mom_12_1", "mom_6_1", "high_52w_proximity", "reversal_5d", "reversal_21d", "idio_vol_60d",
    "beta_252d", "max_daily_return_21d", "volume_ratio_5_60", "sector_mom_6m", "volatility_20d", "log_dollar_volume_20d",
    "sector", "spy_volatility_20d", "spy_return_21d",
)
PAST_REPORTS_USED: Final = 4
_SESSIONS_BETWEEN_REPORTS: Final = 30  # a second release within six weeks is not the next quarter's report
_OLDEST_REPORT_SESSIONS: Final = 275
_CLOSING_HOUR: Final = 16


def stock_state(panel: ResearchPanel) -> dict[str, FloatArray]:
    """Every input per session and stock; the value in a row uses prices up to that session's close only."""
    close, volume = panel.close.astype(np.float64), panel.volume.astype(np.float64)
    state = compute_predictors(panel)
    state["volatility_20d"] = _compute_trailing_realized_vol_20d_matrix(close)
    with np.errstate(divide="ignore", invalid="ignore"):
        state["log_dollar_volume_20d"] = np.log(_compute_trailing_median_dv_20d_matrix(close, volume))
    spy = pd.Series(panel.spy_close.astype(np.float64))
    market = (spy.pct_change(21), spy.pct_change(126), spy.pct_change().rolling(20).std())
    for name, values in zip(MARKET_INPUTS, market, strict=True):
        state[name] = np.broadcast_to(values.to_numpy(dtype=np.float64)[:, None], close.shape)
    state["sector"] = np.where(panel.sector >= 0, panel.sector.astype(np.float64), np.nan)
    return state


def general_rows(panel: ResearchPanel, state: dict[str, FloatArray], rows: npt.NDArray[np.int64]) -> pd.DataFrame:
    """One line per eligible stock on each of ``rows``, with every stock input also ranked against the others that day."""
    at, stock = np.nonzero(panel.eligible[rows] & np.isfinite(state["mom_12_1"][rows]))
    row = rows[at]
    table = pd.DataFrame(
        {"row": row, "stock": stock}
        | {name: state[name][row, stock].astype(np.float32) for name in RANGE_INPUTS}
    )
    ranks = table.groupby("row")[list(STOCK_INPUTS)].rank(pct=True) - 0.5
    return pd.concat([table, ranks.astype(np.float32).add_prefix("rank_")], axis=1)


def return_against_spy(panel: ResearchPanel, rows: npt.NDArray[np.int64], sessions: int) -> FloatArray:
    """Buy at the next open, sell at the open ``sessions`` later, minus SPY. A bought-out stock ends at its last price."""
    opens, spy = panel.open.astype(np.float64), panel.spy_open.astype(np.float64)
    last = pd.DataFrame(panel.close.astype(np.float64)).ffill(limit=sessions + 2).to_numpy()
    start, end = rows + 1, rows + 1 + sessions
    sold = np.where(np.isfinite(opens[end]), opens[end], last[end - 1])
    result: FloatArray = sold / opens[start] - 1.0 - (spy[end] / spy[start] - 1.0)[:, None]
    return result


def reaction_row(sessions: SessionArray, released_utc: datetime | pd.Timestamp) -> int:
    """The first session whose close can react: the same day, or the next session for a release after the close.

    Saved SEC times are up to five hours later than the true ones, in history and live alike (``sec_live_collector``). Reports
    before the open and after the close still land on the right session; the few released from 11:00 on move one session.
    """
    local = pd.Timestamp(released_utc).tz_convert(MARKET_TIMEZONE)
    day = np.datetime64(local.date(), "D")
    row = int(np.searchsorted(sessions, day, side="left"))
    after_close = row < len(sessions) and sessions[row] == day and local.hour >= _CLOSING_HOUR
    return row + 1 if after_close else row


def earnings_reactions(panel: ResearchPanel, releases: pd.DataFrame) -> pd.DataFrame:
    """One line per quarterly report (``stock``, ``row``) with the stock's move against SPY on the reaction session.

    ``releases`` has ``stock`` and ``available_at_utc``. A release that no session has reacted to yet is left out.
    """
    row = [reaction_row(panel.sessions, t) for t in releases["available_at_utc"]]
    found = releases.assign(row=row)[["stock", "row"]].sort_values(["stock", "row"]).drop_duplicates()
    found = found[(found["row"] >= 1) & (found["row"] < len(panel.sessions))]
    found = found[found.groupby("stock")["row"].diff().fillna(_OLDEST_REPORT_SESSIONS) >= _SESSIONS_BETWEEN_REPORTS]
    at, stock = found["row"].to_numpy(dtype=np.int64), found["stock"].to_numpy(dtype=np.int64)
    close, spy = panel.close.astype(np.float64), panel.spy_close.astype(np.float64)
    move = close[at, stock] / close[at - 1, stock] - spy[at] / spy[at - 1]
    return found.assign(move=move)[np.isfinite(move)].reset_index(drop=True)


def past_report_inputs(reports: pd.DataFrame) -> pd.DataFrame:
    """Add what the last four reports did, seen from each report. A report's own move is never part of its inputs."""
    reports = reports.sort_values(["stock", "row"]).reset_index(drop=True)
    by_stock = reports.groupby("stock")
    past = pd.DataFrame({
        k: by_stock["move"].shift(k).where(reports["row"] - by_stock["row"].shift(k) <= _OLDEST_REPORT_SESSIONS)
        for k in range(1, PAST_REPORTS_USED + 1)
    })
    size = past.abs()
    return reports.assign(
        past_reports=past.notna().sum(axis=1), past_size=size.mean(axis=1), past_largest=size.max(axis=1),
        past_mean=past.mean(axis=1), past_share_up=(past > 0).where(past.notna()).astype(float).mean(axis=1),
        last_move=past[1], last_size=size[1], past_size_spread=size.std(axis=1),
    )


def earnings_rows(state: dict[str, FloatArray], reports: pd.DataFrame) -> pd.DataFrame:
    """Join the past reports with the stock's state at the close before the reaction session."""
    table = past_report_inputs(reports)
    before, stock = table["row"].to_numpy(dtype=np.int64) - 1, table["stock"].to_numpy(dtype=np.int64)
    names = [name for name in EARNINGS_INPUTS if name not in PAST_REPORT_INPUTS]
    return table.assign(**{name: state[name][before, stock] for name in names})[table["past_reports"] >= 1].reset_index(drop=True)


__all__ = [
    "EARNINGS_INPUTS", "PAST_REPORTS_USED", "RANGE_INPUTS", "RANK_INPUTS", "earnings_reactions", "earnings_rows",
    "general_rows", "past_report_inputs", "reaction_row", "return_against_spy", "stock_state",
]
