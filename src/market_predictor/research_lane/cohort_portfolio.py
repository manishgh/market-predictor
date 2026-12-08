"""Unified funded Core-SPY + Catalyst Sleeve daily-close cash-and-shares portfolio engine (WP-C2).

Implements exact daily cash-and-shares accounting across single-sleeve and combined
Core-SPY + Catalyst Sleeve portfolios with:
  1. Tiered one-way transaction costs (`sp500`, `midcap_liquid`, `catalyst_earnings`, `spy`)
     and an explicit stress multiplier (`cost_multiplier`, e.g. `2.0` for 2x cost stress).
  2. Strict long-only cash-funded accounting (zero hidden margin/borrowing) supporting
     `idle_mode="cash"`, `idle_mode="spy"`, configurable `core_spy_weight`, overlapping
     rolling tranches, `max_names`, `max_single_name_weight`, and `max_binary_biotech_weight`.
  3. Exact daily-close maximum drawdown across every trading session (never rebalance-endpoint-only),
     exact calendar-year compounding reconciliation against gross and net SPY buy-and-hold,
     and full per-issuer realized + unrealized P&L attribution.
  4. Fail-closed exit resolution: any active holding missing a valid positive exchange exit
     price without a unique verified hash-bound `DocumentarySettlement` covering
     `(entry_date, exit_date]` raises `UnresolvedExitError`.
  5. Exact re-simulated concentration sensitivity (`ex_top_1`, `ex_top_3`) and optional
     `2.0x` transaction-cost stress evaluation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from market_predictor.research_lane.settlement_ledger import DocumentarySettlement

FloatArray = npt.NDArray[np.float64]

SESSIONS_PER_YEAR: Final[float] = 252.0
ALLOWED_COHORTS: Final[frozenset[str]] = frozenset(
    {"sp500", "midcap_liquid", "catalyst_earnings"}
)
_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ZERO_TOL: Final[float] = 1e-12


def _validate_iso_date(value: str, field_name: str) -> str:
    if not _ISO_DATE_RE.match(value):
        raise ValueError(f"{field_name} must be an ISO YYYY-MM-DD date, got {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid calendar date: {value!r}") from exc
    return value


class UnresolvedExitError(RuntimeError):
    """Raised when an active holding cannot exit on exchange and lacks a unique verified settlement."""

    def __init__(
        self,
        security_id: str,
        entry_date: str,
        exit_date: str,
        reason: str = "missing positive exchange exit price and no unique verified DocumentarySettlement",
    ) -> None:
        self.security_id = security_id
        self.entry_date = entry_date
        self.exit_date = exit_date
        self.reason = reason
        super().__init__(
            f"Unresolved exit for security_id={security_id!r}, "
            f"entry_date={entry_date!r}, exit_date={exit_date!r}: {reason}"
        )


@dataclass(frozen=True, slots=True)
class CostModel:
    """Tiered one-way transaction cost model (basis points per side) with stress multiplier."""

    sp500_cost_bps: float = 10.0
    midcap_cost_bps: float = 25.0
    spy_cost_bps: float = 2.0
    cost_multiplier: float = 1.0
    catalyst_earnings_cost_bps: float | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("sp500_cost_bps", self.sp500_cost_bps),
            ("midcap_cost_bps", self.midcap_cost_bps),
            ("spy_cost_bps", self.spy_cost_bps),
            ("cost_multiplier", self.cost_multiplier),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
        if self.catalyst_earnings_cost_bps is not None and (
            not math.isfinite(self.catalyst_earnings_cost_bps)
            or self.catalyst_earnings_cost_bps < 0.0
        ):
            raise ValueError(
                f"catalyst_earnings_cost_bps must be finite and >= 0.0, got {self.catalyst_earnings_cost_bps!r}"
            )
        for cohort in ("sp500", "midcap_liquid", "catalyst_earnings", "spy"):
            if self.one_way_rate(cohort) >= 1.0:
                raise ValueError(
                    f"effective one-way cost rate for {cohort!r} must be < 1.0, "
                    f"got {self.one_way_rate(cohort)!r}"
                )

    def one_way_rate(self, cohort: str) -> float:
        """Return effective one-way fractional cost rate for a cohort or `'spy'`."""
        if cohort == "sp500":
            base_bps = self.sp500_cost_bps
        elif cohort == "midcap_liquid":
            base_bps = self.midcap_cost_bps
        elif cohort == "catalyst_earnings":
            # Conservative fail-closed default when no dedicated earnings rate is specified:
            # use midcap_cost_bps because earnings catalysts span wider post-announcement spreads.
            base_bps = (
                self.catalyst_earnings_cost_bps
                if self.catalyst_earnings_cost_bps is not None
                else self.midcap_cost_bps
            )
        elif cohort == "spy":
            base_bps = self.spy_cost_bps
        else:
            raise ValueError(
                f"unsupported cohort {cohort!r}; expected one of "
                f"{sorted(ALLOWED_COHORTS | {'spy'})}"
            )
        return float(base_bps * self.cost_multiplier / 10_000.0)


DEFAULT_COST_MODEL: Final[CostModel] = CostModel()


@dataclass(frozen=True, slots=True)
class SleeveConfig:
    """Configuration for a funded standalone or Core-SPY + Catalyst Sleeve portfolio."""

    initial_capital_usd: float = 10_000.0
    idle_mode: Literal["cash", "spy"] = "spy"
    core_spy_weight: float = 0.0
    max_names: int = 10
    max_single_name_weight: float = 0.10
    max_binary_biotech_weight: float = 0.0
    overlapping_tranches: int = 1
    hold_rank_buffer: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_capital_usd) or self.initial_capital_usd <= 0.0:
            raise ValueError(
                f"initial_capital_usd must be finite and > 0.0, got {self.initial_capital_usd!r}"
            )
        if self.idle_mode not in ("cash", "spy"):
            raise ValueError(f"idle_mode must be 'cash' or 'spy', got {self.idle_mode!r}")
        if not math.isfinite(self.core_spy_weight) or not (0.0 <= self.core_spy_weight <= 0.95):
            raise ValueError(
                f"core_spy_weight must be finite and in [0.0, 0.95], got {self.core_spy_weight!r}"
            )
        if isinstance(self.max_names, bool) or self.max_names < 1:
            raise ValueError(f"max_names must be an integer >= 1, got {self.max_names!r}")
        if not math.isfinite(self.max_single_name_weight) or not (
            0.0 < self.max_single_name_weight <= 1.0
        ):
            raise ValueError(
                "max_single_name_weight must be finite and in (0.0, 1.0], "
                f"got {self.max_single_name_weight!r}"
            )
        if not math.isfinite(self.max_binary_biotech_weight) or not (
            0.0 <= self.max_binary_biotech_weight <= 1.0
        ):
            raise ValueError(
                "max_binary_biotech_weight must be finite and in [0.0, 1.0], "
                f"got {self.max_binary_biotech_weight!r}"
            )
        if isinstance(self.overlapping_tranches, bool) or self.overlapping_tranches < 1:
            raise ValueError(
                f"overlapping_tranches must be an integer >= 1, got {self.overlapping_tranches!r}"
            )
        if self.hold_rank_buffer is not None:
            if (
                isinstance(self.hold_rank_buffer, bool)
                or not isinstance(self.hold_rank_buffer, int)
                or self.hold_rank_buffer < self.max_names
            ):
                raise ValueError(
                    f"hold_rank_buffer must be an integer >= max_names ({self.max_names}), "
                    f"got {self.hold_rank_buffer!r}"
                )
            if self.overlapping_tranches != 1:
                raise ValueError(
                    "hold_rank_buffer requires overlapping_tranches == 1, "
                    f"got overlapping_tranches={self.overlapping_tranches!r}"
                )


@dataclass(frozen=True, slots=True)
class ScheduledPosition:
    """One candidate stock holding scheduled from `entry_date` close to `exit_date` close."""

    entry_date: str
    exit_date: str
    security_id: str
    ticker: str
    cohort: str
    score: float
    binary_biotech: bool = False
    entry_unadjusted_price_usd: float | None = None

    def __post_init__(self) -> None:
        _validate_iso_date(self.entry_date, "entry_date")
        _validate_iso_date(self.exit_date, "exit_date")
        if self.exit_date <= self.entry_date:
            raise ValueError(
                f"exit_date ({self.exit_date!r}) must be strictly > entry_date ({self.entry_date!r})"
            )
        if not self.security_id.strip():
            raise ValueError("security_id must be non-empty")
        if not self.ticker.strip():
            raise ValueError("ticker must be non-empty")
        if self.cohort not in ALLOWED_COHORTS:
            raise ValueError(
                f"unsupported cohort {self.cohort!r}; allowed={sorted(ALLOWED_COHORTS)}"
            )
        if not math.isfinite(self.score):
            raise ValueError(f"score must be finite, got {self.score!r}")
        if self.entry_unadjusted_price_usd is not None and (
            not math.isfinite(self.entry_unadjusted_price_usd)
            or self.entry_unadjusted_price_usd <= 0.0
        ):
            raise ValueError(
                "entry_unadjusted_price_usd must be finite and > 0.0 when provided, "
                f"got {self.entry_unadjusted_price_usd!r}"
            )


@dataclass(frozen=True, slots=True)
class CalendarYearReturn:
    """Portfolio vs gross SPY return for one calendar year."""

    year: int
    sessions_count: int
    portfolio_return: float
    spy_return: float
    excess_return: float


@dataclass(frozen=True, slots=True)
class PortfolioSimulationResult:
    """Exact daily-close cash-and-shares portfolio simulation output."""

    sessions: tuple[str, ...]
    daily_nav_usd: FloatArray
    daily_stock_weight: FloatArray
    daily_spy_weight: FloatArray
    daily_cash_weight: FloatArray
    total_return: float
    annualized_return: float
    daily_close_max_drawdown: float
    spy_buy_hold_nav_usd: FloatArray
    spy_buy_hold_gross_return: float
    spy_buy_hold_net_return: float
    spy_buy_hold_return: float
    spy_buy_hold_max_drawdown: float
    excess_return_vs_spy: float
    total_transaction_costs_usd: float
    total_turnover_notional_usd: float
    average_stock_weight: float
    average_spy_weight: float
    average_cash_weight: float
    calendar_year_returns: tuple[CalendarYearReturn, ...]
    positive_excess_year_share: float
    issuer_pnl_usd: dict[str, float]
    top_contributors: tuple[tuple[str, float], ...]
    bottom_contributors: tuple[tuple[str, float], ...]
    total_trades: int
    settlement_events_applied: int
    config: SleeveConfig
    cost_model: CostModel
    excluded_security_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class ConcentrationSensitivityResult:
    """Re-simulated portfolio sensitivity excluding top-1 / top-3 winners and optional 2x cost stress."""

    base: PortfolioSimulationResult
    ex_top_1: PortfolioSimulationResult
    ex_top_3: PortfolioSimulationResult
    top_1_excluded_ids: tuple[str, ...]
    top_3_excluded_ids: tuple[str, ...]
    cost_stress_2x: PortfolioSimulationResult | None


@dataclass(slots=True)
class _OpenLot:
    security_id: str
    ticker: str
    cohort: str
    col_idx: int
    entry_date: str
    exit_date: str
    shares: float
    entry_notional_usd: float
    entry_cost_usd: float
    settlement_basis_notional_usd: float
    entry_unadjusted_price_usd: float | None
    binary_biotech: bool
    last_valid_price: float
    score: float = 0.0
    mark_is_stale: bool = False


@dataclass(slots=True)
class _SettledLot:
    security_id: str
    ticker: str
    entry_date: str
    exit_date: str
    effective_date: str
    proceeds_usd: float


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
) -> tuple[
    tuple[str, ...],
    FloatArray,
    dict[str, int],
    FloatArray,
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
        sec_to_col,
        close_arr,
        candidates_by_entry,
        settlements_by_sid,
    )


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
) -> PortfolioSimulationResult:
    """Run exact daily-close cash-and-shares simulation for a standalone or Core-SPY sleeve."""
    (
        session_tuple,
        spy_arr,
        sec_to_col,
        close_arr,
        candidates_by_entry,
        settlements_by_sid,
    ) = _validate_inputs(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        settlements=settlements,
    )
    for park_date in sorted(regime_park_dates):
        _validate_iso_date(park_date, "regime_park_dates")

    n_sessions = len(session_tuple)
    spy_rate = cost_model.one_way_rate("spy")

    cash: float = float(config.initial_capital_usd)
    spy_shares: float = 0.0
    open_lots: list[_OpenLot] = []
    settled_lots: list[_SettledLot] = []

    realized_pnl_by_sid: dict[str, float] = {}
    total_transaction_costs_usd: float = 0.0
    total_turnover_notional_usd: float = 0.0
    total_trades: int = 0
    settlement_events_applied: int = 0

    daily_nav_usd = np.empty(n_sessions, dtype=np.float64)
    daily_stock_weight = np.empty(n_sessions, dtype=np.float64)
    daily_spy_weight = np.empty(n_sessions, dtype=np.float64)
    daily_cash_weight = np.empty(n_sessions, dtype=np.float64)

    for t_idx, session in enumerate(session_tuple):
        spy_px = float(spy_arr[t_idx])
        is_parked = session in regime_park_dates
        day_candidates = candidates_by_entry.get(session)
        hold_buffer = config.hold_rank_buffer
        use_hysteresis_rebalance = (
            hold_buffer is not None and not is_parked and bool(day_candidates)
        )

        # ------------------------------------------------------------------
        # Step 1: Process exits & verified documentary settlements
        # ------------------------------------------------------------------
        still_settled: list[_SettledLot] = []
        for s_lot in settled_lots:
            if session >= s_lot.exit_date:
                cash += s_lot.proceeds_usd
            else:
                still_settled.append(s_lot)
        settled_lots = still_settled

        remaining_open: list[_OpenLot] = []
        due_lots: list[_OpenLot] = []
        for lot in open_lots:
            window_settlements = [
                rec
                for rec in settlements_by_sid.get(lot.security_id, ())
                if lot.entry_date < rec.effective_date <= lot.exit_date
            ]
            due_settlements = [
                rec for rec in window_settlements if rec.effective_date <= session
            ]

            if len(window_settlements) > 1 and (
                len(due_settlements) > 0
                or (
                    session >= lot.exit_date
                    and not _is_valid_price(float(close_arr[t_idx, lot.col_idx]))
                )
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
                    if lot.entry_unadjusted_price_usd is None or not _is_valid_price(
                        lot.entry_unadjusted_price_usd
                    ):
                        raise UnresolvedExitError(
                            lot.security_id,
                            lot.entry_date,
                            lot.exit_date,
                            reason=(
                                "missing finite positive entry_unadjusted_price_usd required for "
                                f"{rec.action_type} documentary settlement"
                            ),
                        )
                    settlement_ratio = rec.cash_per_share_usd / lot.entry_unadjusted_price_usd
                    proceeds = lot.settlement_basis_notional_usd * settlement_ratio

                lot_pnl = proceeds - lot.entry_notional_usd - lot.entry_cost_usd
                realized_pnl_by_sid[lot.security_id] = (
                    realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
                )
                settlement_events_applied += 1

                if session >= lot.exit_date:
                    cash += proceeds
                else:
                    # Proceeds earn 0% cash interest from effective_date through exit_date.
                    settled_lots.append(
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

            px = float(close_arr[t_idx, lot.col_idx])
            if session >= lot.exit_date:
                if use_hysteresis_rebalance:
                    due_lots.append(lot)
                    continue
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

                cash += net_proceeds
                total_transaction_costs_usd += sell_cost
                total_turnover_notional_usd += sell_notional
                total_trades += 1
                lot_pnl = net_proceeds - lot.entry_notional_usd - lot.entry_cost_usd
                realized_pnl_by_sid[lot.security_id] = (
                    realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
                )
                continue

            # Still open before exit_date: refresh mark if available, else carry last valid mark.
            if _is_valid_price(px):
                lot.last_valid_price = px
                lot.mark_is_stale = False
            else:
                lot.mark_is_stale = True
            remaining_open.append(lot)

        if use_hysteresis_rebalance and hold_buffer is not None and day_candidates is not None:
            # ------------------------------------------------------------------
            # Hysteresis Rebalance (overlapping_tranches == 1, hold_rank_buffer):
            # Keep & roll due lots ranked inside 1..hold_rank_buffer without
            # selling and rebuying full notional; trade ONLY incremental deltas.
            # ------------------------------------------------------------------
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

            # Liquidate all due lots NOT in kept_sids (fail closed on missing exit price).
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

                cash += net_proceeds
                total_transaction_costs_usd += sell_cost
                total_turnover_notional_usd += sell_notional
                total_trades += 1
                lot_pnl = net_proceeds - lot.entry_notional_usd - lot.entry_cost_usd
                realized_pnl_by_sid[lot.security_id] = (
                    realized_pnl_by_sid.get(lot.security_id, 0.0) + lot_pnl
                )

            # Compute current NAV after non-kept exits and settlements.
            locked_cash = sum(s_lot.proceeds_usd for s_lot in settled_lots)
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
                lot.shares * close_px
                for _, _, close_px, lots in kept_items
                for lot in lots
            )
            current_spy_value = spy_shares * spy_px
            current_nav = (
                cash + locked_cash + current_spy_value + non_due_stock_value + kept_stock_value
            )

            open_lots = list(non_due_lots)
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

                all_selected_cands: list[ScheduledPosition] = [
                    cand for cand, _, _, _ in kept_items
                ] + [cand for cand, _, _ in new_items]
                hyst_targets: list[float] = [
                    min(
                        equal_target,
                        max(
                            0.0,
                            max_single_name_dollars
                            - non_due_name_value.get(cand.security_id, 0.0),
                        ),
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

                # Trim overweight kept lots first so net proceeds fund top-ups and new buys.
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

                        cash += net_proceeds
                        total_transaction_costs_usd += sell_cost
                        total_turnover_notional_usd += sell_notional
                        total_trades += 1

                        trimmed_entry_notional = lot.entry_notional_usd * trim_frac
                        trimmed_entry_cost = lot.entry_cost_usd * trim_frac
                        trimmed_pnl = (
                            net_proceeds - trimmed_entry_notional - trimmed_entry_cost
                        )
                        realized_pnl_by_sid[lot.security_id] = (
                            realized_pnl_by_sid.get(lot.security_id, 0.0) + trimmed_pnl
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
                            lot.settlement_basis_notional_usd = lot.shares * close_px
                            open_lots.append(lot)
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
                        lot.settlement_basis_notional_usd = lot.shares * close_px
                        open_lots.append(lot)
                        buy_shortfall = target_usd - current_val
                        buy_rate = cost_model.one_way_rate(cand.cohort)
                        planned_hyst_buys.append(
                            (cand, col_idx, close_px, buy_shortfall, buy_rate, lot)
                        )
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
                        lot.settlement_basis_notional_usd = lot.shares * close_px
                        open_lots.append(lot)

                for (cand, col_idx, close_px), target_usd in zip(
                    new_items, new_targets, strict=True
                ):
                    if target_usd > _ZERO_TOL:
                        buy_rate = cost_model.one_way_rate(cand.cohort)
                        planned_hyst_buys.append(
                            (cand, col_idx, close_px, target_usd, buy_rate, None)
                        )

                if planned_hyst_buys:
                    cash_needed = sum(
                        buy_notional * (1.0 + buy_rate)
                        for _, _, _, buy_notional, buy_rate, _ in planned_hyst_buys
                    )

                    # Liquidate only the SPY shares needed to fund incremental buys + fees.
                    if cash_needed > cash + _ZERO_TOL and spy_shares > 0.0:
                        shortfall = cash_needed - cash
                        max_spy_notional = spy_shares * spy_px
                        gross_spy_needed = shortfall / (1.0 - spy_rate)
                        spy_sell_notional = min(gross_spy_needed, max_spy_notional)
                        if spy_sell_notional > _ZERO_TOL:
                            spy_sell_cost = spy_sell_notional * spy_rate
                            net_spy_proceeds = spy_sell_notional - spy_sell_cost
                            shares_sold = spy_sell_notional / spy_px
                            spy_shares = max(0.0, spy_shares - shares_sold)
                            if spy_shares <= _ZERO_TOL:
                                spy_shares = 0.0
                            cash += net_spy_proceeds
                            total_transaction_costs_usd += spy_sell_cost
                            total_turnover_notional_usd += spy_sell_notional
                            total_trades += 1

                    # Strictly prevent negative cash / hidden margin if fees exceed 100% cash.
                    if cash_needed > cash and cash_needed > 0.0:
                        funding_scale = max(0.0, cash / cash_needed)
                        planned_hyst_buys = [
                            (
                                cand,
                                col_idx,
                                entry_px,
                                buy_notional * funding_scale,
                                buy_rate,
                                lot_ref,
                            )
                            for (
                                cand,
                                col_idx,
                                entry_px,
                                buy_notional,
                                buy_rate,
                                lot_ref,
                            ) in planned_hyst_buys
                        ]

                    for (
                        cand,
                        col_idx,
                        entry_px,
                        buy_notional,
                        buy_rate,
                        lot_ref,
                    ) in planned_hyst_buys:
                        if buy_notional <= _ZERO_TOL:
                            continue
                        buy_cost = buy_notional * buy_rate
                        total_outflow = buy_notional + buy_cost
                        cash -= total_outflow
                        shares_bought = buy_notional / entry_px
                        total_transaction_costs_usd += buy_cost
                        total_turnover_notional_usd += buy_notional
                        total_trades += 1
                        if lot_ref is not None:
                            lot_ref.shares += shares_bought
                            lot_ref.entry_notional_usd += buy_notional
                            lot_ref.entry_cost_usd += buy_cost
                            lot_ref.settlement_basis_notional_usd = lot_ref.shares * entry_px
                        else:
                            open_lots.append(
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
                                )
                            )
                    if -1e-9 < cash < 0.0:
                        cash = 0.0
        else:
            open_lots = remaining_open

            # ------------------------------------------------------------------
            # Step 2: Mark current portfolio equity (pre-entry)
            # ------------------------------------------------------------------
            locked_cash = sum(s_lot.proceeds_usd for s_lot in settled_lots)
            current_open_stock_value = sum(
                lot.shares * lot.last_valid_price for lot in open_lots
            )
            current_spy_value = spy_shares * spy_px
            current_nav = cash + locked_cash + current_spy_value + current_open_stock_value

            # ------------------------------------------------------------------
            # Step 3: Process new entries scheduled for entry_date == session
            # ------------------------------------------------------------------
            if not is_parked and day_candidates and current_nav > _ZERO_TOL:
                max_sleeve_dollars = current_nav * (1.0 - config.core_spy_weight)
                available_sleeve_capacity = max(
                    0.0,
                    max_sleeve_dollars - current_open_stock_value - locked_cash,
                )
                tranche_budget = min(
                    max_sleeve_dollars / float(config.overlapping_tranches),
                    available_sleeve_capacity,
                )

                if tranche_budget > _ZERO_TOL:
                    existing_name_value: dict[str, float] = {}
                    existing_biotech_value = 0.0
                    for lot in open_lots:
                        lot_val = lot.shares * lot.last_valid_price
                        existing_name_value[lot.security_id] = (
                            existing_name_value.get(lot.security_id, 0.0) + lot_val
                        )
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
                            config.max_binary_biotech_weight == 0.0
                            or remaining_biotech_dollars <= _ZERO_TOL
                        ):
                            continue
                        col_idx = sec_to_col[cand.security_id]
                        entry_px = float(close_arr[t_idx, col_idx])
                        if not _is_valid_price(entry_px):
                            continue
                        headroom = max(
                            0.0,
                            max_single_name_dollars
                            - existing_name_value.get(cand.security_id, 0.0),
                        )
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

                    if selected:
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
                                for (cand, _, _, _), target in zip(
                                    selected, targets, strict=True
                                )
                            ]

                        planned_orders: list[
                            tuple[ScheduledPosition, int, float, float, float]
                        ] = []
                        for (cand, col_idx, entry_px, _), target in zip(
                            selected, targets, strict=True
                        ):
                            if target > _ZERO_TOL:
                                buy_rate = cost_model.one_way_rate(cand.cohort)
                                planned_orders.append(
                                    (cand, col_idx, entry_px, target, buy_rate)
                                )

                        if planned_orders:
                            cash_needed = sum(
                                target * (1.0 + buy_rate)
                                for _, _, _, target, buy_rate in planned_orders
                            )

                            # Liquidate only the SPY shares needed to fund stock buys + buy fees.
                            if cash_needed > cash + _ZERO_TOL and spy_shares > 0.0:
                                shortfall = cash_needed - cash
                                max_spy_notional = spy_shares * spy_px
                                gross_spy_needed = shortfall / (1.0 - spy_rate)
                                spy_sell_notional = min(gross_spy_needed, max_spy_notional)
                                if spy_sell_notional > _ZERO_TOL:
                                    spy_sell_cost = spy_sell_notional * spy_rate
                                    net_spy_proceeds = spy_sell_notional - spy_sell_cost
                                    shares_sold = spy_sell_notional / spy_px
                                    spy_shares = max(0.0, spy_shares - shares_sold)
                                    if spy_shares <= _ZERO_TOL:
                                        spy_shares = 0.0
                                    cash += net_spy_proceeds
                                    total_transaction_costs_usd += spy_sell_cost
                                    total_turnover_notional_usd += spy_sell_notional
                                    total_trades += 1

                            # Strictly prevent negative cash / hidden margin if fees exceed 100% cash.
                            if cash_needed > cash and cash_needed > 0.0:
                                funding_scale = max(0.0, cash / cash_needed)
                                planned_orders = [
                                    (
                                        cand,
                                        col_idx,
                                        entry_px,
                                        target * funding_scale,
                                        buy_rate,
                                    )
                                    for (
                                        cand,
                                        col_idx,
                                        entry_px,
                                        target,
                                        buy_rate,
                                    ) in planned_orders
                                ]

                            for (
                                cand,
                                col_idx,
                                entry_px,
                                buy_notional,
                                buy_rate,
                            ) in planned_orders:
                                if buy_notional <= _ZERO_TOL:
                                    continue
                                buy_cost = buy_notional * buy_rate
                                total_outflow = buy_notional + buy_cost
                                cash -= total_outflow
                                shares_bought = buy_notional / entry_px
                                total_transaction_costs_usd += buy_cost
                                total_turnover_notional_usd += buy_notional
                                total_trades += 1
                                open_lots.append(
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
                                    )
                                )
                            if -1e-9 < cash < 0.0:
                                cash = 0.0

        # ------------------------------------------------------------------
        # Step 4: Idle capital sweep / Core-SPY rebalance at end of session
        # ------------------------------------------------------------------
        if config.idle_mode == "spy":
            if cash > _ZERO_TOL:
                spy_buy_notional = cash / (1.0 + spy_rate)
                spy_buy_cost = spy_buy_notional * spy_rate
                spy_shares += spy_buy_notional / spy_px
                cash = 0.0
                total_transaction_costs_usd += spy_buy_cost
                total_turnover_notional_usd += spy_buy_notional
                total_trades += 1
        elif config.core_spy_weight > 0.0:
            # idle_mode == "cash" with Core SPY target: rebalance SPY toward core_spy_weight * nav.
            post_entry_stock_value = sum(
                lot.shares * lot.last_valid_price for lot in open_lots
            )
            post_entry_spy_value = spy_shares * spy_px
            post_entry_nav = cash + locked_cash + post_entry_spy_value + post_entry_stock_value
            target_spy_value = config.core_spy_weight * post_entry_nav
            delta_spy = target_spy_value - post_entry_spy_value

            if delta_spy > _ZERO_TOL and cash > _ZERO_TOL:
                max_spy_buy = cash / (1.0 + spy_rate)
                spy_buy_notional = min(delta_spy, max_spy_buy)
                if spy_buy_notional > _ZERO_TOL:
                    spy_buy_cost = spy_buy_notional * spy_rate
                    spy_shares += spy_buy_notional / spy_px
                    cash -= spy_buy_notional + spy_buy_cost
                    if -1e-9 < cash < 0.0:
                        cash = 0.0
                    total_transaction_costs_usd += spy_buy_cost
                    total_turnover_notional_usd += spy_buy_notional
                    total_trades += 1
            elif delta_spy < -_ZERO_TOL and spy_shares > 0.0:
                spy_sell_notional = min(-delta_spy, post_entry_spy_value)
                if spy_sell_notional > _ZERO_TOL:
                    spy_sell_cost = spy_sell_notional * spy_rate
                    spy_shares = max(0.0, spy_shares - spy_sell_notional / spy_px)
                    if spy_shares <= _ZERO_TOL:
                        spy_shares = 0.0
                    cash += spy_sell_notional - spy_sell_cost
                    total_transaction_costs_usd += spy_sell_cost
                    total_turnover_notional_usd += spy_sell_notional
                    total_trades += 1

        # ------------------------------------------------------------------
        # Step 5: Exact end-of-day NAV and asset-class weights
        # ------------------------------------------------------------------
        eod_locked_cash = sum(s_lot.proceeds_usd for s_lot in settled_lots)
        eod_cash = cash + eod_locked_cash
        eod_spy = spy_shares * spy_px
        eod_stock = sum(lot.shares * lot.last_valid_price for lot in open_lots)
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

    # Fail closed if any still-open equity lot ended with a stale/missing price.
    issuer_pnl_usd: dict[str, float] = dict(realized_pnl_by_sid)
    for lot in open_lots:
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

    final_nav = float(daily_nav_usd[-1])
    total_return = float(final_nav / config.initial_capital_usd - 1.0)
    if final_nav <= 0.0:
        annualized_return = -1.0
    elif n_sessions <= 1:
        annualized_return = total_return
    else:
        years = float(n_sessions - 1) / SESSIONS_PER_YEAR
        annualized_return = float((final_nav / config.initial_capital_usd) ** (1.0 / years) - 1.0)

    daily_close_max_drawdown = _compute_max_drawdown(daily_nav_usd)

    spy_buy_hold_nav_usd = config.initial_capital_usd * (spy_arr / float(spy_arr[0]))
    spy_buy_hold_gross_return = float(spy_arr[-1] / spy_arr[0] - 1.0)
    spy_buy_hold_net_return = float((spy_arr[-1] / spy_arr[0]) / (1.0 + spy_rate) - 1.0)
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
    top_contributors = tuple(sorted_desc[:10])
    bottom_contributors = tuple(sorted_asc[:10])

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
        total_transaction_costs_usd=float(total_transaction_costs_usd),
        total_turnover_notional_usd=float(total_turnover_notional_usd),
        average_stock_weight=float(np.mean(daily_stock_weight)),
        average_spy_weight=float(np.mean(daily_spy_weight)),
        average_cash_weight=float(np.mean(daily_cash_weight)),
        calendar_year_returns=calendar_year_returns,
        positive_excess_year_share=positive_excess_year_share,
        issuer_pnl_usd=issuer_pnl_usd,
        top_contributors=top_contributors,
        bottom_contributors=bottom_contributors,
        total_trades=total_trades,
        settlement_events_applied=settlement_events_applied,
        config=config,
        cost_model=cost_model,
        excluded_security_ids=excluded_security_ids,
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
) -> ConcentrationSensitivityResult:
    """Run base simulation plus accounting-exact ex-top-1, ex-top-3, and optional 2x cost stress."""
    base = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
        settlements=settlements,
        excluded_security_ids=excluded_security_ids,
        regime_park_dates=regime_park_dates,
    )

    positive_winners = [
        sid
        for sid, pnl in sorted(base.issuer_pnl_usd.items(), key=lambda kv: (-kv[1], kv[0]))
        if pnl > 0.0
    ]
    top_1_ids = tuple(positive_winners[:1])
    top_3_ids = tuple(positive_winners[:3])

    ex_top_1 = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
        settlements=settlements,
        excluded_security_ids=excluded_security_ids | frozenset(top_1_ids),
        regime_park_dates=regime_park_dates,
    )
    ex_top_3 = simulate_funded_portfolio(
        sessions=sessions,
        spy_close=spy_close,
        security_ids=security_ids,
        close_prices=close_prices,
        candidates=candidates,
        config=config,
        cost_model=cost_model,
        settlements=settlements,
        excluded_security_ids=excluded_security_ids | frozenset(top_3_ids),
        regime_park_dates=regime_park_dates,
    )

    cost_stress_2x: PortfolioSimulationResult | None = None
    if run_2x_cost_stress:
        stressed_cost_model = replace(
            cost_model,
            cost_multiplier=cost_model.cost_multiplier * 2.0,
        )
        cost_stress_2x = simulate_funded_portfolio(
            sessions=sessions,
            spy_close=spy_close,
            security_ids=security_ids,
            close_prices=close_prices,
            candidates=candidates,
            config=config,
            cost_model=stressed_cost_model,
            settlements=settlements,
            excluded_security_ids=excluded_security_ids,
            regime_park_dates=regime_park_dates,
        )

    return ConcentrationSensitivityResult(
        base=base,
        ex_top_1=ex_top_1,
        ex_top_3=ex_top_3,
        top_1_excluded_ids=top_1_ids,
        top_3_excluded_ids=top_3_ids,
        cost_stress_2x=cost_stress_2x,
    )


__all__ = [
    "ALLOWED_COHORTS",
    "CalendarYearReturn",
    "ConcentrationSensitivityResult",
    "CostModel",
    "DEFAULT_COST_MODEL",
    "PortfolioSimulationResult",
    "SESSIONS_PER_YEAR",
    "ScheduledPosition",
    "SleeveConfig",
    "UnresolvedExitError",
    "simulate_funded_portfolio",
    "simulate_with_concentration_sensitivity",
]
