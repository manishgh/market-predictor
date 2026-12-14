"""Typed contracts and ledger state dataclasses for funded daily-close portfolio simulation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from market_predictor.modeling.portfolio.cost_model import CostModel

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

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


@dataclass(frozen=True)
class ContinuousWindows:
    """Non-overlapping open-to-open holding windows ``[open[r_k + 1], open[r_k + h + 1]]``."""

    horizon: int
    decision_rows: IntArray
    entry_rows: IntArray
    exit_rows: IntArray
    years: IntArray
    tradable: BoolArray
    stock_returns: FloatArray
    spy_returns: FloatArray
    unfilled_eligible_entries: int
    missing_exit_fallbacks: int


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
    enable_mid_tranche_regime_exit: bool = False
    stop_loss_atr_multiple: float | None = None
    enable_mid_hold_adverse_filing_exit: bool = False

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
        if self.stop_loss_atr_multiple is not None and (
            isinstance(self.stop_loss_atr_multiple, bool)
            or not math.isfinite(self.stop_loss_atr_multiple)
            or self.stop_loss_atr_multiple <= 0.0
        ):
            raise ValueError(
                "stop_loss_atr_multiple must be finite and > 0.0 when provided, "
                f"got {self.stop_loss_atr_multiple!r}"
            )


@dataclass(frozen=True, slots=True)
class ScheduledPosition:
    """One candidate stock holding scheduled from ``entry_date`` close to ``exit_date`` close."""

    entry_date: str
    exit_date: str
    security_id: str
    ticker: str
    cohort: str
    score: float
    binary_biotech: bool = False
    entry_unadjusted_price_usd: float | None = None
    entry_atr_14_pct: float | None = None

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
        if self.entry_atr_14_pct is not None and (
            not math.isfinite(self.entry_atr_14_pct)
            or self.entry_atr_14_pct <= 0.0
        ):
            raise ValueError(
                "entry_atr_14_pct must be finite and > 0.0 when provided, "
                f"got {self.entry_atr_14_pct!r}"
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
    entry_exec_price: float = 0.0
    entry_atr_14_pct: float | None = None


@dataclass(slots=True)
class _SettledLot:
    security_id: str
    ticker: str
    entry_date: str
    exit_date: str
    effective_date: str
    proceeds_usd: float


@dataclass(slots=True)
class _LedgerState:
    cash: float
    spy_shares: float = 0.0
    open_lots: list[_OpenLot] = field(default_factory=list)
    settled_lots: list[_SettledLot] = field(default_factory=list)
    realized_pnl_by_sid: dict[str, float] = field(default_factory=dict)
    total_transaction_costs_usd: float = 0.0
    total_turnover_notional_usd: float = 0.0
    total_trades: int = 0
    settlement_events_applied: int = 0


__all__ = [
    "ALLOWED_COHORTS",
    "SESSIONS_PER_YEAR",
    "BoolArray",
    "CalendarYearReturn",
    "ConcentrationSensitivityResult",
    "ContinuousWindows",
    "FloatArray",
    "IntArray",
    "PortfolioSimulationResult",
    "ScheduledPosition",
    "SleeveConfig",
    "UnresolvedExitError",
    "_ZERO_TOL",
    "_LedgerState",
    "_OpenLot",
    "_SettledLot",
    "_validate_iso_date",
]
