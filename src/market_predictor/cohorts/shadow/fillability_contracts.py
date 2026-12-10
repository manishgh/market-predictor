"""Typed contracts for the pre-paper liquidity, fillability, and weight-distortion guard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ProposedOrder:
    """One proposed equity buy order submitted to the pre-paper fillability guard."""

    security_id: str
    ticker: str
    cohort: str
    target_usd: float
    median_dollar_volume_20d: float | None
    estimated_opening_bar_usd: float | None = None
    binary_biotech: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.security_id, str) or not self.security_id.strip():
            raise ValueError("security_id must be a non-empty string")
        if not isinstance(self.ticker, str) or not self.ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if not isinstance(self.cohort, str) or not self.cohort.strip():
            raise ValueError("cohort must be a non-empty string")
        if isinstance(self.target_usd, bool) or not math.isfinite(self.target_usd) or self.target_usd <= 0.0:
            raise ValueError(f"target_usd must be a positive finite float, got {self.target_usd!r}")
        if not isinstance(self.binary_biotech, bool):
            raise ValueError(f"binary_biotech must be a bool, got {self.binary_biotech!r}")


@dataclass(frozen=True, slots=True)
class FillabilityGuardConfig:
    """Thresholds controlling opening-bar participation, ADV participation, and basket parity."""

    opening_liquidity_fraction: float = 0.03
    max_opening_bar_participation: float = 0.05
    max_adv_participation: float = 0.0025
    min_deployment_ratio: float = 0.90
    max_weight_distortion_pp: float = 2.0
    veto_binary_biotech: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("opening_liquidity_fraction", self.opening_liquidity_fraction),
            ("max_opening_bar_participation", self.max_opening_bar_participation),
            ("max_adv_participation", self.max_adv_participation),
            ("min_deployment_ratio", self.min_deployment_ratio),
        ):
            if isinstance(val, bool) or not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise ValueError(f"{name} must be a finite float in (0.0, 1.0], got {val!r}")
        if (
            isinstance(self.max_weight_distortion_pp, bool)
            or not math.isfinite(self.max_weight_distortion_pp)
            or self.max_weight_distortion_pp < 0.0
        ):
            raise ValueError(
                f"max_weight_distortion_pp must be a non-negative finite float, got {self.max_weight_distortion_pp!r}"
            )
        if not isinstance(self.veto_binary_biotech, bool):
            raise ValueError(f"veto_binary_biotech must be a bool, got {self.veto_binary_biotech!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "opening_liquidity_fraction": float(self.opening_liquidity_fraction),
            "max_opening_bar_participation": float(self.max_opening_bar_participation),
            "max_adv_participation": float(self.max_adv_participation),
            "min_deployment_ratio": float(self.min_deployment_ratio),
            "max_weight_distortion_pp": float(self.max_weight_distortion_pp),
            "veto_binary_biotech": bool(self.veto_binary_biotech),
        }


@dataclass(frozen=True, slots=True)
class OrderFillabilityCheck:
    """Per-order liquidity, participation, biotech-veto, and weight-distortion audit result."""

    security_id: str
    ticker: str
    cohort: str
    target_usd: float
    median_dollar_volume_20d: float | None
    opening_bar_usd: float | None
    opening_bar_source: str
    binary_biotech: bool
    binary_biotech_vetoed: bool
    opening_bar_cap_usd: float | None
    adv_cap_usd: float | None
    opening_bar_participation: float | None
    adv_participation: float | None
    safe_fillable_usd: float
    fillable_ratio: float
    target_weight: float
    fillable_weight: float
    weight_distortion_pp: float
    order_admitted: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "security_id": self.security_id,
            "ticker": self.ticker,
            "cohort": self.cohort,
            "target_usd": float(self.target_usd),
            "median_dollar_volume_20d": (
                None if self.median_dollar_volume_20d is None else float(self.median_dollar_volume_20d)
            ),
            "opening_bar_usd": None if self.opening_bar_usd is None else float(self.opening_bar_usd),
            "opening_bar_source": self.opening_bar_source,
            "binary_biotech": bool(self.binary_biotech),
            "binary_biotech_vetoed": bool(self.binary_biotech_vetoed),
            "opening_bar_cap_usd": None if self.opening_bar_cap_usd is None else float(self.opening_bar_cap_usd),
            "adv_cap_usd": None if self.adv_cap_usd is None else float(self.adv_cap_usd),
            "opening_bar_participation": (
                None if self.opening_bar_participation is None else float(self.opening_bar_participation)
            ),
            "adv_participation": None if self.adv_participation is None else float(self.adv_participation),
            "safe_fillable_usd": float(self.safe_fillable_usd),
            "fillable_ratio": float(self.fillable_ratio),
            "target_weight": float(self.target_weight),
            "fillable_weight": float(self.fillable_weight),
            "weight_distortion_pp": float(self.weight_distortion_pp),
            "order_admitted": bool(self.order_admitted),
            "issues": list(self.issues),
        }


@dataclass(frozen=True, slots=True)
class FillabilityGuardReport:
    """Basket-level pre-paper admission report aligned with ``execution_parity_summary``."""

    schema: str
    admitted: bool
    actionable_flag: bool
    roster_fresh: bool
    sec_coverage_complete: bool
    total_target_usd: float
    total_fillable_usd: float
    idle_unfillable_usd: float
    expected_deployment_ratio: float | None
    max_weight_distortion_pp: float | None
    config: FillabilityGuardConfig
    orders: tuple[OrderFillabilityCheck, ...]
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "admitted": bool(self.admitted),
            "actionable_flag": bool(self.actionable_flag),
            "roster_fresh": bool(self.roster_fresh),
            "sec_coverage_complete": bool(self.sec_coverage_complete),
            "total_target_usd": float(self.total_target_usd),
            "total_fillable_usd": float(self.total_fillable_usd),
            "idle_unfillable_usd": float(self.idle_unfillable_usd),
            "expected_deployment_ratio": (
                None if self.expected_deployment_ratio is None else float(self.expected_deployment_ratio)
            ),
            "max_weight_distortion_pp": (
                None if self.max_weight_distortion_pp is None else float(self.max_weight_distortion_pp)
            ),
            "config": self.config.to_dict(),
            "orders": [o.to_dict() for o in self.orders],
            "blocking_reasons": list(self.blocking_reasons),
        }


__all__ = [
    "FillabilityGuardConfig",
    "FillabilityGuardReport",
    "OrderFillabilityCheck",
    "ProposedOrder",
]
