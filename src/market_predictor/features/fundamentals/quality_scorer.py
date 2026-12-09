"""Point-in-time SEC fundamental quality, growth rank, and operating hygiene scoring."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

DEFAULT_MAX_SHARE_ISSUANCE: Final[float] = 0.08

FUNDAMENTAL_GROWTH_SPECS: Final[tuple[tuple[str, float], ...]] = (
    ("earnings_surprise", 1.0),
    ("revenue_surprise", 1.0),
    ("gross_profit_to_assets", 1.0),
)

FUNDAMENTAL_QUALITY_SPECS: Final[tuple[tuple[str, float], ...]] = (
    ("free_cash_flow_yield", 1.0),
    ("operating_profitability", 1.0),
    ("gross_profit_to_assets", 1.0),
    ("accruals", -1.0),
    ("net_share_issuance", -1.0),
    ("earnings_surprise", 1.0),
    ("revenue_surprise", 1.0),
)


class FundamentalValuesSource(Protocol):
    """Structural contract for any object exposing fundamental matrices via ``.values``."""

    @property
    def values(self) -> Mapping[str, FloatArray]: ...


def finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


@dataclass(frozen=True, slots=True)
class FundamentalSignal:
    """Strictly causal SEC fundamental quality and earnings-growth scorecard."""

    operating_profitability: float | None
    free_cash_flow_yield: float | None
    gross_profit_to_assets: float | None
    accruals: float | None
    net_share_issuance: float | None
    earnings_surprise: float | None
    revenue_surprise: float | None
    fundamental_growth_rank: float | None
    fundamental_quality_rank: float | None
    hygiene_ok: bool | None
    unavailable_metrics: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operating_profitability": self.operating_profitability,
            "free_cash_flow_yield": self.free_cash_flow_yield,
            "gross_profit_to_assets": self.gross_profit_to_assets,
            "accruals": self.accruals,
            "net_share_issuance": self.net_share_issuance,
            "earnings_surprise": self.earnings_surprise,
            "revenue_surprise": self.revenue_surprise,
            "fundamental_growth_rank": self.fundamental_growth_rank,
            "fundamental_quality_rank": self.fundamental_quality_rank,
            "hygiene_ok": self.hygiene_ok,
            "unavailable_metrics": list(self.unavailable_metrics),
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class FundamentalQualityMatrices:
    """Cross-sectional ``(sessions x securities)`` causal fundamental rank and hygiene matrices."""

    fundamental_growth_rank: FloatArray
    fundamental_quality_rank: FloatArray
    hygiene_ok: BoolArray


def _cross_sectional_pct_rank(values: FloatArray, eligible: BoolArray) -> FloatArray:
    masked = np.where(eligible & np.isfinite(values), values, np.nan)
    ranked: FloatArray = pd.DataFrame(masked).rank(axis=1, method="average", pct=True).to_numpy(dtype=np.float64)
    return ranked


def compute_fundamental_quality_matrices(
    fund_result: FundamentalValuesSource,
    eligible: npt.ArrayLike,
    *,
    max_share_issuance: float = DEFAULT_MAX_SHARE_ISSUANCE,
) -> FundamentalQualityMatrices:
    """Compute strictly causal cross-sectional growth rank, quality rank, and operating hygiene."""
    elig = np.asarray(eligible, dtype=bool)

    growth_ranks = [
        _cross_sectional_pct_rank(fund_result.values[name] * sign, elig)
        for name, sign in FUNDAMENTAL_GROWTH_SPECS
    ]
    g_stack = np.stack(growth_ranks, axis=0)
    with np.errstate(invalid="ignore"):
        g_raw = np.where(np.isfinite(g_stack).sum(axis=0) >= 1, np.nanmean(g_stack, axis=0), np.nan)
    growth_rank = _cross_sectional_pct_rank(g_raw, elig)

    quality_ranks = [
        _cross_sectional_pct_rank(fund_result.values[name] * sign, elig)
        for name, sign in FUNDAMENTAL_QUALITY_SPECS
    ]
    q_stack = np.stack(quality_ranks, axis=0)
    with np.errstate(invalid="ignore"):
        q_raw = np.where(np.isfinite(q_stack).sum(axis=0) >= 2, np.nanmean(q_stack, axis=0), np.nan)
    quality_rank = _cross_sectional_pct_rank(q_raw, elig)

    op_prof = fund_result.values["operating_profitability"]
    share_iss = fund_result.values["net_share_issuance"]
    hygiene_ok = (
        ((~np.isfinite(op_prof)) | (op_prof > 0.0))
        & ((~np.isfinite(share_iss)) | (share_iss <= float(max_share_issuance)))
    ).astype(bool)

    return FundamentalQualityMatrices(
        fundamental_growth_rank=growth_rank,
        fundamental_quality_rank=quality_rank,
        hygiene_ok=hygiene_ok,
    )


def evaluate_fundamental_signal(
    *,
    operating_profitability: float | None = None,
    free_cash_flow_yield: float | None = None,
    gross_profit_to_assets: float | None = None,
    accruals: float | None = None,
    net_share_issuance: float | None = None,
    earnings_surprise: float | None = None,
    revenue_surprise: float | None = None,
    fundamental_growth_rank: float | None = None,
    fundamental_quality_rank: float | None = None,
    max_share_issuance: float = DEFAULT_MAX_SHARE_ISSUANCE,
) -> FundamentalSignal:
    """Build a single-security causal fundamental scorecard, preserving explicit ``None``."""
    metrics: dict[str, float | None] = {
        "operating_profitability": finite_or_none(operating_profitability),
        "free_cash_flow_yield": finite_or_none(free_cash_flow_yield),
        "gross_profit_to_assets": finite_or_none(gross_profit_to_assets),
        "accruals": finite_or_none(accruals),
        "net_share_issuance": finite_or_none(net_share_issuance),
        "earnings_surprise": finite_or_none(earnings_surprise),
        "revenue_surprise": finite_or_none(revenue_surprise),
    }
    unavailable = tuple(k for k, v in metrics.items() if v is None)
    op = metrics["operating_profitability"]
    iss = metrics["net_share_issuance"]

    hygiene_ok: bool | None
    issues: list[str] = []
    if op is None and iss is None:
        hygiene_ok = None
    else:
        ok = True
        if op is not None and op <= 0.0:
            ok = False
            issues.append(f"operating profitability non-positive ({op:.3f})")
        if iss is not None and iss > max_share_issuance:
            ok = False
            issues.append(f"share dilution exceeds {max_share_issuance:.0%} ({iss:.1%})")
        hygiene_ok = ok

    g_rank = finite_or_none(fundamental_growth_rank)
    q_rank = finite_or_none(fundamental_quality_rank)

    if len(unavailable) == len(metrics) and g_rank is None and q_rank is None:
        summary = "SEC company-facts fundamentals unavailable; left null."
    elif hygiene_ok is False:
        summary = "Fundamental hygiene warning: " + "; ".join(issues) + "."
    else:
        parts: list[str] = []
        if g_rank is not None:
            parts.append(f"growth rank {g_rank:.0%}")
        if q_rank is not None:
            parts.append(f"quality rank {q_rank:.0%}")
        if hygiene_ok is True:
            parts.append("operating profit positive and dilution contained")
        summary = "Causal SEC fundamentals: " + (", ".join(parts) if parts else "partial metrics available") + "."

    return FundamentalSignal(
        operating_profitability=metrics["operating_profitability"],
        free_cash_flow_yield=metrics["free_cash_flow_yield"],
        gross_profit_to_assets=metrics["gross_profit_to_assets"],
        accruals=metrics["accruals"],
        net_share_issuance=metrics["net_share_issuance"],
        earnings_surprise=metrics["earnings_surprise"],
        revenue_surprise=metrics["revenue_surprise"],
        fundamental_growth_rank=g_rank,
        fundamental_quality_rank=q_rank,
        hygiene_ok=hygiene_ok,
        unavailable_metrics=unavailable,
        summary=summary,
    )


__all__ = [
    "BoolArray",
    "DEFAULT_MAX_SHARE_ISSUANCE",
    "FUNDAMENTAL_GROWTH_SPECS",
    "FUNDAMENTAL_QUALITY_SPECS",
    "FloatArray",
    "FundamentalQualityMatrices",
    "FundamentalSignal",
    "FundamentalValuesSource",
    "compute_fundamental_quality_matrices",
    "evaluate_fundamental_signal",
    "finite_or_none",
]
