"""Two-Signal decision combiner and pure-numpy zero-fit continuous momentum estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from market_predictor.features.signals.catalyst_signal import CatalystNewsSignal
from market_predictor.features.signals.technical_signal import FloatArray, TechnicalSignal

CombinedAction = Literal[
    "BUY",
    "HOLD",
    "SELL_TECHNICAL",
    "SELL_NEGATIVE_NEWS",
    "SELL_MACRO_PANIC",
    "VETO_NEGATIVE_CATALYST",
    "UNAVAILABLE",
]

CONTINUOUS_MOMENTUM_FEATURES: Final[tuple[str, ...]] = (
    "px_mom_12_1",
    "px_mom_6_1",
    "px_high_52w_proximity",
)
CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "px_mom_12_1",
    "px_mom_6_1",
    "px_high_52w_proximity",
    "ind_dist_sma_50",
    "ind_dist_sma_200",
    "dilutive_offering_flag_60d",
    "accounting_distress_flag_60d",
)


@dataclass(frozen=True, slots=True)
class TwoSignalDecision:
    """Combined research decision preserving both underlying signals separately."""

    technical_signal: TechnicalSignal
    catalyst_news_signal: CatalystNewsSignal
    combined_action: CombinedAction
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "technical_signal": self.technical_signal.to_dict(),
            "catalyst_news_signal": self.catalyst_news_signal.to_dict(),
            "combined_action": self.combined_action,
            "explanation": self.explanation,
        }


def combine_two_signals(
    technical: TechnicalSignal,
    catalyst: CatalystNewsSignal,
) -> TwoSignalDecision:
    """Combine independent technical and catalyst/news signals with explicit priority."""
    combined_action: CombinedAction
    explanation: str

    if catalyst.macro_vix_panic_trigger is True:
        combined_action = "SELL_MACRO_PANIC"
        explanation = f"Macro VIX panic override: {' '.join(catalyst.reasons)}"
    elif catalyst.state == "NEGATIVE_SELL":
        combined_action = "SELL_NEGATIVE_NEWS"
        explanation = f"Negative catalyst/news sell override: {' '.join(catalyst.reasons)}"
    elif catalyst.state == "NEGATIVE_VETO":
        combined_action = "VETO_NEGATIVE_CATALYST"
        explanation = f"Catalyst veto blocks entry: {' '.join(catalyst.reasons)}"
    elif technical.action == "UNAVAILABLE":
        combined_action = "UNAVAILABLE"
        explanation = (
            f"Technical signal unavailable ({technical.reason}); "
            f"catalyst state is {catalyst.state}."
        )
    elif technical.action == "SELL":
        combined_action = "SELL_TECHNICAL"
        explanation = f"Technical sell ({technical.reason}); catalyst state is {catalyst.state}."
    elif technical.action == "BUY":
        combined_action = "BUY"
        explanation = f"Technical buy ({technical.reason}); catalyst state is {catalyst.state}."
    else:
        combined_action = "HOLD"
        explanation = f"Technical hold ({technical.reason}); catalyst state is {catalyst.state}."

    return TwoSignalDecision(
        technical_signal=technical,
        catalyst_news_signal=catalyst,
        combined_action=combined_action,
        explanation=explanation,
    )


@dataclass(frozen=True)
class ContinuousMomentumTwoSignalEstimator:
    """Picklable zero-fit S&P 500 continuous two-signal momentum-uptrend estimator."""

    feature_names: tuple[str, ...] = CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS
    sma50_penalty: float = 0.25
    sma200_penalty: float = 0.50
    dilutive_offering_penalty: float = 1.0
    accounting_distress_penalty: float = 1.0

    def __post_init__(self) -> None:
        if not self.feature_names:
            raise ValueError("feature_names must be non-empty")
        if not any(name in self.feature_names for name in CONTINUOUS_MOMENTUM_FEATURES):
            raise ValueError(
                f"feature_names must include at least one momentum feature from {CONTINUOUS_MOMENTUM_FEATURES}"
            )
        for label, val in (
            ("sma50_penalty", self.sma50_penalty),
            ("sma200_penalty", self.sma200_penalty),
            ("dilutive_offering_penalty", self.dilutive_offering_penalty),
            ("accounting_distress_penalty", self.accounting_distress_penalty),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{label} must be finite and non-negative, got {val!r}")

    def fit(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike | None = None,
    ) -> ContinuousMomentumTwoSignalEstimator:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {arr.shape}")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} feature columns matching feature_names, got {arr.shape[1]}"
            )
        return self

    def predict(self, x: npt.ArrayLike) -> FloatArray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"expected 2D array, got shape {arr.shape}")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} feature columns matching feature_names, got {arr.shape[1]}"
            )
        n_rows = arr.shape[0]
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)

        name_to_idx = {name: idx for idx, name in enumerate(self.feature_names)}
        mom_indices = [name_to_idx[name] for name in CONTINUOUS_MOMENTUM_FEATURES if name in name_to_idx]
        mom_block = arr[:, mom_indices]
        finite_mom = np.isfinite(mom_block)
        mom_counts = finite_mom.sum(axis=1)
        mom_sums = np.where(finite_mom, mom_block, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            scores = np.where(mom_counts > 0, mom_sums / np.maximum(mom_counts, 1), np.nan).astype(np.float64)

        has_score = np.isfinite(scores)
        penalties = np.zeros(n_rows, dtype=np.float64)

        sma50_idx = name_to_idx.get("ind_dist_sma_50")
        if sma50_idx is not None:
            col = arr[:, sma50_idx]
            penalties = np.where(np.isfinite(col) & (col < 0.0), penalties + self.sma50_penalty, penalties)

        sma200_idx = name_to_idx.get("ind_dist_sma_200")
        if sma200_idx is not None:
            col = arr[:, sma200_idx]
            penalties = np.where(np.isfinite(col) & (col < 0.0), penalties + self.sma200_penalty, penalties)

        dil_idx = name_to_idx.get("dilutive_offering_flag_60d")
        if dil_idx is not None:
            col = arr[:, dil_idx]
            penalties = np.where(
                np.isfinite(col) & (col >= 1.0),
                penalties + self.dilutive_offering_penalty,
                penalties,
            )

        distress_idx = name_to_idx.get("accounting_distress_flag_60d")
        if distress_idx is not None:
            col = arr[:, distress_idx]
            penalties = np.where(
                np.isfinite(col) & (col >= 1.0),
                penalties + self.accounting_distress_penalty,
                penalties,
            )

        return np.where(has_score, scores - penalties, np.nan).astype(np.float64)


__all__ = [
    "CONTINUOUS_MOMENTUM_FEATURES",
    "CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS",
    "CombinedAction",
    "ContinuousMomentumTwoSignalEstimator",
    "TwoSignalDecision",
    "combine_two_signals",
]
