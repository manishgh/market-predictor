"""Scores of the judged strategies. Anything fitted uses only trades that had already closed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market_predictor.cohorts.training.contracts import (
    PRIMARY_HORIZON_SESSIONS,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    BoolArray,
    FloatArray,
    IntArray,
)
from market_predictor.cohorts.training.midcap_inputs import MidcapInputs
from market_predictor.features.fundamentals.quality_and_cap import QUALITY_EXPECTED_SIGNS
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical.predictors import centered_rank
from market_predictor.modeling.estimators import Stage2ResidualEstimator, compute_factor_neutral_rank_target

REFIT_EVERY_SESSIONS: Final = 63
FIRST_FIT_SESSIONS: Final = 252
MINIMUM_SECTOR_NAMES: Final = 5


@dataclass(frozen=True, slots=True)
class TrainingRows:
    """Which past stock-days the model learns from. It only ever scores eligible mid-caps."""

    every: int  # sessions between two training days
    index_members: bool = False  # also S&P 500 stocks, ranked among themselves
    biotech: bool = False  # also mid-caps with clinical-trial risk, which are never bought


def fundamental_scores(inputs: MidcapInputs) -> FloatArray:
    """Equal average of three ranks, each pointing up by assumption. Nothing is fitted; two of three must be known."""
    parts = (
        inputs.catalysts[:, :, SEC_CROSS_SECTIONAL_FEATURE_NAMES.index("gross_margin_delta_yoy")],
        inputs.catalysts[:, :, SEC_CROSS_SECTIONAL_FEATURE_NAMES.index("revenue_acceleration_yoy")],
        inputs.rates[:, :, RATE_TRANSMISSION_FEATURE_NAMES.index("rate_fcf_short_duration")],
    )
    ranks = np.stack([centered_rank(part.astype(np.float64), inputs.eligible) for part in parts])
    known = np.isfinite(ranks).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        average = np.where(np.isfinite(ranks), ranks, 0.0).sum(axis=0) / np.maximum(known, 1)
    return np.where(inputs.eligible & (known >= 2), average, np.nan)


def sector_rank(values: FloatArray, include: BoolArray, sector: npt.NDArray[np.int16]) -> FloatArray:
    """Rank inside each sector on each day, as ``(position - 0.5) / count - 0.5``; ties share their average.

    The best of five stocks therefore ranks below the best of eighty. Sectors with fewer than five values get none.
    """
    out = np.full(values.shape, np.nan, dtype=np.float64)
    known = include & np.isfinite(values)
    for code in np.unique(sector[known]):
        inside = known & (sector == code)
        ranks = pd.DataFrame(np.where(inside, values, np.nan)).rank(axis=1).to_numpy(dtype=np.float64)
        count = inside.sum(axis=1, keepdims=True)
        ranked = (ranks - 0.5) / np.maximum(count, 1) - 0.5
        out = np.where(inside & (count >= MINIMUM_SECTOR_NAMES), ranked, out)
    return out


def published_measure_scores(inputs: MidcapInputs, names: Sequence[str]) -> FloatArray:
    """Equal average of sector ranks, each turned the way published research points. At least half must be known."""
    ranks = np.stack([
        QUALITY_EXPECTED_SIGNS[name]
        * sector_rank(inputs.company_measures[name].astype(np.float64), inputs.eligible, inputs.sector)
        for name in names
    ])
    known = np.isfinite(ranks).sum(axis=0)
    average = np.where(np.isfinite(ranks), ranks, 0.0).sum(axis=0) / np.maximum(known, 1)
    return np.where(inputs.eligible & (known > 0) & (2 * known >= len(names)), average, np.nan)


def forward_open_returns(panel: ResearchPanel, rows: IntArray, horizon: int = PRIMARY_HORIZON_SESSIONS) -> FloatArray:
    """Next open to the open ``horizon`` sessions later; missing when that exit has not happened yet."""
    out = np.full((rows.size, len(panel.security_ids)), np.nan, dtype=np.float64)
    ready = np.flatnonzero(rows + 1 + horizon < len(panel.sessions))
    entry = panel.open[rows[ready] + 1].astype(np.float64)
    leave = panel.open[rows[ready] + 1 + horizon].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ready] = np.where((entry > 0.0) & (leave > 0.0), leave / entry - 1.0, np.nan)
    return out


def training_targets(inputs: MidcapInputs, returns: FloatArray, wanted: TrainingRows) -> FloatArray:
    """Rank of each stock's return on its own day and in its own group, without sector, beta and volatility effects."""
    midcaps = inputs.eligible | inputs.biotech_midcaps if wanted.biotech and inputs.biotech_midcaps is not None else inputs.eligible
    groups = {"midcap_liquid": midcaps}
    if wanted.index_members:
        if inputs.index_members is None:
            raise ValueError("these inputs hold no S&P 500 training rows")
        groups["sp500"] = inputs.index_members
    out = np.full(returns.shape, np.nan, dtype=np.float64)
    for group, members in groups.items():
        chosen = np.zeros(returns.shape, dtype=bool)
        chosen[:: wanted.every] = (members & np.isfinite(returns))[:: wanted.every]
        day, stock = np.nonzero(chosen)
        out[day, stock] = compute_factor_neutral_rank_target(
            returns[day, stock], [str(d) for d in day], [group] * day.size,
            [str(code) if code >= 0 else "" for code in inputs.sector[day, stock]],
            inputs.beta[day, stock], inputs.idio_vol[day, stock],
        )
    return out


def walk_forward_model_scores(
    inputs: MidcapInputs, panel: ResearchPanel, wanted: TrainingRows, horizon: int = PRIMARY_HORIZON_SESSIONS,
) -> FloatArray:
    """The two-stage ridge model, refitted every quarter on trades that had already closed at the refit date."""
    decisions = inputs.rows.size
    scores = np.full(inputs.stage1.shape, np.nan, dtype=np.float64)
    features = np.concatenate([inputs.stage1[:, :, None].astype(np.float32), inputs.catalysts, inputs.rates], axis=2)
    targets = training_targets(inputs, forward_open_returns(panel, inputs.rows, horizon), wanted)
    sessions = np.datetime_as_string(panel.sessions, unit="D")
    n_catalysts = inputs.catalysts.shape[2]
    for start in range(FIRST_FIT_SESSIONS, decisions, REFIT_EVERY_SESSIONS):
        # Decision d is traded at row d + 1 and leaves at row d + 1 + horizon; that open must be in the past.
        last_closed = start - 1 - horizon
        day, stock = np.nonzero(np.isfinite(targets[: last_closed + 1]))
        model = Stage2ResidualEstimator(
            residual_estimator=make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=200.0)
            ),
            residual_feature_indices=tuple(range(1, 1 + n_catalysts)),
            rate_feature_indices=tuple(range(1 + n_catalysts, features.shape[2])),
            rate_ridge_alpha=50.0, rate_blend=1.5,
        )
        history = inputs.rate_history
        if history is not None:
            past = history.exit_dates <= sessions[inputs.rows[start]]
            model.fit_auxiliary_rate_panel(
                history.rate_features[past], history.y_bn_rank[past], sample_weight=history.sample_weights[past]
            )
        model.fit(features[day, stock], targets[day, stock])
        block = np.arange(start, min(start + REFIT_EVERY_SESSIONS, decisions))
        day, stock = np.nonzero(inputs.eligible[block])
        day = block[day]
        scores[day, stock] = model.predict(features[day, stock])
    return scores


__all__ = [
    "FIRST_FIT_SESSIONS", "TrainingRows", "forward_open_returns", "fundamental_scores", "published_measure_scores", "sector_rank",
    "training_targets", "walk_forward_model_scores",
]
