"""Fit, check and save the outlook models. One fixed setup, chosen before the check; nothing here is tuned to its result."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from market_predictor.cohorts.outlook.contracts import (
    HOLDING_SESSIONS,
    MANIFEST_FILE,
    MODEL_SCHEMA,
    MODELS_FILE,
    read_manifest,
)
from market_predictor.cohorts.outlook.inputs import EARNINGS_INPUTS, RANGE_INPUTS, RANK_INPUTS
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.io import write_json_atomic

FloatArray = npt.NDArray[np.float64]
_COMMON: Final[dict[str, Any]] = {
    "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 10.0, "early_stopping": False, "random_state": 0,
}
_GENERAL: Final[dict[str, Any]] = {**_COMMON, "max_iter": 120, "min_samples_leaf": 2000, "max_bins": 63}
_EARNINGS: Final[dict[str, Any]] = {**_COMMON, "max_iter": 150, "min_samples_leaf": 200}
_MINIMUM_REPORTS: Final = 1500
_GROUPS: Final = 10


@dataclass(frozen=True)
class OutlookModels:
    models: dict[str, Any]
    manifest: dict[str, Any]

    def predict(self, name: str, table: pd.DataFrame) -> FloatArray:
        inputs = _INPUTS[name.partition("_")[0]]
        if table.empty:
            return np.empty(0)
        if name in _CHANCES:
            return np.asarray(self.models[name].predict_proba(table[list(inputs)])[:, 1], dtype=np.float64)
        return np.asarray(self.models[name].predict(table[list(inputs)]), dtype=np.float64)

    def measured_share(self, name: str, scores: FloatArray) -> FloatArray:
        """How often stocks with a score this high really went up in the check, instead of the model's own claim."""
        saved = self.manifest["measured_shares"][name]
        return np.asarray(saved["shares"], dtype=np.float64)[np.searchsorted(saved["edges"], scores, side="right")]


_INPUTS: Final[Mapping[str, tuple[str, ...]]] = {"rank": RANK_INPUTS, "range": RANGE_INPUTS, "size": EARNINGS_INPUTS, "up": EARNINGS_INPUTS}
_CHANCES: Final = frozenset({"up"})


def fit_general(rows: pd.DataFrame) -> dict[str, Any]:
    """``rank`` orders the stocks of one day; ``range_low`` and ``range_high`` leave one result in ten on each side."""
    target = rows.groupby("row")["result"].rank(pct=True) - 0.5
    models = {"rank": HistGradientBoostingRegressor(**_GENERAL).fit(rows[list(RANK_INPUTS)], target)}
    for name, quantile in (("range_low", 0.1), ("range_high", 0.9)):
        model = HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **_GENERAL)
        models[name] = model.fit(rows[list(RANGE_INPUTS)], rows["result"])
    return models


def fit_earnings(reports: pd.DataFrame) -> dict[str, Any]:
    """Size of the move without its sign (``size_low``, ``size_middle``, ``size_high``), and the chance that it is up."""
    table, size = reports[list(EARNINGS_INPUTS)], reports["move"].abs()
    models: dict[str, Any] = {
        name: HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **_EARNINGS).fit(table, size)
        for name, quantile in (("size_low", 0.2), ("size_middle", 0.5), ("size_high", 0.8))
    }
    models["up"] = HistGradientBoostingClassifier(**_EARNINGS).fit(table, reports["move"] > 0)
    return models


def _by_year(
    table: pd.DataFrame, fit: Callable[[pd.DataFrame], dict[str, Any]], *, results_known_after: int, minimum: int
) -> pd.DataFrame:
    """Predict each year with models that saw only results already known when the year began."""
    parts: list[pd.DataFrame] = []
    for year in sorted(table["year"].unique()):
        tested = table[table["year"] == year]
        known = table[table["row"] + results_known_after < tested["row"].min()]
        if len(known) < minimum:
            continue
        fitted = OutlookModels(fit(known), {})
        parts.append(tested.assign(**{f"p_{name}": fitted.predict(name, tested) for name in fitted.models}))
    if not parts:
        raise DataReadinessError("the history is too short to check the outlook models")
    return pd.concat(parts, ignore_index=True)


def _measured_shares(score: pd.Series, up: pd.Series) -> dict[str, list[float]]:
    edges = np.unique(np.quantile(score, np.linspace(0, 1, _GROUPS + 1)[1:-1]))
    group = np.searchsorted(edges, score, side="right")
    return {"edges": [float(e) for e in edges], "shares": [float(up[group == g].mean()) for g in range(len(edges) + 1)]}


def _rank_correlation(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def _separates(score: pd.Series, up: pd.Series) -> float:
    """Chance that a stock that went up had the higher score of a random pair: 0.5 is a coin toss."""
    ranks, wins = score.rank(), int(up.sum())
    return float((ranks[up].sum() - wins * (wins + 1) / 2) / (wins * (len(up) - wins)))


def _general_result(tested: pd.DataFrame) -> dict[str, float | int]:
    daily = pd.Series([_rank_correlation(day["p_rank"], day["result"]) for _, day in tested.groupby("row")])
    inside = (tested["result"] > tested["p_range_low"]) & (tested["result"] < tested["p_range_high"])
    top = tested.groupby("row")["p_rank"].rank(pct=True) > 0.9
    # Predictions start every 5 sessions and last 21, so about one in four is independent.
    independent = len(daily) * 5 / HOLDING_SESSIONS
    return {
        "predictions": len(tested), "average_daily_rank_correlation": float(daily.mean()),
        "rank_correlation_t": float(daily.mean() / daily.std() * np.sqrt(independent)),
        "beat_spy_separation": _separates(tested["p_rank"], tested["result"] > 0),
        "top_tenth_against_spy_pct": 100 * float(tested.loc[top, "result"].mean()),
        "inside_80pct_range_share": float(inside.mean()),
    }


def _earnings_result(tested: pd.DataFrame) -> dict[str, float | int]:
    size = tested["move"].abs()
    return {
        "reports": len(tested), "size_rank_correlation": _rank_correlation(tested["p_size_middle"], size),
        "size_rank_correlation_of_past_average": _rank_correlation(tested["past_size"], size),
        "inside_60pct_range_share": float(((size > tested["p_size_low"]) & (size < tested["p_size_high"])).mean()),
        "up_down_separation": _separates(tested["p_up"], tested["move"] > 0),
    }


def _yearly(tested: pd.DataFrame, summary: Callable[[pd.DataFrame], dict[str, float | int]]) -> dict[str, Any]:
    return {"all": summary(tested), **{str(year): summary(part) for year, part in tested.groupby("year")}}


def check_and_fit(general: pd.DataFrame, reports: pd.DataFrame, *, first_year: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Year-by-year check from ``first_year`` first, then the models that are used, fitted on everything."""
    general_test = _by_year(general, fit_general, results_known_after=HOLDING_SESSIONS + 1, minimum=20 * _GENERAL["min_samples_leaf"])
    earnings_test = _by_year(reports, fit_earnings, results_known_after=0, minimum=_MINIMUM_REPORTS)
    general_test, earnings_test = (t[t["year"] >= first_year].reset_index(drop=True) for t in (general_test, earnings_test))
    evidence = {
        "checks": {"general": _yearly(general_test, _general_result), "earnings": _yearly(earnings_test, _earnings_result)},
        "measured_shares": {
            "rank": _measured_shares(general_test["p_rank"], general_test["result"] > 0),
            "up": _measured_shares(earnings_test["p_up"], earnings_test["move"] > 0),
        },
    }
    return fit_general(general) | fit_earnings(reports), evidence


def save_models(folder: Path, models: Mapping[str, Any], details: Mapping[str, Any]) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(models), folder / MODELS_FILE, compress=3)
    manifest = {
        "schema": MODEL_SCHEMA, "research_only": True, "actionable": False, "scikit_learn": sklearn.__version__,
        "inputs": {name: list(columns) for name, columns in _INPUTS.items()}, **details,
        "files": {MODELS_FILE: file_sha256(folder / MODELS_FILE)},
    }
    write_json_atomic(folder / MANIFEST_FILE, manifest)
    return manifest


def load_models(folder: Path) -> OutlookModels:
    manifest = read_manifest(folder, MODEL_SCHEMA)
    if manifest["inputs"] != {name: list(columns) for name, columns in _INPUTS.items()}:
        raise DataReadinessError("the saved outlook models were fitted on other inputs; run train_stock_outlook again")
    if manifest["scikit_learn"] != sklearn.__version__:
        raise DataReadinessError(f"the outlook models were saved with scikit-learn {manifest['scikit_learn']}, not {sklearn.__version__}")
    return OutlookModels(joblib.load(folder / MODELS_FILE), manifest)


__all__ = ["OutlookModels", "check_and_fit", "fit_earnings", "fit_general", "load_models", "save_models"]
