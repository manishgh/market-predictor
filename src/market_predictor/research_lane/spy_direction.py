"""Frozen, out-of-time SPY ten-session direction and long/cash comparison."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market_predictor.canonical.store import file_sha256
from market_predictor.catalyst_model_lab.calendar_clock import get_xnys_calendar
from market_predictor.core.runtime_memory import guard
from market_predictor.heavy_jobs import heavy_job_lease
from market_predictor.research_lane.vol_regime import CBOE_DIRECTORY

START = "2019-07-09"
TEST_START = "2022-01-03"
END = "2024-05-28"
HORIZON = 10
PRICE = ("return_1", "return_5", "return_20", "realized_vol_20")
VIX = ("vix", "vix_term")
OPTIONS = ("skew", "skew_change_5")
ARMS = {
    "price": PRICE,
    "price_vix": PRICE + VIX,
    "price_options": PRICE + OPTIONS,
    "price_vix_options": PRICE + VIX + OPTIONS,
}


def _spy_bars(root: Path, folder: str, adjustment: str, pins: dict[str, str]) -> pd.DataFrame:
    directory = root / "data/raw" / folder
    manifest = json.loads((directory / "_manifest.json").read_bytes())
    unit, = [u for u in manifest["unit_artifacts"] if u["security_id"] == "benchmark:SPY" and u["status"] == "observed"]
    path = directory / unit["bars_path"]
    digest = file_sha256(path)
    if digest != unit["bars_sha256"]:
        raise ValueError(f"SPY {adjustment} bar digest mismatch")
    frame = pd.read_parquet(path)
    for column, value in (("ticker", "SPY"), ("price_feed", "sip"), ("adjustment", adjustment), ("timeframe", "1Day")):
        if not frame[column].eq(value).all():
            raise ValueError(f"Unexpected {column} in SPY {adjustment} bars")
    pins[str(path.relative_to(root))] = digest
    return frame.set_index("session_date", verify_integrity=True).sort_index()


def make_panel(raw: pd.DataFrame, adjusted: pd.DataFrame, indices: pd.DataFrame, grid: pd.Index) -> pd.DataFrame:
    """Align before shifting: a missing index close never advances another day's observation."""
    bars = raw.reindex(grid)
    opens = adjusted["open"].reindex(grid)
    prices = pd.concat([bars[["open", "close"]], opens.rename("adjusted_open")], axis=1)
    if not np.isfinite(prices.to_numpy(dtype=float)).all() or prices.le(0).any().any():
        raise ValueError("Missing or invalid SPY price on the XNYS grid")
    panel = pd.DataFrame(index=grid)
    prior = prices["close"].shift(1)
    for n in (1, 5, 20):
        panel[f"return_{n}"] = prior.pct_change(n, fill_method=None)
    panel["realized_vol_20"] = panel["return_1"].rolling(20).std()
    # Give the historical end-of-day index publications one extra full session of latency.
    index_closes = indices[["vix", "vix3m", "skew"]].reindex(grid).shift(2)
    index_closes = index_closes.where(index_closes.gt(0) & np.isfinite(index_closes))
    panel["vix"] = index_closes["vix"]
    panel["vix_term"] = index_closes["vix"] / index_closes["vix3m"]
    panel["skew"] = index_closes["skew"]
    panel["skew_change_5"] = panel["skew"].diff(5)
    panel["exit_session"] = grid.to_series().shift(-HORIZON)
    panel["price_return_10"] = prices["open"].shift(-HORIZON) / prices["open"] - 1
    panel["total_return_10"] = opens.shift(-HORIZON) / opens - 1
    panel["adjusted_open"] = opens
    return panel


def score(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    common = panel[list(ARMS["price_vix_options"])].notna().all(axis=1)
    train = panel.loc[common & panel["exit_session"].fillna(TEST_START).lt(TEST_START)]
    if train.empty or train.index.max() >= TEST_START:
        raise ValueError("Invalid chronological training window")
    target = train["price_return_10"].gt(0)
    if target.nunique() != 2:
        raise ValueError("Training requires both up and non-up outcomes")
    test = panel.loc[panel.index >= TEST_START].copy()
    available = common.loc[test.index]
    for name, features in ARMS.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))
        model.fit(train[list(features)], target)
        test[name] = np.nan
        if available.any():
            test.loc[available, name] = model.predict_proba(test.loc[available, list(features)])[:, 1]
    test["training_up_prior"] = float(target.mean())
    return test, {
        "first_entry": train.index.min(), "last_entry": train.index.max(),
        "latest_training_exit": train["exit_session"].max(), "training_dates": len(train),
        "training_up_rate": float(target.mean()), "test_missing_common_features": int((~available).sum()),
    }


def funded_returns(test: pd.DataFrame, side_cost: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One funded slot, rebalanced every ten XNYS opens; unchanged exposure carries across rolls."""
    last = ((len(test) - 1) // HORIZON) * HORIZON
    if last < HORIZON:
        raise ValueError("No matured non-overlapping holding period")
    navs = pd.DataFrame(index=test.index[:last + 1])
    summary = {}
    for name in (*ARMS, "buy_hold"):
        wealth, invested, trades, periods_long = 1.0, False, 0, 0
        levels = []
        for i in range(last + 1):
            if i and invested:
                wealth *= test["adjusted_open"].iloc[i] / test["adjusted_open"].iloc[i - 1]
            if i % HORIZON == 0:
                want = i < last and (name == "buy_hold" or test[name].iloc[i] >= 0.5)
                if want != invested:
                    wealth *= 1 / (1 + side_cost) if want else 1 - side_cost
                    trades += 1
                invested = want
                periods_long += int(want)
            levels.append(wealth)
        navs[name] = levels
        path = np.array([1.0, *levels])
        summary[name] = {
            "net_return": float(wealth - 1), "max_drawdown_daily_opens": float((path / np.maximum.accumulate(path) - 1).min()),
            "one_way_trades": trades, "long_periods": periods_long, "total_periods": last // HORIZON,
        }
    return navs, summary


def _metrics(test: pd.DataFrame) -> dict[str, Any]:
    matched = test.dropna(subset=[*ARMS, "price_return_10"])
    y = matched["price_return_10"].gt(0)
    if y.nunique() != 2:
        raise ValueError("Evaluation requires common mature dates and both outcomes")
    result: dict[str, Any] = {"dates": len(y), "first_entry": y.index.min(), "last_entry": y.index.max(), "up_dates": int(y.sum())}
    for name in (*ARMS, "training_up_prior"):
        probabilities = matched[name]
        prediction = probabilities.ge(0.5)
        result[name] = {
            "correct": int(prediction.eq(y).sum()), "predicted_up": int(prediction.sum()),
            "accuracy": float(accuracy_score(y, prediction)), "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "auc": float(roc_auc_score(y, probabilities)), "brier": float(brier_score_loss(y, probabilities)),
        }
    return result


def _paired_accuracy_intervals(test: pd.DataFrame) -> dict[str, list[float]]:
    """Paired circular block bootstrap over sessions, keeping overlapping ten-day outcomes together."""
    data = test.dropna(subset=[*ARMS, "price_return_10"])
    y = data["price_return_10"].gt(0)
    correct = data[list(ARMS)].ge(0.5).eq(y, axis=0).astype(int)
    block = 20
    rng = np.random.default_rng(42)
    starts = rng.integers(len(y), size=(2000, (len(y) + block - 1) // block))
    samples = ((starts[:, :, None] + np.arange(block)) % len(y)).reshape(len(starts), -1)[:, :len(y)]
    intervals = {}
    for arm in ("price_vix", "price_options", "price_vix_options"):
        diff = (correct[arm] - correct["price"]).to_numpy()
        intervals[arm] = [float(x) for x in np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])]
    return intervals


def run_spy_direction(*, root: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError("Use a new output directory")
    with heavy_job_lease("spy-direction", runtime_dir=root / "data/runtime"):
        guard(stage="SPY direction research")
        pins: dict[str, str] = {}
        raw = _spy_bars(root, "swing_initial_fit_raw_share_canonical", "raw", pins)
        adjusted = _spy_bars(root, "swing_initial_fit_adjusted_canonical", "all", pins)
        index_path = root / CBOE_DIRECTORY / "cboe_daily.parquet"
        pins[str(index_path.relative_to(root))] = file_sha256(index_path)
        indices = pd.read_parquet(index_path).set_index("session_date", verify_integrity=True)
        grid = get_xnys_calendar().sessions_in_range(START, END).strftime("%Y-%m-%d")
        test, training = score(make_panel(raw, adjusted, indices, pd.Index(grid)))
        nav, performance = funded_returns(test, 0.001)
        _, stress = funded_returns(test, 0.002)
        report = {
            "input_sha256": pins, "training": training, "features": ARMS, "classification": _metrics(test),
            "target": "SPY raw SIP open 10 XNYS sessions later strictly above entry open; ties in non-up class",
            "forecast": "Fixed L2 logistic regression and training-only scaling; predict up at probability >= 0.5",
            "execution": "One long/cash allocation, ten-session open-to-open rolls, dividend-adjusted SPY, zero cash interest",
            "paired_accuracy_difference_vs_price_95pct_block_interval": _paired_accuracy_intervals(test),
            "unmatured_dates": int(test["price_return_10"].isna().sum()), "policy_start": nav.index[0], "policy_end": nav.index[-1],
            "trade_cost_10bps_per_side": performance, "trade_cost_20bps_per_side": stress,
        }
        offsets = []
        for offset in range(HORIZON):
            _, phase = funded_returns(test.iloc[offset:], 0.001)
            offsets.append({"first_signal": test.index[offset], **{name: arm["net_return"] for name, arm in phase.items()}})
        report["rebalance_start_sensitivity"] = offsets
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir.parent) as temp:
            staged = Path(temp) / "result"
            staged.mkdir()
            test.to_csv(staged / "predictions.csv", index_label="entry_session")
            nav.to_csv(staged / "portfolio_nav.csv", index_label="session")
            (staged / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            staged.rename(output_dir)
    return report
