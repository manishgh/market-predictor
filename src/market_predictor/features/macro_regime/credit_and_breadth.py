"""Causal macro credit, yield-curve, breadth, and 2-of-3 adaptive stress regime features."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

MacroRegimeRecommendation = Literal["RISK_ON", "ROTATE_TO_SGOV_OR_SPY"]
HyOasUnit = Literal["percent", "bps"]


@dataclass(frozen=True, slots=True)
class MacroStressConfig:
    """Thresholds for causal credit, breadth, and 2-of-3 adaptive macro stress confirmation."""

    vix_smoothing_sessions: int = 3
    hyg_ief_zscore_window: int = 20
    hyg_ief_stress_zscore_threshold: float = -1.5
    hy_oas_change_window: int = 20
    hy_oas_widening_stress_bps: float = 50.0
    rsp_spy_sma_window: int = 50
    min_signals_for_stress: int = 2
    max_staleness_calendar_days: int = 10


@dataclass(frozen=True, slots=True)
class AdaptiveMacroStressDecision:
    """Point-in-time 2-of-3 macro stress evaluation recommending risk posture."""

    decision_date: date
    recommendation: MacroRegimeRecommendation
    stress_votes: int
    available_signals: int
    vix_term_stress: bool | None
    credit_stress: bool | None
    breadth_stress: bool | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_date": self.decision_date.isoformat(),
            "recommendation": self.recommendation,
            "stress_votes": self.stress_votes,
            "available_signals": self.available_signals,
            "vix_term_stress": self.vix_term_stress,
            "credit_stress": self.credit_stress,
            "breadth_stress": self.breadth_stress,
            "reasons": list(self.reasons),
        }


def _to_finite_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _to_optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    parsed = _to_finite_float(value)
    if parsed is None:
        return None
    return parsed >= 0.5


def evaluate_adaptive_macro_stress(
    *,
    decision_date: date,
    vix_to_vix3m_3d_avg: float | None = None,
    vix_3d_avg: float | None = None,
    vix3m_3d_avg: float | None = None,
    hyg_ief_zscore_20d: float | None = None,
    hy_oas_change_20d_bps: float | None = None,
    rsp_spy_below_sma50_flag: bool | float | None = None,
    config: MacroStressConfig = MacroStressConfig(),
) -> AdaptiveMacroStressDecision:
    """Evaluate the 2-of-3 macro stress confirmation rule strictly from point-in-time inputs.

    Pillars:
      1. Volatility term structure: smoothed 3-day ``VIX > VIX3M`` (``vix_to_vix3m_3d_avg > 1.0``).
      2. Credit stress: ``hyg_ief_zscore_20d < -1.5`` OR ``hy_oas_change_20d_bps >= +50 bps``.
      3. Breadth breakdown: ``rsp_spy_below_sma50_flag`` is True.
    """
    reasons: list[str] = []

    ratio_3d = _to_finite_float(vix_to_vix3m_3d_avg)
    if ratio_3d is None:
        vix_val = _to_finite_float(vix_3d_avg)
        vix3m_val = _to_finite_float(vix3m_3d_avg)
        if vix_val is not None and vix3m_val is not None and vix3m_val > 0.0:
            ratio_3d = vix_val / vix3m_val

    vix_term_stress: bool | None = None
    if ratio_3d is not None and ratio_3d > 0.0:
        vix_term_stress = ratio_3d > 1.0
        if vix_term_stress:
            reasons.append(f"vix_term_backwardation_3d:{ratio_3d:.3f}>1.000")

    z_val = _to_finite_float(hyg_ief_zscore_20d)
    oas_chg = _to_finite_float(hy_oas_change_20d_bps)
    credit_stress: bool | None = None
    if z_val is not None or oas_chg is not None:
        z_trigger = z_val is not None and z_val < config.hyg_ief_stress_zscore_threshold
        oas_trigger = oas_chg is not None and oas_chg >= config.hy_oas_widening_stress_bps
        credit_stress = bool(z_trigger or oas_trigger)
        if z_trigger and z_val is not None:
            reasons.append(f"hyg_ief_zscore_20d:{z_val:.2f}<{config.hyg_ief_stress_zscore_threshold:.2f}")
        if oas_trigger and oas_chg is not None:
            reasons.append(f"hy_oas_widening_20d:{oas_chg:.1f}>={config.hy_oas_widening_stress_bps:.1f}bps")

    breadth_stress = _to_optional_bool(rsp_spy_below_sma50_flag)
    if breadth_stress is True:
        reasons.append("rsp_spy_below_sma50")

    pillars = (vix_term_stress, credit_stress, breadth_stress)
    available_signals = sum(1 for item in pillars if item is not None)
    stress_votes = sum(1 for item in pillars if item is True)
    recommendation: MacroRegimeRecommendation = (
        "ROTATE_TO_SGOV_OR_SPY"
        if stress_votes >= config.min_signals_for_stress
        else "RISK_ON"
    )
    return AdaptiveMacroStressDecision(
        decision_date=decision_date,
        recommendation=recommendation,
        stress_votes=stress_votes,
        available_signals=available_signals,
        vix_term_stress=vix_term_stress,
        credit_stress=credit_stress,
        breadth_stress=breadth_stress,
        reasons=tuple(reasons),
    )


def _normalize_date_array(dates: Sequence[date] | pd.Series | npt.NDArray[Any]) -> list[date]:
    result: list[date] = []
    for item in dates:
        if isinstance(item, pd.Timestamp):
            result.append(item.date())
        elif isinstance(item, date):
            result.append(item)
        else:
            result.append(pd.Timestamp(item).date())
    return sorted(dict.fromkeys(result))


def _align_causal_series(
    decision_days: npt.NDArray[np.datetime64],
    frame: pd.DataFrame | None,
    *,
    date_col: str,
    value_col: str,
    max_staleness_days: int,
    positive_only: bool = False,
) -> npt.NDArray[np.float64]:
    out = np.full(len(decision_days), np.nan, dtype=np.float64)
    if frame is None or frame.empty or date_col not in frame.columns or value_col not in frame.columns:
        return out
    sub = frame[[date_col, value_col]].copy()
    sub["_avail"] = pd.to_datetime(sub[date_col]).dt.normalize()
    sub["_val"] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna(subset=["_avail", "_val"])
    if positive_only:
        sub = sub[sub["_val"] > 0.0]
    if sub.empty:
        return out
    sub = sub.sort_values("_avail", kind="stable").drop_duplicates("_avail", keep="last")
    src_days = sub["_avail"].to_numpy().astype("datetime64[D]")
    src_vals = sub["_val"].to_numpy(dtype=np.float64)
    pos = np.searchsorted(src_days, decision_days, side="right") - 1
    valid = pos >= 0
    clipped = np.where(valid, pos, 0)
    gap = (decision_days - src_days[clipped]).astype("timedelta64[D]").astype(np.int64)
    use = valid & (gap >= 0) & (gap <= max_staleness_days)
    out[use] = src_vals[clipped[use]]
    return out


def _extract_etf_close_frame(
    etf_closes: pd.DataFrame | Mapping[str, pd.DataFrame] | None,
    ticker: str,
) -> pd.DataFrame | None:
    if etf_closes is None:
        return None
    sym = ticker.upper()
    if isinstance(etf_closes, Mapping):
        frame = etf_closes.get(sym)
        if frame is None:
            frame = etf_closes.get(sym.lower())
        if frame is None or frame.empty:
            return None
        date_col = "available_date" if "available_date" in frame.columns else (
            "session_date" if "session_date" in frame.columns else "date"
        )
        return pd.DataFrame({"available_date": frame[date_col], "value": frame["close"]})
    if etf_closes.empty:
        return None
    if "symbol" in etf_closes.columns and "close" in etf_closes.columns:
        sub = etf_closes[etf_closes["symbol"].astype(str).str.upper() == sym]
        if sub.empty:
            return None
        date_col = "available_date" if "available_date" in sub.columns else (
            "session_date" if "session_date" in sub.columns else "date"
        )
        return pd.DataFrame({"available_date": sub[date_col], "value": sub["close"]})
    if sym in etf_closes.columns:
        date_col = "available_date" if "available_date" in etf_closes.columns else (
            "session_date" if "session_date" in etf_closes.columns else "date"
        )
        if date_col in etf_closes.columns:
            return pd.DataFrame({"available_date": etf_closes[date_col], "value": etf_closes[sym]})
        return pd.DataFrame({"available_date": etf_closes.index, "value": etf_closes[sym].to_numpy()})
    return None


def _rolling_zscore_causal(values: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(window - 1, n):
        if not np.isfinite(values[t]):
            continue
        win = values[t - window + 1 : t + 1]
        if not np.all(np.isfinite(win)):
            continue
        sd = float(np.std(win, ddof=1))
        if sd > 1e-12:
            out[t] = (float(values[t]) - float(np.mean(win))) / sd
    return out


def _rolling_mean_causal(values: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(window - 1, n):
        win = values[t - window + 1 : t + 1]
        if np.all(np.isfinite(win)):
            out[t] = float(np.mean(win))
    return out


def build_causal_macro_regime_features(
    decision_dates: Sequence[date] | pd.Series | npt.NDArray[Any],
    *,
    fred_hy_oas: pd.DataFrame | None = None,
    fred_t10y2y: pd.DataFrame | None = None,
    etf_closes: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
    vix_df: pd.DataFrame | None = None,
    hy_oas_unit: HyOasUnit = "percent",
    config: MacroStressConfig = MacroStressConfig(),
) -> pd.DataFrame:
    """Compute point-in-time daily macro regime features strictly using ``available_date <= decision_date``."""
    ordered_dates = _normalize_date_array(decision_dates)
    n = len(ordered_dates)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "decision_date", "hy_oas_bps", "hy_oas_change_20d_bps",
                "yield_curve_10y2y", "yield_curve_inverted_flag",
                "hyg_ief_ratio", "hyg_ief_zscore_20d", "hyg_ief_credit_stress_flag",
                "rsp_spy_ratio", "rsp_spy_sma50", "rsp_spy_below_sma50_flag",
                "vix_to_vix3m_3d_avg", "vix_term_stress_flag",
                "macro_stress_votes", "macro_regime_recommendation",
            ]
        )

    day_arr = np.array([np.datetime64(d.isoformat(), "D") for d in ordered_dates], dtype="datetime64[D]")
    max_stale = config.max_staleness_calendar_days

    raw_hy = _align_causal_series(
        day_arr, fred_hy_oas, date_col="available_date", value_col="value", max_staleness_days=max_stale
    )
    scale = 100.0 if hy_oas_unit == "percent" else 1.0
    hy_oas_bps = raw_hy * scale

    hy_oas_chg = np.full(n, np.nan, dtype=np.float64)
    w_oas = config.hy_oas_change_window
    for t in range(w_oas, n):
        if np.isfinite(hy_oas_bps[t]) and np.isfinite(hy_oas_bps[t - w_oas]):
            hy_oas_chg[t] = hy_oas_bps[t] - hy_oas_bps[t - w_oas]

    yc = _align_causal_series(
        day_arr, fred_t10y2y, date_col="available_date", value_col="value", max_staleness_days=max_stale
    )
    yc_inv = np.where(np.isfinite(yc), (yc < 0.0).astype(np.float64), np.nan)

    hyg = _align_causal_series(
        day_arr, _extract_etf_close_frame(etf_closes, "HYG"),
        date_col="available_date", value_col="value", max_staleness_days=max_stale, positive_only=True,
    )
    ief = _align_causal_series(
        day_arr, _extract_etf_close_frame(etf_closes, "IEF"),
        date_col="available_date", value_col="value", max_staleness_days=max_stale, positive_only=True,
    )
    rsp = _align_causal_series(
        day_arr, _extract_etf_close_frame(etf_closes, "RSP"),
        date_col="available_date", value_col="value", max_staleness_days=max_stale, positive_only=True,
    )
    spy = _align_causal_series(
        day_arr, _extract_etf_close_frame(etf_closes, "SPY"),
        date_col="available_date", value_col="value", max_staleness_days=max_stale, positive_only=True,
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        hyg_ief_ratio = np.where(np.isfinite(hyg) & np.isfinite(ief) & (ief > 0.0), hyg / ief, np.nan)
        rsp_spy_ratio = np.where(np.isfinite(rsp) & np.isfinite(spy) & (spy > 0.0), rsp / spy, np.nan)

    hyg_ief_z20 = _rolling_zscore_causal(hyg_ief_ratio, config.hyg_ief_zscore_window)
    hyg_ief_stress = np.where(
        np.isfinite(hyg_ief_z20),
        (hyg_ief_z20 < config.hyg_ief_stress_zscore_threshold).astype(np.float64),
        np.nan,
    )
    rsp_spy_sma50 = _rolling_mean_causal(rsp_spy_ratio, config.rsp_spy_sma_window)
    rsp_spy_below = np.where(
        np.isfinite(rsp_spy_ratio) & np.isfinite(rsp_spy_sma50),
        (rsp_spy_ratio < rsp_spy_sma50).astype(np.float64),
        np.nan,
    )

    vix_ratio_3d = np.full(n, np.nan, dtype=np.float64)
    if vix_df is not None and not vix_df.empty:
        vix_date_col = "available_date" if "available_date" in vix_df.columns else "session_date"
        vix_arr = _align_causal_series(
            day_arr, vix_df, date_col=vix_date_col, value_col="vix",
            max_staleness_days=max_stale, positive_only=True,
        )
        vix3m_arr = _align_causal_series(
            day_arr, vix_df, date_col=vix_date_col, value_col="vix3m",
            max_staleness_days=max_stale, positive_only=True,
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            raw_vix_ratio = np.where(
                np.isfinite(vix_arr) & np.isfinite(vix3m_arr) & (vix3m_arr > 0.0),
                vix_arr / vix3m_arr,
                np.nan,
            )
        vix_ratio_3d = _rolling_mean_causal(raw_vix_ratio, config.vix_smoothing_sessions)

    vix_term_flag = np.where(np.isfinite(vix_ratio_3d), (vix_ratio_3d > 1.0).astype(np.float64), np.nan)

    votes: list[int] = []
    recs: list[str] = []
    for i, d in enumerate(ordered_dates):
        decision = evaluate_adaptive_macro_stress(
            decision_date=d,
            vix_to_vix3m_3d_avg=float(vix_ratio_3d[i]) if np.isfinite(vix_ratio_3d[i]) else None,
            hyg_ief_zscore_20d=float(hyg_ief_z20[i]) if np.isfinite(hyg_ief_z20[i]) else None,
            hy_oas_change_20d_bps=float(hy_oas_chg[i]) if np.isfinite(hy_oas_chg[i]) else None,
            rsp_spy_below_sma50_flag=float(rsp_spy_below[i]) if np.isfinite(rsp_spy_below[i]) else None,
            config=config,
        )
        votes.append(decision.stress_votes)
        recs.append(decision.recommendation)

    return pd.DataFrame(
        {
            "decision_date": ordered_dates,
            "hy_oas_bps": hy_oas_bps,
            "hy_oas_change_20d_bps": hy_oas_chg,
            "yield_curve_10y2y": yc,
            "yield_curve_inverted_flag": yc_inv,
            "hyg_ief_ratio": hyg_ief_ratio,
            "hyg_ief_zscore_20d": hyg_ief_z20,
            "hyg_ief_credit_stress_flag": hyg_ief_stress,
            "rsp_spy_ratio": rsp_spy_ratio,
            "rsp_spy_sma50": rsp_spy_sma50,
            "rsp_spy_below_sma50_flag": rsp_spy_below,
            "vix_to_vix3m_3d_avg": vix_ratio_3d,
            "vix_term_stress_flag": vix_term_flag,
            "macro_stress_votes": votes,
            "macro_regime_recommendation": recs,
        }
    )


__all__ = [
    "AdaptiveMacroStressDecision",
    "HyOasUnit",
    "MacroRegimeRecommendation",
    "MacroStressConfig",
    "build_causal_macro_regime_features",
    "evaluate_adaptive_macro_stress",
]
