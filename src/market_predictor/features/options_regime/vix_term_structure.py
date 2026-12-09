"""Causal CBOE index volatility term-structure & skew parsing and regime feature construction."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.core.errors import SealedPeriodError
from market_predictor.features.panel import ResearchPanel, check_development_end
from market_predictor.features.technical.predictors import centered_rank

FloatArray = npt.NDArray[np.float64]

CBOE_DIRECTORY: Final = Path("data/research/research_lane/cboe_vol_indices")
CBOE_PARQUET_NAME: Final = "cboe_daily.parquet"
COLLECT_CBOE_COMMAND: Final = "collect-research-lane-cboe-term-structure"

CBOE_CSV_URLS: Final[Mapping[str, str]] = {
    "vix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "vix3m": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "vix9d": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "vxn": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv",
    "skew": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}


def parse_cboe_csv_truncated(
    csv_text: str,
    *,
    series_name: str,
    development_end: date,
    min_date: date = date(2014, 1, 1),
    unseal_final_test_period: bool = False,
) -> pd.DataFrame:
    """Parse one CBOE daily CSV and drop every row dated ``> development_end`` immediately in memory."""
    check_development_end(development_end, unseal_final_test_period=unseal_final_test_period)
    end_iso = development_end.isoformat()
    min_iso = min_date.isoformat()

    reader = csv.DictReader(io.StringIO(csv_text))
    rows: list[tuple[str, float]] = []
    for raw in reader:
        d_raw = str(raw.get("DATE") or raw.get("Date") or "").strip()
        if not d_raw:
            continue
        parts = d_raw.split("/")
        if len(parts) == 3:
            iso = f"{parts[2].strip()}-{parts[0].strip().zfill(2)}-{parts[1].strip().zfill(2)}"
        else:
            iso = d_raw[:10]
        if iso > end_iso or iso < min_iso:
            continue
        val_raw = raw.get("CLOSE")
        if val_raw is None:
            val_raw = raw.get("SKEW") or raw.get("Close")
        val_str = str(val_raw or "").strip()
        if not val_str or val_str == ".":
            continue
        try:
            val_f = float(val_str)
        except ValueError:
            continue
        if np.isfinite(val_f) and val_f > 0.0:
            rows.append((iso, val_f))

    df = pd.DataFrame(rows, columns=["session_date", series_name]).drop_duplicates("session_date", keep="last")
    return df.sort_values("session_date").reset_index(drop=True)


def build_causal_vol_regime_features(
    sessions: npt.NDArray[np.datetime64],
    spy_close: npt.NDArray[np.floating[Any]],
    cboe_df: pd.DataFrame,
    *,
    development_end: date,
    unseal_final_test_period: bool = False,
) -> dict[str, FloatArray]:
    """Align CBOE daily series onto ``sessions`` (``<= t``, forward-fill ``<= 5`` calendar days) and compute causal ratios."""
    check_development_end(development_end, unseal_final_test_period=unseal_final_test_period)
    if len(cboe_df) and str(cboe_df["session_date"].max()) > development_end.isoformat():
        raise SealedPeriodError(
            f"CBOE volatility input contains date {cboe_df['session_date'].max()} > {development_end.isoformat()}"
        )

    n_s = len(sessions)
    aligned: dict[str, FloatArray] = {}
    c_df = cboe_df.sort_values("session_date").reset_index(drop=True)
    c_days = pd.to_datetime(c_df["session_date"]).to_numpy().astype("datetime64[D]")

    for col in ("vix", "vix3m", "vix9d", "vxn", "skew"):
        arr = np.full(n_s, np.nan, dtype=np.float64)
        if col in c_df.columns and len(c_df):
            vals = pd.to_numeric(c_df[col], errors="coerce").to_numpy(dtype=np.float64)
            ok = np.isfinite(vals) & (vals > 0.0)
            ok_days = c_days[ok]
            ok_vals = vals[ok]
            if ok_days.size > 0:
                pos = np.searchsorted(ok_days, sessions, side="right") - 1
                valid_p = pos >= 0
                pk = np.where(valid_p, pos, 0)
                gap_days = (sessions - ok_days[pk]).astype("timedelta64[D]").astype(np.int64)
                use = valid_p & (gap_days >= 0) & (gap_days <= 5)
                arr[use] = ok_vals[pk[use]]
        aligned[col] = arr

    with np.errstate(invalid="ignore", divide="ignore"):
        term_30_90 = np.where(
            np.isfinite(aligned["vix"]) & np.isfinite(aligned["vix3m"]) & (aligned["vix3m"] > 0.0),
            aligned["vix"] / aligned["vix3m"],
            np.nan,
        )
        term_9_30 = np.where(
            np.isfinite(aligned["vix9d"]) & np.isfinite(aligned["vix"]) & (aligned["vix"] > 0.0),
            aligned["vix9d"] / aligned["vix"],
            np.nan,
        )
        vxn_vix = np.where(
            np.isfinite(aligned["vxn"]) & np.isfinite(aligned["vix"]) & (aligned["vix"] > 0.0),
            aligned["vxn"] / aligned["vix"],
            np.nan,
        )

    skew = aligned["skew"]
    skew_z60 = np.full(n_s, np.nan, dtype=np.float64)
    for t in range(19, n_s):
        win = skew[max(0, t - 59) : t + 1]
        fin = win[np.isfinite(win)]
        if fin.size >= 20 and np.isfinite(skew[t]):
            sd = float(np.std(fin, ddof=1))
            if sd > 1e-8:
                skew_z60[t] = (skew[t] - float(fin.mean())) / sd

    sc = spy_close.astype(np.float64)
    spy_ret = np.full(n_s, np.nan, dtype=np.float64)
    ok_sc = np.isfinite(sc[1:]) & (sc[1:] > 0.0) & np.isfinite(sc[:-1]) & (sc[:-1] > 0.0)
    spy_ret[1:][ok_sc] = sc[1:][ok_sc] / sc[:-1][ok_sc] - 1.0
    spy_vrp_20 = np.full(n_s, np.nan, dtype=np.float64)
    for t in range(20, n_s):
        rw = spy_ret[t - 19 : t + 1]
        fin_r = rw[np.isfinite(rw)]
        if fin_r.size >= 15 and np.isfinite(aligned["vix"][t]):
            rv = float(np.std(fin_r, ddof=1) * np.sqrt(252.0) * 100.0)
            if rv > 1e-6:
                spy_vrp_20[t] = aligned["vix"][t] / rv

    is_back = (
        (np.isfinite(term_30_90) & (term_30_90 > 1.0))
        | (np.isfinite(term_9_30) & (term_9_30 > 1.05))
    ).astype(np.float64)

    return {
        "vix": aligned["vix"],
        "vix3m": aligned["vix3m"],
        "vix9d": aligned["vix9d"],
        "vxn": aligned["vxn"],
        "skew": skew,
        "vix_term_30_90": term_30_90,
        "vix_term_9_30": term_9_30,
        "vxn_to_vix": vxn_vix,
        "cboe_skew_z60": skew_z60,
        "spy_vrp_20": spy_vrp_20,
        "is_backwardation": is_back,
    }


def build_r2_adaptive_hedge_signal(
    panel: ResearchPanel,
    *,
    raw_score: FloatArray,
    beta_neutral_score: FloatArray,
    reversal_5d_rank: FloatArray,
    is_backwardation: FloatArray,
) -> FloatArray:
    """Zero-parameter regime state machine: ``raw_score`` in contango, ``0.7*beta_neutral + 0.3*rev5`` in backwardation."""
    n_s, n_c = raw_score.shape
    out = np.full((n_s, n_c), np.nan, dtype=np.float64)
    back_rows = is_backwardation > 0.5
    cont_rows = ~back_rows
    out[cont_rows] = raw_score[cont_rows]
    if bool(back_rows.any()):
        bn_sub = beta_neutral_score[back_rows]
        rv_sub = np.nan_to_num(reversal_5d_rank[back_rows], nan=0.0)
        blend = np.where(np.isfinite(bn_sub), 0.70 * bn_sub + 0.30 * rv_sub, np.nan)
        out[back_rows] = centered_rank(blend, panel.eligible[back_rows])
    return out


__all__ = [
    "CBOE_CSV_URLS",
    "CBOE_DIRECTORY",
    "CBOE_PARQUET_NAME",
    "COLLECT_CBOE_COMMAND",
    "FloatArray",
    "build_causal_vol_regime_features",
    "build_r2_adaptive_hedge_signal",
    "parse_cboe_csv_truncated",
]
