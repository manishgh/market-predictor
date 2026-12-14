"""Zero-ML causal FRED Real-Yield / Inflation / Policy x SEC Balance-Sheet rate-transmission features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical.predictors import centered_rank

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

RATE_TRANSMISSION_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "rate_real_beta_x_dreal60",
    "rate_infl_beta_x_dinfl60",
    "rate_fcf_dur_x_dreal60",
    "rate_net_debt_x_ddgs2_60",
    "rate_int_burden_x_fed_spread",
    "rate_fcf_short_duration",
)

_LT_DEBT_TAGS: Final[tuple[str, ...]] = (
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "LongTermDebtAndCapitalLeaseObligations",
)
_ST_DEBT_TAGS: Final[tuple[str, ...]] = (
    "DebtCurrent",
    "ShortTermBorrowings",
    "LongTermDebtCurrent",
)
_CASH_TAGS: Final[tuple[str, ...]] = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
)
_INTEREST_TAGS: Final[tuple[str, ...]] = ("InterestExpense", "InterestExpenseDebt")
_OCF_TAGS: Final[tuple[str, ...]] = ("NetCashProvidedByUsedInOperatingActivities",)
_CAPEX_TAGS: Final[tuple[str, ...]] = ("PaymentsToAcquirePropertyPlantAndEquipment",)

RATE_BALANCE_SHEET_TAGS: Final[tuple[tuple[str, str], ...]] = tuple(
    ("us-gaap", tag)
    for tag in ("Assets", "StockholdersEquity", *_LT_DEBT_TAGS, *_ST_DEBT_TAGS, *_CASH_TAGS, *_INTEREST_TAGS, *_OCF_TAGS, *_CAPEX_TAGS)
)

_REQUIRED_FRED_RATE_SERIES: Final[tuple[str, ...]] = ("DFII10", "T10YIE", "DGS10", "DGS2", "DFF")
_RATE_BETA_WINDOW: Final[int] = 126
_RATE_CHANGE_WINDOW: Final[int] = 60

IssuerBalanceSheetTimeline = dict[str, tuple[npt.NDArray[np.str_], FloatArray]]


def load_causal_fred_rate_panel(
    fred_dir: Path | None,
    session_isos: Sequence[str],
    *,
    max_cutoff_iso: str | None = None,
) -> dict[str, FloatArray] | None:
    """Load decomposed FRED rate velocities aligned strictly ``available_date <= session_date`` on the XNYS calendar."""
    if fred_dir is None or not fred_dir.is_dir() or not session_isos:
        return None
    raw_frames: dict[str, pd.DataFrame] = {}
    combined_df: pd.DataFrame | None = None
    combined_checked = False
    for sid in _REQUIRED_FRED_RATE_SERIES:
        fpath = fred_dir / f"{sid.lower()}.parquet"
        if fpath.is_file():
            df = cast(Any, pq).read_table(fpath, use_threads=False).to_pandas()
        else:
            if not combined_checked:
                combined_checked = True
                cpath = fred_dir / "fred_macro_observations.parquet"
                if cpath.is_file():
                    cdf = cast(Any, pq).read_table(cpath, use_threads=False).to_pandas()
                    if "series_id" in cdf.columns:
                        combined_df = cdf
            if combined_df is None:
                return None
            df = combined_df.loc[combined_df["series_id"].astype(str).str.upper() == sid].reset_index(drop=True)
        if df.empty or "available_date" not in df.columns or "value" not in df.columns:
            return None
        raw_frames[sid] = df

    cutoff = max_cutoff_iso if max_cutoff_iso is not None else max(session_isos)
    cal = get_xnys_calendar()
    first_req = min(session_isos)
    start_ts = max(pd.Timestamp(cal.first_session), pd.Timestamp(first_req) - pd.Timedelta(days=420))
    end_ts = min(pd.Timestamp(cal.last_session), pd.Timestamp(cutoff))
    if start_ts <= end_ts:
        xnys_isos = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in cal.sessions_in_range(start_ts, end_ts)]
    else:
        xnys_isos = sorted(set(session_isos))
    for s in session_isos:
        if s <= cutoff and (not xnys_isos or s > xnys_isos[-1]):
            xnys_isos.append(s)
    xnys_arr = np.asarray(xnys_isos, dtype="U10")
    n_cal = len(xnys_isos)
    if n_cal == 0:
        return None

    aligned_cal: dict[str, FloatArray] = {}
    for sid, df in raw_frames.items():
        sub = df[["available_date", "value"]].copy()
        sub["_d"] = pd.to_datetime(sub["available_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        sub["_v"] = pd.to_numeric(sub["value"], errors="coerce")
        sub = sub.dropna(subset=["_d", "_v"])
        sub = sub.loc[sub["_d"] <= cutoff].sort_values("_d", kind="mergesort").drop_duplicates("_d", keep="last")
        if sub.empty:
            return None
        sd = sub["_d"].to_numpy(dtype="U10")
        sv = sub["_v"].to_numpy(dtype=np.float64)
        pos = np.searchsorted(sd, xnys_arr, side="right") - 1
        aligned_cal[sid] = np.where(pos >= 0, sv[np.maximum(pos, 0)], np.nan)

    dfii10 = aligned_cal["DFII10"]
    t10yie = aligned_cal["T10YIE"]
    dgs10 = aligned_cal["DGS10"]
    dgs2 = aligned_cal["DGS2"]
    dff = aligned_cal["DFF"]

    d_real_1d = np.zeros(n_cal, dtype=np.float64)
    d_y10_1d = np.zeros(n_cal, dtype=np.float64)
    if n_cal >= 2:
        d_real_1d[1:] = np.where(np.isfinite(dfii10[1:]) & np.isfinite(dfii10[:-1]), dfii10[1:] - dfii10[:-1], 0.0)
        d_y10_1d[1:] = np.where(np.isfinite(dgs10[1:]) & np.isfinite(dgs10[:-1]), dgs10[1:] - dgs10[:-1], 0.0)

    d_real_60 = np.full(n_cal, np.nan, dtype=np.float64)
    d_infl_60 = np.full(n_cal, np.nan, dtype=np.float64)
    d_dgs2_60 = np.full(n_cal, np.nan, dtype=np.float64)
    if n_cal > _RATE_CHANGE_WINDOW:
        w = _RATE_CHANGE_WINDOW
        d_real_60[w:] = dfii10[w:] - dfii10[:-w]
        d_infl_60[w:] = t10yie[w:] - t10yie[:-w]
        d_dgs2_60[w:] = dgs2[w:] - dgs2[:-w]
    fed_spread = dgs2 - dff

    cal_idx = {iso: idx for idx, iso in enumerate(xnys_isos)}
    n_req = len(session_isos)
    out = {
        k: np.full(n_req, np.nan, dtype=np.float64)
        for k in ("d_real_1d", "d_y10_1d", "d_real_60", "d_infl_60", "d_dgs2_60", "fed_spread")
    }
    for r_i, iso in enumerate(session_isos):
        c_i = cal_idx.get(iso)
        if c_i is not None:
            out["d_real_1d"][r_i] = d_real_1d[c_i]
            out["d_y10_1d"][r_i] = d_y10_1d[c_i]
            out["d_real_60"][r_i] = d_real_60[c_i]
            out["d_infl_60"][r_i] = d_infl_60[c_i]
            out["d_dgs2_60"][r_i] = d_dgs2_60[c_i]
            out["fed_spread"][r_i] = fed_spread[c_i]
    return out


def extract_issuer_rate_balance_sheet_timeline(
    payload: Mapping[str, Any] | None,
    *,
    max_filed_iso: str | None = None,
) -> IssuerBalanceSheetTimeline:
    """Compress causal SEC XBRL debt, cash, interest, OCF, CapEx, and asset timelines (``filed <= max_filed_iso``)."""
    if payload is None:
        return {}
    facts = payload.get("facts")
    ug = facts.get("us-gaap") if isinstance(facts, Mapping) else None
    if not isinstance(ug, Mapping):
        return {}

    def _collapse(pts: list[tuple[str, str, float]]) -> tuple[npt.NDArray[np.str_], FloatArray]:
        if not pts:
            return np.empty(0, dtype="U10"), np.empty(0, dtype=np.float64)
        pts.sort(key=lambda item: (item[0], item[1]))
        cur_end = ""
        f_out: list[str] = []
        v_out: list[float] = []
        for f_iso, e_iso, val in pts:
            if e_iso >= cur_end:
                cur_end = e_iso
                if f_out and f_out[-1] == f_iso:
                    v_out[-1] = val
                else:
                    f_out.append(f_iso)
                    v_out.append(val)
        return np.asarray(f_out, dtype="U10"), np.asarray(v_out, dtype=np.float64)

    def _inst(tags: tuple[str, ...]) -> tuple[npt.NDArray[np.str_], FloatArray]:
        pts: list[tuple[str, str, float]] = []
        for tag in tags:
            rows = ug.get(tag, {}).get("units", {}).get("USD", []) if isinstance(ug.get(tag), Mapping) else []
            for r in rows:
                if not isinstance(r, Mapping) or "start" in r:
                    continue
                f_raw, e_raw, v_raw = r.get("filed"), r.get("end"), r.get("val")
                if not (isinstance(f_raw, str) and len(f_raw) >= 10 and isinstance(e_raw, str) and len(e_raw) >= 10):
                    continue
                f_iso, e_iso = f_raw[:10], e_raw[:10]
                if max_filed_iso is not None and f_iso > max_filed_iso:
                    continue
                if isinstance(v_raw, (int, float)) and not isinstance(v_raw, bool) and np.isfinite(float(v_raw)):
                    pts.append((f_iso, e_iso, float(v_raw)))
        return _collapse(pts)

    def _flow(tags: tuple[str, ...]) -> tuple[npt.NDArray[np.str_], FloatArray]:
        pts: list[tuple[str, str, float]] = []
        for tag in tags:
            rows = ug.get(tag, {}).get("units", {}).get("USD", []) if isinstance(ug.get(tag), Mapping) else []
            for r in rows:
                if not isinstance(r, Mapping):
                    continue
                f_raw, s_raw, e_raw, v_raw = r.get("filed"), r.get("start"), r.get("end"), r.get("val")
                if not (
                    isinstance(f_raw, str) and len(f_raw) >= 10
                    and isinstance(s_raw, str) and len(s_raw) >= 10
                    and isinstance(e_raw, str) and len(e_raw) >= 10
                ):
                    continue
                f_iso, s_iso, e_iso = f_raw[:10], s_raw[:10], e_raw[:10]
                if max_filed_iso is not None and f_iso > max_filed_iso:
                    continue
                if not (isinstance(v_raw, (int, float)) and not isinstance(v_raw, bool) and np.isfinite(float(v_raw))):
                    continue
                try:
                    days = (date.fromisoformat(e_iso) - date.fromisoformat(s_iso)).days
                except ValueError:
                    continue
                if 345 <= days <= 380:
                    pts.append((f_iso, e_iso, float(v_raw)))
                elif 80 <= days <= 102:
                    pts.append((f_iso, e_iso, float(v_raw) * 4.0))
        return _collapse(pts)

    return {
        "assets": _inst(("Assets",)),
        "equity": _inst(("StockholdersEquity",)),
        "lt_debt": _inst(_LT_DEBT_TAGS),
        "st_debt": _inst(_ST_DEBT_TAGS),
        "cash": _inst(_CASH_TAGS),
        "int_exp": _flow(_INTEREST_TAGS),
        "ocf": _flow(_OCF_TAGS),
        "capex": _flow(_CAPEX_TAGS),
    }


def _query_timeline_vec(tl: IssuerBalanceSheetTimeline, key: str, query_isos: npt.NDArray[np.str_]) -> FloatArray:
    arr_d, arr_v = tl.get(key, (np.empty(0, dtype="U10"), np.empty(0, dtype=np.float64)))
    if arr_d.size == 0:
        return np.full(query_isos.size, np.nan, dtype=np.float64)
    pos = np.searchsorted(arr_d, query_isos, side="right") - 1
    return np.where(pos >= 0, arr_v[np.maximum(pos, 0)], np.nan)


def compute_rate_transmission_matrix_for_rows(
    panel: ResearchPanel,
    *,
    sample_rows: IntArray,
    session_isos: Sequence[str],
    fred_panel: Mapping[str, FloatArray] | None,
    timelines_by_col: Mapping[int, IssuerBalanceSheetTimeline],
) -> FloatArray:
    """Compute ``(len(sample_rows), n_securities, 6)`` causal rate-transmission interaction features."""
    n_samp = int(sample_rows.size)
    n_sec = len(panel.security_ids)
    n_feat = len(RATE_TRANSMISSION_FEATURE_NAMES)
    out = np.full((n_samp, n_sec, n_feat), np.nan, dtype=np.float64)
    if fred_panel is None or n_samp == 0 or n_sec == 0:
        return out

    samp_isos = np.asarray([session_isos[int(r)] for r in sample_rows], dtype="U10")
    raw_fcf = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    raw_nd = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    raw_int = np.full((n_samp, n_sec), np.nan, dtype=np.float64)

    for col_i, tl in timelines_by_col.items():
        if not tl:
            continue
        ast = _query_timeline_vec(tl, "assets", samp_isos)
        ok_a = np.isfinite(ast) & (ast > 0.0)
        if not bool(ok_a.any()):
            continue
        eq = _query_timeline_vec(tl, "equity", samp_isos)
        ltd = _query_timeline_vec(tl, "lt_debt", samp_isos)
        std = _query_timeline_vec(tl, "st_debt", samp_isos)
        csh = np.nan_to_num(_query_timeline_vec(tl, "cash", samp_isos), nan=0.0)
        iex = _query_timeline_vec(tl, "int_exp", samp_isos)
        ocf = _query_timeline_vec(tl, "ocf", samp_isos)
        cpx = np.nan_to_num(_query_timeline_vec(tl, "capex", samp_isos), nan=0.0)

        has_d = np.isfinite(ltd) | np.isfinite(std)
        tot_d = np.nan_to_num(ltd, nan=0.0) + np.nan_to_num(std, nan=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            nd_d = np.where(ok_a & has_d, (tot_d - csh) / ast, np.nan)
            nd_e = np.where(ok_a & (~has_d) & np.isfinite(eq), ((ast - eq) - csh) / ast, np.nan)
            raw_nd[:, col_i] = np.where(np.isfinite(nd_d), nd_d, nd_e)
            raw_int[:, col_i] = np.where(ok_a & np.isfinite(iex), iex / ast, np.nan)
            raw_fcf[:, col_i] = np.where(ok_a & np.isfinite(ocf), (ocf - cpx) / ast, np.nan)

    close_f64 = panel.close.astype(np.float64)
    spy_f64 = panel.spy_close.astype(np.float64)
    spy_ret = np.zeros(len(session_isos), dtype=np.float64)
    if len(session_isos) >= 2:
        with np.errstate(invalid="ignore", divide="ignore"):
            sr = spy_f64[1:] / spy_f64[:-1] - 1.0
        spy_ret[1:] = np.where(np.isfinite(sr), sr, 0.0)

    d_real_1d = fred_panel["d_real_1d"]
    d_infl_1d = fred_panel["d_y10_1d"] - d_real_1d
    w = _RATE_BETA_WINDOW

    for s_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        elig_row = panel.eligible[r : r + 1, :]
        dr60 = float(fred_panel["d_real_60"][r])
        di60 = float(fred_panel["d_infl_60"][r])
        dd2 = float(fred_panel["d_dgs2_60"][r])
        fsp = float(fred_panel["fed_spread"][r])

        rk_fcf = centered_rank(raw_fcf[s_i : s_i + 1, :], elig_row)[0]
        rk_nd = centered_rank(raw_nd[s_i : s_i + 1, :], elig_row)[0]
        rk_int = centered_rank(raw_int[s_i : s_i + 1, :], elig_row)[0]

        rk_rb = np.full(n_sec, np.nan, dtype=np.float64)
        rk_ib = np.full(n_sec, np.nan, dtype=np.float64)
        if r >= w:
            s_win = spy_ret[r - w + 1 : r + 1]
            ry_win = d_real_1d[r - w + 1 : r + 1]
            in_win = d_infl_1d[r - w + 1 : r + 1]
            s_var = max(float(np.var(s_win)), 1e-12)
            sm = float(np.mean(s_win))
            s_c = s_win - sm
            ry_res = ry_win - float(np.mean(ry_win * s_c) / s_var) * s_win
            in_res = in_win - float(np.mean(in_win * s_c) / s_var) * s_win
            ry_c = ry_res - float(np.mean(ry_res))
            in_c = in_res - float(np.mean(in_res))
            ry_var = max(float(np.var(ry_res)), 1e-12)
            in_var = max(float(np.var(in_res)), 1e-12)

            c_prev = close_f64[r - w : r, :]
            c_curr = close_f64[r - w + 1 : r + 1, :]
            valid_c = np.all(np.isfinite(c_prev) & (c_prev > 0.0) & np.isfinite(c_curr) & (c_curr > 0.0), axis=0)
            if bool(valid_c.any()):
                r_mat = c_curr[:, valid_c] / c_prev[:, valid_c] - 1.0
                rm = np.mean(r_mat, axis=0)
                r_c = r_mat - rm
                eq_b = np.mean(r_c * s_c[:, None], axis=0) / s_var
                stk_res = r_c - np.outer(s_c, eq_b)
                rb_raw = np.full((1, n_sec), np.nan, dtype=np.float64)
                ib_raw = np.full((1, n_sec), np.nan, dtype=np.float64)
                rb_raw[0, valid_c] = np.mean(stk_res * ry_c[:, None], axis=0) / ry_var
                ib_raw[0, valid_c] = np.mean(stk_res * in_c[:, None], axis=0) / in_var
                rk_rb = centered_rank(rb_raw, elig_row)[0]
                rk_ib = centered_rank(ib_raw, elig_row)[0]

        out[s_i, :, 0] = rk_rb * dr60 if np.isfinite(dr60) else np.nan
        out[s_i, :, 1] = rk_ib * di60 if np.isfinite(di60) else np.nan
        out[s_i, :, 2] = rk_fcf * dr60 if np.isfinite(dr60) else np.nan
        out[s_i, :, 3] = rk_nd * dd2 if np.isfinite(dd2) else np.nan
        out[s_i, :, 4] = rk_int * fsp if np.isfinite(fsp) else np.nan
        out[s_i, :, 5] = rk_fcf

    return out


__all__ = [
    "IssuerBalanceSheetTimeline",
    "RATE_BALANCE_SHEET_TAGS",
    "RATE_TRANSMISSION_FEATURE_NAMES",
    "compute_rate_transmission_matrix_for_rows",
    "extract_issuer_rate_balance_sheet_timeline",
    "load_causal_fred_rate_panel",
]
