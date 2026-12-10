"""Low-memory adjusted bar streaming and point-in-time liquidity eligibility for wider US panels."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.features.panel import (
    BAR_DIRECTORY,
    BAR_MANIFEST,
    PRICE_FIELDS,
    SealedPeriodError,
)
from market_predictor.process_memory import release_unused_process_memory

WIDER_UNIVERSE_DIRECTORY: Final = Path("data/research/research_lane/wider_us_universe")
BACKFILL_DIRECTORY: Final = Path("data/research/research_lane/sp500_free_backfill")
EXTRA_FACTS_DIR: Final = Path("data/raw/investment_company_facts")
SEC_IDENTITY_RELATIONS: Final = Path(
    "data/canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
)
UNADJUSTED_DIRECTORY: Final = Path("data/raw/swing_initial_fit_raw_share_canonical")
FILINGS_DIRECTORY: Final = Path("data/research/swing_initial_fit_sec_form_inventory_corrected_clock")
FILINGS_FILE: Final = "filings.parquet"
SEALED_DIRECTORY_PREFIX: Final = "swing_later_sealed_"
FILING_COLUMNS: Final = (
    "security_id",
    "sec_cik",
    "accession_number",
    "sec_form",
    "item_codes",
    "accepted_at_utc",
    "available_at_utc",
)

EARLY_DECISION_START: Final = date(2018, 5, 29)
NEWS_DECISION_START: Final = date(2019, 7, 9)
MINIMUM_WARMUP_CLOSES: Final = 252
MIN_UNADJUSTED_PRICE: Final = 5.0
MIN_DOLLAR_VOLUME_60D: Final = 1_000_000.0
TOP_LIQUID_COUNT: Final = 1_200

UniverseSubset = Literal["all_top1200", "mid_small_ex_sp500"]


def _trailing_finite_count(matrix: npt.NDArray[np.float32], window: int) -> npt.NDArray[np.int32]:
    """Per-cell count of finite positive prices in ``matrix[max(0, r - window + 1) : r + 1]``."""
    valid = (np.isfinite(matrix) & (matrix > 0.0)).astype(np.int32)
    csum = np.cumsum(valid, axis=0, dtype=np.int32)
    out = csum.copy()
    if matrix.shape[0] > window:
        out[window:] = csum[window:] - csum[:-window]
    return out


def compute_pit_liquidity_eligibility(
    close: npt.NDArray[np.float32],
    volume: npt.NDArray[np.float32],
    unadjusted_close: npt.NDArray[np.float64],
    in_span: npt.NDArray[np.bool_],
    sessions: npt.NDArray[np.datetime64],
    *,
    decision_start: date = EARLY_DECISION_START,
    min_warmup_closes: int = MINIMUM_WARMUP_CLOSES,
    min_unadjusted_price: float = MIN_UNADJUSTED_PRICE,
    min_dollar_volume_60d: float = MIN_DOLLAR_VOLUME_60D,
    top_n: int = TOP_LIQUID_COUNT,
) -> npt.NDArray[np.bool_]:
    """Point-in-time causal Top-``top_n`` US common-stock eligibility at session ``t`` close."""
    n_sess, n_sec = close.shape
    trailing_cnt = _trailing_finite_count(close, min_warmup_closes)
    has_warmup = (trailing_cnt >= min_warmup_closes) & np.isfinite(close) & (close > 0.0)

    dv = close.astype(np.float64) * volume.astype(np.float64)
    dv_ok = np.isfinite(dv) & (dv >= 0.0)
    dv_clean = np.where(dv_ok, dv, 0.0)
    dv_csum = np.vstack([np.zeros((1, n_sec), dtype=np.float64), np.cumsum(dv_clean, axis=0)])
    cnt_csum = np.vstack([np.zeros((1, n_sec), dtype=np.int32), np.cumsum(dv_ok.astype(np.int32), axis=0)])
    r_idx = np.arange(1, n_sess + 1)
    r_prev = np.maximum(0, r_idx - 60)
    win_sum = dv_csum[r_idx] - dv_csum[r_prev]
    win_cnt = cnt_csum[r_idx] - cnt_csum[r_prev]
    with np.errstate(invalid="ignore", divide="ignore"):
        dvol_60 = np.where(win_cnt >= 45, win_sum / np.maximum(win_cnt, 1), np.nan)

    px_ok = np.isfinite(unadjusted_close) & (unadjusted_close >= min_unadjusted_price)
    qualifies = in_span & has_warmup & px_ok & np.isfinite(dvol_60) & (dvol_60 >= min_dollar_volume_60d)

    first_row = int(np.searchsorted(sessions, np.datetime64(decision_start, "D"), side="left"))
    eligible = np.zeros((n_sess, n_sec), dtype=bool)
    for r in range(first_row, n_sess):
        q_cols = np.flatnonzero(qualifies[r])
        if q_cols.size == 0:
            continue
        if q_cols.size <= top_n:
            eligible[r, q_cols] = True
        else:
            row_dv = dvol_60[r, q_cols]
            order = np.argsort(-row_dv, kind="stable")[:top_n]
            eligible[r, q_cols[order]] = True
    return eligible


def _load_sessions_and_benchmarks(
    panel_dir: Path,
    sp500_bf_dir: Path,
    development_end: date,
) -> tuple[
    npt.NDArray[np.datetime64],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    dict[str, float],
    dict[str, float],
]:
    """Load extended ``2016-01-04..development_end`` SPY/QQQ benchmarks and stitch map."""
    end_iso = development_end.isoformat()
    cutoff_ts = (pd.Timestamp(development_end, tz=MARKET_TIMEZONE) + pd.Timedelta(days=1)).tz_convert("UTC")
    stitch_day = np.datetime64(EARLY_DECISION_START, "D")
    artifacts = json.loads((panel_dir / BAR_MANIFEST).read_text(encoding="utf-8"))["artifacts"]

    bench_post: dict[str, pd.DataFrame] = {}
    for item in artifacts:
        tk = str(item["ticker"])
        if tk not in ("SPY", "QQQ"):
            continue
        tbl = cast(Any, pq).read_table(
            panel_dir / BAR_DIRECTORY / str(item["path"]),
            columns=["bar_start_utc", "open", "close"],
            partitioning=None,
            filters=[("bar_start_utc", "<", cutoff_ts.to_pydatetime())],
            use_threads=False,
        )
        df = tbl.to_pandas()
        del tbl
        sess = pd.to_datetime(df["bar_start_utc"], utc=True).dt.tz_convert(MARKET_TIMEZONE).dt.tz_localize(None).dt.floor("D")
        df["session"] = sess.to_numpy().astype("datetime64[D]")
        bench_post[tk] = df.loc[df["session"] <= np.datetime64(development_end, "D"), ["session", "open", "close"]]

    warm_path = sp500_bf_dir / "bars" / "warmup_adjusted_20160104_20180529.parquet"
    w_tbl = cast(Any, pq).read_table(
        warm_path,
        columns=["ticker", "session_date", "close", "open"],
        partitioning=None,
        filters=[("session_date", "<=", end_iso)],
        use_threads=False,
    )
    w_df = w_tbl.to_pandas()
    del w_tbl
    w_df["session"] = pd.to_datetime(w_df["session_date"]).to_numpy().astype("datetime64[D]")
    w_on = w_df.loc[w_df["session"] == stitch_day].drop_duplicates("ticker", keep="first")
    warm_stitch = {
        str(tk): float(cl)
        for tk, cl in zip(w_on["ticker"], w_on["close"], strict=False)
        if np.isfinite(cl) and float(cl) > 0.0
    }

    bench_frames: dict[str, list[pd.DataFrame]] = {k: [v] for k, v in bench_post.items()}
    for b_sym in ("SPY", "QQQ"):
        b_post_on = bench_post[b_sym].loc[bench_post[b_sym]["session"] == stitch_day]
        sub_b = w_df.loc[(w_df["ticker"] == b_sym) & (w_df["session"] < stitch_day), ["session", "open", "close"]].copy()
        if len(sub_b) and len(b_post_on) and b_sym in warm_stitch:
            b_sc = float(b_post_on["close"].iloc[0]) / warm_stitch[b_sym]
            sub_b["open"] = sub_b["open"] * b_sc
            sub_b["close"] = sub_b["close"] * b_sc
        bench_frames[b_sym].append(sub_b)
    del w_df, bench_post

    spy_df = pd.concat(bench_frames["SPY"], ignore_index=True).drop_duplicates("session", keep="first").sort_values("session")
    qqq_df = pd.concat(bench_frames["QQQ"], ignore_index=True).drop_duplicates("session", keep="first").sort_values("session")
    sessions = spy_df["session"].to_numpy().astype("datetime64[D]")
    qqq_al = pd.DataFrame({"session": sessions}).merge(qqq_df, on="session", how="left")
    return (
        sessions,
        spy_df["open"].to_numpy(dtype=np.float32),
        spy_df["close"].to_numpy(dtype=np.float32),
        qqq_al["open"].to_numpy(dtype=np.float32),
        qqq_al["close"].to_numpy(dtype=np.float32),
        warm_stitch,
        {},
    )


def _stream_adjusted_bars_into_matrices(
    *,
    sessions: npt.NDArray[np.datetime64],
    ciks: tuple[str, ...],
    roster_df: pd.DataFrame,
    panel_dir: Path,
    sp500_bf_dir: Path,
    adj_dir: Path,
    warm_stitch: dict[str, float],
    development_end: date,
    fields: tuple[str, ...] = PRICE_FIELDS,
) -> tuple[dict[str, npt.NDArray[np.float32]], npt.NDArray[np.bool_]]:
    """Stream adjusted bars from S&P 500 + backfill + wider shards into ``(sessions, ciks)`` float32 matrices."""
    n_sess, n_sec = len(sessions), len(ciks)
    col_of = {c: idx for idx, c in enumerate(ciks)}
    end_iso = development_end.isoformat()
    cutoff_ts = (pd.Timestamp(development_end, tz=MARKET_TIMEZONE) + pd.Timedelta(days=1)).tz_convert("UTC")
    stitch_day = np.datetime64(EARLY_DECISION_START, "D")

    sub_r = roster_df.loc[roster_df["cik"].isin(col_of)].copy()
    in_span = np.zeros((n_sess, n_sec), dtype=bool)
    tk_intervals: dict[str, list[tuple[int, int, int]]] = {}
    for rec in sub_r.to_dict(orient="records"):
        c_idx = col_of[str(rec["cik"])]
        r0 = int(np.searchsorted(sessions, np.datetime64(rec["valid_from"], "D"), side="left"))
        r1 = int(np.searchsorted(sessions, np.datetime64(rec["valid_to"], "D"), side="right"))
        if r0 < r1:
            in_span[r0:r1, c_idx] = True
            tk_intervals.setdefault(str(rec["ticker"]), []).append((r0, r1, c_idx))

    matrices: dict[str, npt.NDArray[np.float32]] = {
        f: np.full((n_sess, n_sec), np.nan, dtype=np.float32) for f in fields
    }
    base_stitch: dict[str, float] = {}

    def _place_df(tk: str, df_b: pd.DataFrame, *, min_session: np.datetime64 | None = None, scale: float = 1.0) -> None:
        ivs = tk_intervals.get(tk)
        if not ivs or df_b.empty:
            return
        if min_session is not None:
            on_st = df_b.loc[df_b["session"] == stitch_day, "close"]
            if len(on_st) and np.isfinite(on_st.iloc[0]) and float(on_st.iloc[0]) > 0.0 and tk not in base_stitch:
                base_stitch[tk] = float(on_st.iloc[0])
            df_b = df_b.loc[df_b["session"] >= min_session]
            if df_b.empty:
                return
        b_s = df_b["session"].to_numpy().astype("datetime64[D]")
        rc = np.searchsorted(sessions, b_s)
        ok = (rc < n_sess) & (sessions[np.minimum(rc, n_sess - 1)] == b_s)
        if not bool(ok.any()):
            return
        rr_all = rc[ok]
        idx_all = np.flatnonzero(ok)
        for r0, r1, col_i in ivs:
            w_mask = (rr_all >= r0) & (rr_all < r1)
            if not bool(w_mask.any()):
                continue
            rr = rr_all[w_mask]
            src_i = idx_all[w_mask]
            for f in fields:
                vals = df_b[f].to_numpy(dtype=np.float64)[src_i]
                if scale != 1.0:
                    vals = vals / scale if f == "volume" else vals * scale
                matrices[f][rr, col_i] = vals.astype(np.float32)

    skipped_etfs = {"SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"}
    artifacts = json.loads((panel_dir / BAR_MANIFEST).read_text(encoding="utf-8"))["artifacts"]
    for idx_a, item in enumerate(artifacts):
        tk = str(item["ticker"])
        if tk in skipped_etfs or tk not in tk_intervals:
            continue
        tbl = cast(Any, pq).read_table(
            panel_dir / BAR_DIRECTORY / str(item["path"]),
            columns=["bar_start_utc", *fields],
            partitioning=None,
            filters=[("bar_start_utc", "<", cutoff_ts.to_pydatetime())],
            use_threads=False,
        )
        df = tbl.to_pandas()
        del tbl
        if not df.empty:
            sess = pd.to_datetime(df["bar_start_utc"], utc=True).dt.tz_convert(MARKET_TIMEZONE).dt.tz_localize(None).dt.floor("D")
            df["session"] = sess.to_numpy().astype("datetime64[D]")
            df = df.loc[df["session"] <= np.datetime64(development_end, "D")]
            _place_df(tk, df, min_session=stitch_day)
        del df
        if (idx_a + 1) % 100 == 0:
            release_unused_process_memory()

    shard_paths = [
        sp500_bf_dir / "bars" / "missing_members_adjusted_20160104_20240528.parquet",
        *sorted(adj_dir.glob("shard_*.parquet")),
    ]
    for sp_path in shard_paths:
        if not sp_path.is_file():
            continue
        tbl = cast(Any, pq).read_table(
            sp_path,
            columns=["ticker", "session_date", *fields],
            partitioning=None,
            filters=[("session_date", "<=", end_iso)],
            use_threads=False,
        )
        df = tbl.to_pandas()
        del tbl
        if not df.empty:
            if str(df["session_date"].max()) > end_iso:
                raise SealedPeriodError(f"adjusted bars after {end_iso} reached memory from {sp_path}")
            df["session"] = pd.to_datetime(df["session_date"]).to_numpy().astype("datetime64[D]")
            for tk_s, grp_s in df.groupby("ticker", sort=False):
                _place_df(str(tk_s), grp_s, min_session=None)
        del df
        release_unused_process_memory()

    warm_path = sp500_bf_dir / "bars" / "warmup_adjusted_20160104_20180529.parquet"
    w_tbl = cast(Any, pq).read_table(
        warm_path,
        columns=["ticker", "session_date", *fields],
        partitioning=None,
        filters=[("session_date", "<=", end_iso)],
        use_threads=False,
    )
    w_df = w_tbl.to_pandas()
    del w_tbl
    if not w_df.empty:
        w_df["session"] = pd.to_datetime(w_df["session_date"]).to_numpy().astype("datetime64[D]")
        w_pre = w_df.loc[w_df["session"] < stitch_day]
        for tk_w, grp_w in w_pre.groupby("ticker", sort=False):
            tk_str = str(tk_w)
            sc = (
                base_stitch[tk_str] / warm_stitch[tk_str]
                if tk_str in base_stitch and tk_str in warm_stitch and warm_stitch[tk_str] > 0.0
                else 1.0
            )
            _place_df(tk_str, grp_w, min_session=None, scale=sc)
    del w_df
    release_unused_process_memory()
    return matrices, in_span


__all__ = [
    "BACKFILL_DIRECTORY",
    "EARLY_DECISION_START",
    "EXTRA_FACTS_DIR",
    "FILINGS_DIRECTORY",
    "FILINGS_FILE",
    "FILING_COLUMNS",
    "MINIMUM_WARMUP_CLOSES",
    "MIN_DOLLAR_VOLUME_60D",
    "MIN_UNADJUSTED_PRICE",
    "NEWS_DECISION_START",
    "SEALED_DIRECTORY_PREFIX",
    "SEC_IDENTITY_RELATIONS",
    "TOP_LIQUID_COUNT",
    "UNADJUSTED_DIRECTORY",
    "WIDER_UNIVERSE_DIRECTORY",
    "UniverseSubset",
    "_load_sessions_and_benchmarks",
    "_stream_adjusted_bars_into_matrices",
    "_trailing_finite_count",
    "compute_pit_liquidity_eligibility",
]
