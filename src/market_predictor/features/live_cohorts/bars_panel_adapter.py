"""Causal live SIP daily-bars -> ``ResearchPanel`` adapter and O(1) local SEC corpus loader."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.fundamentals import COMPANY_FACTS_DIRECTORY, COMPANY_FACTS_FILE, COMPANY_FACTS_SOURCES
from market_predictor.features.live_cohorts.contracts import (
    BoolArray,
    FloatArray,
    LiveCrossSectionalSlice,
    LiveSecCorpus,
)
from market_predictor.features.live_cohorts.panel_slice_builder import (
    compute_live_cross_sectional_slice_from_panel,
    resolve_session_close_cutoff_utc,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import (
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
    SENSITIVITY_MIN_MARKET_CAP_USD,
    apply_dated_roster_cik_overrides,
    apply_dated_submissions_meta_overrides,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR, normalize_cik

_WIDER_DIR: Final[Path] = Path("data/research/research_lane/wider_us_universe")
_BACKFILL_DIR: Final[Path] = Path("data/research/research_lane/sp500_pre2019_backfill")
_CANONICAL_FILINGS_PATH: Final[Path] = Path("data/canonical/sec_filings/filings.parquet")
_FRED_MACRO_DIR: Final[Path] = Path("data/raw/free_feeds/macro_regime/fred")


def _find_company_facts_file(root: Path, cik: str) -> Path | None:
    p1 = resolve_relocatable_path(root, COMPANY_FACTS_DIRECTORY) / COMPANY_FACTS_SOURCES / cik / COMPANY_FACTS_FILE
    if p1.is_file():
        return p1
    extra_dir = resolve_relocatable_path(root, _WIDER_DIR) / "company_facts_extra" / cik
    if extra_dir.is_dir():
        for child in sorted(extra_dir.iterdir()):
            cand = child / COMPANY_FACTS_FILE
            if cand.is_file():
                return cand
    p3 = resolve_relocatable_path(root, _BACKFILL_DIR) / "company_facts" / "sources" / cik / COMPANY_FACTS_FILE
    return p3 if p3.is_file() else None


def load_local_causal_sec_corpus(
    root: Path,
    decision_date: date,
    *,
    symbols: Collection[str] | None = None,
) -> LiveSecCorpus:
    """Load strictly causal local SEC metadata, filings, 8-Ks, and company-facts loader up to ``decision_date``."""
    cutoff_utc = resolve_session_close_cutoff_utc(decision_date)
    wider_dir = resolve_relocatable_path(root, _WIDER_DIR)
    meta_path = wider_dir / "submissions_meta.jsonl"
    roster_path = wider_dir / "roster_spans.parquet"

    meta_map: dict[str, dict[str, Any]] = {}
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                txt = line.strip()
                if not txt:
                    continue
                obj = json.loads(txt)
                cik = normalize_cik(obj.get("cik"))
                if cik is not None:
                    meta_map[cik] = {
                        "cik": cik, "name": obj.get("name"), "sic": obj.get("sic"),
                        "ticker": str(obj.get("ticker") or "").strip().upper() or None,
                    }
        meta_map = apply_dated_submissions_meta_overrides(meta_map)

    ticker_to_cik: dict[str, str] = {}
    if roster_path.is_file():
        r_df = cast(Any, pq).read_table(roster_path, use_threads=False).to_pandas()
        r_df, _, _ = apply_dated_roster_cik_overrides(r_df)
        active_r = r_df.loc[(r_df["valid_from"] <= decision_date) & (r_df["valid_to"] >= decision_date)]
        for rec in active_r.to_dict(orient="records"):
            tk = str(rec["ticker"]).strip().upper()
            cik = normalize_cik(rec.get("cik"))
            if tk and cik is not None:
                ticker_to_cik.setdefault(tk, cik)

    for cik, m_obj in meta_map.items():
        tk_m = m_obj.get("ticker")
        if isinstance(tk_m, str) and tk_m:
            ticker_to_cik.setdefault(tk_m, cik)

    if symbols is not None:
        sym_up = {str(s).strip().upper() for s in symbols if str(s).strip()}
        target_ciks = {
            c for s in sym_up
            if (c := (normalize_cik(s) if s.startswith("CIK:") or s.isdigit() else ticker_to_cik.get(s))) is not None
        }
    else:
        target_ciks = set(meta_map.keys()) | set(ticker_to_cik.values())

    if not target_ciks and not meta_map:
        return LiveSecCorpus()

    target_sids = frozenset(f"cik:{c}" for c in target_ciks)
    filings_by_sid: dict[str, list[SecFilingRecord]] = {}
    ev_8k_by_sid: dict[str, list[tuple[datetime, str]]] = {}
    cutoff_ts = pd.Timestamp(cutoff_utc)

    for ev_path, has_sec_form in (
        (wider_dir / "wider_8k_events.parquet", False),
        (resolve_relocatable_path(root, _CANONICAL_FILINGS_PATH), True),
        (resolve_relocatable_path(root, _BACKFILL_DIR) / "pre2019_8k_releases.parquet", True),
    ):
        if not ev_path.is_file():
            continue
        cols = ["security_id", "accession_number", "item_codes", "available_at_utc"] + (
            ["sec_cik", "sec_form"] if has_sec_form else []
        )
        try:
            edf = cast(Any, pq).read_table(ev_path, columns=cols, use_threads=False).to_pandas()
        except Exception:
            continue
        if edf.empty:
            continue
        if has_sec_form:
            edf = edf.loc[edf["sec_form"].eq("8-K")].copy()
            if edf.empty:
                continue
            edf["security_id"] = "cik:" + edf["sec_cik"].astype(str).str.strip().str.zfill(10)
        if target_sids:
            edf = edf.loc[edf["security_id"].astype(str).isin(target_sids)]
        if edf.empty:
            continue
        edf["avail"] = pd.to_datetime(edf["available_at_utc"], utc=True, errors="coerce")
        edf = edf.loc[edf["avail"].notna() & (edf["avail"] <= cutoff_ts)]
        for sid, acc, items, av in zip(
            edf["security_id"].astype(str),
            edf["accession_number"].astype(str),
            edf["item_codes"].fillna("").astype(str),
            edf["avail"],
            strict=False,
        ):
            dt_utc = av.to_pydatetime()
            ev_8k_by_sid.setdefault(sid, []).append((dt_utc, items))
            if "4.02" in {tok.strip() for tok in items.split(",") if tok.strip()}:
                filings_by_sid.setdefault(sid, []).append(
                    SecFilingRecord(sec_form="8-K", available_at_utc=dt_utc, item_codes=("4.02",), accession_number=acc)
                )

    non8k_path = wider_dir / "wider_non8k_catalysts.parquet"
    if non8k_path.is_file():
        ndf = cast(Any, pq).read_table(non8k_path, use_threads=False).to_pandas()
        if not ndf.empty:
            if target_sids:
                ndf = ndf.loc[ndf["security_id"].astype(str).isin(target_sids)]
            if not ndf.empty:
                ndf["avail"] = pd.to_datetime(ndf["available_at_utc"], utc=True, errors="coerce")
                ndf = ndf.loc[ndf["avail"].notna() & (ndf["avail"] <= cutoff_ts)]
                for sid, frm, acc, av in zip(
                    ndf["security_id"].astype(str),
                    ndf["sec_form"].astype(str),
                    ndf["accession_number"].astype(str),
                    ndf["avail"],
                    strict=False,
                ):
                    filings_by_sid.setdefault(sid, []).append(
                        SecFilingRecord(sec_form=frm, available_at_utc=av.to_pydatetime(), accession_number=acc)
                    )

    facts_paths = {cik: p for cik in target_ciks if (p := _find_company_facts_file(root, cik)) is not None}

    def _load_facts(cik: str) -> Mapping[str, Any] | None:
        fpath = facts_paths.get(cik)
        if fpath is None or not fpath.is_file():
            return None
        try:
            obj = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return obj if isinstance(obj, Mapping) else None

    queried_sids = frozenset(
        f"cik:{c}" for c in target_ciks if (c in facts_paths or c in meta_map or f"cik:{c}" in ev_8k_by_sid or f"cik:{c}" in filings_by_sid)
    )
    cand_fred = resolve_relocatable_path(root, _FRED_MACRO_DIR)
    return LiveSecCorpus(
        submissions_meta=meta_map,
        sec_filings_by_sid=filings_by_sid,
        sec_8k_events_by_sid=ev_8k_by_sid,
        company_facts_loader=_load_facts,
        ticker_to_cik=ticker_to_cik,
        sec_queried_sids=queried_sids,
        fred_dir=cand_fred if cand_fred.is_dir() else None,
    )


def build_live_cross_sectional_slice_from_bars(
    bars_df: pd.DataFrame,
    *,
    decision_date: date,
    sp500_tickers: Collection[str],
    sp500_meta: Mapping[str, Mapping[str, str]] | None = None,
    screener_by_tk: Mapping[str, Mapping[str, Any]] | None = None,
    excluded_tickers: Collection[str] = (),
    sec_corpus: LiveSecCorpus | None = None,
    allow_screener_market_cap_fallback: bool = True,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_2b_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
    min_market_cap_5b_usd: float = SENSITIVITY_MIN_MARKET_CAP_USD,
    min_realized_vol_20d: float = 0.006,
    exclude_binary_biotech_from_midcap: bool = False,
) -> LiveCrossSectionalSlice:
    """Construct a causal ``ResearchPanel`` strictly ``<= decision_date`` from ``bars_df`` and compute features."""
    cutoff_utc = resolve_session_close_cutoff_utc(decision_date)
    if bars_df.empty:
        return LiveCrossSectionalSlice(
            decision_date=decision_date, cutoff_utc=cutoff_utc,
            rows_by_cohort={"sp500": (), "midcap_liquid": ()},
            exclusion_counts={"bars_empty": 1},
            audit={"available": False, "reason": "bars_empty"},
        )

    sym_col = "symbol" if "symbol" in bars_df.columns else ("ticker" if "ticker" in bars_df.columns else None)
    date_col = "date" if "date" in bars_df.columns else ("session_date" if "session_date" in bars_df.columns else None)
    if sym_col is None or date_col is None:
        raise ValueError("bars_df must contain symbol/ticker and date/session_date columns")

    df = bars_df.copy()
    df["_sym"] = df[sym_col].astype(str).str.strip().str.upper()
    df["_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
    df = df.loc[df["_date"].notna() & (df["_date"] <= decision_date) & df["_sym"].ne("")].copy()
    if df.empty or decision_date not in set(df["_date"].tolist()):
        return LiveCrossSectionalSlice(
            decision_date=decision_date, cutoff_utc=cutoff_utc,
            rows_by_cohort={"sp500": (), "midcap_liquid": ()},
            exclusion_counts={"decision_day_bars_missing": 1},
            audit={"available": False, "reason": "decision_day_bars_missing"},
        )

    spy_df = df.loc[df["_sym"] == "SPY"].sort_values("_date", kind="mergesort").drop_duplicates("_date", keep="last")
    if spy_df.empty or spy_df["_date"].iloc[-1] != decision_date:
        return LiveCrossSectionalSlice(
            decision_date=decision_date, cutoff_utc=cutoff_utc,
            rows_by_cohort={"sp500": (), "midcap_liquid": ()},
            exclusion_counts={"spy_decision_day_bar_missing": 1},
            audit={"available": False, "reason": "spy_decision_day_bar_missing"},
        )

    ordered_dates = tuple(spy_df["_date"].tolist())
    sessions_np = np.asarray([np.datetime64(d, "D") for d in ordered_dates])
    n_sess = len(ordered_dates)
    date_to_row = {d: idx for idx, d in enumerate(ordered_dates)}

    spy_open = pd.to_numeric(spy_df["open"], errors="coerce").to_numpy(dtype=np.float32)
    spy_close = pd.to_numeric(spy_df["close"], errors="coerce").to_numpy(dtype=np.float32)
    qqq_df = df.loc[df["_sym"] == "QQQ"].sort_values("_date", kind="mergesort").drop_duplicates("_date", keep="last")
    qqq_open = np.full(n_sess, np.nan, dtype=np.float32)
    qqq_close = np.full(n_sess, np.nan, dtype=np.float32)
    if not qqq_df.empty:
        q_idx = [date_to_row[d] for d in qqq_df["_date"].tolist() if d in date_to_row]
        q_sub = qqq_df.loc[qqq_df["_date"].isin(date_to_row)]
        if q_idx:
            qqq_open[q_idx] = pd.to_numeric(q_sub["open"], errors="coerce").to_numpy(dtype=np.float32)
            qqq_close[q_idx] = pd.to_numeric(q_sub["close"], errors="coerce").to_numpy(dtype=np.float32)

    corpus = sec_corpus or LiveSecCorpus()
    sp_set = {str(t).strip().upper() for t in sp500_tickers if str(t).strip()}
    sp_meta = sp500_meta or {}
    scr_map = screener_by_tk or {}
    extra_syms = set(df["_sym"].unique()) if "security_id" in df.columns else set()
    candidate_universe = (sp_set | set(scr_map.keys()) | extra_syms) - {"SPY", "QQQ"}
    present_syms = sorted(s for s in set(df["_sym"].unique()) if s in candidate_universe)
    if not present_syms:
        return LiveCrossSectionalSlice(
            decision_date=decision_date, cutoff_utc=cutoff_utc,
            rows_by_cohort={"sp500": (), "midcap_liquid": ()},
            exclusion_counts={"no_candidate_bars": 1},
            audit={"available": False, "reason": "no_candidate_bars"},
        )

    # Resolve security_id per symbol (prefer explicit security_id column, then sp500_meta cik, then corpus ticker_to_cik, else ticker:<SYM>)
    has_sid_col = "security_id" in df.columns
    has_unadj_col = "unadjusted_close" in df.columns
    has_elig_col = "eligible" in df.columns
    has_sp500_col = "sp500_member" in df.columns

    sids_list: list[str] = []
    sid_to_tk: dict[str, str] = {}
    used_sids: set[str] = set()
    sym_to_col: dict[str, int] = {}
    for sym in present_syms:
        explicit_sid: str | None = None
        if has_sid_col:
            sub_s = df.loc[(df["_sym"] == sym) & (df["_date"] == decision_date), "security_id"]
            if not sub_s.empty and str(sub_s.iloc[-1]).strip():
                explicit_sid = str(sub_s.iloc[-1]).strip()
        meta_sid = sp_meta.get(sym, {}).get("security_id")
        cik_hit = normalize_cik(explicit_sid) or normalize_cik(meta_sid) or corpus.ticker_to_cik.get(sym)
        sid = explicit_sid or (f"cik:{cik_hit}" if cik_hit is not None else (meta_sid or f"ticker:{sym}"))
        if sid in used_sids:
            sid = f"ticker:{sym}"
        used_sids.add(sid)
        sym_to_col[sym] = len(sids_list)
        sids_list.append(sid)
        sid_to_tk[sid] = sym

    n_sec = len(sids_list)
    o_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float32)
    h_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float32)
    l_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float32)
    c_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float32)
    v_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float32)
    unadj_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    elig_mat = np.zeros((n_sess, n_sec), dtype=bool)
    sp500_mat = np.zeros((n_sess, n_sec), dtype=bool)

    df_cand = df.loc[df["_sym"].isin(sym_to_col) & df["_date"].isin(date_to_row)].sort_values("_date", kind="mergesort")
    for sym, grp in df_cand.groupby("_sym", sort=False):
        c_i = sym_to_col[str(sym)]
        grp_dedup = grp.drop_duplicates("_date", keep="last")
        r_idx = np.asarray([date_to_row[d] for d in grp_dedup["_date"].tolist()], dtype=np.int64)
        c_vals = pd.to_numeric(grp_dedup["close"], errors="coerce").to_numpy(dtype=np.float64)
        v_vals = pd.to_numeric(grp_dedup["volume"], errors="coerce").to_numpy(dtype=np.float64)
        o_mat[r_idx, c_i] = pd.to_numeric(grp_dedup["open"], errors="coerce").to_numpy(dtype=np.float32)
        h_mat[r_idx, c_i] = pd.to_numeric(grp_dedup["high"], errors="coerce").to_numpy(dtype=np.float32)
        l_mat[r_idx, c_i] = pd.to_numeric(grp_dedup["low"], errors="coerce").to_numpy(dtype=np.float32)
        c_mat[r_idx, c_i] = c_vals.astype(np.float32)
        v_mat[r_idx, c_i] = v_vals.astype(np.float32)
        unadj_vals = pd.to_numeric(grp_dedup["unadjusted_close"], errors="coerce").to_numpy(dtype=np.float64) if has_unadj_col else c_vals
        unadj_mat[r_idx, c_i] = unadj_vals
        if has_elig_col:
            elig_mat[r_idx, c_i] = grp_dedup["eligible"].fillna(False).astype(bool).to_numpy()
        else:
            elig_mat[r_idx, c_i] = np.isfinite(c_vals) & (c_vals > 0.0) & np.isfinite(v_vals) & (v_vals > 0.0)
        if has_sp500_col:
            sp500_mat[r_idx, c_i] = grp_dedup["sp500_member"].fillna(False).astype(bool).to_numpy()
        elif str(sym) in sp_set:
            sp500_mat[r_idx, c_i] = True

    panel = ResearchPanel(
        sessions=sessions_np, security_ids=tuple(sids_list),
        open=o_mat, high=h_mat, low=l_mat, close=c_mat, volume=v_mat,
        eligible=elig_mat, sector=np.full((n_sess, n_sec), -1, dtype=np.int16),
        sector_names=(UNKNOWN_SECTOR,), spy_open=spy_open, spy_close=spy_close,
        qqq_open=qqq_open, qqq_close=qqq_close, development_end=decision_date,
    )
    return compute_live_cross_sectional_slice_from_panel(
        panel,
        decision_date=decision_date,
        unadjusted_close=unadj_mat,
        sp500_member_mask=sp500_mat,
        submissions_meta=corpus.submissions_meta,
        sec_filings_by_sid=corpus.sec_filings_by_sid,
        sec_8k_events_by_sid=corpus.sec_8k_events_by_sid,
        company_facts_loader=corpus.company_facts_loader,
        ticker_lookup=lambda sid, _d: sid_to_tk.get(sid, sid.split(":")[-1]),
        excluded_tickers=excluded_tickers,
        screener_by_tk=scr_map,
        sp500_meta_by_tk=sp_meta,
        sec_queried_sids=corpus.sec_queried_sids if corpus.sec_queried_sids else frozenset(),
        allow_screener_market_cap_fallback=allow_screener_market_cap_fallback,
        min_price_usd=min_price_usd,
        min_adv_usd=min_adv_usd,
        min_market_cap_2b_usd=min_market_cap_2b_usd,
        min_market_cap_5b_usd=min_market_cap_5b_usd,
        min_realized_vol_20d=min_realized_vol_20d,
        exclude_binary_biotech_from_midcap=exclude_binary_biotech_from_midcap,
        fred_dir=corpus.fred_dir,
    )


__all__ = [
    "BoolArray",
    "FloatArray",
    "build_live_cross_sectional_slice_from_bars",
    "load_local_causal_sec_corpus",
]
