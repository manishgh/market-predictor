"""Point-in-time wider US common-stock panel loader for three-cohort training."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.training.contracts import WiderUniverseData
from market_predictor.cohorts.training.wider_bars_stream import (
    BACKFILL_DIRECTORY,
    EARLY_DECISION_START,
    EXTRA_FACTS_DIR,
    FILINGS_DIRECTORY,
    FILINGS_FILE,
    NEWS_DECISION_START,
    SEC_IDENTITY_RELATIONS,
    TOP_LIQUID_COUNT,
    UNADJUSTED_DIRECTORY,
    WIDER_UNIVERSE_DIRECTORY,
    UniverseSubset,
    _load_sessions_and_benchmarks,
    _stream_adjusted_bars_into_matrices,
    compute_pit_liquidity_eligibility,
)
from market_predictor.cohorts.training.wider_metadata_loader import (
    _existing_company_facts_paths,
    _read_panel_membership,
    _resolve_all_sp500_ciks,
)
from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.features.fundamentals import (
    COMPANY_FACTS_DIRECTORY,
    COMPANY_FACTS_FILE,
    COMPANY_FACTS_SOURCES,
)
from market_predictor.features.panel import (
    BAR_MANIFEST,
    PANEL_DIRECTORY,
    PRICE_FIELDS,
    SEALED_PERIOD_START,
    ResearchPanel,
    SealedPeriodError,
    check_development_end,
)
from market_predictor.process_memory import release_unused_process_memory
from market_predictor.universe.operating_stocks import (
    DATED_ROSTER_OVERRIDES_BY_VERIFIED_CIK,
    apply_dated_roster_cik_overrides,
    apply_verified_spinoff_bar_adjustments,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR

INDEX_COMPANIES: Final = "index_companies"
LATER_YEARS: Final = "later_years"  # everything after 2024-05-28; read only when that period is opened on purpose


def universe_folders(wider: Path, *, development_end: date, with_index_companies: bool) -> list[Path]:
    """The first collection and its additions. A later folder wins where two hold the same price."""
    added = [INDEX_COMPANIES] if with_index_companies else []
    return [wider, *(wider / name for name in (*added, *([LATER_YEARS] if development_end >= SEALED_PERIOD_START else [])))]


def load_wider_universe_data(
    paths: EvidencePaths,
    *,
    development_end: date,
    subset: UniverseSubset = "all_top1200",
    panel_rel: Path = PANEL_DIRECTORY,
    sp500_backfill_rel: Path = BACKFILL_DIRECTORY,
    wider_rel: Path = WIDER_UNIVERSE_DIRECTORY,
    unseal_final_test_period: bool = False,
    with_index_companies: bool = True,
) -> WiderUniverseData:
    """Load the survivorship-checked wider US panel (``all_top1200`` or ``mid_small_ex_sp500``) in low memory.

    ``with_index_companies`` adds the prices that index companies had outside their membership, and the companies that
    joined the index after ``development_end``. Without them the panel misses future winners such as Enphase before 2021.
    """
    check_development_end(development_end, unseal_final_test_period=unseal_final_test_period)
    panel_dir = paths.directory(panel_rel)
    sp500_bf_dir = paths.directory(sp500_backfill_rel)
    wider_dir = paths.directory(wider_rel)
    end_iso = development_end.isoformat()

    added = universe_folders(wider_dir, development_end=development_end, with_index_companies=with_index_companies)[1:]
    later = development_end >= SEALED_PERIOD_START
    roster_path = (added[-1] if later else wider_dir) / "roster_spans.parquet"
    selected_path = wider_dir / "selected_ciks.json"
    events_8k_path = wider_dir / "wider_8k_events.parquet"
    sectors_path = wider_dir / "cik_sectors.json"

    hashes = {
        "combined_daily_manifest_sha256": file_sha256(panel_dir / BAR_MANIFEST),
        "wider_roster_spans_sha256": file_sha256(roster_path),
        "wider_selected_ciks_sha256": file_sha256(selected_path),
        "wider_8k_events_sha256": file_sha256(events_8k_path),
        "wider_cik_sectors_sha256": file_sha256(sectors_path),
    }

    selected = set(json.loads(selected_path.read_text(encoding="utf-8"))["selected_ciks"])
    cik_sectors = json.loads(sectors_path.read_text(encoding="utf-8"))
    if with_index_companies:
        left_out = json.loads((wider_dir / INDEX_COMPANIES / "cik_sectors.json").read_text(encoding="utf-8"))
        selected, cik_sectors = selected | set(left_out), cik_sectors | left_out
    for folder in added:
        hashes |= {f"{folder.name}_{f.stem}_sha256": file_sha256(f) for f in sorted(folder.iterdir()) if f.is_file()}
    raw_selected_ciks = tuple(sorted(selected))
    raw_roster_df = cast(Any, pq).read_table(roster_path, use_threads=False).to_pandas()
    roster_df, selected_ciks, roster_override_audit = apply_dated_roster_cik_overrides(
        raw_roster_df,
        raw_selected_ciks,
    )
    security_ids = tuple(f"cik:{c}" for c in selected_ciks)
    col_of_cik = {c: idx for idx, c in enumerate(selected_ciks)}

    sessions, spy_open, spy_close, qqq_open, qqq_close, warm_stitch, _ = _load_sessions_and_benchmarks(
        panel_dir, sp500_bf_dir, development_end
    )
    matrices, in_span = _stream_adjusted_bars_into_matrices(
        sessions=sessions,
        ciks=selected_ciks,
        roster_df=roster_df,
        panel_dir=panel_dir,
        sp500_bf_dir=sp500_bf_dir,
        adjusted_files=[
            *sorted((wider_dir / "bars_adjusted").glob("shard_*.parquet")),
            *(folder / "adjusted.parquet" for folder in added),
        ],
        warm_stitch=warm_stitch,
        development_end=development_end,
        fields=PRICE_FIELDS,
    )
    spinoff_adjustment_audit = apply_verified_spinoff_bar_adjustments(
        matrices,
        sessions=sessions,
        selected_ciks=selected_ciks,
    )

    n_sess, n_sec = len(sessions), len(selected_ciks)
    unadj = np.full((n_sess, n_sec), np.nan, dtype=np.float64)

    sub_r = roster_df.loc[roster_df["cik"].isin(col_of_cik)]
    tk_ivs: dict[str, list[tuple[int, int, int]]] = {}
    for rec in sub_r.to_dict(orient="records"):
        c_i = col_of_cik[str(rec["cik"])]
        r0 = int(np.searchsorted(sessions, np.datetime64(rec["valid_from"], "D"), side="left"))
        r1 = int(np.searchsorted(sessions, np.datetime64(rec["valid_to"], "D"), side="right"))
        if r0 < r1:
            tk_ivs.setdefault(str(rec["ticker"]), []).append((r0, r1, c_i))

    def _place_raw_by_ticker(df_r: pd.DataFrame) -> None:
        if df_r.empty:
            return
        df_r = df_r.copy()
        df_r["session"] = pd.to_datetime(df_r["session_date"]).to_numpy().astype("datetime64[D]")
        for tk_k, grp_r in df_r.groupby("ticker", sort=False):
            ivs = tk_ivs.get(str(tk_k))
            if not ivs:
                continue
            b_s = grp_r["session"].to_numpy().astype("datetime64[D]")
            rc = np.searchsorted(sessions, b_s)
            ok = (rc < n_sess) & (sessions[np.minimum(rc, n_sess - 1)] == b_s)
            if not bool(ok.any()):
                continue
            rr_a = rc[ok]
            cl_a = grp_r["close"].to_numpy(dtype=np.float64)[ok]
            for r0, r1, c_i in ivs:
                wm = (rr_a >= r0) & (rr_a < r1)
                if bool(wm.any()):
                    unadj[rr_a[wm], c_i] = cl_a[wm]

    membership = _read_panel_membership(
        panel_dir, development_end, unseal_final_test_period=unseal_final_test_period
    )
    sp500_sec_ids = tuple(sorted(membership["security_id"].astype(str).unique()))
    sp500_cik_map, _ = _resolve_all_sp500_ciks(
        sp500_sec_ids,
        identity_relations_path=paths.read(SEC_IDENTITY_RELATIONS),
        filings_path=paths.read(FILINGS_DIRECTORY / FILINGS_FILE),
        development_end=development_end,
        unseal_final_test_period=unseal_final_test_period,
    )
    raw_dir_can = paths.directory(UNADJUSTED_DIRECTORY)
    raw_units = json.loads((raw_dir_can / "_manifest.json").read_text(encoding="utf-8"))["unit_artifacts"]
    for idx_u, item in enumerate(raw_units):
        if item.get("role") != "stock":
            continue
        c_hit = sp500_cik_map.get(str(item["security_id"]))
        if c_hit is None or c_hit not in col_of_cik:
            continue
        c_col = col_of_cik[c_hit]
        u_tbl = cast(Any, pq).read_table(
            raw_dir_can / Path(str(item["bars_path"]).replace("\\", "/")),
            columns=["session_date", "close"],
            partitioning=None,
            filters=[("session_date", "<=", end_iso)],
            use_threads=False,
        )
        u_df = u_tbl.to_pandas()
        del u_tbl
        if not u_df.empty:
            b_s = pd.to_datetime(u_df["session_date"]).to_numpy().astype("datetime64[D]")
            rc = np.searchsorted(sessions, b_s)
            ok = (rc < n_sess) & (sessions[np.minimum(rc, n_sess - 1)] == b_s)
            if bool(ok.any()):
                unadj[rc[ok], c_col] = u_df["close"].to_numpy(dtype=np.float64)[ok]
        del u_df
        if (idx_u + 1) % 120 == 0:
            release_unused_process_memory()

    for r_sh_path in [
        sp500_bf_dir / "bars" / "early_and_missing_raw_20180529_20240528.parquet",
        *sorted((wider_dir / "bars_raw").glob("raw_shard_*.parquet")),
        *(folder / "raw_close.parquet" for folder in added),
    ]:
        if not r_sh_path.is_file():
            continue
        rt = cast(Any, pq).read_table(
            r_sh_path,
            columns=["ticker", "session_date", "close"],
            partitioning=None,
            filters=[("session_date", "<=", end_iso)],
            use_threads=False,
        )
        rdf = rt.to_pandas()
        del rt
        if len(rdf) and str(rdf["session_date"].max()) > end_iso:
            raise SealedPeriodError(f"raw bars after {end_iso} reached memory from {r_sh_path}")
        _place_raw_by_ticker(rdf)
        del rdf
        release_unused_process_memory()

    sp500_mask = np.zeros((n_sess, n_sec), dtype=bool)
    mem_known = membership.loc[
        (membership["membership_available_at_utc"] <= membership["decision_time_utc"]).fillna(False)
        & membership["session"].isin(sessions)
        & membership["security_id"].isin(sp500_cik_map)
    ]
    mr = np.searchsorted(sessions, mem_known["session"].to_numpy().astype("datetime64[D]"))
    mc_ciks = mem_known["security_id"].map(sp500_cik_map)
    valid_mc = mc_ciks.isin(col_of_cik).to_numpy()
    if bool(valid_mc.any()):
        mc_idx = np.asarray([col_of_cik[str(c)] for c in mc_ciks.loc[valid_mc]], dtype=np.int32)
        sp500_mask[mr[valid_mc], mc_idx] = True
    del membership, mem_known
    release_unused_process_memory()

    elig_top1200 = compute_pit_liquidity_eligibility(
        matrices["close"], matrices["volume"], unadj, in_span, sessions, top_n=TOP_LIQUID_COUNT
    )
    eligible = elig_top1200 & (~sp500_mask) if subset == "mid_small_ex_sp500" else elig_top1200
    del elig_top1200, in_span

    keep_cols = np.flatnonzero(eligible.any(axis=0))
    selected_ciks = tuple(selected_ciks[int(i)] for i in keep_cols)
    security_ids = tuple(f"cik:{c}" for c in selected_ciks)
    n_sec = len(selected_ciks)
    for f_k in PRICE_FIELDS:
        matrices[f_k] = np.ascontiguousarray(matrices[f_k][:, keep_cols])
    unadj = np.ascontiguousarray(unadj[:, keep_cols])
    eligible = np.ascontiguousarray(eligible[:, keep_cols])
    sp500_mask = np.ascontiguousarray(sp500_mask[:, keep_cols])
    release_unused_process_memory()

    for ov_cik, ov in DATED_ROSTER_OVERRIDES_BY_VERIFIED_CIK.items():
        cik_sectors.setdefault(ov_cik, ov.sector)
    sec_per_col = [str(cik_sectors.get(c, UNKNOWN_SECTOR)) for c in selected_ciks]
    sector_names = tuple(sorted(set(sec_per_col)))
    sec_codes_1d = pd.Index(sector_names).get_indexer(sec_per_col).astype(np.int16)
    sector_mat = np.broadcast_to(sec_codes_1d[None, :], (n_sess, n_sec)).copy()

    first_dec_row = int(np.searchsorted(sessions, np.datetime64(EARLY_DECISION_START, "D"), side="left"))
    wider_panel = ResearchPanel(
        sessions=sessions,
        security_ids=security_ids,
        open=matrices["open"],
        high=matrices["high"],
        low=matrices["low"],
        close=matrices["close"],
        volume=matrices["volume"],
        eligible=eligible,
        sector=sector_mat,
        sector_names=sector_names,
        spy_open=spy_open,
        spy_close=spy_close,
        qqq_open=qqq_open,
        qqq_close=qqq_close,
        development_end=development_end,
        load_report={
            "subset": subset,
            "development_end": end_iso,
            "sessions": {"count": n_sess, "first": str(sessions[0]), "last": str(sessions[-1])},
            "first_eligible_decision_session": str(sessions[first_dec_row]),
            "panel_securities_total": n_sec,
            "eligible_cells_total": int(eligible.sum()),
            "mean_eligible_stocks_per_decision_session": float(eligible[first_dec_row:].sum(axis=1).mean()),
            "eligible_cells_pre_20190709": int(
                eligible[: int(np.searchsorted(sessions, np.datetime64(NEWS_DECISION_START, "D")))].sum()
            ),
            "roster_identity_overrides": roster_override_audit,
            "spinoff_price_adjustments": spinoff_adjustment_audit,
        },
        input_sha256=hashes,
    )

    cutoff_utc = (pd.Timestamp(development_end, tz=MARKET_TIMEZONE) + pd.Timedelta(days=1)).tz_convert("UTC")
    sealed_start_utc = pd.Timestamp(SEALED_PERIOD_START, tz=MARKET_TIMEZONE).tz_convert("UTC")
    ev_frames: list[pd.DataFrame] = []
    w_ev = pd.concat([
        cast(Any, pq).read_table(path, use_threads=False).to_pandas()
        for path in (events_8k_path, *(folder / "8k_events.parquet" for folder in added))
    ], ignore_index=True)
    if len(w_ev):
        w_ev["available_at_utc"] = pd.to_datetime(w_ev["available_at_utc"], utc=True)
        w_ev["accepted_at_utc"] = pd.to_datetime(w_ev["accepted_at_utc"], utc=True)
        if not unseal_final_test_period and bool((w_ev["available_at_utc"] >= sealed_start_utc).any()):
            raise SealedPeriodError("wider_8k_events contains sealed timestamp")
        w_ev = w_ev.loc[w_ev["available_at_utc"] < cutoff_utc].copy()
        ev_frames.append(w_ev[["security_id", "accession_number", "item_codes", "accepted_at_utc", "available_at_utc"]])

    for sp_ev_path in (
        paths.read(FILINGS_DIRECTORY / FILINGS_FILE),
        sp500_bf_dir / "pre2019_8k_releases.parquet",
    ):
        if not sp_ev_path.is_file():
            continue
        st_tbl = cast(Any, pq).read_table(
            sp_ev_path,
            columns=["security_id", "sec_cik", "accession_number", "sec_form", "item_codes", "accepted_at_utc", "available_at_utc"],
            filters=[("available_at_utc", "<", cutoff_utc.to_pydatetime())],
            use_threads=False,
        )
        sdf = st_tbl.to_pandas()
        del st_tbl
        sdf = sdf.loc[sdf["sec_form"].eq("8-K")].copy()
        if len(sdf):
            sdf["security_id"] = "cik:" + sdf["sec_cik"].astype(str).str.zfill(10)
            sdf = sdf.loc[sdf["security_id"].isin(security_ids)]
            ev_frames.append(sdf[["security_id", "accession_number", "item_codes", "accepted_at_utc", "available_at_utc"]])

    all_8k = (
        pd.concat(ev_frames, ignore_index=True).drop_duplicates(["security_id", "accession_number"])
        if ev_frames
        else pd.DataFrame(columns=["security_id", "accession_number", "item_codes", "accepted_at_utc", "available_at_utc"])
    )
    has_202 = all_8k["item_codes"].fillna("").astype(str).map(lambda s: "2.02" in {x.strip() for x in s.split(",")})
    releases_202 = all_8k.loc[has_202, ["security_id", "accession_number", "accepted_at_utc", "available_at_utc"]].reset_index(drop=True)

    extra_f: Path | None = None
    try:
        cand_extra = paths.directory(EXTRA_FACTS_DIR)
        if cand_extra.is_dir():
            extra_f = cand_extra
    except Exception:
        fallback_extra = paths.project_root / EXTRA_FACTS_DIR
        if fallback_extra.is_dir():
            extra_f = fallback_extra
    facts_paths = _existing_company_facts_paths(
        set(selected_ciks),
        primary_sources=paths.directory(COMPANY_FACTS_DIRECTORY / COMPANY_FACTS_SOURCES),
        extra_sources=extra_f,
        backfill_sources=sp500_bf_dir / "company_facts",
    )
    for folder in (wider_dir, *added):
        for c_id in selected_ciks:
            pw = folder / "company_facts" / c_id / COMPANY_FACTS_FILE
            if c_id not in facts_paths and pw.is_file():
                facts_paths[c_id] = pw

    active_cik_map = {f"cik:{c}": c for c in selected_ciks if c in facts_paths}
    release_unused_process_memory()

    return WiderUniverseData(
        panel=wider_panel,
        unadjusted_close=unadj,
        releases_202=releases_202,
        all_8k_events=all_8k,
        security_cik_map=active_cik_map,
        company_facts_paths=facts_paths,
        sp500_member_mask=sp500_mask,
        input_sha256=hashes,
        report={
            "panel": wider_panel.load_report,
            "securities_with_company_facts": len(active_cik_map),
            "securities_with_unadjusted_close": int(np.isfinite(unadj).any(axis=0).sum()),
            "total_8k_events": len(all_8k),
            "total_8k_202_earnings_releases": len(releases_202),
        },
    )


__all__ = ["INDEX_COMPANIES", "LATER_YEARS", "WIDER_UNIVERSE_DIRECTORY", "load_wider_universe_data", "universe_folders"]
