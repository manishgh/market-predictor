"""Point-in-time panel sector assignment, liquidity matrices, and company-facts extraction."""

from __future__ import annotations

import gc
import math
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from market_predictor.catalysts.sec_filings.content_features import (
    SecFilingRecord,
    compute_causal_fundamental_surprise,
)
from market_predictor.cohorts.training.compressed_issuer_facts import (
    compress_facts,
    compress_slim_facts,
    decompress_facts,
    decompress_slim_facts,
)
from market_predictor.cohorts.training.contracts import BoolArray, FloatArray, IntArray, _session_iso_strings
from market_predictor.cohorts.training.matrix_features import (
    _compute_trailing_median_dv_20d_matrix,
    _compute_trailing_realized_vol_20d_matrix,
)
from market_predictor.cohorts.training.source_loaders import _slim_company_facts_for_date_queries
from market_predictor.features.fundamentals import (
    IssuerFacts,
    build_quality_and_market_cap,
    keep_filed_by,
    project_needed_rows,
)
from market_predictor.features.macro_regime import (
    IssuerBalanceSheetTimeline,
    compute_rate_transmission_matrix_for_rows,
    extract_issuer_rate_balance_sheet_timeline,
    load_causal_fred_rate_panel,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import (
    ADV_WINDOW_SESSIONS,
    classify_us_operating_common_stock,
    latest_causal_common_shares,
)
from market_predictor.universe.sectors import (
    UNKNOWN_SECTOR,
    classify_issuer_sector,
    normalize_cik,
)


def _prepare_verified_panel_and_liquidity(
    panel: ResearchPanel,
    *,
    session_dates: tuple[date, ...],
    unadjusted_close: FloatArray,
    unadjusted_volume: FloatArray | None,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    precomputed_panel_cache: dict[str, Any] | None,
) -> tuple[
    list[str | None],
    list[str | int | None],
    list[str | None],
    list[list[str]],
    ResearchPanel,
    FloatArray,
    str,
    FloatArray,
]:
    n_sess, n_sec = len(panel.sessions), len(panel.security_ids)
    if precomputed_panel_cache is not None and "verified_panel" in precomputed_panel_cache:
        return (
            precomputed_panel_cache["cik_per_col"],
            precomputed_panel_cache["sic_per_col"],
            precomputed_panel_cache["name_per_col"],
            precomputed_panel_cache["sector_mat_names"],
            precomputed_panel_cache["verified_panel"],
            precomputed_panel_cache["median_dv_20d"],
            precomputed_panel_cache["adv_basis"],
            precomputed_panel_cache["realized_vol_20d_mat"],
        )

    cik_per_col = [normalize_cik(sid) for sid in panel.security_ids]
    sic_per_col: list[str | int | None] = []
    name_per_col: list[str | None] = []
    for col_i, cik in enumerate(cik_per_col):
        meta = (
            submissions_meta.get(cik, {})
            if cik is not None
            else submissions_meta.get(panel.security_ids[col_i], {})
        )
        sic_per_col.append(meta.get("sic"))
        raw_name = meta.get("name")
        name_per_col.append(str(raw_name) if isinstance(raw_name, str) and raw_name.strip() else None)

    all_sectors_seen: set[str] = set()
    sector_mat_names = [[UNKNOWN_SECTOR] * n_sec for _ in range(n_sess)]
    for col_i in range(n_sec):
        cik = cik_per_col[col_i]
        sic = sic_per_col[col_i]
        first_s = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[0])
        last_s = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[-1])
        if first_s == last_s:
            all_sectors_seen.add(first_s)
            for r in range(n_sess):
                sector_mat_names[r][col_i] = first_s
        else:
            for r in range(n_sess):
                sec_name = classify_issuer_sector(sic, cik=cik, as_of_date=session_dates[r])
                sector_mat_names[r][col_i] = sec_name
                all_sectors_seen.add(sec_name)

    sorted_sector_names = tuple(sorted(all_sectors_seen))
    sector_to_code = {s: idx for idx, s in enumerate(sorted_sector_names)}
    unknown_code = sector_to_code.get(UNKNOWN_SECTOR, -1)
    sector_code_mat = np.full((n_sess, n_sec), -1, dtype=np.int16)
    for r in range(n_sess):
        for col_i in range(n_sec):
            code = sector_to_code[sector_mat_names[r][col_i]]
            sector_code_mat[r, col_i] = -1 if code == unknown_code else code

    verified_panel = ResearchPanel(
        sessions=panel.sessions,
        security_ids=panel.security_ids,
        open=panel.open,
        high=panel.high,
        low=panel.low,
        close=panel.close,
        volume=panel.volume,
        eligible=panel.eligible,
        sector=sector_code_mat,
        sector_names=sorted_sector_names,
        spy_open=panel.spy_open,
        spy_close=panel.spy_close,
        qqq_open=panel.qqq_open,
        qqq_close=panel.qqq_close,
        development_end=panel.development_end,
        load_report=panel.load_report,
        input_sha256=panel.input_sha256,
    )

    adv_close = unadjusted_close.astype(np.float64) if unadjusted_volume is not None else panel.close.astype(np.float64)
    adv_vol = unadjusted_volume.astype(np.float64) if unadjusted_volume is not None else panel.volume.astype(np.float64)
    adv_basis = (
        "unadjusted_close_times_unadjusted_volume"
        if unadjusted_volume is not None
        else "adjusted_close_times_adjusted_volume_split_invariant"
    )
    median_dv_20d = _compute_trailing_median_dv_20d_matrix(adv_close, adv_vol, window=ADV_WINDOW_SESSIONS)
    realized_vol_20d_mat = _compute_trailing_realized_vol_20d_matrix(panel.close.astype(np.float64), window=20)

    if precomputed_panel_cache is not None:
        precomputed_panel_cache["cik_per_col"] = cik_per_col
        precomputed_panel_cache["sic_per_col"] = sic_per_col
        precomputed_panel_cache["name_per_col"] = name_per_col
        precomputed_panel_cache["sector_mat_names"] = sector_mat_names
        precomputed_panel_cache["verified_panel"] = verified_panel
        precomputed_panel_cache["median_dv_20d"] = median_dv_20d
        precomputed_panel_cache["adv_basis"] = adv_basis
        precomputed_panel_cache["realized_vol_20d_mat"] = realized_vol_20d_mat

    return (
        cik_per_col,
        sic_per_col,
        name_per_col,
        sector_mat_names,
        verified_panel,
        median_dv_20d,
        adv_basis,
        realized_vol_20d_mat,
    )


def _change_days(
    slim_classify: Mapping[str, Any] | None,
    slim_numeric: Mapping[str, Any] | None,
    dated_forms: Sequence[tuple[str, date]],
) -> list[date]:
    """Sorted days on which any filed fact, reported period or form can start to count."""
    days = {day for _, day in dated_forms}
    for document in (slim_classify, slim_numeric):
        for concepts in ((document or {}).get("facts") or {}).values():
            for concept in concepts.values():
                for rows in (concept.get("units") or {}).values():
                    for row in rows:
                        for key in ("filed", "end"):
                            text = row.get(key)
                            if isinstance(text, str) and len(text) >= 10:
                                days.add(date.fromisoformat(text[:10]))
    return sorted(days)


def _issuer_values(
    as_of: date,
    slim_classify: Mapping[str, Any] | None,
    slim_numeric: Mapping[str, Any] | None,
    dated_forms: Sequence[tuple[str, date]],
    name: str | None,
    sic: str | int | None,
) -> tuple[bool, str | None, float, float, float, float]:
    is_common, reason = classify_us_operating_common_stock(
        entity_name=name, sic=sic, dated_sec_forms=dated_forms, company_facts_payload=slim_classify, as_of_date=as_of,
    )
    if slim_numeric is None:
        return is_common, reason, math.nan, math.nan, math.nan, math.nan
    surprise = compute_causal_fundamental_surprise(slim_numeric, as_of_date=as_of)
    values = (
        latest_causal_common_shares(slim_numeric, as_of_date=as_of),
        surprise["sue_eps_surprise"], surprise["revenue_acceleration_yoy"], surprise["gross_margin_delta_yoy"],
    )
    shares, sue, acceleration, margin = (math.nan if value is None else float(value) for value in values)
    return is_common, reason, shares, sue, acceleration, margin


def _extract_issuer_company_facts_features(
    panel: ResearchPanel,
    verified_panel: ResearchPanel,
    *,
    sample_rows: IntArray,
    session_dates: tuple[date, ...],
    unadjusted_close: FloatArray,
    cik_per_col: list[str | None],
    sic_per_col: list[str | int | None],
    name_per_col: list[str | None],
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    precomputed_panel_cache: dict[str, Any] | None,
    fred_dir: Path | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, BoolArray, list[list[str | None]], FloatArray, FloatArray | None]:
    n_sess, n_sec = len(panel.sessions), len(panel.security_ids)
    n_samp = int(sample_rows.size)
    causal_shares_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    sue_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    rev_acc_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    gm_delta_samp = np.full((n_samp, n_sec), np.nan, dtype=np.float64)
    is_us_common_samp = np.zeros((n_samp, n_sec), dtype=bool)
    class_reason_samp: list[list[str | None]] = [[None] * n_sec for _ in range(n_samp)]

    last_filed_iso = panel.development_end.isoformat()
    # Only compressed projections outlive an issuer's iteration (see ``compressed_issuer_facts``).
    compressed_slim_by_cik: dict[str, bytes] = (
        precomputed_panel_cache.setdefault("compressed_slim_facts_by_cik", {})
        if precomputed_panel_cache is not None
        else {}
    )
    rate_timelines_by_col: dict[int, IssuerBalanceSheetTimeline] = (
        precomputed_panel_cache.setdefault("rate_timelines_by_col", {})
        if precomputed_panel_cache is not None
        else {}
    )
    need_quality_slow = precomputed_panel_cache is None or "quality_slow_mat" not in precomputed_panel_cache
    compressed_quality_rows_by_cik: dict[str, bytes] = {}

    def _load_issuer_facts_for_quality(cik_key: str) -> IssuerFacts | None:
        blob = compressed_quality_rows_by_cik.get(cik_key)
        if blob is None:
            return None
        kept_facts, _ = keep_filed_by(decompress_facts(blob), last_filed_iso)
        return kept_facts

    sec_issuer_map: dict[str, str] = {}
    processed_ciks = 0
    for col_i, sid in enumerate(panel.security_ids):
        cik = cik_per_col[col_i]
        active_samp_indices = [
            s_i for s_i, r_idx in enumerate(sample_rows) if bool(panel.eligible[int(r_idx), col_i])
        ]
        slim_classify: dict[str, Any] | None = None
        slim_numeric: dict[str, Any] | None = None
        if cik is not None and active_samp_indices:
            if not need_quality_slow and cik in compressed_slim_by_cik:
                slim_classify, slim_numeric = decompress_slim_facts(compressed_slim_by_cik[cik])
            else:
                payload = company_facts_loader(cik)
                if payload is not None:
                    if need_quality_slow:
                        sec_issuer_map[sid] = cik
                        compressed_quality_rows_by_cik[cik] = compress_facts(project_needed_rows(payload))
                    if col_i not in rate_timelines_by_col:
                        rate_timelines_by_col[col_i] = extract_issuer_rate_balance_sheet_timeline(
                            payload, max_filed_iso=last_filed_iso
                        )
                slim_classify, slim_numeric = _slim_company_facts_for_date_queries(payload)
                del payload
                if precomputed_panel_cache is not None:
                    compressed_slim_by_cik[cik] = compress_slim_facts(slim_classify, slim_numeric)

        filings_list = sec_filings_by_sid.get(sid, ())
        dated_forms_for_sid: list[tuple[str, date]] = [
            (rec.sec_form, rec.available_at_utc.date()) for rec in filings_list
        ]

        # Every value below changes only on a day when something was filed, so one answer serves each quiet stretch.
        change_days = _change_days(slim_classify, slim_numeric, dated_forms_for_sid)
        known: dict[int, tuple[bool, str | None, float, float, float, float]] = {}
        for s_i in active_samp_indices:
            as_of = session_dates[int(sample_rows[s_i])]
            stretch = bisect_right(change_days, as_of)
            if stretch not in known:
                known[stretch] = _issuer_values(
                    as_of, slim_classify, slim_numeric, dated_forms_for_sid, name_per_col[col_i], sic_per_col[col_i]
                )
            (
                is_us_common_samp[s_i, col_i], class_reason_samp[s_i][col_i], causal_shares_samp[s_i, col_i],
                sue_samp[s_i, col_i], rev_acc_samp[s_i, col_i], gm_delta_samp[s_i, col_i],
            ) = known[stretch]

        processed_ciks += 1
        if processed_ciks % 200 == 0:
            gc.collect()

    if not need_quality_slow and precomputed_panel_cache is not None:
        quality_slow_mat: FloatArray = precomputed_panel_cache["quality_slow_mat"]
    else:
        if sec_issuer_map:
            q_res = build_quality_and_market_cap(
                verified_panel,
                unadjusted_close.astype(np.float64),
                sec_issuer_map,
                _load_issuer_facts_for_quality,
            )
            quality_slow_mat = q_res.quality_slow.astype(np.float64)
            if precomputed_panel_cache is not None:
                precomputed_panel_cache["quality_members_samp"] = {
                    name: values[sample_rows].astype(np.float32) for name, values in q_res.members.items()
                }
            del q_res
        else:
            quality_slow_mat = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
        if precomputed_panel_cache is not None:
            precomputed_panel_cache["quality_slow_mat"] = quality_slow_mat
    compressed_quality_rows_by_cik.clear()
    gc.collect()

    rate_samp: FloatArray | None = None
    if fred_dir is not None:
        session_isos = _session_iso_strings(verified_panel.sessions)
        fred_panel = (
            precomputed_panel_cache.get("fred_rate_panel")
            if precomputed_panel_cache is not None and "fred_rate_panel" in precomputed_panel_cache
            else load_causal_fred_rate_panel(fred_dir, session_isos, max_cutoff_iso=last_filed_iso)
        )
        if precomputed_panel_cache is not None:
            precomputed_panel_cache["fred_rate_panel"] = fred_panel
        if fred_panel is not None:
            rate_samp = compute_rate_transmission_matrix_for_rows(
                verified_panel,
                sample_rows=sample_rows,
                session_isos=session_isos,
                fred_panel=fred_panel,
                timelines_by_col=rate_timelines_by_col,
            )

    return (
        causal_shares_samp,
        sue_samp,
        rev_acc_samp,
        gm_delta_samp,
        is_us_common_samp,
        class_reason_samp,
        quality_slow_mat,
        rate_samp,
    )


__all__ = ["_extract_issuer_company_facts_features", "_prepare_verified_panel_and_liquidity"]
