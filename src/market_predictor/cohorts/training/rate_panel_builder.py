"""Causal 2017+ multi-cycle weekly rate-transmission panel builder for fold-purged Stage-2 fitting."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np

from market_predictor.cohorts.training.contracts import (
    PRIMARY_HORIZON_SESSIONS,
    AuxiliaryRatePanel,
    BoolArray,
    FloatArray,
    _session_iso_strings,
)
from market_predictor.features.macro_regime import (
    IssuerBalanceSheetTimeline,
    compute_rate_transmission_matrix_for_rows,
    extract_issuer_rate_balance_sheet_timeline,
    load_causal_fred_rate_panel,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.modeling.estimators import compute_factor_neutral_rank_target
from market_predictor.universe.operating_stocks import DEFAULT_MIN_ADV_USD, DEFAULT_MIN_PRICE_USD
from market_predictor.universe.sectors import normalize_cik

_AUX_RATE_START: Final[date] = date(2017, 1, 4)
_AUX_STEP_SESSIONS: Final[int] = 5


def build_auxiliary_rate_transmission_panel(
    panel: ResearchPanel,
    *,
    unadjusted_close: FloatArray,
    sp500_member_mask: BoolArray,
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    fred_dir: Path | None,
    precomputed_panel_cache: dict[str, Any],
    horizon_sessions: int = PRIMARY_HORIZON_SESSIONS,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_price_usd: float = DEFAULT_MIN_PRICE_USD,
    min_stocks_per_date: int = 25,
) -> AuxiliaryRatePanel | None:
    """Build weekly (every 5 sessions) 2017+ mid-cap rate-transmission rows reusing cached panel matrices."""
    if fred_dir is None or not fred_dir.is_dir():
        return None
    verified_panel: ResearchPanel | None = precomputed_panel_cache.get("verified_panel")
    sector_mat_names: list[list[str]] | None = precomputed_panel_cache.get("sector_mat_names")
    median_dv_20d: FloatArray | None = precomputed_panel_cache.get("median_dv_20d")
    beta_252d_mat: FloatArray | None = precomputed_panel_cache.get("beta_252d_mat")
    idio_vol_60d_mat: FloatArray | None = precomputed_panel_cache.get("idio_vol_60d_mat")
    if (
        verified_panel is None
        or sector_mat_names is None
        or median_dv_20d is None
        or beta_252d_mat is None
        or idio_vol_60d_mat is None
    ):
        return None

    session_isos = _session_iso_strings(verified_panel.sessions)
    n_sess = len(session_isos)
    last_filed_iso = verified_panel.development_end.isoformat()
    fred_panel = precomputed_panel_cache.get("fred_rate_panel")
    if fred_panel is None:
        fred_panel = load_causal_fred_rate_panel(fred_dir, session_isos, max_cutoff_iso=last_filed_iso)
    if fred_panel is None:
        return None

    start_idx = max(252, int(np.searchsorted(verified_panel.sessions, np.datetime64(_AUX_RATE_START, "D"), side="left")))
    max_dec_idx = n_sess - 1 - horizon_sessions - 1
    if start_idx > max_dec_idx:
        return None
    sample_rows = np.arange(start_idx, max_dec_idx + 1, _AUX_STEP_SESSIONS, dtype=np.int64)

    timelines_by_col: dict[int, IssuerBalanceSheetTimeline] = precomputed_panel_cache.setdefault(
        "rate_timelines_by_col", {}
    )
    for col_i, sid in enumerate(verified_panel.security_ids):
        if col_i in timelines_by_col:
            continue
        if not bool(np.any(verified_panel.eligible[sample_rows, col_i])):
            continue
        cik = normalize_cik(sid)
        if cik is None:
            continue
        payload = company_facts_loader(cik)
        if payload is not None:
            timelines_by_col[col_i] = extract_issuer_rate_balance_sheet_timeline(payload, max_filed_iso=last_filed_iso)

    rate_samp = compute_rate_transmission_matrix_for_rows(
        verified_panel,
        sample_rows=sample_rows,
        session_isos=session_isos,
        fred_panel=fred_panel,
        timelines_by_col=timelines_by_col,
    )

    open_f64 = verified_panel.open.astype(np.float64)
    dec_out: list[str] = []
    ent_out: list[str] = []
    ex_out: list[str] = []
    sid_out: list[str] = []
    sec_out: list[str] = []
    fwd_out: list[float] = []
    b252_out: list[float] = []
    iv60_out: list[float] = []
    rate_rows: list[FloatArray] = []

    for s_i, r_raw in enumerate(sample_rows):
        r = int(r_raw)
        ent_r = r + 1
        ex_r = ent_r + horizon_sessions
        d_iso, e_iso, x_iso = session_isos[r], session_isos[ent_r], session_isos[ex_r]
        elig = (
            verified_panel.eligible[r, :]
            & (~sp500_member_mask[r, :])
            & np.isfinite(median_dv_20d[r, :])
            & (median_dv_20d[r, :] >= min_adv_usd * 0.8)
            & np.isfinite(unadjusted_close[r, :])
            & (unadjusted_close[r, :] >= min_price_usd)
        )
        cols = np.flatnonzero(elig)
        if cols.size < min_stocks_per_date:
            continue
        kept_cols: list[int] = []
        for col_i in cols.tolist():
            o0, o1 = float(open_f64[ent_r, col_i]), float(open_f64[ex_r, col_i])
            if math.isfinite(o0) and o0 > 0.0 and math.isfinite(o1) and o1 > 0.0:
                kept_cols.append(col_i)
                fwd_out.append(o1 / o0 - 1.0)
        if len(kept_cols) < min_stocks_per_date:
            del fwd_out[len(fwd_out) - len(kept_cols) :]
            continue
        k_n = len(kept_cols)
        dec_out.extend([d_iso] * k_n)
        ent_out.extend([e_iso] * k_n)
        ex_out.extend([x_iso] * k_n)
        for col_i in kept_cols:
            sid_out.append(verified_panel.security_ids[col_i])
            sec_out.append(sector_mat_names[r][col_i])
            b252_out.append(float(beta_252d_mat[r, col_i]))
            iv60_out.append(float(idio_vol_60d_mat[r, col_i]))
        rate_rows.append(rate_samp[s_i, kept_cols, :])

    if not dec_out:
        return None

    y_bn = compute_factor_neutral_rank_target(
        np.asarray(fwd_out, dtype=np.float64),
        dec_out,
        ["midcap_liquid"] * len(dec_out),
        sec_out,
        np.asarray(b252_out, dtype=np.float64),
        np.asarray(iv60_out, dtype=np.float64),
    )
    dec_arr = np.asarray(dec_out, dtype="U10")
    uniq_d, cnts = np.unique(dec_arr, return_counts=True)
    cnt_map = dict(zip(uniq_d.tolist(), cnts.tolist(), strict=True))
    weights = np.asarray([1.0 / float(cnt_map[d]) for d in dec_out], dtype=np.float64)

    return AuxiliaryRatePanel(
        decision_dates=dec_arr,
        entry_dates=np.asarray(ent_out, dtype="U10"),
        exit_dates=np.asarray(ex_out, dtype="U10"),
        security_ids=np.asarray(sid_out, dtype="U32"),
        rate_features=np.vstack(rate_rows),
        y_bn_rank=y_bn,
        sample_weights=weights,
    )


__all__ = ["build_auxiliary_rate_transmission_panel"]
