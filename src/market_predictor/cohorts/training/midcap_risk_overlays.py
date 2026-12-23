"""Causal decision-day ATR(14)% extraction and mid-hold adverse SEC filing exit keys for mid-cap portfolios."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np

from market_predictor.catalysts.sec_filings.content_features import (
    ACCOUNTING_DISTRESS_FORMS,
    DILUTIVE_OFFERING_FORMS,
    NON_RELIANCE_ITEM_CODE,
    SecFilingRecord,
)
from market_predictor.cohorts.training.contracts import (
    FloatArray,
    _decision_cutoff_for_session,
    _session_date_objects,
    _session_iso_strings,
)

ADVERSE_MIDHOLD_SEC_FORMS: frozenset[str] = frozenset(
    f.upper() for f in (*DILUTIVE_OFFERING_FORMS, *ACCOUNTING_DISTRESS_FORMS)
)


def compute_causal_atr14_pct_matrix(
    high: FloatArray,
    low: FloatArray,
    close: FloatArray,
    *,
    window: int = 14,
) -> FloatArray:
    """Compute strictly causal ``window``-session Average True Range divided by closing price ``[n_sess, n_sec]``."""
    if high.shape != close.shape or low.shape != close.shape or close.ndim != 2:
        raise ValueError("high, low, and close must share the same 2D (n_sessions, n_securities) shape")
    n_sess, n_sec = close.shape
    atr_pct = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    if n_sess < window or n_sec == 0:
        return atr_pct

    tr = np.full((n_sess, n_sec), np.nan, dtype=np.float64)
    valid0 = np.isfinite(high[0]) & np.isfinite(low[0]) & np.isfinite(close[0]) & (close[0] > 0.0) & (high[0] >= low[0])
    tr[0] = np.where(valid0, high[0] - low[0], np.nan)

    if n_sess > 1:
        prev_c = close[:-1]
        cur_h = high[1:]
        cur_l = low[1:]
        valid = (
            np.isfinite(cur_h)
            & np.isfinite(cur_l)
            & np.isfinite(prev_c)
            & (prev_c > 0.0)
            & (cur_h >= cur_l)
        )
        hl = cur_h - cur_l
        hpc = np.abs(cur_h - prev_c)
        lpc = np.abs(cur_l - prev_c)
        tr[1:] = np.where(valid, np.maximum(hl, np.maximum(hpc, lpc)), np.nan)

    tr_sum = np.cumsum(np.where(np.isfinite(tr), tr, 0.0), axis=0)
    tr_cnt = np.cumsum(np.isfinite(tr).astype(np.int32), axis=0)
    for t_idx in range(window - 1, n_sess):
        win_sum = tr_sum[t_idx] - (tr_sum[t_idx - window] if t_idx >= window else 0.0)
        win_cnt = tr_cnt[t_idx] - (tr_cnt[t_idx - window] if t_idx >= window else 0)
        ok = (win_cnt >= window) & np.isfinite(close[t_idx]) & (close[t_idx] > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            atr_pct[t_idx] = np.where(ok, (win_sum / float(window)) / close[t_idx], np.nan)
    return atr_pct


def build_causal_adverse_filing_exit_keys(
    sessions: np.ndarray,
    *,
    sec_filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    sec_8k_events_by_sid: Mapping[str, Sequence[tuple[datetime, str]]],
) -> frozenset[tuple[str, str]]:
    """Map adverse SEC filings (dilutive offerings, NT 10-K/Q, 8-K Item 4.02) to their causal XNYS close session.

    A filing with ``available_at_utc`` becomes actionable at the close of the earliest XNYS session ``s``
    satisfying ``available_at_utc <= session_close_utc(s)`` (executing at the *next* session's open ``s + 1``).
    """
    if sessions.size == 0:
        return frozenset()

    session_isos = _session_iso_strings(sessions)
    session_dates = _session_date_objects(sessions)
    close_cutoffs_utc = [_decision_cutoff_for_session(day).astimezone(UTC) for day in session_dates]
    n_sess = len(close_cutoffs_utc)

    def _know_session_iso(avail_dt: datetime) -> str | None:
        ts_utc = avail_dt.astimezone(UTC) if avail_dt.tzinfo is not None else avail_dt.replace(tzinfo=UTC)
        pos = bisect_left(close_cutoffs_utc, ts_utc)
        if pos >= n_sess:
            return None
        return session_isos[pos]

    keys: set[tuple[str, str]] = set()
    for sid, records in sec_filings_by_sid.items():
        for rec in records:
            if rec.sec_form.strip().upper() in ADVERSE_MIDHOLD_SEC_FORMS:
                know_iso = _know_session_iso(rec.available_at_utc)
                if know_iso is not None:
                    keys.add((sid, know_iso))

    for sid, ev_list in sec_8k_events_by_sid.items():
        for avail_utc, item_codes in ev_list:
            codes = {part.strip() for part in str(item_codes).split(",") if part.strip()}
            if NON_RELIANCE_ITEM_CODE in codes:
                know_iso = _know_session_iso(avail_utc)
                if know_iso is not None:
                    keys.add((sid, know_iso))

    return frozenset(keys)


__all__ = ["ADVERSE_MIDHOLD_SEC_FORMS", "build_causal_adverse_filing_exit_keys", "compute_causal_atr14_pct_matrix"]
