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
    PRIMARY_MIDCAP_PORTFOLIO_KEY,
    STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
    CrossSectionalDataset,
    FloatArray,
    _decision_cutoff_for_session,
    _session_date_objects,
    _session_iso_strings,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.modeling.portfolio import (
    CostModel,
    ScheduledPosition,
    SleeveConfig,
    compute_causal_atr14_pct_matrix,
)

ADVERSE_MIDHOLD_SEC_FORMS: frozenset[str] = frozenset(
    f.upper() for f in (*DILUTIVE_OFFERING_FORMS, *ACCOUNTING_DISTRESS_FORMS)
)


def extract_dataset_decision_atr14_pct(
    panel: ResearchPanel,
    dataset: CrossSectionalDataset,
    *,
    window: int = 14,
) -> FloatArray:
    """Return strictly causal ``ATR(window)%`` observed on each row's ``decision_date`` (never ``entry_date``)."""
    atr_mat = compute_causal_atr14_pct_matrix(
        panel.high.astype(np.float64),
        panel.low.astype(np.float64),
        panel.close.astype(np.float64),
        window=window,
    )
    session_isos = _session_iso_strings(panel.sessions)
    sess_to_row = {iso: idx for idx, iso in enumerate(session_isos)}
    sid_to_col = {sid: idx for idx, sid in enumerate(panel.security_ids)}

    out = np.full(dataset.n_rows, np.nan, dtype=np.float64)
    for row_idx, (dec_iso, sid) in enumerate(
        zip(dataset.decision_dates, dataset.security_ids, strict=True)
    ):
        r_i = sess_to_row.get(dec_iso)
        c_i = sid_to_col.get(sid)
        if r_i is not None and c_i is not None:
            out[row_idx] = atr_mat[r_i, c_i]
    return out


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


def build_midcap_guarded_portfolio_specs(
    *,
    model_name: str,
    candidates: list[ScheduledPosition],
    macro_park_entry_dates: frozenset[str],
    cost_alpaca_realistic: CostModel,
    cost_cs_stress: CostModel,
    has_atr_stop: bool,
    has_adverse_filing_exit: bool,
) -> list[tuple[str, str, list[ScheduledPosition], SleeveConfig, frozenset[str], CostModel]]:
    """Build SPY-parked and Cash-parked 100% Mid-Cap Standalone + Core 70/30 reference specs."""
    atr_mult = 3.0 if has_atr_stop else None
    stop_note = ", causal 3.0x ATR(14) stop," if has_atr_stop else ""
    filing_note = " and mid-hold SEC dilutive/4.02 exit" if has_adverse_filing_exit else ""

    spy_active_cfg = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="spy",
        core_spy_weight=0.0,
        max_names=15,
        max_single_name_weight=0.08,
        max_binary_biotech_weight=0.0,
        overlapping_tranches=1,
        hold_rank_buffer=50,
        stop_loss_atr_multiple=atr_mult,
        enable_mid_hold_adverse_filing_exit=has_adverse_filing_exit,
    )
    spy_nostop_cfg = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="spy",
        core_spy_weight=0.0,
        max_names=15,
        max_single_name_weight=0.08,
        max_binary_biotech_weight=0.0,
        overlapping_tranches=1,
        hold_rank_buffer=50,
    )
    cash_active_cfg = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="cash",
        core_spy_weight=0.0,
        max_names=15,
        max_single_name_weight=0.08,
        max_binary_biotech_weight=0.0,
        overlapping_tranches=1,
        hold_rank_buffer=50,
        enable_mid_tranche_regime_exit=True,
        stop_loss_atr_multiple=atr_mult,
        enable_mid_hold_adverse_filing_exit=has_adverse_filing_exit,
    )
    core_ref_cfg = SleeveConfig(
        initial_capital_usd=10_000.0,
        idle_mode="spy",
        core_spy_weight=0.70,
        max_names=15,
        max_single_name_weight=0.05,
        max_binary_biotech_weight=0.0,
        overlapping_tranches=1,
        hold_rank_buffer=50,
    )

    specs: list[tuple[str, str, list[ScheduledPosition], SleeveConfig, frozenset[str], CostModel]] = [
        (
            PRIMARY_MIDCAP_PORTFOLIO_KEY,
            (
                f"100% Mid-Cap Standalone ($2B floor, {model_name}, hold_rank_buffer=50) "
                f"with causal Macro 2-of-3 -> SPY shield, fail-closed FINRA DTC <= 10d guard{stop_note}"
                f"{filing_note} at realistic Alpaca execution costs ($0 commission + 5 bps slippage/side)."
            ),
            candidates,
            spy_active_cfg,
            macro_park_entry_dates,
            cost_alpaca_realistic,
        ),
        (
            STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
            (
                f"100% Mid-Cap Standalone ($2B floor, {model_name}, hold_rank_buffer=50) "
                f"with causal Macro 2-of-3 -> SPY shield, fail-closed FINRA DTC <= 10d guard{stop_note}"
                f"{filing_note} at conservative 25 bps/side stress costs."
            ),
            candidates,
            spy_active_cfg,
            macro_park_entry_dates,
            cost_cs_stress,
        ),
    ]
    if has_atr_stop or has_adverse_filing_exit:
        specs.extend(
            [
                (
                    "standalone_midcap_no_stop_macro_2of3_spy_alpaca_5bps",
                    (
                        f"Reference un-stopped 100% Mid-Cap Standalone ($2B floor, {model_name}, hold_rank_buffer=50) "
                        "with causal Macro 2-of-3 -> SPY shield and FINRA DTC <= 10d guard (5 bps/side)."
                    ),
                    candidates,
                    spy_nostop_cfg,
                    macro_park_entry_dates,
                    cost_alpaca_realistic,
                ),
                (
                    "standalone_midcap_macro_2of3_cash_midtranche_atr_stop_alpaca_5bps",
                    (
                        f"100% Mid-Cap + Pure Cash ($2B floor, {model_name}, hold_rank_buffer=50, zero SPY) "
                        f"with causal Macro 2-of-3 -> Cash + mid-tranche macro exit, FINRA DTC <= 10d guard{stop_note}"
                        f"{filing_note} at realistic Alpaca execution costs (5 bps/side)."
                    ),
                    candidates,
                    cash_active_cfg,
                    macro_park_entry_dates,
                    cost_alpaca_realistic,
                ),
                (
                    "standalone_midcap_macro_2of3_cash_midtranche_atr_stop_stress_25bps",
                    (
                        f"100% Mid-Cap + Pure Cash ($2B floor, {model_name}, hold_rank_buffer=50, zero SPY) "
                        f"with causal Macro 2-of-3 -> Cash + mid-tranche macro exit, FINRA DTC <= 10d guard{stop_note}"
                        f"{filing_note} at conservative 25 bps/side stress costs."
                    ),
                    candidates,
                    cash_active_cfg,
                    macro_park_entry_dates,
                    cost_cs_stress,
                ),
            ]
        )
    specs.append(
        (
            "core_70_spy_30_midcap_buffered_macro_2of3_dtc_veto",
            (
                f"Reference 70% SPY + 30% mid-cap liquid ($2B, {model_name}, hold_rank_buffer=50) "
                "with causal Macro 2-of-3 -> SPY shield and FINRA DTC <= 10d guard (25 bps/side)."
            ),
            candidates,
            core_ref_cfg,
            macro_park_entry_dates,
            cost_cs_stress,
        )
    )
    return specs


__all__ = [
    "ADVERSE_MIDHOLD_SEC_FORMS",
    "build_causal_adverse_filing_exit_keys",
    "build_midcap_guarded_portfolio_specs",
    "extract_dataset_decision_atr14_pct",
]
