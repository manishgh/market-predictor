"""Causal SEC company-facts slimming, 8-K reaction decay, and 1-row ``quality_slow`` helper."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from market_predictor.catalysts.sec_filings.content_features import (
    COST_OF_REVENUE_TAGS,
    EPS_TAGS,
    GROSS_PROFIT_TAGS,
    REVENUE_TAGS,
)
from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.features.fundamentals import (
    IssuerFacts,
    build_quality_and_market_cap,
    keep_filed_by,
)
from market_predictor.features.intraday import resolve_decision_cutoff_utc
from market_predictor.features.live_cohorts.contracts import BoolArray, FloatArray
from market_predictor.features.macro_regime import (
    RATE_BALANCE_SHEET_TAGS,
    compute_rate_transmission_matrix_for_rows,
    extract_issuer_rate_balance_sheet_timeline,
    load_causal_fred_rate_panel,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.universe.operating_stocks import FALLBACK_SHARE_TAGS, PRIMARY_SHARE_TAGS
from market_predictor.universe.operating_stocks.share_count_guard import SPLIT_RATIO_TAG

_SLIM_FACT_TAGS: Final[frozenset[tuple[str, str]]] = frozenset(
    PRIMARY_SHARE_TAGS
    + FALLBACK_SHARE_TAGS
    + (SPLIT_RATIO_TAG,)
    + EPS_TAGS
    + REVENUE_TAGS
    + GROSS_PROFIT_TAGS
    + COST_OF_REVENUE_TAGS
    + RATE_BALANCE_SHEET_TAGS
)


def resolve_session_close_cutoff_utc(session_day: date) -> datetime:
    """Resolve exact XNYS regular-session market-close UTC cutoff for ``session_day``."""
    try:
        return resolve_decision_cutoff_utc(session_day, decision_mode="close")
    except Exception:
        ts = pd.Timestamp(session_day).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=16)
        return cast(datetime, ts.tz_convert("UTC").to_pydatetime())


def slim_facts_for_date(
    payload: Mapping[str, Any] | None,
    *,
    filed_cutoff_iso: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Filter raw SEC ``company_facts.json`` strictly to ``filed <= filed_cutoff_iso``."""
    if payload is None:
        return None, None
    facts = payload.get("facts")
    if not isinstance(facts, Mapping):
        return None, None
    seen_forms: set[tuple[str, str]] = set()
    seen_ifrs: set[str] = set()
    numeric_facts: dict[str, dict[str, Any]] = {}
    for taxonomy, concepts in facts.items():
        if not isinstance(concepts, Mapping):
            continue
        tax_str = str(taxonomy)
        is_ifrs = tax_str.strip().lower() == "ifrs-full"
        for cname, cobj in concepts.items():
            if not isinstance(cobj, Mapping):
                continue
            units = cobj.get("units")
            if not isinstance(units, Mapping):
                continue
            keep_numeric = (tax_str, str(cname)) in _SLIM_FACT_TAGS
            filtered_units: dict[str, list[Mapping[str, Any]]] = {}
            for unit_key, rows in units.items():
                if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                    continue
                kept_rows: list[Mapping[str, Any]] = []
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    filed = row.get("filed")
                    if not isinstance(filed, str) or len(filed) < 10 or filed[:10] > filed_cutoff_iso:
                        continue
                    f_iso = filed[:10]
                    if is_ifrs:
                        seen_ifrs.add(f_iso)
                    raw_form = row.get("form")
                    if isinstance(raw_form, str) and raw_form.strip():
                        seen_forms.add((raw_form.strip().upper(), f_iso))
                    if keep_numeric:
                        kept_rows.append(row)
                if keep_numeric and kept_rows:
                    filtered_units[str(unit_key)] = kept_rows
            if keep_numeric and filtered_units:
                numeric_facts.setdefault(tax_str, {})[str(cname)] = {"units": filtered_units}
    classify_facts: dict[str, Any] = {}
    if seen_forms:
        classify_facts["us-gaap"] = {
            "_CondensedForms": {"units": {"pure": [{"form": frm, "filed": fl} for frm, fl in sorted(seen_forms)]}}
        }
    if seen_ifrs:
        classify_facts["ifrs-full"] = {
            "_CondensedIfrs": {"units": {"pure": [{"filed": fl} for fl in sorted(seen_ifrs)]}}
        }
    return {"facts": classify_facts}, {"facts": numeric_facts}


def compute_8k_features_at_decision(
    ev_list: Sequence[tuple[datetime, str]],
    session_close_utcs: Sequence[datetime],
    close_col: FloatArray,
    spy_close: FloatArray,
    r_dec: int,
    cutoff_utc: datetime,
    *,
    queried: bool,
) -> tuple[float, float, float]:
    """Compute trailing 21-session 8-K count, recency, and Item 2.02 decayed reaction at ``r_dec``."""
    if not queried:
        return math.nan, math.nan, math.nan
    n_sess = len(session_close_utcs)
    ev_rows: list[int] = []
    ev_202: list[bool] = []
    for avail_dt, items_str in ev_list:
        avail_utc = avail_dt.astimezone(UTC)
        if avail_utc > cutoff_utc:
            continue
        lo, hi = 0, n_sess
        while lo < hi:
            mid = (lo + hi) // 2
            if session_close_utcs[mid] < avail_utc:
                lo = mid + 1
            else:
                hi = mid
        if lo <= r_dec:
            ev_rows.append(lo)
            tokens = {tok.strip() for tok in items_str.split(",") if tok.strip()}
            ev_202.append("2.02" in tokens)
    if not ev_rows:
        return 0.0, 0.0, math.nan
    order = np.argsort(np.asarray(ev_rows, dtype=np.int64), kind="mergesort")
    ev_sorted = np.asarray(ev_rows, dtype=np.int64)[order]
    is_202_sorted = np.asarray(ev_202, dtype=bool)[order]
    right = int(np.searchsorted(ev_sorted, r_dec, side="right"))
    left = int(np.searchsorted(ev_sorted, r_dec - 21, side="left"))
    cnt = right - left
    recency = float((22 - (r_dec - int(ev_sorted[right - 1]))) / 22.0) if cnt > 0 else 0.0
    rx_val = math.nan
    ev_202_rows = ev_sorted[is_202_sorted]
    if ev_202_rows.size > 0:
        p202 = int(np.searchsorted(ev_202_rows, r_dec, side="right")) - 1
        if p202 >= 0:
            ri = int(ev_202_rows[p202])
            age = r_dec - ri
            if 0 <= age <= 21 and 1 <= ri <= r_dec:
                c0, c1 = float(close_col[ri - 1]), float(close_col[ri])
                s0, s1 = float(spy_close[ri - 1]), float(spy_close[ri])
                if all(math.isfinite(v) and v > 0.0 for v in (c0, c1, s0, s1)):
                    rx_val = float(((c1 / c0 - 1.0) - (s1 / s0 - 1.0)) * (0.5 ** (age / 5.0)))
    return float(cnt), recency, rx_val


def build_decision_row_quality_and_slim_facts(
    verified_panel: ResearchPanel,
    *,
    r_dec: int,
    decision_date: date,
    sub_unadj: FloatArray,
    active_dec: BoolArray,
    cik_per_col: Sequence[str | None],
    facts_fn: Callable[[str], Mapping[str, Any] | None],
    fred_dir: Path | None = None,
) -> tuple[FloatArray, dict[int, tuple[dict[str, Any] | None, dict[str, Any] | None]], FloatArray]:
    """Compute 1-row causal ``quality_slow``, slimmed ``company_facts``, and rate-transmission row at ``r_dec``."""
    n_sec = len(verified_panel.security_ids)
    filed_iso = decision_date.isoformat()
    sec_issuer_map: dict[str, str] = {}
    issuer_facts_cache: dict[str, IssuerFacts | None] = {}
    slim_by_col: dict[int, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
    for col_i, sid in enumerate(verified_panel.security_ids):
        if not bool(active_dec[0, col_i]):
            continue
        cik = cik_per_col[col_i]
        if cik is None:
            continue
        payload = facts_fn(cik)
        if payload is not None:
            sec_issuer_map[sid] = cik
            if cik not in issuer_facts_cache:
                kept_facts, _ = keep_filed_by(payload, filed_iso)
                issuer_facts_cache[cik] = kept_facts
        slim_by_col[col_i] = slim_facts_for_date(payload, filed_cutoff_iso=filed_iso)

    if sec_issuer_map:
        panel_1r = ResearchPanel(
            sessions=verified_panel.sessions[r_dec : r_dec + 1],
            security_ids=verified_panel.security_ids,
            open=verified_panel.open[r_dec : r_dec + 1, :],
            high=verified_panel.high[r_dec : r_dec + 1, :],
            low=verified_panel.low[r_dec : r_dec + 1, :],
            close=verified_panel.close[r_dec : r_dec + 1, :],
            volume=verified_panel.volume[r_dec : r_dec + 1, :],
            eligible=active_dec,
            sector=verified_panel.sector[r_dec : r_dec + 1, :],
            sector_names=verified_panel.sector_names,
            spy_open=verified_panel.spy_open[r_dec : r_dec + 1],
            spy_close=verified_panel.spy_close[r_dec : r_dec + 1],
            qqq_open=verified_panel.qqq_open[r_dec : r_dec + 1],
            qqq_close=verified_panel.qqq_close[r_dec : r_dec + 1],
            development_end=decision_date,
        )
        q_row = build_quality_and_market_cap(
            panel_1r, sub_unadj[r_dec : r_dec + 1, :], sec_issuer_map, lambda k: issuer_facts_cache.get(k)
        ).quality_slow.astype(np.float64)
    else:
        q_row = np.full((1, n_sec), np.nan, dtype=np.float64)
    issuer_facts_cache.clear()

    session_isos = tuple(str(np.datetime_as_string(s, unit="D")) for s in verified_panel.sessions)
    fred_panel = load_causal_fred_rate_panel(fred_dir, session_isos, max_cutoff_iso=filed_iso)
    timelines = {
        col_i: extract_issuer_rate_balance_sheet_timeline(slim_num, max_filed_iso=filed_iso)
        for col_i, (_cls, slim_num) in slim_by_col.items()
        if slim_num is not None
    }
    rate_row = compute_rate_transmission_matrix_for_rows(
        verified_panel,
        sample_rows=np.asarray([r_dec], dtype=np.int64),
        session_isos=session_isos,
        fred_panel=fred_panel,
        timelines_by_col=timelines,
    )[0]
    return q_row, slim_by_col, rate_row


__all__ = [
    "build_decision_row_quality_and_slim_facts",
    "compute_8k_features_at_decision",
    "resolve_session_close_cutoff_utc",
    "slim_facts_for_date",
]
