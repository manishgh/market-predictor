"""Verified dated ticker-to-CIK identity overrides for wider US universe rosters.

Corrects provider/ticker-table reuse errors before prices, company facts, or SEC
filings are joined onto a CIK column.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final

import pandas as pd


@dataclass(frozen=True, slots=True)
class DatedRosterCikOverride:
    """One SEC-filing-verified dated ticker-to-CIK identity mapping override."""

    ticker: str
    legacy_ciks: tuple[str, ...]
    verified_cik: str
    entity_name: str
    sic: str
    sector: str
    valid_from: date
    valid_to: date | None
    sec_evidence_urls: tuple[str, ...]
    reason: str


DATED_ROSTER_CIK_OVERRIDES: Final[tuple[DatedRosterCikOverride, ...]] = (
    DatedRosterCikOverride(
        ticker="MPLX",
        legacy_ciks=("0001339048", "0000050104"),
        verified_cik="0001552000",
        entity_name="MPLX LP",
        sic="4610",
        sector="Energy",
        valid_from=date(2012, 10, 26),
        valid_to=None,
        sec_evidence_urls=(
            "https://www.sec.gov/Archives/edgar/data/1339048/000119312517193141/d407175d8k.htm",
            "https://www.sec.gov/Archives/edgar/data/1552000/000155200021000026/mplx-20210331.htm",
        ),
        reason=(
            "NYSE symbol MPLX belongs to Master Limited Partnership MPLX LP (CIK 0001552000, SIC 4610) "
            "since its October 2012 IPO; CIK 0001339048 is Western Refining, Inc. (acquired June 2017) "
            "and CIK 0000050104 is Andeavor LLC."
        ),
    ),
)

DATED_ROSTER_OVERRIDES_BY_VERIFIED_CIK: Final[dict[str, DatedRosterCikOverride]] = {
    ov.verified_cik: ov for ov in DATED_ROSTER_CIK_OVERRIDES
}


def apply_dated_roster_cik_overrides(
    roster_df: pd.DataFrame,
    selected_ciks: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, tuple[str, ...], dict[str, Any]]:
    """Apply dated ticker-to-CIK identity overrides to a roster span frame idempotently."""
    if roster_df.empty:
        cleaned_sel = tuple(sorted({str(c).strip().zfill(10) for c in (selected_ciks or ())}))
        return roster_df.copy(), cleaned_sel, {"remapped_spans": 0, "evicted_legacy_ciks": []}

    df = roster_df.copy()
    df["cik"] = df["cik"].astype(str).str.strip().str.zfill(10)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["valid_from"] = pd.to_datetime(df["valid_from"]).dt.date
    df["valid_to"] = pd.to_datetime(df["valid_to"]).dt.date

    ov_by_ticker = {ov.ticker: ov for ov in DATED_ROSTER_CIK_OVERRIDES}
    out_rows: list[dict[str, Any]] = []
    remapped_spans = 0

    for rec in df.to_dict(orient="records"):
        tk = str(rec["ticker"])
        cik = str(rec["cik"])
        v0: date = rec["valid_from"]
        v1: date = rec["valid_to"]
        ov = ov_by_ticker.get(tk)
        if ov is None or cik not in ov.legacy_ciks:
            out_rows.append(rec)
            continue

        ov_end = ov.valid_to if ov.valid_to is not None else date(2099, 12, 31)
        if v1 < ov.valid_from or v0 > ov_end:
            out_rows.append(rec)
            continue

        remapped_spans += 1
        if v0 < ov.valid_from:
            pre = dict(rec)
            pre["valid_to"] = ov.valid_from - timedelta(days=1)
            out_rows.append(pre)

        mid = dict(rec)
        mid["cik"] = ov.verified_cik
        mid["valid_from"] = max(v0, ov.valid_from)
        mid["valid_to"] = min(v1, ov_end)
        out_rows.append(mid)

        if v1 > ov_end:
            post = dict(rec)
            post["valid_from"] = ov_end + timedelta(days=1)
            out_rows.append(post)

    patched = pd.DataFrame(out_rows, columns=list(df.columns)).drop_duplicates(
        subset=["cik", "ticker", "valid_from", "valid_to"], keep="first"
    ).reset_index(drop=True)

    active_roster_ciks = set(patched["cik"].astype(str).tolist())
    sel_set = {str(c).strip().zfill(10) for c in (selected_ciks or ())}
    evicted_legacy: list[str] = []
    added_verified: list[str] = []
    for ov in DATED_ROSTER_CIK_OVERRIDES:
        had_legacy_selected = any(lc in sel_set for lc in ov.legacy_ciks)
        for lc in ov.legacy_ciks:
            if lc in sel_set and lc not in active_roster_ciks:
                sel_set.remove(lc)
                evicted_legacy.append(lc)
        if (had_legacy_selected or ov.verified_cik in active_roster_ciks) and selected_ciks is not None:
            if ov.verified_cik in active_roster_ciks and ov.verified_cik not in sel_set:
                sel_set.add(ov.verified_cik)
                added_verified.append(ov.verified_cik)

    return patched, tuple(sorted(sel_set)), {
        "remapped_spans": remapped_spans,
        "evicted_legacy_ciks": sorted(evicted_legacy),
        "added_verified_ciks": sorted(added_verified),
    }


def apply_dated_submissions_meta_overrides(
    meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Ensure submissions metadata reflects verified CIK entity identity and strips false ticker aliases."""
    updated: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in meta.items()}
    for ov in DATED_ROSTER_CIK_OVERRIDES:
        for lc in ov.legacy_ciks:
            if lc in updated and str(updated[lc].get("ticker") or "").strip().upper() == ov.ticker:
                updated[lc]["ticker"] = None
        existing = updated.get(ov.verified_cik, {})
        updated[ov.verified_cik] = {
            "cik": ov.verified_cik,
            "name": existing.get("name") or ov.entity_name,
            "sic": existing.get("sic") or ov.sic,
            "ticker": existing.get("ticker") or ov.ticker,
            "first_filing_date": existing.get("first_filing_date"),
            "last_filing_date": existing.get("last_filing_date"),
        }
    return updated


__all__ = [
    "DATED_ROSTER_CIK_OVERRIDES",
    "DATED_ROSTER_OVERRIDES_BY_VERIFIED_CIK",
    "DatedRosterCikOverride",
    "apply_dated_roster_cik_overrides",
    "apply_dated_submissions_meta_overrides",
]
