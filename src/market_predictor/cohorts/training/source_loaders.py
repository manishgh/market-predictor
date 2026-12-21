"""Point-in-time loaders for SEC metadata, tickers, filings, settlements, and CBOE VIX regime dates."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalysts.sec_filings.content_features import (
    COST_OF_REVENUE_TAGS,
    EPS_TAGS,
    GROSS_PROFIT_TAGS,
    REVENUE_TAGS,
    SecFilingRecord,
)
from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.evidence.hashing import file_sha256
from market_predictor.features.panel import SealedPeriodError
from market_predictor.modeling.portfolio.settlement_ledger import (
    DocumentarySettlement,
    build_alpaca_cash_merger_settlements,
    load_verified_settlement_ledger,
)
from market_predictor.universe.operating_stocks import (
    FALLBACK_SHARE_TAGS,
    PRIMARY_SHARE_TAGS,
    apply_dated_roster_cik_overrides,
    apply_dated_submissions_meta_overrides,
)
from market_predictor.universe.operating_stocks.share_count_guard import SPLIT_RATIO_TAG
from market_predictor.universe.sectors import normalize_cik

_SLIM_FACT_TAGS: Final[frozenset[tuple[str, str]]] = frozenset(
    PRIMARY_SHARE_TAGS
    + FALLBACK_SHARE_TAGS
    + (SPLIT_RATIO_TAG,)
    + EPS_TAGS
    + REVENUE_TAGS
    + GROSS_PROFIT_TAGS
    + COST_OF_REVENUE_TAGS
)


def _slim_company_facts_for_date_queries(
    payload: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compress raw SEC ``company_facts.json`` once per CIK into classify + numeric subsets."""
    if payload is None:
        return None, None
    facts = payload.get("facts")
    if not isinstance(facts, Mapping):
        return None, None

    seen_forms: set[tuple[str, str]] = set()
    seen_ifrs_dates: set[str] = set()
    numeric_facts: dict[str, dict[str, Any]] = {}

    for taxonomy, concepts in facts.items():
        if not isinstance(concepts, Mapping):
            continue
        tax_str = str(taxonomy)
        is_ifrs = tax_str.strip().lower() == "ifrs-full"
        for concept_name, concept_obj in concepts.items():
            if not isinstance(concept_obj, Mapping):
                continue
            cname_str = str(concept_name)
            if (tax_str, cname_str) in _SLIM_FACT_TAGS:
                numeric_facts.setdefault(tax_str, {})[cname_str] = concept_obj
            units = concept_obj.get("units")
            if not isinstance(units, Mapping):
                continue
            for rows in units.values():
                if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                    continue
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    filed = row.get("filed")
                    if not isinstance(filed, str) or len(filed) < 10:
                        continue
                    filed_str = filed[:10]
                    if is_ifrs:
                        seen_ifrs_dates.add(filed_str)
                    raw_form = row.get("form")
                    if isinstance(raw_form, str) and raw_form.strip():
                        seen_forms.add((raw_form.strip().upper(), filed_str))

    classify_facts: dict[str, Any] = {}
    if seen_forms:
        classify_facts["us-gaap"] = {
            "_CondensedForms": {
                "units": {"pure": [{"form": frm, "filed": fl} for frm, fl in sorted(seen_forms)]}
            }
        }
    if seen_ifrs_dates:
        classify_facts["ifrs-full"] = {
            "_CondensedIfrs": {
                "units": {"pure": [{"filed": fl} for fl in sorted(seen_ifrs_dates)]}
            }
        }
    return {"facts": classify_facts}, {"facts": numeric_facts}


def _load_submissions_meta_map(path: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return meta
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            cik = normalize_cik(obj.get("cik"))
            if cik is not None:
                meta[cik] = {
                    "cik": cik,
                    "name": obj.get("name"),
                    "sic": obj.get("sic"),
                    "ticker": obj.get("ticker"),
                    "first_filing_date": obj.get("first_filing_date"),
                    "last_filing_date": obj.get("last_filing_date"),
                }
    return apply_dated_submissions_meta_overrides(meta)


def _build_pit_ticker_lookup(
    roster_path: Path,
    submissions_meta: Mapping[str, Mapping[str, Any]],
) -> Callable[[str, date], str]:
    spans_by_cik: dict[str, list[tuple[date, date, str]]] = {}
    if roster_path.is_file():
        rdf = cast(Any, pq).read_table(roster_path, use_threads=False).to_pandas()
        if not rdf.empty:
            rdf, _, _ = apply_dated_roster_cik_overrides(rdf)
            for raw_row in rdf.itertuples(index=False):
                row: Any = raw_row
                cik = normalize_cik(row.cik)
                tk = str(row.ticker).strip().upper()
                if cik is not None and tk:
                    spans_by_cik.setdefault(cik, []).append((row.valid_from, row.valid_to, tk))

    def _lookup(sid: str, as_of: date) -> str:
        cik = normalize_cik(sid)
        if cik is not None:
            for v0, v1, tk in spans_by_cik.get(cik, ()):
                if v0 <= as_of <= v1:
                    return tk
            meta_tk = submissions_meta.get(cik, {}).get("ticker")
            if isinstance(meta_tk, str) and meta_tk.strip():
                return meta_tk.strip().upper()
        return sid

    return _lookup


def _load_sec_filings_and_8k_maps(
    all_8k_events: pd.DataFrame,
    non8k_path: Path,
    *,
    development_end: date,
) -> tuple[dict[str, list[SecFilingRecord]], dict[str, list[tuple[datetime, str]]]]:
    cutoff_utc = (pd.Timestamp(development_end, tz=MARKET_TIMEZONE) + pd.Timedelta(days=1)).tz_convert("UTC")
    sealed_start_utc = pd.Timestamp(date(2024, 5, 29), tz=MARKET_TIMEZONE).tz_convert("UTC")

    filings_by_sid: dict[str, list[SecFilingRecord]] = {}
    ev_8k_by_sid: dict[str, list[tuple[datetime, str]]] = {}

    if not all_8k_events.empty:
        ev_df = all_8k_events.copy()
        ev_df["available_at_utc"] = pd.to_datetime(ev_df["available_at_utc"], utc=True)
        ev_df["accepted_at_utc"] = pd.to_datetime(ev_df["accepted_at_utc"], utc=True)
        ev_df = ev_df.loc[ev_df["available_at_utc"] < cutoff_utc]
        for raw_row in ev_df.itertuples(index=False):
            row: Any = raw_row
            sid = str(row.security_id)
            avail = cast(datetime, pd.Timestamp(row.available_at_utc).tz_convert("UTC").to_pydatetime())
            acc = cast(datetime, pd.Timestamp(row.accepted_at_utc).tz_convert("UTC").to_pydatetime())
            items = str(getattr(row, "item_codes", "") or "")
            accn = str(getattr(row, "accession_number", "") or "") or None
            ev_8k_by_sid.setdefault(sid, []).append((avail, items))
            filings_by_sid.setdefault(sid, []).append(
                SecFilingRecord(
                    sec_form="8-K",
                    available_at_utc=avail,
                    item_codes=items,
                    accepted_at_utc=acc if acc <= avail else None,
                    accession_number=accn,
                )
            )

    if non8k_path.is_file():
        n_tbl = cast(Any, pq).read_table(non8k_path, use_threads=False)
        ndf = n_tbl.to_pandas()
        del n_tbl
        if not ndf.empty:
            ndf["available_at_utc"] = pd.to_datetime(ndf["available_at_utc"], utc=True)
            if bool((ndf["available_at_utc"] >= sealed_start_utc).any()):
                raise SealedPeriodError(f"{non8k_path} contains timestamps >= 2024-05-29")
            ndf = ndf.loc[ndf["available_at_utc"] < cutoff_utc]
            for raw_n_row in ndf.itertuples(index=False):
                n_row: Any = raw_n_row
                sid = str(n_row.security_id)
                avail = cast(datetime, pd.Timestamp(n_row.available_at_utc).tz_convert("UTC").to_pydatetime())
                form = str(getattr(n_row, "sec_form", "") or "").strip()
                accn = str(getattr(n_row, "accession_number", "") or "") or None
                if form:
                    filings_by_sid.setdefault(sid, []).append(
                        SecFilingRecord(
                            sec_form=form,
                            available_at_utc=avail,
                            accession_number=accn,
                        )
                    )
        del ndf

    return filings_by_sid, ev_8k_by_sid


def _load_documentary_settlements(
    *,
    settlement_ledger_path: Path | None,
    corporate_actions_json_path: Path | None,
    ticker_to_sid: dict[str, str],
) -> tuple[DocumentarySettlement, ...]:
    records: list[DocumentarySettlement] = []
    if settlement_ledger_path is not None and settlement_ledger_path.is_file():
        records.extend(load_verified_settlement_ledger(settlement_ledger_path))
    if corporate_actions_json_path is not None and corporate_actions_json_path.is_file():
        raw = json.loads(corporate_actions_json_path.read_text(encoding="utf-8"))
        blocks = raw if isinstance(raw, list) else [raw]
        records.extend(
            build_alpaca_cash_merger_settlements(
                blocks,
                ticker_to_security_id=ticker_to_sid,
                source_reference=corporate_actions_json_path.as_posix(),
                source_sha256=file_sha256(corporate_actions_json_path),
            )
        )
    deduped: dict[tuple[str, str], DocumentarySettlement] = {}
    for rec in records:
        deduped.setdefault((rec.security_id, rec.effective_date), rec)
    return tuple(deduped.values())


def _load_vix_backwardation_dates(
    path: Path,
    *,
    development_end: date,
) -> tuple[frozenset[str], dict[str, Any]]:
    """Load strictly causal ``VIX > VIX3M`` backwardation dates (``<= development_end``) from CBOE parquet."""
    if not path.is_file():
        return frozenset(), {
            "available": False,
            "path": path.as_posix(),
            "sha256": None,
            "total_rows_le_development_end": 0,
            "backwardation_dates_count": 0,
            "first_date": None,
            "last_date": None,
        }

    dev_end_iso = development_end.isoformat()
    df = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    if df.empty or "session_date" not in df.columns or "vix" not in df.columns or "vix3m" not in df.columns:
        return frozenset(), {
            "available": False,
            "path": path.as_posix(),
            "sha256": file_sha256(path),
            "total_rows_le_development_end": 0,
            "backwardation_dates_count": 0,
            "first_date": None,
            "last_date": None,
        }

    df = df.copy()
    df["session_date"] = df["session_date"].astype(str).str.slice(0, 10)
    df = df.loc[df["session_date"] <= dev_end_iso]
    vix = pd.to_numeric(df["vix"], errors="coerce")
    vix3m = pd.to_numeric(df["vix3m"], errors="coerce")
    mask = vix.notna() & vix3m.notna() & (vix > vix3m)
    dates = frozenset(str(d) for d in df.loc[mask, "session_date"].tolist())
    return dates, {
        "available": True,
        "path": path.as_posix(),
        "sha256": file_sha256(path),
        "total_rows_le_development_end": int(len(df)),
        "backwardation_dates_count": len(dates),
        "first_date": min(dates) if dates else None,
        "last_date": max(dates) if dates else None,
    }


def _make_company_facts_loader(
    company_facts_paths: Mapping[str, Path],
) -> Callable[[str], Mapping[str, Any] | None]:
    def _load(cik: str) -> Mapping[str, Any] | None:
        fpath = company_facts_paths.get(cik)
        if fpath is None or not fpath.is_file():
            return None
        try:
            loaded = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return loaded if isinstance(loaded, Mapping) else None

    return _load


__all__ = [
    "_build_pit_ticker_lookup",
    "_load_documentary_settlements",
    "_load_sec_filings_and_8k_maps",
    "_load_submissions_meta_map",
    "_load_vix_backwardation_dates",
    "_make_company_facts_loader",
    "_slim_company_facts_for_date_queries",
]
