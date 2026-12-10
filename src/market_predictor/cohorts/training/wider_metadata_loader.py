"""Panel membership, SEC CIK resolution, and company-facts path discovery for wider panels."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.training.wider_bars_stream import (
    FILING_COLUMNS,
    SEALED_DIRECTORY_PREFIX,
)
from market_predictor.core.calendar import MARKET_TIMEZONE
from market_predictor.features.fundamentals import COMPANY_FACTS_FILE
from market_predictor.features.panel import (
    PANEL_COLUMNS,
    PROFILE_DIRECTORY,
    SealedPeriodError,
    check_development_end,
)


def _read_panel_membership(
    panel_root: Path,
    development_end: date,
    *,
    unseal_final_test_period: bool = False,
) -> pd.DataFrame:
    check_development_end(development_end, unseal_final_test_period=unseal_final_test_period)
    profile_dir = panel_root / PROFILE_DIRECTORY
    end_text = development_end.isoformat()
    frames: list[pd.DataFrame] = []
    for child in sorted(profile_dir.iterdir()):
        if not child.is_dir() or not child.name.startswith("year="):
            continue
        yr = int(child.name.split("=", 1)[1])
        if yr > development_end.year:
            continue
        table = cast(Any, pq).read_table(
            child / "part.parquet",
            columns=list(PANEL_COLUMNS),
            partitioning=None,
            filters=[("session_date_et", "<=", development_end)],
        )
        df = table.to_pandas()
        if len(df) and str(df["session_date_et"].astype(str).max()) > end_text:
            raise SealedPeriodError(f"membership rows after {end_text} reached memory from {child}")
        frames.append(df)
    if not frames:
        raise ValueError(f"no membership rows <= {end_text} in {profile_dir}")
    out = pd.concat(frames, ignore_index=True)
    out["session"] = pd.to_datetime(out["session_date_et"]).to_numpy().astype("datetime64[D]")
    return out


def _read_sec_filings_le(path: Path, development_end: date) -> pd.DataFrame:
    if any(part.startswith(SEALED_DIRECTORY_PREFIX) for part in path.parts):
        raise SealedPeriodError(f"{path} belongs to a later-sealed SEC inventory and is not read")
    cutoff = pd.Timestamp(development_end + timedelta(days=1), tz=MARKET_TIMEZONE).tz_convert("UTC")
    table = cast(Any, pq).read_table(
        path,
        columns=list(FILING_COLUMNS),
        partitioning=None,
        filters=[("accepted_at_utc", "<", cutoff.to_pydatetime())],
    )
    frame: pd.DataFrame = table.to_pandas()
    if len(frame) and (frame["accepted_at_utc"].isna().any() or bool((frame["accepted_at_utc"] >= cutoff).any())):
        raise SealedPeriodError(f"SEC filings accepted after {development_end} reached memory from {path}")
    return frame


def _resolve_all_sp500_ciks(
    security_ids: tuple[str, ...],
    *,
    identity_relations_path: Path,
    filings_path: Path,
    development_end: date,
    unseal_final_test_period: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    check_development_end(development_end, unseal_final_test_period=unseal_final_test_period)
    cutoff = pd.Timestamp(development_end, tz=MARKET_TIMEZONE) + pd.Timedelta(days=1)

    rel_ciks: dict[str, set[str]] = {}
    if identity_relations_path.is_file():
        rel_tbl = cast(Any, pq).read_table(
            identity_relations_path,
            columns=["security_id", "sec_cik", "available_at_utc"],
            partitioning=None,
        )
        rel_df = rel_tbl.to_pandas()
        rel_df = rel_df.loc[pd.to_datetime(rel_df["available_at_utc"], utc=True) < cutoff.tz_convert("UTC")]
        for sec_id, cik_val in zip(rel_df["security_id"].astype(str), rel_df["sec_cik"].astype(str), strict=False):
            digits = cik_val.strip().zfill(10)
            if digits.isdigit() and len(digits) == 10:
                rel_ciks.setdefault(sec_id, set()).add(digits)

    filings = _read_sec_filings_le(filings_path, development_end)
    pairs = filings[["security_id", "sec_cik"]].dropna().drop_duplicates()
    filing_ciks = {
        str(security): tuple(sorted(str(cik) for cik in group["sec_cik"]))
        for security, group in pairs.groupby("security_id")
    }
    del filings

    mapping: dict[str, str] = {}
    sources: Counter[str] = Counter()
    for sec_id in security_ids:
        parts = sec_id.split(":")
        if parts[0] == "cik" and len(parts) >= 2 and parts[1].isdigit():
            mapping[sec_id] = parts[1].zfill(10)
            sources["cik_prefix"] += 1
            continue
        rel_set = rel_ciks.get(sec_id, set())
        if len(rel_set) == 1:
            mapping[sec_id] = next(iter(rel_set))
            sources["sec_identity_relations"] += 1
            continue
        f_ciks = filing_ciks.get(sec_id, ())
        if len(f_ciks) == 1:
            mapping[sec_id] = f_ciks[0].zfill(10)
            sources["sec_filings_inventory"] += 1
            continue
        sources["unmapped"] += 1

    return mapping, {
        "total_securities": len(security_ids),
        "mapped_securities": len(mapping),
        "distinct_ciks": len(set(mapping.values())),
        "by_source": dict(sorted(sources.items())),
    }


def _existing_company_facts_paths(
    ciks: set[str],
    *,
    primary_sources: Path,
    extra_sources: Path | None,
    backfill_sources: Path,
) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for cik in sorted(ciks):
        p1 = primary_sources / cik / COMPANY_FACTS_FILE
        if p1.is_file():
            found[cik] = p1
            continue
        if extra_sources is not None and (extra_sources / cik).is_dir():
            hit = None
            for child in sorted((extra_sources / cik).iterdir()):
                cand = child / COMPANY_FACTS_FILE
                if cand.is_file():
                    hit = cand
                    break
            if hit is not None:
                found[cik] = hit
                continue
        p3 = backfill_sources / cik / COMPANY_FACTS_FILE
        if p3.is_file():
            found[cik] = p3
    return found


__all__ = [
    "_existing_company_facts_paths",
    "_read_panel_membership",
    "_read_sec_filings_le",
    "_resolve_all_sp500_ciks",
]
