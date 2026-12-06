"""Read-only offline archive provenance audit and scoped schema-driven coverage builder.

Strictly read-only against Market Predictor (--root) and TradingFlow (--trading-flow-root). Produces immutable provenance hashes,
scoped option quote discovery/loading, explicit separation of diagnostic coverage
from evidence-qualified executable arms, calendar denominator audits, real traces,
and a blocked-quote capture specification.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalyst_model_lab.calendar_clock import (
    MARKET_TIMEZONE,
    ensure_utc,
    is_xnys_session,
    map_release_timestamp_to_entry_session,
    parse_utc_timestamp,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.hashing import canonical_json_bytes, file_sha256, json_sha256
from market_predictor.catalyst_model_lab.schemas import (
    SCHEMA_VERSION,
    SUPPORTED_SPOT_SOURCE_TYPES,
    EarningsEvent,
    EventFeatureRow,
    FeatureConfig,
    HeadlineRevision,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row


def resolve_default_mp_root() -> Path:
    """Resolve Market Predictor root dynamically from MARKET_PREDICTOR_ROOT or package location."""
    env_mp = os.environ.get("MARKET_PREDICTOR_ROOT")
    if env_mp:
        return Path(env_mp).resolve()
    return Path(__file__).resolve().parents[3]


def resolve_default_tf_root(mp_root: Path | None = None) -> Path:
    """Resolve TradingFlow root dynamically from TRADING_FLOW_ROOT or sibling of mp_root."""
    env_tf = os.environ.get("TRADING_FLOW_ROOT")
    if env_tf:
        return Path(env_tf).resolve()
    base = mp_root.resolve() if mp_root is not None else resolve_default_mp_root()
    return (base.parent / "trading_flow").resolve()


DEFAULT_MP_ROOT = resolve_default_mp_root()
DEFAULT_TF_ROOT = resolve_default_tf_root(DEFAULT_MP_ROOT)

# Latest snapshot cutoff of Market Predictor's verified S&P 500 membership and SEC identity spans
SP500_SNAPSHOT_COVERAGE_END_UTC = datetime(2026, 7, 8, 23, 59, 59, tzinfo=UTC)

REQUIRED_RAW_OPTION_QUOTE_COLUMNS: frozenset[str] = frozenset(
    {
        "contract_symbol",
        "underlying_ticker",
        "expiration_date",
        "option_type",
        "strike",
        "multiplier",
        "is_standard",
        "is_adjusted",
        "share_unit_basis",
        "quote_timestamp_utc",
        "bid",
        "ask",
        "bid_size",
        "ask_size",
        "source_type",
    }
)

REQUIRED_SPOT_OBSERVATION_COLUMNS: frozenset[str] = frozenset(
    {
        "ticker",
        "spot_timestamp_utc",
        "spot_price",
        "price_basis",
        "source_type",
    }
)

VALID_OPTION_TYPES: frozenset[str] = frozenset({"call", "put"})
VALID_PRICE_BASES: frozenset[str] = frozenset({"raw_as_traded", "split_adjusted", "total_return_adjusted", "unknown"})
VALID_OPTION_SOURCE_TYPES: frozenset[str] = frozenset(
    {
        "raw_two_sided_quote",
        "daily_option_vwap",
        "option_trade_bar",
        "undated_iv_estimate",
        "retrospective_download_quote",
    }
)
VALID_CLOCK_SEMANTICS: frozenset[str] = frozenset(
    {
        "historical_exchange_time_diagnostic",
        "prospective_local_receipt",
        "provider_publication_proxy",
        "exchange_session_close_date_diagnostic",
        "retrospective_download_timestamp",
    }
)

# Primary issuer / regulatory sources capable of independent earnings release confirmation.
# Third-party news aggregators (alpaca, finviz, benzinga, yahoo) remain news_proxy_only.
INDEPENDENT_ISSUER_CONFIRMATION_SOURCES: frozenset[str] = frozenset(
    {
        "sec_edgar",
        "sec_8k_item_2_02",
        "issuer_ir",
        "issuer_press_release",
    }
)

DERIVED_OPTION_INDICATOR_COLUMNS: frozenset[str] = frozenset(
    {
        "atm_straddle_pct",
        "vwap_proxy_atm_straddle_pct",
        "option_observation_kind",
    }
)

DEFAULT_SKIPPED_SURVEY_DIRS: frozenset[str] = frozenset(
    {
        "raw_pages",
        "cache",
        "company_facts",
        "bars_raw",
        "bars_adjusted",
        "sec_cache",
        "bar_batches",
        "implementation_snapshots",
        "__pycache__",
        "unclassified",
        "attempts",
        "jobs",
        "objects",
        "requests",
        "node_modules",
        ".git",
    }
)


def _safe_file_provenance(
    path: Path,
    *,
    category: str,
    source_type: str,
    clock_semantics: str,
    notes: str = "",
    date_min: str | None = None,
    date_max: str | None = None,
    row_count: int | None = None,
    extra: dict[str, Any] | None = None,
    precomputed_sha256: str | None = None,
) -> dict[str, Any]:
    exists = path.exists() and path.is_file()
    entry: dict[str, Any] = {
        "category": category,
        "path": str(path),
        "exists": exists,
        "sha256": (precomputed_sha256 if precomputed_sha256 is not None else file_sha256(path)) if exists else None,
        "size_bytes": int(path.stat().st_size) if exists else None,
        "row_count": row_count,
        "date_range": {"min": date_min, "max": date_max},
        "source_type": source_type,
        "clock_semantics": clock_semantics,
        "notes": notes,
    }
    if extra:
        entry["details"] = extra
    return entry


def _bucket_market_cap_millions(val: Any) -> str:
    if val is None:
        return "unknown"
    try:
        mcap = float(val)
    except (TypeError, ValueError):
        return "unknown"
    if not pd.notna(mcap) or mcap <= 0:
        return "unknown"
    if mcap >= 200_000.0:
        return "mega_cap_ge_200b"
    if mcap >= 10_000.0:
        return "large_cap_10b_200b"
    if mcap >= 2_000.0:
        return "mid_cap_2b_10b"
    if mcap >= 300.0:
        return "small_cap_300m_2b"
    return "micro_cap_lt_300m"


def _parse_strict_bool(val: Any) -> bool | None:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return None


def _parse_strict_int(val: Any) -> int | None:
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    return None


def _parse_strict_float(val: Any) -> float | None:
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _parse_non_empty_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if s else None


def _parse_strict_date(val: Any) -> date | None:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, str):
        s = val.strip()
        if len(s) != 10:
            return None
        try:
            return date.fromisoformat(s)
        except ValueError:
            return None
    return None


def _parse_strict_utc_ts(val: Any) -> datetime | None:
    """Strictly parse a timezone-aware UTC timestamp; return None on malformed or timezone-naive values."""
    if isinstance(val, datetime):
        if val.tzinfo is None or val.utcoffset() is None:
            return None
        return ensure_utc(val)
    if isinstance(val, str):
        try:
            return parse_utc_timestamp(val)
        except (ValueError, TypeError):
            return None
    return None


def _has_valid_causal_receipt(
    exchange_ts: datetime,
    receipt_ts: datetime | None,
    clock_sem: str,
) -> bool:
    """Enforce causal receipt requirements during archive qualification.

    - retrospective_download_timestamp: never qualifies.
    - prospective_local_receipt: requires a non-null local_receipt_utc >= exchange_ts.
    - historical diagnostic clocks: allow null local_receipt_utc, but reject premature receipts (< exchange_ts).
    """
    if clock_sem == "retrospective_download_timestamp":
        return False
    if clock_sem == "prospective_local_receipt":
        return receipt_ts is not None and receipt_ts >= exchange_ts
    if receipt_ts is not None and receipt_ts < exchange_ts:
        return False
    return True


def _inspect_tabular_columns_strict(path: Path) -> tuple[set[str], str | None, bool]:
    """Inspect schema columns from parquet or jsonl strictly.

    For JSONL files, inspects all records and returns the union of keys across all rows
    so classification never depends on the first record.
    Returns `(columns, error_message, is_empty)`.
    """
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            schema = pq.read_schema(path)  # type: ignore[no-untyped-call]
            return set(schema.names), None, False
        except Exception as exc:
            return set(), f"{type(exc).__name__}: {exc}", False
    if suffix == ".jsonl":
        records, err = _read_tabular_records_strict(path)
        if err is not None:
            return set(), err, False
        if not records:
            return set(), None, True
        union_cols: set[str] = set()
        for rec in records:
            union_cols.update(rec.keys())
        return union_cols, None, False
    return set(), f"unsupported_tabular_suffix:{suffix}", False


def _read_tabular_records_strict(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Read all records strictly from parquet (preserving Arrow scalar types) or jsonl."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            table = pq.read_table(path)  # type: ignore[no-untyped-call]
            return table.to_pylist(), None
        except Exception as exc:
            return [], f"{type(exc).__name__}: {exc}"
    if suffix == ".jsonl":
        out: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        return [], f"expected JSON object on line {line_no}, got {type(obj).__name__}"
                    out.append(obj)
            return out, None
        except Exception as exc:
            return [], f"{type(exc).__name__}: {exc}"
    return [], f"unsupported_tabular_suffix:{suffix}"


def _ny_date_from_utc(ts: datetime) -> date:
    return cast(date, pd.Timestamp(ts).tz_convert(MARKET_TIMEZONE).date())


def _validate_option_quote_records(
    records: Sequence[dict[str, Any]],
    *,
    extra_invalid_rows: int = 0,
) -> tuple[list[tuple[str, date, OptionQuoteSnapshot]], int, int, int, int, list[str]]:
    """Validate candidate option quote records row-by-row without aborting on malformed rows.

    Returns `(parsed_snapshots, qualifying_raw_rows, non_raw_source_rows, invalid_rows, invalid_receipt_rows, dates_seen)`.
    """
    parsed_snapshots: list[tuple[str, date, OptionQuoteSnapshot]] = []
    qualifying_raw_rows = 0
    non_raw_source_rows = 0
    invalid_rows = extra_invalid_rows
    invalid_receipt_rows = 0
    dates_seen: list[str] = []

    for rec in records:
        if not REQUIRED_RAW_OPTION_QUOTE_COLUMNS.issubset(rec.keys()):
            invalid_rows += 1
            continue

        sym = _parse_non_empty_str(rec.get("contract_symbol"))
        tkr = _parse_non_empty_str(rec.get("underlying_ticker"))
        exp_day = _parse_strict_date(rec.get("expiration_date"))
        opt_type_raw = _parse_non_empty_str(rec.get("option_type"))
        opt_type = opt_type_raw.lower() if opt_type_raw is not None else None
        strike = _parse_strict_float(rec.get("strike"))
        multiplier = _parse_strict_int(rec.get("multiplier"))
        is_standard = _parse_strict_bool(rec.get("is_standard"))
        is_adjusted = _parse_strict_bool(rec.get("is_adjusted"))
        share_basis = _parse_non_empty_str(rec.get("share_unit_basis"))
        qts = _parse_strict_utc_ts(rec.get("quote_timestamp_utc"))
        bid = _parse_strict_float(rec.get("bid"))
        ask = _parse_strict_float(rec.get("ask"))
        bid_size = _parse_strict_int(rec.get("bid_size"))
        ask_size = _parse_strict_int(rec.get("ask_size"))
        source_type = _parse_non_empty_str(rec.get("source_type"))

        clk_raw = rec.get("clock_semantics")
        if clk_raw is None:
            clock_sem = "historical_exchange_time_diagnostic"
        else:
            clock_sem = _parse_non_empty_str(clk_raw) or ""

        rcpt_raw = rec.get("local_receipt_utc")
        rcpt_utc: datetime | None = None
        if rcpt_raw is not None:
            rcpt_utc = _parse_strict_utc_ts(rcpt_raw)
            if rcpt_utc is None:
                invalid_rows += 1
                continue

        if (
            sym is None
            or tkr is None
            or exp_day is None
            or opt_type not in VALID_OPTION_TYPES
            or strike is None
            or strike <= 0.0
            or multiplier is None
            or is_standard is None
            or is_adjusted is None
            or share_basis not in VALID_PRICE_BASES
            or qts is None
            or bid is None
            or ask is None
            or bid_size is None
            or ask_size is None
            or source_type not in VALID_OPTION_SOURCE_TYPES
            or clock_sem not in VALID_CLOCK_SEMANTICS
        ):
            invalid_rows += 1
            continue

        issuer_raw = rec.get("underlying_issuer_id")
        issuer_id: str | None = None
        if issuer_raw is not None:
            issuer_id = _parse_non_empty_str(issuer_raw)
            if issuer_id is None:
                invalid_rows += 1
                continue

        quote_id_raw = rec.get("quote_id")
        quote_id = str(quote_id_raw) if quote_id_raw is not None else ""

        contract = OptionContractSpec(
            contract_symbol=sym,
            underlying_ticker=tkr.upper(),
            expiration_date=exp_day,
            option_type=opt_type,  # type: ignore[arg-type]
            strike=strike,
            multiplier=multiplier,
            is_standard=is_standard,
            is_adjusted=is_adjusted,
            share_unit_basis=share_basis,  # type: ignore[arg-type]
            underlying_issuer_id=issuer_id,
        )
        snap = OptionQuoteSnapshot(
            contract=contract,
            quote_timestamp_utc=qts,
            bid=bid,
            ask=ask,
            bid_size=bid_size,
            ask_size=ask_size,
            source_type=source_type,  # type: ignore[arg-type]
            clock_semantics=clock_sem,  # type: ignore[arg-type]
            local_receipt_utc=rcpt_utc,
            quote_id=quote_id,
        )
        ny_day = _ny_date_from_utc(qts)
        parsed_snapshots.append((contract.underlying_ticker, ny_day, snap))

        if source_type != "raw_two_sided_quote":
            non_raw_source_rows += 1
        elif not _has_valid_causal_receipt(qts, rcpt_utc, clock_sem):
            invalid_receipt_rows += 1
        elif (
            multiplier == 100
            and is_standard is True
            and is_adjusted is False
            and share_basis == "raw_as_traded"
            and bid > 0.0
            and ask >= bid
            and bid_size > 0
            and ask_size > 0
        ):
            qualifying_raw_rows += 1
            dates_seen.append(ny_day.isoformat())

    return parsed_snapshots, qualifying_raw_rows, non_raw_source_rows, invalid_rows, invalid_receipt_rows, dates_seen


def _validate_spot_records(
    records: Sequence[dict[str, Any]],
    *,
    extra_invalid_rows: int = 0,
) -> tuple[list[tuple[str, date, UnderlyingSpotObservation]], int, int, int, int, list[str]]:
    """Validate candidate synchronized spot records row-by-row without aborting on malformed rows.

    Returns `(parsed_spots, qualifying_spot_rows, non_sip_spot_source_rows, invalid_rows, invalid_receipt_rows, dates_seen)`.
    """
    parsed_spots: list[tuple[str, date, UnderlyingSpotObservation]] = []
    qualifying_spot_rows = 0
    non_sip_spot_source_rows = 0
    invalid_rows = extra_invalid_rows
    invalid_receipt_rows = 0
    dates_seen: list[str] = []

    for rec in records:
        if not REQUIRED_SPOT_OBSERVATION_COLUMNS.issubset(rec.keys()):
            invalid_rows += 1
            continue

        tkr = _parse_non_empty_str(rec.get("ticker"))
        sts = _parse_strict_utc_ts(rec.get("spot_timestamp_utc"))
        spot_px = _parse_strict_float(rec.get("spot_price"))
        price_basis = _parse_non_empty_str(rec.get("price_basis"))
        source_type = _parse_non_empty_str(rec.get("source_type"))
        clk_raw = rec.get("clock_semantics")
        clock_sem = "historical_exchange_time_diagnostic" if clk_raw is None else (_parse_non_empty_str(clk_raw) or "")

        rcpt_raw = rec.get("local_receipt_utc")
        rcpt_utc: datetime | None = None
        if rcpt_raw is not None:
            rcpt_utc = _parse_strict_utc_ts(rcpt_raw)
            if rcpt_utc is None:
                invalid_rows += 1
                continue

        if (
            tkr is None
            or sts is None
            or spot_px is None
            or spot_px <= 0.0
            or price_basis not in VALID_PRICE_BASES
            or source_type is None
            or clock_sem not in VALID_CLOCK_SEMANTICS
        ):
            invalid_rows += 1
            continue

        issuer_raw = rec.get("issuer_id")
        issuer_id: str | None = None
        if issuer_raw is not None:
            issuer_id = _parse_non_empty_str(issuer_raw)
            if issuer_id is None:
                invalid_rows += 1
                continue

        tkr_up = tkr.upper()
        obs = UnderlyingSpotObservation(
            ticker=tkr_up,
            spot_timestamp_utc=sts,
            spot_price=spot_px,
            price_basis=price_basis,  # type: ignore[arg-type]
            source_type=source_type,
            clock_semantics=clock_sem,  # type: ignore[arg-type]
            local_receipt_utc=rcpt_utc,
            issuer_id=issuer_id,
        )
        ny_day = _ny_date_from_utc(sts)
        parsed_spots.append((tkr_up, ny_day, obs))
        if source_type not in SUPPORTED_SPOT_SOURCE_TYPES:
            non_sip_spot_source_rows += 1
        elif not _has_valid_causal_receipt(sts, rcpt_utc, clock_sem):
            invalid_receipt_rows += 1
        elif price_basis == "raw_as_traded":
            qualifying_spot_rows += 1
            dates_seen.append(ny_day.isoformat())

    return parsed_spots, qualifying_spot_rows, non_sip_spot_source_rows, invalid_rows, invalid_receipt_rows, dates_seen


def discover_and_load_option_quote_archives(
    surveyed_roots: Sequence[Path],
    *,
    skipped_dirs: frozenset[str] = DEFAULT_SKIPPED_SURVEY_DIRS,
    uninspected_boundaries: Sequence[Path] = (),
) -> tuple[
    dict[tuple[str, date], list[OptionQuoteSnapshot]],
    dict[tuple[str, date], list[UnderlyingSpotObservation]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Dynamically survey scoped roots, inspect all tabular files (including neutral filenames), and load qualifying raw records.

    Requires complete raw contract/quote metadata with strict types (no silent defaults), enforces causal receipt
    requirements for prospective rows, classifies heterogeneous JSONL records order-invariantly, counts usable
    archives strictly from qualifying raw rows, and surfaces unreadable/malformed/empty files and scope boundaries.
    """
    quotes_by_ticker_date: dict[tuple[str, date], list[OptionQuoteSnapshot]] = defaultdict(list)
    spots_by_ticker_date: dict[tuple[str, date], list[UnderlyingSpotObservation]] = defaultdict(list)
    provenance: list[dict[str, Any]] = []

    qualified_raw_archives: list[dict[str, Any]] = []
    qualified_spot_archives: list[dict[str, Any]] = []
    unqualified_schema_archives: list[dict[str, Any]] = []
    malformed_or_empty_archives: list[dict[str, Any]] = []
    unreadable_files: list[dict[str, Any]] = []
    derived_non_qualifying_archives: list[dict[str, Any]] = []
    unsupported_archives: list[dict[str, Any]] = []
    skipped_dirs_encountered: list[str] = []

    existing_roots = [r for r in surveyed_roots if r.exists()]
    surveyed_root_records = [{"path": str(r), "exists": r.exists()} for r in surveyed_roots]

    candidate_files: list[Path] = []
    for root in existing_roots:
        for dirpath, dirnames, filenames in os.walk(root):
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in skipped_dirs:
                    skipped_dirs_encountered.append(str(Path(dirpath) / d))
                else:
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs
            dir_lower = dirpath.lower()
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                suf = p.suffix.lower()
                if suf in (".parquet", ".jsonl"):
                    # Inspect EVERY tabular file in surveyed roots regardless of filename (including neutral part-000.jsonl).
                    candidate_files.append(p)
                elif fname == "_status.json" and "microstructure" in dir_lower:
                    candidate_files.append(p)

    # Group derived option summaries by parent evaluation directory for concise provenance
    derived_by_group: dict[Path, list[tuple[Path, set[str], int, int]]] = defaultdict(list)
    inspected_tabular_file_count = 0

    def _record_quote_archive_result(
        path: Path,
        cols: set[str],
        total_rows: int,
        parsed_snapshots: list[tuple[str, date, OptionQuoteSnapshot]],
        qualifying_raw_rows: int,
        non_raw_source_rows: int,
        invalid_rows: int,
        invalid_receipt_rows: int,
        dates_seen: list[str],
    ) -> None:
        if qualifying_raw_rows > 0:
            for tkr_up, ny_day, snap in parsed_snapshots:
                quotes_by_ticker_date[(tkr_up, ny_day)].append(snap)
            arch_info: dict[str, Any] = {
                "path": str(path),
                "classification": "qualified_raw_two_sided_quote_archive",
                "sha256": file_sha256(path),
                "total_rows": total_rows,
                "row_count": qualifying_raw_rows,
                "qualifying_raw_rows": qualifying_raw_rows,
                "non_raw_source_rows": non_raw_source_rows,
                "invalid_rows": invalid_rows,
                "invalid_receipt_rows": invalid_receipt_rows,
                "date_range": {
                    "min": min(dates_seen) if dates_seen else None,
                    "max": max(dates_seen) if dates_seen else None,
                },
                "columns": sorted(cols),
            }
            qualified_raw_archives.append(arch_info)
            provenance.append(
                _safe_file_provenance(
                    path,
                    category="option_quotes",
                    source_type="qualified_raw_two_sided_quote_archive",
                    clock_semantics="schema_declared_per_row",
                    date_min=arch_info["date_range"]["min"],
                    date_max=arch_info["date_range"]["max"],
                    row_count=qualifying_raw_rows,
                    notes="Qualified raw two-sided option contract quote archive loaded into feature builder.",
                    extra={
                        "columns": sorted(cols),
                        "total_rows": total_rows,
                        "qualifying_raw_rows": qualifying_raw_rows,
                        "non_raw_source_rows": non_raw_source_rows,
                        "invalid_rows": invalid_rows,
                        "invalid_receipt_rows": invalid_receipt_rows,
                    },
                    precomputed_sha256=arch_info["sha256"],
                )
            )
        elif invalid_rows == total_rows:
            malformed_or_empty_archives.append(
                {
                    "path": str(path),
                    "classification": "malformed_quote_archive",
                    "reason": "all_rows_failed_strict_validation",
                    "total_rows": total_rows,
                    "qualifying_raw_rows": 0,
                    "invalid_rows": invalid_rows,
                    "invalid_receipt_rows": invalid_receipt_rows,
                    "columns": sorted(cols),
                }
            )
        else:
            unqualified_schema_archives.append(
                {
                    "path": str(path),
                    "classification": "unqualified_option_quote_archive",
                    "reason": "zero_qualifying_raw_two_sided_quote_rows",
                    "total_rows": total_rows,
                    "qualifying_raw_rows": 0,
                    "non_raw_source_rows": non_raw_source_rows,
                    "invalid_rows": invalid_rows,
                    "invalid_receipt_rows": invalid_receipt_rows,
                    "columns": sorted(cols),
                }
            )

    def _record_spot_archive_result(
        path: Path,
        cols: set[str],
        total_rows: int,
        parsed_spots: list[tuple[str, date, UnderlyingSpotObservation]],
        qualifying_spot_rows: int,
        non_sip_spot_source_rows: int,
        invalid_rows: int,
        invalid_receipt_rows: int,
        dates_seen: list[str],
    ) -> None:
        if qualifying_spot_rows > 0:
            for tkr_up, ny_day, obs in parsed_spots:
                spots_by_ticker_date[(tkr_up, ny_day)].append(obs)
            spot_info: dict[str, Any] = {
                "path": str(path),
                "classification": "qualified_synchronized_spot_archive",
                "sha256": file_sha256(path),
                "total_rows": total_rows,
                "row_count": qualifying_spot_rows,
                "qualifying_spot_rows": qualifying_spot_rows,
                "non_sip_spot_source_rows": non_sip_spot_source_rows,
                "invalid_rows": invalid_rows,
                "invalid_receipt_rows": invalid_receipt_rows,
                "date_range": {
                    "min": min(dates_seen) if dates_seen else None,
                    "max": max(dates_seen) if dates_seen else None,
                },
                "columns": sorted(cols),
            }
            qualified_spot_archives.append(spot_info)
            provenance.append(
                _safe_file_provenance(
                    path,
                    category="synchronized_underlying_spot",
                    source_type="qualified_synchronized_spot_archive",
                    clock_semantics="schema_declared_per_row",
                    date_min=spot_info["date_range"]["min"],
                    date_max=spot_info["date_range"]["max"],
                    row_count=qualifying_spot_rows,
                    notes="Synchronized underlying spot archive loaded into feature builder.",
                    extra={
                        "columns": sorted(cols),
                        "total_rows": total_rows,
                        "qualifying_spot_rows": qualifying_spot_rows,
                        "non_sip_spot_source_rows": non_sip_spot_source_rows,
                        "invalid_rows": invalid_rows,
                        "invalid_receipt_rows": invalid_receipt_rows,
                    },
                    precomputed_sha256=spot_info["sha256"],
                )
            )
        elif invalid_rows == total_rows:
            malformed_or_empty_archives.append(
                {
                    "path": str(path),
                    "classification": "malformed_spot_archive",
                    "reason": "all_rows_failed_strict_validation",
                    "total_rows": total_rows,
                    "qualifying_spot_rows": 0,
                    "non_sip_spot_source_rows": non_sip_spot_source_rows,
                    "invalid_rows": invalid_rows,
                    "invalid_receipt_rows": invalid_receipt_rows,
                    "columns": sorted(cols),
                }
            )
        else:
            unqualified_schema_archives.append(
                {
                    "path": str(path),
                    "classification": "unqualified_spot_archive",
                    "reason": "zero_qualifying_raw_spot_rows",
                    "total_rows": total_rows,
                    "qualifying_spot_rows": 0,
                    "non_sip_spot_source_rows": non_sip_spot_source_rows,
                    "invalid_rows": invalid_rows,
                    "invalid_receipt_rows": invalid_receipt_rows,
                    "columns": sorted(cols),
                }
            )

    for path in sorted(set(candidate_files)):
        if path.name == "_status.json":
            try:
                ms = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                unreadable_files.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
                continue
            rec = {
                "path": str(path),
                "classification": "equity_only_or_unsupported_schema",
                "status": ms.get("status"),
                "completed_jobs": ms.get("completed_jobs"),
                "requested_jobs": ms.get("requested_jobs"),
                "reason": "equity_sip_microstructure_not_option_quotes",
            }
            unsupported_archives.append(rec)
            provenance.append(
                _safe_file_provenance(
                    path,
                    category="equity_microstructure_quotes",
                    source_type="alpaca_equity_sip_trades_quotes_status",
                    clock_semantics="historical_exchange_time_diagnostic",
                    notes=(
                        "Equity SIP microstructure archive (NOT option quotes). Status="
                        f"{ms.get('status')}: completed_jobs={ms.get('completed_jobs')}/{ms.get('requested_jobs')}."
                    ),
                    extra=rec,
                )
            )
            continue

        inspected_tabular_file_count += 1

        # Heterogeneous JSONL path: read all records once and classify record-by-record (100% order-invariant)
        if path.suffix.lower() == ".jsonl":
            records, read_err = _read_tabular_records_strict(path)
            if read_err is not None:
                unreadable_files.append({"path": str(path), "error": read_err})
                continue
            if not records:
                malformed_or_empty_archives.append(
                    {
                        "path": str(path),
                        "classification": "empty_archive",
                        "reason": "empty_file",
                        "total_rows": 0,
                        "qualifying_raw_rows": 0,
                    }
                )
                continue

            cols: set[str] = set()
            quote_recs: list[dict[str, Any]] = []
            spot_recs: list[dict[str, Any]] = []
            derived_recs: list[dict[str, Any]] = []
            unmatched_count = 0

            for rec in records:
                rk = rec.keys()
                cols.update(rk)
                if REQUIRED_RAW_OPTION_QUOTE_COLUMNS.issubset(rk):
                    quote_recs.append(rec)
                elif REQUIRED_SPOT_OBSERVATION_COLUMNS.issubset(rk):
                    spot_recs.append(rec)
                elif DERIVED_OPTION_INDICATOR_COLUMNS.intersection(rk):
                    derived_recs.append(rec)
                else:
                    unmatched_count += 1

            handled = False
            if quote_recs:
                handled = True
                (
                    parsed_snaps,
                    qual_raw,
                    non_raw,
                    inv_rows,
                    inv_rcpt,
                    dates_seen,
                ) = _validate_option_quote_records(quote_recs, extra_invalid_rows=unmatched_count)
                _record_quote_archive_result(
                    path,
                    cols,
                    len(quote_recs) + unmatched_count,
                    parsed_snaps,
                    qual_raw,
                    non_raw,
                    inv_rows,
                    inv_rcpt,
                    dates_seen,
                )
            if spot_recs:
                handled = True
                spot_extra_invalid = unmatched_count if not quote_recs else 0
                (
                    parsed_spots,
                    qual_spot,
                    non_sip_spot,
                    inv_rows,
                    inv_rcpt,
                    dates_seen,
                ) = _validate_spot_records(spot_recs, extra_invalid_rows=spot_extra_invalid)
                _record_spot_archive_result(
                    path,
                    cols,
                    len(spot_recs) + spot_extra_invalid,
                    parsed_spots,
                    qual_spot,
                    non_sip_spot,
                    inv_rows,
                    inv_rcpt,
                    dates_seen,
                )
            if derived_recs and not handled:
                handled = True
                non_null_straddle = sum(
                    1 for r in derived_recs if r.get("atm_straddle_pct") is not None and pd.notna(r.get("atm_straddle_pct"))
                )
                group_dir = path.parent.parent if len(path.parent.name) == 10 and path.parent.name[4] == "-" else path.parent
                derived_by_group[group_dir].append((path, cols, len(records), non_null_straddle))
            if not handled:
                unsupported_archives.append(
                    {
                        "path": str(path),
                        "classification": "equity_only_or_unsupported_schema",
                        "columns": sorted(cols),
                        "missing_required_raw_quote_columns": sorted(REQUIRED_RAW_OPTION_QUOTE_COLUMNS - cols),
                    }
                )
            continue

        # Parquet path: fast schema check first, then row-by-row strict validation
        cols, inspect_err, is_empty = _inspect_tabular_columns_strict(path)
        if inspect_err is not None:
            unreadable_files.append({"path": str(path), "error": inspect_err})
            continue
        if is_empty:
            malformed_or_empty_archives.append(
                {
                    "path": str(path),
                    "classification": "empty_archive",
                    "reason": "empty_file",
                    "total_rows": 0,
                    "qualifying_raw_rows": 0,
                }
            )
            continue

        # 1. Candidate raw two-sided option quote archive (requires ALL raw contract & basis metadata columns)
        if REQUIRED_RAW_OPTION_QUOTE_COLUMNS.issubset(cols):
            records, read_err = _read_tabular_records_strict(path)
            if read_err is not None:
                unreadable_files.append({"path": str(path), "error": read_err})
                continue
            if not records:
                malformed_or_empty_archives.append(
                    {
                        "path": str(path),
                        "classification": "empty_archive",
                        "reason": "empty_archive",
                        "total_rows": 0,
                        "qualifying_raw_rows": 0,
                        "columns": sorted(cols),
                    }
                )
                continue

            (
                parsed_snaps,
                qual_raw,
                non_raw,
                inv_rows,
                inv_rcpt,
                dates_seen,
            ) = _validate_option_quote_records(records)
            _record_quote_archive_result(
                path,
                cols,
                len(records),
                parsed_snaps,
                qual_raw,
                non_raw,
                inv_rows,
                inv_rcpt,
                dates_seen,
            )
            continue

        # 2. Companion synchronized underlying spot archive (requires explicit price_basis & source_type)
        if REQUIRED_SPOT_OBSERVATION_COLUMNS.issubset(cols):
            records, read_err = _read_tabular_records_strict(path)
            if read_err is not None:
                unreadable_files.append({"path": str(path), "error": read_err})
                continue
            if not records:
                malformed_or_empty_archives.append(
                    {
                        "path": str(path),
                        "classification": "empty_spot_archive",
                        "reason": "empty_archive",
                        "total_rows": 0,
                        "qualifying_raw_rows": 0,
                        "columns": sorted(cols),
                    }
                )
                continue

            (
                parsed_spots,
                qual_spot,
                non_sip_spot,
                inv_rows,
                inv_rcpt,
                dates_seen,
            ) = _validate_spot_records(records)
            _record_spot_archive_result(
                path,
                cols,
                len(records),
                parsed_spots,
                qual_spot,
                non_sip_spot,
                inv_rows,
                inv_rcpt,
                dates_seen,
            )
            continue

        # 3. Derived non-qualifying option summary (e.g. option_chain.parquet / options_metrics.parquet)
        if DERIVED_OPTION_INDICATOR_COLUMNS.intersection(cols):
            records, read_err = _read_tabular_records_strict(path)
            if read_err is not None:
                unreadable_files.append({"path": str(path), "error": read_err})
                continue
            non_null_straddle = sum(1 for r in records if r.get("atm_straddle_pct") is not None and pd.notna(r.get("atm_straddle_pct")))
            group_dir = path.parent.parent if len(path.parent.name) == 10 and path.parent.name[4] == "-" else path.parent
            derived_by_group[group_dir].append((path, cols, len(records), non_null_straddle))
            continue

        # 4. Other unsupported file in surveyed roots (missing required raw metadata columns)
        unsupported_archives.append(
            {
                "path": str(path),
                "classification": "equity_only_or_unsupported_schema",
                "columns": sorted(cols),
                "missing_required_raw_quote_columns": sorted(REQUIRED_RAW_OPTION_QUOTE_COLUMNS - cols),
            }
        )

    # Sort loaded snapshots deterministically so downstream evaluation is invariant to file row order
    for key in quotes_by_ticker_date:
        quotes_by_ticker_date[key].sort(
            key=lambda s: (
                s.quote_timestamp_utc,
                s.contract.contract_symbol,
                s.quote_id,
                s.local_receipt_utc is None,
                s.local_receipt_utc or s.quote_timestamp_utc,
                s.clock_semantics,
            )
        )
    for key in spots_by_ticker_date:
        spots_by_ticker_date[key].sort(
            key=lambda o: (
                o.spot_timestamp_utc,
                o.ticker,
                o.source_type,
                o.local_receipt_utc is None,
                o.local_receipt_utc or o.spot_timestamp_utc,
                o.clock_semantics,
            )
        )

    for group_dir, entries in sorted(derived_by_group.items()):
        files = [e[0] for e in entries]
        union_cols = sorted(set().union(*(e[1] for e in entries)))
        missing_cols = sorted(REQUIRED_RAW_OPTION_QUOTE_COLUMNS - set(union_cols))
        total_rows = sum(e[2] for e in entries)
        non_null_straddle = sum(e[3] for e in entries)
        dates = sorted({f.parent.name for f in files})
        dir_digest = json_sha256([{"path": str(f), "sha256": file_sha256(f)} for f in files])
        info = {
            "directory": str(group_dir),
            "classification": "derived_non_qualifying_summary",
            "file_count": len(files),
            "dates": dates,
            "total_rows": total_rows,
            "derived_atm_straddle_non_null_rows": non_null_straddle,
            "qualifies_for_plan_section_1_3": False,
            "missing_required_raw_quote_columns": missing_cols,
            "rejection_reason": "derived_trade_bar_or_vwap_summary_missing_raw_bid_ask_quotes",
        }
        derived_non_qualifying_archives.append(info)
        provenance.append(
            {
                "category": "option_quotes",
                "path": str(group_dir),
                "exists": True,
                "sha256": dir_digest,
                "size_bytes": int(sum(f.stat().st_size for f in files)),
                "row_count": total_rows,
                "date_range": {"min": dates[0] if dates else None, "max": dates[-1] if dates else None},
                "source_type": "derived_non_qualifying_option_summary",
                "clock_semantics": "historical_exchange_time_diagnostic",
                "notes": (
                    f"{len(files)} derived OPRA summary files lacking raw quote columns {missing_cols}; "
                    "not eligible under PLAN.md Section 1.2-1.3."
                ),
                "details": info,
            }
        )

    uninspected_list = sorted(str(p) for p in uninspected_boundaries)
    skipped_encountered_sorted = sorted(set(skipped_dirs_encountered))

    if unreadable_files:
        survey_completeness = "incomplete_unreadable_files_present"
    elif skipped_encountered_sorted or uninspected_list:
        survey_completeness = "partial_surveyed_roots_only"
    else:
        survey_completeness = "complete_within_surveyed_roots"

    raw_count = len(qualified_raw_archives)
    if raw_count > 0:
        cohort_status = "QUALIFIED_RAW_QUOTES_AVAILABLE_IN_SURVEYED_ROOTS"
        blocking_reasons: list[str] = []
    elif unreadable_files:
        cohort_status = "INCOMPLETE_SURVEY_UNREADABLE_FILES_PRESENT"
        blocking_reasons = [
            f"Surveyed {len(existing_roots)} existing root(s) out of {len(surveyed_roots)} configured root(s); "
            f"encountered {len(unreadable_files)} unreadable file(s) and found 0 qualified raw two-sided option quote archives.",
        ]
    elif derived_non_qualifying_archives:
        cohort_status = "BLOCKED_DERIVED_ONLY_IN_SURVEYED_ROOTS"
        blocking_reasons = [
            f"Surveyed {len(existing_roots)} existing root(s) out of {len(surveyed_roots)} configured root(s) "
            f"({inspected_tabular_file_count} tabular files inspected, including neutral filenames); "
            "found 0 qualified raw two-sided option quote archives and "
            f"{len(derived_non_qualifying_archives)} derived summary directory group(s).",
            "Discovered option_chain.parquet / options_metrics.parquet files lack required raw quote columns: "
            f"{sorted(REQUIRED_RAW_OPTION_QUOTE_COLUMNS)}.",
            (
                "Per PLAN.md Section 1.2 and 1.6, daily option VWAP and trade-bar summaries "
                "must never be substituted for genuine as-of two-sided quotes."
            ),
        ]
    else:
        cohort_status = "BLOCKED_ABSENT_IN_SURVEYED_ROOTS"
        blocking_reasons = [
            f"Surveyed {len(existing_roots)} existing root(s) out of {len(surveyed_roots)} configured root(s) "
            f"({inspected_tabular_file_count} tabular files inspected); "
            "found 0 qualified raw two-sided option quote archives and 0 derived option archives.",
        ]

    assessment = {
        "scope_disclaimer": (
            "Surveyed-only scope: inventory and counts apply strictly to the listed surveyed_roots "
            "(excluding documented skipped_directories and uninspected_boundaries) and do not assert "
            "universal absence outside surveyed paths."
        ),
        "survey_completeness": survey_completeness,
        "inspected_tabular_file_count": inspected_tabular_file_count,
        "surveyed_roots": surveyed_root_records,
        "skipped_directories_configured": sorted(skipped_dirs),
        "skipped_directories_encountered": skipped_encountered_sorted,
        "uninspected_boundaries": uninspected_list,
        "required_raw_quote_columns": sorted(REQUIRED_RAW_OPTION_QUOTE_COLUMNS),
        "required_spot_columns": sorted(REQUIRED_SPOT_OBSERVATION_COLUMNS),
        "raw_two_sided_option_quote_archives_found": raw_count,
        "synchronized_spot_archives_found": len(qualified_spot_archives),
        "quote_cohort_status": cohort_status,
        "blocking_reasons": blocking_reasons,
        "qualified_raw_archives": qualified_raw_archives,
        "qualified_spot_archives": qualified_spot_archives,
        "unqualified_schema_archives": unqualified_schema_archives,
        "malformed_or_empty_archives": malformed_or_empty_archives,
        "unreadable_files": unreadable_files,
        "non_qualifying_derived_archives": derived_non_qualifying_archives,
        "unsupported_archives": unsupported_archives,
    }
    return quotes_by_ticker_date, spots_by_ticker_date, provenance, assessment


def _load_vix_lookup(mp_data: Path) -> tuple[dict[date, VixObservation], list[dict[str, Any]]]:
    """Load prior-session CBOE VIX/VIX3M observations read-only and return lookup + provenance entries."""
    vix_map: dict[date, VixObservation] = {}
    provenance: list[dict[str, Any]] = []

    cboe_dev = mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet"
    cboe_ext = mp_data / "research/research_lane/sealed_holdout_extension_20240529_20260708/cboe_daily.parquet"
    vol_csv = mp_data / "research/research_lane/forward_evaluations/backtest_20260601_20261127/volatility.csv"
    vol_sources = mp_data / "research/research_lane/forward_evaluations/backtest_20260601_20261127/vix_sources.json"

    for p, note in [
        (cboe_dev, "CBOE daily closes through 2024-05-28 development boundary; session-date granularity only."),
        (cboe_ext, "CBOE daily closes through 2026-07-08; session-date granularity only (no intraday UTC clock)."),
    ]:
        if p.exists():
            df = pd.read_parquet(p)
            dmin = str(df["session_date"].min()) if len(df) else None
            dmax = str(df["session_date"].max()) if len(df) else None
            provenance.append(
                _safe_file_provenance(
                    p,
                    category="vix_vix3m",
                    source_type="cboe_daily_parquet",
                    clock_semantics="exchange_session_close_date_diagnostic",
                    date_min=dmin,
                    date_max=dmax,
                    row_count=int(len(df)),
                    notes=note,
                    extra={
                        "vix_non_null": int(df["vix"].notna().sum()),
                        "vix3m_non_null": int(df["vix3m"].notna().sum()),
                    },
                )
            )
            for row in df.itertuples(index=False):
                s_day = date.fromisoformat(str(row.session_date))
                vix_v = float(row.vix) if pd.notna(row.vix) else None
                vix3m_v = float(row.vix3m) if pd.notna(row.vix3m) else None
                vix_map[s_day] = VixObservation(
                    session_date=s_day,
                    vix_close=vix_v,
                    vix3m_close=vix3m_v,
                    available_at_utc=None,
                    source=p.name,
                    clock_semantics="exchange_session_close_date_diagnostic",
                )

    if vol_csv.exists():
        df_v = pd.read_csv(vol_csv)
        dmin = str(df_v["session_date"].min()) if len(df_v) else None
        dmax = str(df_v["session_date"].max()) if len(df_v) else None
        src_meta = json.loads(vol_sources.read_text(encoding="utf-8")) if vol_sources.exists() else {}
        provenance.append(
            _safe_file_provenance(
                vol_csv,
                category="vix_vix3m",
                source_type="cboe_daily_csv",
                clock_semantics="exchange_session_close_date_diagnostic",
                date_min=dmin,
                date_max=dmax,
                row_count=int(len(df_v)),
                notes="CBOE daily VIX/VIX3M closes 2026-05-29..2026-11-27 with upstream source hashes in vix_sources.json.",
                extra={
                    "vix_non_null": int(df_v["vix"].notna().sum()),
                    "vix3m_non_null": int(df_v["vix3m"].notna().sum()),
                    "vix_sources_json_sha256": file_sha256(vol_sources) if vol_sources.exists() else None,
                    "upstream_cboe_hashes": src_meta,
                },
            )
        )
        for row in df_v.itertuples(index=False):
            s_day = date.fromisoformat(str(row.session_date))
            vix_v = float(row.vix) if pd.notna(row.vix) else None
            vix3m_v = float(row.vix3m) if pd.notna(row.vix3m) else None
            vix_map[s_day] = VixObservation(
                session_date=s_day,
                vix_close=vix_v,
                vix3m_close=vix3m_v,
                available_at_utc=None,
                source="backtest_volatility.csv",
                clock_semantics="exchange_session_close_date_diagnostic",
            )

    return vix_map, provenance


def _load_sip_bars_lookup(
    mp_data: Path,
) -> tuple[dict[tuple[str, date], UnderlyingBar], list[dict[str, Any]]]:
    """Load Market Predictor SIP daily bars read-only and audit their adjustment basis."""
    bars_map: dict[tuple[str, date], UnderlyingBar] = {}
    provenance: list[dict[str, Any]] = []

    stock_bars_path = mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1/stock_bars.parquet"
    if stock_bars_path.exists():
        df = pd.read_parquet(
            stock_bars_path,
            columns=[
                "ticker",
                "bar_start_utc",
                "bar_end_utc",
                "available_at_utc",
                "open",
                "close",
                "price_feed",
                "adjustment",
            ],
        )
        session_dates = df["bar_start_utc"].dt.tz_convert(MARKET_TIMEZONE).dt.date
        dmin = str(session_dates.min()) if len(df) else None
        dmax = str(session_dates.max()) if len(df) else None
        adj_vals = sorted(df["adjustment"].dropna().astype(str).unique().tolist())
        feed_vals = sorted(df["price_feed"].dropna().astype(str).unique().tolist())
        provenance.append(
            _safe_file_provenance(
                stock_bars_path,
                category="sip_underlying_bars",
                source_type="alpaca_sip_daily_bars_parquet",
                clock_semantics="historical_exchange_time_diagnostic",
                date_min=dmin,
                date_max=dmax,
                row_count=int(len(df)),
                notes=(
                    "SIP daily OHLC bars for S&P 500 PIT universe. NOTE: adjustment='all' "
                    "(retrospective split/dividend total-return adjusted, not raw as-traded); "
                    "diagnostic gap coverage only until corporate actions are reconciled."
                ),
                extra={
                    "unique_tickers": int(df["ticker"].nunique()),
                    "price_feeds": feed_vals,
                    "adjustments": adj_vals,
                },
            )
        )
        for ticker, s_day, open_px, close_px, feed, adj in zip(
            df["ticker"].astype(str).tolist(),
            session_dates.tolist(),
            df["open"].tolist(),
            df["close"].tolist(),
            df["price_feed"].astype(str).tolist(),
            df["adjustment"].astype(str).tolist(),
            strict=True,
        ):
            basis = "total_return_adjusted" if adj == "all" else ("raw_as_traded" if adj == "raw" else "unknown")
            bars_map[(ticker.upper(), s_day)] = UnderlyingBar(
                ticker=ticker.upper(),
                session_date=s_day,
                open_price=float(open_px) if pd.notna(open_px) else None,
                close_price=float(close_px) if pd.notna(close_px) else None,
                price_basis=basis,  # type: ignore[arg-type]
                price_feed=feed.lower(),
                clock_semantics="historical_exchange_time_diagnostic",
            )

    raw_share_dir = mp_data / "raw/swing_initial_fit_raw_share_daily"
    raw_share_manifest = raw_share_dir / "_manifest.json"
    if raw_share_manifest.exists():
        raw_status_path = raw_share_dir / "_status.json"
        raw_status = json.loads(raw_status_path.read_text(encoding="utf-8")) if raw_status_path.exists() else {}
        provenance.append(
            _safe_file_provenance(
                raw_share_manifest,
                category="sip_underlying_bars",
                source_type="alpaca_sip_daily_raw_as_traded_units",
                clock_semantics="historical_exchange_time_diagnostic",
                date_min="2019-07-09",
                date_max="2024-05-28",
                row_count=int(raw_status.get("observed_units", 0)),
                notes=(
                    "Raw as-traded (adjustment='raw') SIP daily OHLC bars across 564 S&P 500 PIT units "
                    "(2019-07-09..2024-05-28). Requires verified corporate-action reconciliation across splits."
                ),
                extra={
                    "status": raw_status.get("status"),
                    "observed_units": raw_status.get("observed_units"),
                    "authority_sha256": file_sha256(raw_share_dir / "_authority.json")
                    if (raw_share_dir / "_authority.json").exists()
                    else None,
                },
            )
        )

    wider_raw_dir = mp_data / "research/research_lane/wider_us_universe/bars_raw"
    if wider_raw_dir.exists():
        shards = sorted(wider_raw_dir.glob("*.parquet"))
        sample_cols: list[str] = list(pd.read_parquet(shards[0]).columns) if shards else []
        provenance.append(
            {
                "category": "sip_underlying_bars",
                "path": str(wider_raw_dir),
                "exists": True,
                "sha256": json_sha256([{"file": s.name, "size": s.stat().st_size} for s in shards]),
                "size_bytes": int(sum(s.stat().st_size for s in shards)),
                "row_count": None,
                "date_range": {"min": "2018-05-29", "max": "2024-05-28"},
                "source_type": "wider_us_raw_close_only_shards",
                "clock_semantics": "historical_exchange_time_diagnostic",
                "notes": (
                    f"{len(shards)} parquet shards with columns {sample_cols}. "
                    "Contains raw close only (NO open price column -> cannot compute overnight entry open gap)."
                ),
            }
        )

    ca_checkpoint = mp_data / "raw/swing_corporate_action_sources_canonical/_checkpoint.json"
    if ca_checkpoint.exists():
        ca_meta = json.loads(ca_checkpoint.read_text(encoding="utf-8"))
        provenance.append(
            _safe_file_provenance(
                ca_checkpoint,
                category="corporate_actions",
                source_type="alpaca_corporate_actions_checkpoint",
                clock_semantics="historical_exchange_time_diagnostic",
                notes=(
                    "Corporate action audit checkpoint: accounting_eligible="
                    f"{ca_meta.get('accounting_eligible')}, absence_of_actions_proven="
                    f"{ca_meta.get('absence_of_actions_proven')}."
                ),
                extra={
                    "accounting_eligible": ca_meta.get("accounting_eligible"),
                    "absence_of_actions_proven": ca_meta.get("absence_of_actions_proven"),
                    "completed_ticker_count": len(ca_meta.get("completed_tickers", [])),
                },
            )
        )

    return bars_map, provenance


def _audit_identity_and_membership(
    mp_data: Path,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    """Audit permanent CIK IDs, S&P 500 PIT membership, wider roster spans, and XNYS calendar."""
    provenance: list[dict[str, Any]] = []
    membership_by_sec_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    membership_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    identity_by_sec_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    identity_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)

    sec_id_path = mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
    if sec_id_path.exists():
        df_id = pd.read_parquet(sec_id_path)
        provenance.append(
            _safe_file_provenance(
                sec_id_path,
                category="permanent_issuer_ids",
                source_type="sec_cik_identity_relations_parquet",
                clock_semantics="historical_exchange_time_diagnostic",
                date_min=str(df_id["effective_from_utc"].min()),
                date_max=str(df_id["effective_from_utc"].max()),
                row_count=int(len(df_id)),
                notes="Permanent CIK-to-ticker identity spans for S&P 500 PIT universe (snapshot valid through 2026-07-08).",
                extra={"unique_ciks": int(df_id["sec_cik"].nunique())},
            )
        )
        for row in df_id.itertuples(index=False):
            span = {
                "security_id": str(row.security_id),
                "ticker": str(row.ticker).upper(),
                "sec_cik": str(row.sec_cik),
                "effective_from_utc": row.effective_from_utc.to_pydatetime(),
                "effective_to_utc": (row.effective_to_utc.to_pydatetime() if pd.notna(row.effective_to_utc) else None),
            }
            identity_by_sec_id[span["security_id"]].append(span)
            composite_key = f"{span['security_id']}:ticker:{span['ticker']}"
            if composite_key != span["security_id"]:
                identity_by_sec_id[composite_key].append(span)
            identity_by_ticker[span["ticker"]].append(span)

    mem_path = mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet"
    if mem_path.exists():
        df_m = pd.read_parquet(mem_path)
        provenance.append(
            _safe_file_provenance(
                mem_path,
                category="universe_membership",
                source_type="sp500_point_in_time_membership_parquet",
                clock_semantics="provider_publication_proxy",
                date_min=str(df_m["effective_from_utc"].min()),
                date_max=str(df_m["effective_from_utc"].max()),
                row_count=int(len(df_m)),
                notes="Verified point-in-time S&P 500 membership spans (snapshot valid through 2026-07-08).",
                extra={
                    "unique_security_ids": int(df_m["security_id"].nunique()),
                    "liquidity_buckets": df_m["liquidity_bucket"].value_counts(dropna=False).to_dict(),
                },
            )
        )
        for row in df_m.itertuples(index=False):
            span = {
                "security_id": str(row.security_id),
                "ticker": str(row.ticker).upper(),
                "liquidity_bucket": str(row.liquidity_bucket),
                "market_cap_bucket": str(row.market_cap_bucket),
                "sector": str(row.sector),
                "effective_from_utc": row.effective_from_utc.to_pydatetime(),
                "effective_to_utc": (row.effective_to_utc.to_pydatetime() if pd.notna(row.effective_to_utc) else None),
            }
            membership_by_sec_id[span["security_id"]].append(span)
            membership_by_ticker[span["ticker"]].append(span)

    wider_roster = mp_data / "research/research_lane/wider_us_universe/roster_spans.parquet"
    if wider_roster.exists():
        df_r = pd.read_parquet(wider_roster)
        provenance.append(
            _safe_file_provenance(
                wider_roster,
                category="universe_membership",
                source_type="wider_us_cik_roster_spans_parquet",
                clock_semantics="historical_exchange_time_diagnostic",
                date_min=str(df_r["valid_from"].min()),
                date_max=str(df_r["valid_to"].max()),
                row_count=int(len(df_r)),
                notes="Wider US CIK-to-ticker roster spans (3,493 spans across 2016..2024).",
                extra={"unique_ciks": int(df_r["cik"].nunique())},
            )
        )

    cal = xcals.get_calendar("XNYS")
    provenance.append(
        {
            "category": "exchange_calendar",
            "path": f"python_package:exchange_calendars=={getattr(xcals, '__version__', 'unknown')}",
            "exists": True,
            "sha256": json_sha256(
                {
                    "calendar": "XNYS",
                    "version": getattr(xcals, "__version__", "unknown"),
                    "first_session": str(cal.first_session.date()),
                    "last_session": str(cal.last_session.date()),
                }
            ),
            "size_bytes": None,
            "row_count": int(len(cal.sessions)),
            "date_range": {"min": str(cal.first_session.date()), "max": str(cal.last_session.date())},
            "source_type": "exchange_calendars_xnys",
            "clock_semantics": "authoritative_exchange_schedule",
            "notes": "Authoritative XNYS regular/early-close and holiday calendar.",
        }
    )

    return membership_by_sec_id, membership_by_ticker, identity_by_sec_id, identity_by_ticker, provenance


def _resolve_dated_span(
    spans: Sequence[dict[str, Any]],
    at_utc: datetime,
    *,
    snapshot_end_utc: datetime = SP500_SNAPSHOT_COVERAGE_END_UTC,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve whether a dated span is active at `at_utc`, expired/outside, or unverified."""
    if at_utc > snapshot_end_utc:
        return "unverified_post_snapshot", None
    if not spans:
        return "missing", None
    for sp in spans:
        eff_from = sp["effective_from_utc"]
        eff_to = sp["effective_to_utc"]
        if at_utc >= eff_from and (eff_to is None or at_utc < eff_to):
            return "active", sp
    return "expired_or_outside", spans[0]


def _is_independent_issuer_snapshot(
    news_provider: str | None,
    result_data_source: str | None,
) -> bool:
    """Return True only when a coherent snapshot cites a primary issuer/regulatory confirmation source."""
    prov = (news_provider or "").strip().lower()
    src = (result_data_source or "").strip().lower()
    return prov in INDEPENDENT_ISSUER_CONFIRMATION_SOURCES or src in INDEPENDENT_ISSUER_CONFIRMATION_SOURCES


def _audit_tradingflow_earnings_cohort(
    tf_data: Path,
    membership_by_ticker: dict[str, list[dict[str, Any]]],
    identity_by_ticker: dict[str, list[dict[str, Any]]],
    bars_map: dict[tuple[str, date], UnderlyingBar],
    quotes_by_ticker_date: dict[tuple[str, date], list[OptionQuoteSnapshot]],
    spots_by_ticker_date: dict[tuple[str, date], list[UnderlyingSpotObservation]],
    vix_map: dict[date, VixObservation],
    config: FeatureConfig,
    *,
    no_quotes_reason: str,
) -> tuple[list[EventFeatureRow], list[dict[str, Any]], dict[str, Any]]:
    """Audit TradingFlow's dated Finviz earnings calendar reconciled against coherent analysis snapshots.

    Never combines independent MIN() aggregates across different snapshots, evaluates calendar FirstSeenAtUtc
    strictly against each event's actual UTC decision cutoff, and keeps third-party news snapshots without
    primary issuer/SEC confirmation explicitly marked as news_proxy_only (unverified/diagnostic).
    """
    db_path = tf_data / "tradingflow.db"
    catalog_path = tf_data / "research/evidence/catalog.db"
    provenance: list[dict[str, Any]] = []
    rows: list[EventFeatureRow] = []

    if catalog_path.exists():
        uri_cat = f"file:{catalog_path.as_posix()}?mode=ro&immutable=1"
        conn_cat = sqlite3.connect(uri_cat, uri=True)
        ds_rows = conn_cat.execute("SELECT kind, data_feed, COUNT(*) FROM datasets GROUP BY kind, data_feed").fetchall()
        conn_cat.close()
        provenance.append(
            _safe_file_provenance(
                catalog_path,
                category="tradingflow_evidence_catalog",
                source_type="sqlite_evidence_catalog_ro",
                clock_semantics="prospective_local_receipt",
                notes=(
                    "TradingFlow immutable evidence catalog (SIP bars, news revisions, "
                    "security master, corporate actions; 0 option quote datasets)."
                ),
                extra={"dataset_summary": [{"kind": k, "data_feed": f, "count": c} for k, f, c in ds_rows]},
            )
        )

    if not db_path.exists():
        return rows, provenance, {"present": False}

    db_sha = file_sha256(db_path)
    uri = f"file:{db_path.as_posix()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)

    cal_rows = conn.execute(
        """
        SELECT
            Id,
            Ticker,
            ReportDateExchange,
            ScheduledAtUtc,
            ReleaseWindow,
            MarketCapMillions,
            Provider,
            SourceArtifactSha256,
            ProviderReceivedAtUtc,
            ResultFirstSeenAtUtc,
            FirstSeenAtUtc
        FROM EarningsCalendarEvents
        ORDER BY ReportDateExchange, Ticker, Id
        """
    ).fetchall()

    snap_cols = {str(col_info[1]) for col_info in conn.execute("PRAGMA table_info(EarningsAnalysisSnapshots)").fetchall()}
    prov_expr = "NewsProvider" if "NewsProvider" in snap_cols else "NULL"
    src_expr = "ResultDataSource" if "ResultDataSource" in snap_cols else "NULL"
    hl_expr = "NewsHeadline" if "NewsHeadline" in snap_cols else "NULL"
    url_expr = "NewsUrl" if "NewsUrl" in snap_cols else "NULL"

    snap_rows = conn.execute(
        f"""
        SELECT
            EarningsEventId,
            Id,
            ResultNewsPublishedAtUtc,
            AnalyzedAtUtc,
            {prov_expr} AS NewsProvider,
            {src_expr} AS ResultDataSource,
            {hl_expr} AS NewsHeadline,
            {url_expr} AS NewsUrl
        FROM EarningsAnalysisSnapshots
        ORDER BY EarningsEventId, AnalyzedAtUtc, Id
        """
    ).fetchall()
    conn.close()

    snaps_by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sr in snap_rows:
        snaps_by_event[str(sr[0])].append(
            {
                "id": str(sr[1]),
                "pub_utc": parse_utc_timestamp(sr[2]),
                "analyzed_utc": parse_utc_timestamp(sr[3]),
                "news_provider": str(sr[4]) if sr[4] is not None else None,
                "result_data_source": str(sr[5]) if sr[5] is not None else None,
                "headline": str(sr[6]) if sr[6] is not None else "",
                "url": str(sr[7]) if sr[7] is not None else "",
            }
        )

    dates_all = [r[2] for r in cal_rows if r[2]]
    seen_by_prior_close = 0
    seen_after_prior_close_by_cutoff = 0
    seen_after_cutoff_or_missing = 0
    reconciled_coherent_total = 0
    reconciled_independent_total = 0
    reconciled_proxy_only_total = 0
    unconfirmed_calendar_only = 0
    earlier_null_news_snap_events = 0

    cal = xcals.get_calendar("XNYS")
    for r in cal_rows:
        (
            ev_id,
            ticker,
            report_date_str,
            scheduled_utc_raw,
            release_window,
            mcap_m,
            provider,
            src_sha,
            provider_rcvd_raw,
            result_first_seen_raw,
            first_seen_raw,
        ) = r

        ticker_up = str(ticker).upper().strip()
        rep_day = date.fromisoformat(str(report_date_str))
        sched_utc = parse_utc_timestamp(scheduled_utc_raw)
        cal_first_seen_utc = parse_utc_timestamp(first_seen_raw)

        ev_all_snaps = snaps_by_event.get(str(ev_id), [])
        news_snaps = [s for s in ev_all_snaps if s["pub_utc"] is not None]

        if news_snaps:
            reconciled_coherent_total += 1
            all_analyzed_times = [s["analyzed_utc"] for s in ev_all_snaps if s["analyzed_utc"] is not None]
            news_analyzed_times = [s["analyzed_utc"] for s in news_snaps if s["analyzed_utc"] is not None]
            if all_analyzed_times and news_analyzed_times and min(all_analyzed_times) < min(news_analyzed_times):
                earlier_null_news_snap_events += 1

            earliest_pub_utc = min(s["pub_utc"] for s in news_snaps)
            mapped_entry, _ = map_release_timestamp_to_entry_session(earliest_pub_utc)
            if mapped_entry is not None:
                entry_day = mapped_entry
            else:
                entry_day = (
                    rep_day
                    if is_xnys_session(rep_day)
                    else pd.Timestamp(cal.date_to_session(pd.Timestamp(rep_day), direction="next")).date()
                )
            first_rel_utc = earliest_pub_utc
        else:
            unconfirmed_calendar_only += 1
            rep_ts = pd.Timestamp(rep_day)
            if release_window == "AfterMarketClose":
                if bool(cal.is_session(rep_ts)):
                    entry_day = pd.Timestamp(cal.next_session(rep_ts)).date()
                else:
                    entry_day = pd.Timestamp(cal.date_to_session(rep_ts, direction="next")).date()
            else:
                entry_day = rep_day if bool(cal.is_session(rep_ts)) else pd.Timestamp(cal.date_to_session(rep_ts, direction="next")).date()
            first_rel_utc = sched_utc or datetime(rep_day.year, rep_day.month, rep_day.day, 20, 0, tzinfo=UTC)

        win = (
            resolve_overnight_window(
                entry_day,
                option_window_minutes=config.option_window_minutes,
                decision_cutoff_offset_minutes=config.decision_cutoff_offset_minutes,
                closing_anchor_offset_seconds=config.closing_anchor_offset_seconds,
            )
            if is_xnys_session(entry_day)
            else None
        )

        cal_avail_by_prior_close = cal_first_seen_utc is not None and win is not None and cal_first_seen_utc <= win.prior_session_close_utc
        cal_avail_by_cutoff = cal_first_seen_utc is not None and win is not None and cal_first_seen_utc <= win.decision_cutoff_utc
        if cal_avail_by_prior_close:
            seen_by_prior_close += 1
        elif cal_avail_by_cutoff:
            seen_after_prior_close_by_cutoff += 1
        else:
            seen_after_cutoff_or_missing += 1

        # Build coherent per-snapshot revisions (published_at_utc, analyzed_utc receipt, and source from the SAME row)
        revs: tuple[HeadlineRevision, ...] = tuple(
            HeadlineRevision(
                revision_id=s["id"],
                published_at_utc=s["pub_utc"],
                updated_at_utc=None,
                local_receipt_utc=s["analyzed_utc"],
                confirms_earnings_release=_is_independent_issuer_snapshot(s["news_provider"], s["result_data_source"]),
                headline=s["headline"],
                source=s["result_data_source"] or s["news_provider"] or "",
            )
            for s in sorted(news_snaps, key=lambda x: (x["pub_utc"], x["id"]))
        )

        if news_snaps:
            any_independent = any(rv.confirms_earnings_release for rv in revs)
            if any_independent:
                reconciled_independent_total += 1
                if cal_avail_by_cutoff:
                    confirmed = True
                    confirm_utc = None  # evaluated causally at revision level
                    clock_sem = "prospective_local_receipt"
                    rel_basis = "independent_issuer_confirmation"
                    ev_local_rcpt = None
                    catalyst_src = f"tradingflow_reconciled_independent_{provider or 'issuer'}"
                elif cal_first_seen_utc is not None and win is not None and cal_first_seen_utc > win.decision_cutoff_utc:
                    confirmed = True
                    confirm_utc = None
                    clock_sem = "prospective_local_receipt"
                    rel_basis = "independent_issuer_confirmation"
                    # Calendar row arrived strictly after decision cutoff -> enforce post-cutoff envelope floor
                    ev_local_rcpt = max(first_rel_utc, cal_first_seen_utc)
                    catalyst_src = f"tradingflow_post_cutoff_calendar_{provider or 'issuer'}"
                else:
                    confirmed = False
                    confirm_utc = None
                    clock_sem = "provider_publication_proxy"
                    rel_basis = "calendar_only_unconfirmed"
                    ev_local_rcpt = None
                    catalyst_src = f"tradingflow_unverified_calendar_clock_{provider or 'issuer'}"
            else:
                reconciled_proxy_only_total += 1
                confirmed = False
                confirm_utc = None
                clock_sem = "provider_publication_proxy"
                rel_basis = "news_proxy_only"
                ev_local_rcpt = None
                catalyst_src = (
                    f"tradingflow_news_proxy_{provider or 'alpaca'}"
                    if cal_avail_by_cutoff
                    else f"tradingflow_backfilled_news_proxy_{provider or 'alpaca'}"
                )
        else:
            confirmed = False
            confirm_utc = None
            clock_sem = "provider_publication_proxy"
            rel_basis = "calendar_only_unconfirmed"
            ev_local_rcpt = None
            catalyst_src = "tradingflow_finviz_calendar_unconfirmed"

        # Verify permanent CIK identity & dated XNYS membership honestly (never fabricate!)
        id_state, id_span = _resolve_dated_span(identity_by_ticker.get(ticker_up, ()), first_rel_utc)
        if id_state == "active" and id_span is not None:
            issuer_id = f"cik:{id_span['sec_cik']}"
            issuer_id_status = "verified_permanent_id"
        elif id_state == "expired_or_outside":
            issuer_id = f"unverified_ticker:{ticker_up}"
            issuer_id_status = "expired_identity_mapping"
        else:
            issuer_id = f"unverified_ticker:{ticker_up}"
            issuer_id_status = "unverified_ticker_only"

        mem_state, _ = _resolve_dated_span(membership_by_ticker.get(ticker_up, ()), first_rel_utc)
        if mem_state == "active":
            mem_status = "verified_member"
            is_member = True
        elif mem_state == "expired_or_outside":
            mem_status = "expired_membership_span"
            is_member = False
        else:
            mem_status = "unverified_membership"
            is_member = False

        event = EarningsEvent(
            event_id=f"tf:{ev_id}",
            issuer_id=issuer_id,
            ticker=ticker_up,
            entry_session_date=entry_day,
            first_public_release_utc=first_rel_utc,
            issuer_confirmation_utc=confirm_utc,
            catalyst_source=catalyst_src,
            clock_semantics=clock_sem,  # type: ignore[arg-type]
            local_receipt_utc=ev_local_rcpt,
            liquidity_bucket=_bucket_market_cap_millions(mcap_m),
            is_xnys_member=is_member,
            is_confirmed_release=confirmed,
            issuer_id_status=issuer_id_status,  # type: ignore[arg-type]
            membership_status=mem_status,  # type: ignore[arg-type]
            release_confirmation_basis=rel_basis,  # type: ignore[arg-type]
            revisions=revs,
            input_provenance_sha256=str(src_sha or db_sha),
        )

        if win is not None:
            prior_bar = bars_map.get((ticker_up, win.prior_session_date))
            entry_bar = bars_map.get((ticker_up, win.entry_session_date))
            vix_obs = vix_map.get(win.prior_session_date)
            ev_quotes = quotes_by_ticker_date.get((ticker_up, win.prior_session_date), ())
            ev_spots = spots_by_ticker_date.get((ticker_up, win.prior_session_date), ())
        else:
            prior_bar = None
            entry_bar = None
            vix_obs = None
            ev_quotes = ()
            ev_spots = ()

        rows.append(
            build_event_feature_row(
                event,
                prior_bar=prior_bar,
                entry_bar=entry_bar,
                option_quotes=ev_quotes,
                spot_observations=ev_spots,
                corporate_actions=(),
                vix_observation=vix_obs,
                config=config,
                no_quotes_reason=no_quotes_reason,
            )
        )

    calendar_audit = {
        "calendar_rows": len(cal_rows),
        "first_seen_before_or_at_prior_close_utc": seen_by_prior_close,
        "first_seen_after_prior_close_up_to_cutoff_utc": seen_after_prior_close_by_cutoff,
        "first_seen_before_or_at_decision_cutoff_utc": seen_by_prior_close + seen_after_prior_close_by_cutoff,
        "first_seen_after_decision_cutoff_or_missing_utc": seen_after_cutoff_or_missing,
        "reconciled_with_coherent_news_snapshot_total": reconciled_coherent_total,
        "reconciled_with_independent_issuer_source_total": reconciled_independent_total,
        "reconciled_third_party_news_proxy_only_total": reconciled_proxy_only_total,
        "unconfirmed_calendar_only": unconfirmed_calendar_only,
        "events_with_earlier_null_news_snapshot_than_first_news_snapshot": earlier_null_news_snap_events,
        "independent_issuer_sources_recognized": sorted(INDEPENDENT_ISSUER_CONFIRMATION_SOURCES),
        "reconciliation_coverage_status": (
            "independent_issuer_evidence_present" if reconciled_independent_total > 0 else "partial_backfilled_third_party_news_proxy_only"
        ),
        "reconciliation_notes": (
            "Calendar FirstSeenAtUtc is compared strictly in UTC against each event's XNYS decision_cutoff_utc. "
            "Snapshots are evaluated coherently per row (no independent MIN across snapshots). "
            "Third-party aggregator snapshots (alpaca/finviz) without primary issuer/SEC evidence remain news_proxy_only."
        ),
    }

    provenance.append(
        _safe_file_provenance(
            db_path,
            category="earnings_calendar_and_reconciliation",
            source_type="tradingflow_sqlite_finviz_calendar_and_snapshots",
            clock_semantics="prospective_local_receipt",
            date_min=min(dates_all) if dates_all else None,
            date_max=max(dates_all) if dates_all else None,
            row_count=len(cal_rows),
            notes=(
                "TradingFlow dated Finviz earnings calendar reconciled coherently per snapshot row. "
                "Third-party news proxies stay unverified/diagnostic; identity/membership unverified after 2026-07-08."
            ),
            extra={
                **calendar_audit,
                "release_window_counts": dict(Counter(str(r[4]) for r in cal_rows)),
            },
            precomputed_sha256=db_sha,
        )
    )

    return rows, provenance, {"present": True, **calendar_audit}


def _audit_mp_sp500_earnings_cohort(
    mp_data: Path,
    membership_by_sec_id: dict[str, list[dict[str, Any]]],
    identity_by_sec_id: dict[str, list[dict[str, Any]]],
    bars_map: dict[tuple[str, date], UnderlyingBar],
    quotes_by_ticker_date: dict[tuple[str, date], list[OptionQuoteSnapshot]],
    spots_by_ticker_date: dict[tuple[str, date], list[UnderlyingSpotObservation]],
    vix_map: dict[date, VixObservation],
    config: FeatureConfig,
    *,
    no_quotes_reason: str,
) -> tuple[list[EventFeatureRow], list[dict[str, Any]], dict[str, Any]]:
    """Audit Market Predictor S&P 500 direct-issuer earnings news proxy (2019-07-09 .. 2026-07-08)."""
    provenance: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    for yf_name, yf_clock, yf_note in [
        (
            "sp500_earnings_calendar_yfinance_20260708.csv",
            "retrospective_download_timestamp",
            "Single-date yfinance snapshot fetched 2026-07-08 covering 2026-04-16..2026-09-29; not a historical point-in-time calendar.",
        ),
        (
            "sp500_upcoming_earnings_calendar_yfinance_20260708.csv",
            "provider_publication_proxy",
            "Upcoming S&P 500 earnings schedule fetched 2026-07-08 for 2026-07-09..2026-09-29.",
        ),
    ]:
        yp = mp_data / "external/earnings" / yf_name
        if yp.exists():
            ydf = pd.read_csv(yp)
            edates = ydf["earnings_date"].dropna().astype(str)
            provenance.append(
                _safe_file_provenance(
                    yp,
                    category="earnings_calendar_snapshot",
                    source_type="yfinance_earnings_csv",
                    clock_semantics=yf_clock,
                    date_min=str(edates.min()) if len(edates) else None,
                    date_max=str(edates.max()) if len(edates) else None,
                    row_count=int(len(ydf)),
                    notes=yf_note,
                )
            )

    for rel, label in [
        ("research/issuer_event_family_20190709_20210708_v2/family_events.parquet", "issuer_event_family_2019_2021"),
        ("research/issuer_event_family_20210709_20260708_v2/family_events.parquet", "issuer_event_family_2021_2026"),
    ]:
        p = mp_data / rel
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        earn = df[df["event_family"] == "earnings"].copy()
        sha = file_sha256(p)
        earn["__source_sha256"] = sha
        earn["__source_label"] = label
        provenance.append(
            _safe_file_provenance(
                p,
                category="issuer_earnings_releases",
                source_type="alpaca_news_direct_issuer_earnings_parquet",
                clock_semantics="provider_publication_proxy",
                date_min=str(earn["published_at_utc"].min()) if len(earn) else None,
                date_max=str(earn["published_at_utc"].max()) if len(earn) else None,
                row_count=int(len(earn)),
                notes=(
                    f"Direct-issuer Alpaca earnings headline proxy ({len(earn)} earnings rows of {len(df)} total; "
                    "production_eligible=False, issuer_anchored_title_rule, NOT reconciled to a dated earnings calendar)."
                ),
                extra={
                    "total_family_rows": int(len(df)),
                    "unique_security_ids": int(earn["security_id"].nunique()),
                    "production_eligible_rows": int(earn["production_eligible"].sum()),
                },
                precomputed_sha256=sha,
            )
        )
        frames.append(earn)

    for rel, src_type, note, filter_202 in [
        (
            "research/research_lane/wider_us_universe/wider_8k_events.parquet",
            "sec_edgar_8k_item_2_02_parquet",
            "SEC EDGAR 8-K filings (2018-01-02..2024-05-29); Item 2.02 identifies earnings releases on regulator acceptance clock.",
            True,
        ),
        (
            "external/sec_filings_20190709_20260708_v1/filing_events.parquet",
            "sec_edgar_sp500_filings_parquet",
            (
                "S&P 500 SEC filings (689,467 rows, 2019-07-09..2026-07-08); "
                "accepted_at_utc + 5m safety lag proxy, retrospective first_seen_at_utc=2026-08-02."
            ),
            False,
        ),
    ]:
        sp = mp_data / rel
        if sp.exists():
            if filter_202:
                sdf = pd.read_parquet(sp, columns=["security_id", "item_codes", "accepted_at_utc"])
                sub = sdf[sdf["item_codes"].astype(str).str.contains("2.02", na=False)]
                dmin = str(sub["accepted_at_utc"].min()) if len(sub) else None
                dmax = str(sub["accepted_at_utc"].max()) if len(sub) else None
                provenance.append(
                    _safe_file_provenance(
                        sp,
                        category="sec_earnings_filings",
                        source_type=src_type,
                        clock_semantics="historical_exchange_time_diagnostic",
                        date_min=dmin,
                        date_max=dmax,
                        row_count=int(len(sub)),
                        notes=note,
                        extra={
                            "total_8k_rows": int(len(sdf)),
                            "item_2_02_rows": int(len(sub)),
                            "unique_security_ids_item_2_02": int(sub["security_id"].nunique()),
                        },
                    )
                )
            else:
                sdf = pd.read_parquet(sp, columns=["sec_cik", "accepted_at_utc"])
                dmin = str(sdf["accepted_at_utc"].min()) if len(sdf) else None
                dmax = str(sdf["accepted_at_utc"].max()) if len(sdf) else None
                provenance.append(
                    _safe_file_provenance(
                        sp,
                        category="sec_earnings_filings",
                        source_type=src_type,
                        clock_semantics="provider_publication_proxy",
                        date_min=dmin,
                        date_max=dmax,
                        row_count=int(len(sdf)),
                        notes=note,
                        extra={"unique_ciks": int(sdf["sec_cik"].nunique())},
                    )
                )

    if not frames:
        return (
            [],
            provenance,
            {
                "raw_earnings_rows": 0,
                "dedup_episodes": 0,
                "calendar_denominator_status": "missing_historical_dated_earnings_calendar",
            },
        )

    all_earn = pd.concat(frames, ignore_index=True)
    raw_count = int(len(all_earn))

    grouped: dict[tuple[str, date, str], list[dict[str, Any]]] = defaultdict(list)
    cal = xcals.get_calendar("XNYS")

    for rec in all_earn.to_dict(orient="records"):
        pub_utc = ensure_utc(pd.Timestamp(rec["published_at_utc"]).to_pydatetime())
        avail_utc = ensure_utc(pd.Timestamp(rec["feature_available_at_utc"]).to_pydatetime())
        entry_day, cls_tag = map_release_timestamp_to_entry_session(pub_utc)
        if entry_day is None:
            ny_day = pd.Timestamp(pub_utc).tz_convert(MARKET_TIMEZONE).date()
            entry_day = (
                ny_day if is_xnys_session(ny_day) else pd.Timestamp(cal.date_to_session(pd.Timestamp(ny_day), direction="next")).date()
            )
        sec_id = str(rec["security_id"])
        ticker = str(rec["ticker"]).upper()
        grouped[(sec_id, entry_day, cls_tag)].append(
            {
                "family_event_id": str(rec["family_event_id"]),
                "ticker": ticker,
                "pub_utc": pub_utc,
                "avail_utc": avail_utc,
                "matched_text": str(rec.get("matched_text", "")),
                "source_family": str(rec.get("source_family", "alpaca")),
                "production_eligible": bool(rec.get("production_eligible", False)),
                "availability_policy": str(rec.get("availability_policy", "provider_publication_proxy")),
                "source_sha256": str(rec["__source_sha256"]),
            }
        )

    rows: list[EventFeatureRow] = []
    for sec_id, entry_day, cls_tag in sorted(grouped.keys()):
        items = sorted(grouped[(sec_id, entry_day, cls_tag)], key=lambda x: (x["pub_utc"], x["family_event_id"]))
        first_item = items[0]
        ticker_up = first_item["ticker"]

        # Only rows explicitly marked production_eligible with non-proxy policy could confirm independently
        revs = tuple(
            HeadlineRevision(
                revision_id=it["family_event_id"],
                published_at_utc=it["pub_utc"],
                updated_at_utc=it["avail_utc"] if it["avail_utc"] > it["pub_utc"] else None,
                confirms_earnings_release=bool(it["production_eligible"] and it["availability_policy"] != "provider_publication_proxy"),
                headline=it["matched_text"],
                source=it["source_family"],
            )
            for it in items
        )
        any_independent_confirm = any(rv.confirms_earnings_release for rv in revs)

        # Membership check (missing span -> unverified_membership, NEVER assumed True!)
        mem_state, mem_span = _resolve_dated_span(membership_by_sec_id.get(sec_id, ()), first_item["pub_utc"])
        if mem_state == "active" and mem_span is not None:
            liq_bucket = mem_span["liquidity_bucket"]
            mem_status = "verified_member"
            is_member = True
        elif mem_state == "expired_or_outside" and mem_span is not None:
            liq_bucket = mem_span["liquidity_bucket"]
            mem_status = "expired_membership_span"
            is_member = False
        else:
            liq_bucket = "unknown"
            mem_status = "unverified_membership"
            is_member = False

        # Permanent CIK identity check against sec_identity_relations.parquet
        id_state, id_span = _resolve_dated_span(identity_by_sec_id.get(sec_id, ()), first_item["pub_utc"])
        if id_state == "active" and id_span is not None:
            resolved_issuer_id = f"cik:{id_span['sec_cik']}"
            issuer_id_status = "verified_permanent_id"
        elif id_state == "expired_or_outside":
            resolved_issuer_id = sec_id
            issuer_id_status = "expired_identity_mapping"
        else:
            resolved_issuer_id = sec_id
            issuer_id_status = "missing_identity_mapping"

        event = EarningsEvent(
            event_id=f"mp:{sec_id}:{entry_day.isoformat()}:{cls_tag}",
            issuer_id=resolved_issuer_id,
            ticker=ticker_up,
            entry_session_date=entry_day,
            first_public_release_utc=first_item["pub_utc"],
            issuer_confirmation_utc=first_item["avail_utc"] if any_independent_confirm else None,
            catalyst_source=f"mp_alpaca_issuer_family_{first_item['source_family']}",
            clock_semantics="provider_publication_proxy",
            liquidity_bucket=liq_bucket,
            is_xnys_member=is_member,
            is_confirmed_release=any_independent_confirm,
            issuer_id_status=issuer_id_status,  # type: ignore[arg-type]
            membership_status=mem_status,  # type: ignore[arg-type]
            release_confirmation_basis=("independent_issuer_confirmation" if any_independent_confirm else "news_proxy_only"),
            revisions=revs,
            input_provenance_sha256=first_item["source_sha256"],
        )

        if is_xnys_session(entry_day):
            win = resolve_overnight_window(
                entry_day,
                option_window_minutes=config.option_window_minutes,
                decision_cutoff_offset_minutes=config.decision_cutoff_offset_minutes,
                closing_anchor_offset_seconds=config.closing_anchor_offset_seconds,
            )
            prior_bar = bars_map.get((ticker_up, win.prior_session_date))
            entry_bar = bars_map.get((ticker_up, win.entry_session_date))
            vix_obs = vix_map.get(win.prior_session_date)
            ev_quotes = quotes_by_ticker_date.get((ticker_up, win.prior_session_date), ())
            ev_spots = spots_by_ticker_date.get((ticker_up, win.prior_session_date), ())
        else:
            prior_bar = None
            entry_bar = None
            vix_obs = None
            ev_quotes = ()
            ev_spots = ()

        rows.append(
            build_event_feature_row(
                event,
                prior_bar=prior_bar,
                entry_bar=entry_bar,
                option_quotes=ev_quotes,
                spot_observations=ev_spots,
                corporate_actions=(),
                vix_observation=vix_obs,
                config=config,
                no_quotes_reason=no_quotes_reason,
            )
        )

    meta = {
        "raw_earnings_rows": raw_count,
        "dedup_episodes": len(rows),
        "calendar_denominator_status": "missing_historical_dated_earnings_calendar_news_proxy_only",
        "calendar_denominator_notes": (
            "No historical point-in-time earnings calendar exists for 2019-07-09..2026-07-08; "
            "issuer_event_family rows are Alpaca headline regex proxies (production_eligible=False) "
            "and represent diagnostic proxy coverage rather than evidence-qualified executable events."
        ),
    }
    return rows, provenance, meta


def _summarize_rows(rows: list[EventFeatureRow]) -> dict[str, Any]:
    """Build exact coverage denominators separating diagnostic coverage from evidence-qualified executable arms."""
    total = len(rows)
    intersections = {
        "total_events": total,
        # Diagnostic coverage (window/gap/VIX presence regardless of proxy confirmation or unverified membership)
        "diagnostic_overnight_window": sum(1 for r in rows if r.diagnostic_overnight_window),
        "diagnostic_gap_covered": sum(1 for r in rows if r.diagnostic_gap_covered),
        "diagnostic_vix_covered": sum(1 for r in rows if r.diagnostic_vix_covered),
        "diagnostic_gap_and_vix_covered": sum(1 for r in rows if r.diagnostic_gap_and_vix_covered),
        # Independent source validity counts
        "valid_sip_gap_independent": sum(1 for r in rows if r.gap_status == "valid"),
        "valid_raw_option_straddle_independent": sum(1 for r in rows if r.options_status == "valid"),
        "valid_prior_vix_vix3m_independent": sum(1 for r in rows if r.vix_status == "valid"),
        # Evidence-qualified executable arms (require verified membership, permanent ID, confirmed release, valid clocks)
        "eligible_overnight_window": sum(1 for r in rows if r.event_status == "eligible_window"),
        "eligible_arm_a_baseline": sum(1 for r in rows if r.eligible_arm_a),
        "eligible_arm_b_options_common": sum(1 for r in rows if r.eligible_arm_b),
        "eligible_arm_c_vix_common": sum(1 for r in rows if r.eligible_arm_c),
        "eligible_arm_d_four_arm_intersection": sum(1 for r in rows if r.eligible_arm_d),
    }

    def _group_breakdown(key_fn: Any) -> dict[str, dict[str, int]]:
        buckets: dict[str, dict[str, int]] = {}
        for r in rows:
            k = str(key_fn(r))
            if k not in buckets:
                buckets[k] = {
                    "total": 0,
                    "diag_overnight": 0,
                    "diag_gap_vix": 0,
                    "eligible_window": 0,
                    "arm_a": 0,
                    "arm_b": 0,
                    "arm_c": 0,
                    "arm_d": 0,
                }
            b = buckets[k]
            b["total"] += 1
            if r.diagnostic_overnight_window:
                b["diag_overnight"] += 1
            if r.diagnostic_gap_and_vix_covered:
                b["diag_gap_vix"] += 1
            if r.event_status == "eligible_window":
                b["eligible_window"] += 1
            if r.eligible_arm_a:
                b["arm_a"] += 1
            if r.eligible_arm_b:
                b["arm_b"] += 1
            if r.eligible_arm_c:
                b["arm_c"] += 1
            if r.eligible_arm_d:
                b["arm_d"] += 1
        return dict(sorted(buckets.items()))

    return {
        "intersections": intersections,
        "status_counts": {
            "membership_status": dict(sorted(Counter(r.membership_status for r in rows).items())),
            "issuer_id_status": dict(sorted(Counter(r.issuer_id_status for r in rows).items())),
            "release_confirmation_basis": dict(sorted(Counter(r.release_confirmation_basis for r in rows).items())),
            "event_status": dict(sorted(Counter(r.event_status for r in rows).items())),
            "gap_status": dict(sorted(Counter(r.gap_status for r in rows).items())),
            "options_status": dict(sorted(Counter(r.options_status for r in rows).items())),
            "vix_status": dict(sorted(Counter(r.vix_status for r in rows).items())),
            "row_status": dict(sorted(Counter(r.row_status for r in rows).items())),
        },
        "by_month": _group_breakdown(lambda r: r.entry_session_date[:7]),
        "by_liquidity_bucket": _group_breakdown(lambda r: r.liquidity_bucket),
        "by_catalyst_source": _group_breakdown(lambda r: r.catalyst_source),
    }


def _select_real_traces(
    mp_rows: list[EventFeatureRow],
    tf_rows: list[EventFeatureRow],
) -> dict[str, Any]:
    """Select concrete, reproducible real traces from local archives for Codex independent review."""
    mp_diag_gap_vix = next(
        (
            r
            for r in mp_rows
            if r.diagnostic_gap_and_vix_covered
            and r.membership_status == "verified_member"
            and r.issuer_id_status == "verified_permanent_id"
            and r.entry_session_date <= "2024-05-28"
        ),
        None,
    )
    mp_missing_membership = next(
        (r for r in mp_rows if r.membership_status == "unverified_membership"),
        None,
    )
    mp_expired_membership = next(
        (r for r in mp_rows if r.membership_status == "expired_membership_span"),
        None,
    )
    mp_rejected_intraday = next(
        (r for r in mp_rows if r.event_status == "release_at_or_after_entry_open" and r.entry_session_date <= "2024-05-28"),
        None,
    )
    tf_news_proxy_unverified = next(
        (
            r
            for r in tf_rows
            if r.diagnostic_overnight_window
            and r.release_confirmation_basis == "news_proxy_only"
            and r.membership_status == "unverified_membership"
        ),
        None,
    )
    tf_unconfirmed = next(
        (r for r in tf_rows if r.event_status == "unconfirmed_release"),
        None,
    )
    return {
        "sp500_real_diagnostic_gap_vix_proxy_only_options_blocked": (mp_diag_gap_vix.to_dict() if mp_diag_gap_vix else None),
        "sp500_real_rejected_missing_membership": (mp_missing_membership.to_dict() if mp_missing_membership else None),
        "sp500_real_rejected_expired_membership": (mp_expired_membership.to_dict() if mp_expired_membership else None),
        "sp500_real_rejected_intraday_release": (mp_rejected_intraday.to_dict() if mp_rejected_intraday else None),
        "tradingflow_real_news_proxy_unverified_membership_and_missing_sip": (
            tf_news_proxy_unverified.to_dict() if tf_news_proxy_unverified else None
        ),
        "tradingflow_real_rejected_unconfirmed_calendar": (tf_unconfirmed.to_dict() if tf_unconfirmed else None),
    }


def build_quote_capture_specification() -> str:
    """Return the precise raw option quote capture specification required to unblock Arm B / Arm D."""
    lines = [
        "# Raw Pre-Release Option Quote Capture Specification",
        "",
        (
            "**Status:** Blocked Quote Cohort within surveyed local roots "
            "(`0` qualified raw two-sided option quote archives found in surveyed directories).  "
        ),
        (
            "**Why blocked:** Discovered local OPRA archives (`option_chain.parquet`, `options_metrics.parquet`) store derived summaries "
            "built from `5Min` option trade bars (15-minute closing window, 300s spot skew, DTE `[2, 35]`) and `1Day` VWAP proxies. "
            "Per `PLAN.md` §1.2–1.3 and §1.6, neither trade bars nor daily VWAP proxies may substitute for genuine as-of two-sided quotes."
        ),
        "",
        "## 1. Capture Trigger and Universe Scope",
        (
            "- Start from a **dated, prospectively captured earnings calendar** reconciled against primary issuer releases "
            "(all eligible issuers on the target universe, never filtered to tickers known to have liquid options)."
        ),
        (
            "- Bind every issuer to a dated **permanent issuer/security ID** (e.g., CIK) and dated "
            "**XNYS/universe membership** valid as of the event date."
        ),
        (
            "- Capture quotes on the **prior XNYS regular session** for every issuer scheduled to report between "
            "`prior_session_close_utc` and `next_session_open_utc`, plus a safety buffer for unscheduled releases."
        ),
        (
            "- Record **negative coverage** explicitly (`no_listed_options`, `no_qualifying_expiry_1_to_14d`, "
            "`empty_closing_window_quotes`, `provider_error`) so the denominator remains complete."
        ),
        "",
        "## 2. Predetermined Closing Anchor & Clock Semantics",
        (
            "- **Window:** Last 5 minutes of the preceding XNYS regular session: `[prior_session_close_utc - 5m, prior_session_close_utc]` "
            "(`12:55–13:00` New York on early-close sessions, `15:55–16:00` New York on regular sessions)."
        ),
        (
            "- **Predetermined closing anchor:** Exact XNYS session close (`prior_session_close_utc`, or predeclared offset inside the "
            "5-minute window). Both call and put quote timestamps and synchronized underlying spot timestamp must be "
            "within `<= 60` seconds of this predetermined anchor and mutually within `<= 60` seconds of each other."
        ),
        (
            "- **Strict pre-release invariant:** Every captured option quote timestamp and synchronized underlying spot timestamp must "
            "satisfy `quote_timestamp_utc < first_public_release_utc` and `spot_timestamp_utc < first_public_release_utc`. If the release "
            "coincides with the close, quotes at exact close are rejected; only quotes strictly before close qualify."
        ),
        (
            "- **Prospective local receipts:** Persist both `exchange_quote_timestamp_utc` and non-null `local_receipt_utc` "
            "(plus bar/VIX availability timestamps), requiring `quote_timestamp_utc <= local_receipt_utc <= decision_cutoff_utc`. "
            "Never stamp a retrospective download time as an as-of receipt."
        ),
        "",
        "## 3. Required Contract & Quote Schema (Parquet / JSONL + SHA-256 Manifest)",
        "| Field | Type | Requirement |",
        "| --- | --- | --- |",
        "| `contract_symbol` | string | Standard OCC contract symbol |",
        "| `underlying_issuer_id` | string | Permanent issuer/security ID (e.g., `cik:0000320193`) |",
        "| `underlying_ticker` | string | As-traded ticker on `prior_session_date` |",
        (
            "| `expiration_date` | date | Strict filter: "
            "`entry_session_date < expiration_date <= entry_session_date + 14 calendar days` |"
        ),
        '| `option_type` | enum | `"call"` or `"put"` |',
        "| `strike` | float64 | Unadjusted as-traded contract strike |",
        "| `multiplier` | int32 | Must equal `100` |",
        "| `is_standard` | bool | Must be `true` |",
        "| `is_adjusted` | bool | Must be `false` |",
        "| `quote_timestamp_utc` | timestamp[us, UTC] | OPRA quote timestamp |",
        "| `local_receipt_utc` | timestamp[us, UTC] | Collector receive timestamp (required in prospective mode) |",
        "| `bid` | float64 | Positive, finite bid price (`bid > 0`) |",
        "| `ask` | float64 | Positive, finite ask price (`ask >= bid`, uncrossed) |",
        "| `bid_size` | int32 | Displayed bid contract size (`bid_size > 0`) |",
        "| `ask_size` | int32 | Displayed ask contract size (`ask_size > 0`) |",
        '| `source_type` | enum | Must be `"raw_two_sided_quote"` |',
        "| `raw_payload_sha256` | string | SHA-256 of immutable transport response bytes |",
        "",
        "## 4. Synchronized Underlying Spot & Corporate Action Companion Capture",
        (
            "- Capture raw, as-traded SIP NBBO midpoint / spot quotes (`sip_spot_quote`) with `ticker`, `issuer_id`, "
            '`spot_timestamp_utc`, `spot_price`, `local_receipt_utc`, `price_basis="raw_as_traded"`, and `raw_payload_sha256`.'
        ),
        (
            "- Capture verified SIP `prior_session_date` raw close, `entry_session_date` raw open "
            "(with `open_available_at_utc <= decision_cutoff_utc`), and reconciled intervening corporate actions "
            "(`ex_date` in `(prior_session_date, entry_session_date]`) before computing `signed_gap`."
        ),
        "",
    ]
    return "\n".join(lines)


def render_coverage_markdown(report: dict[str, Any]) -> str:
    """Render an auditable Markdown summary separating diagnostic coverage from evidence-qualified arms."""
    qa = report["quote_cohort_assessment"]
    tf_meta = report.get("cohort_metadata", {}).get("tradingflow_finviz_calendar_20260616_20261116", {})
    lines: list[str] = [
        "# Milestone 1 Offline Coverage Audit Report",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Feature Config SHA-256:** `{report['config_sha256']}`",
        f"- **Quote Cohort Status (Surveyed Roots):** `{qa['quote_cohort_status']}`",
        f"- **Survey Completeness:** `{qa['survey_completeness']}` "
        f"(`{qa['inspected_tabular_file_count']}` tabular files inspected, "
        f"`{len(qa.get('unreadable_files', []))}` unreadable, "
        f"`{len(qa.get('skipped_directories_encountered', []))}` skipped subdirs, "
        f"`{len(qa.get('uninspected_boundaries', []))}` uninspected sibling boundaries)",
        f"- **Qualified Raw Option Quote Archives Found:** `{qa['raw_two_sided_option_quote_archives_found']}`",
        f"- **Scope Disclaimer:** {qa['scope_disclaimer']}",
        "",
        "## 1. Diagnostic Coverage vs Evidence-Qualified Executable Arms",
        "",
        "| Cohort | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B (Options) | Arm C (VIX) | Arm D (All 4) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cohort_name, summary in report["cohorts"].items():
        ix = summary["intersections"]
        lines.append(
            f"| `{cohort_name}` | {ix['total_events']} | {ix['diagnostic_overnight_window']} | "
            f"{ix['diagnostic_gap_and_vix_covered']} | {ix['eligible_overnight_window']} | "
            f"{ix['eligible_arm_a_baseline']} | {ix['eligible_arm_b_options_common']} | "
            f"{ix['eligible_arm_c_vix_common']} | {ix['eligible_arm_d_four_arm_intersection']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Remaining Data Blockers (Why Executable Arms Are 0)",
            "",
        ]
    )
    for reason in qa["blocking_reasons"]:
        lines.append(f"- **Option Quotes:** {reason}")
    lines.append(
        "- **Historical Earnings Calendar & Confirmation (2019–2026-07):** Market Predictor `issuer_event_family` rows are "
        "`provider_publication_proxy` headline regex matches (`production_eligible=False`) "
        "with no dated historical earnings calendar denominator."
    )
    lines.append(
        "- **TradingFlow Calendar Denominator, Confirmation & Membership (2026-06..2026-11):** "
        f"{tf_meta.get('first_seen_after_decision_cutoff_or_missing_utc', 'unknown')} of {tf_meta.get('calendar_rows', 'unknown')} "
        "Finviz calendar rows have `FirstSeenAtUtc` strictly after UTC `decision_cutoff_utc` or missing; "
        f"{tf_meta.get('reconciled_with_independent_issuer_source_total', 0)} snapshots cite independent primary issuer/SEC evidence "
        f"({tf_meta.get('reconciled_third_party_news_proxy_only_total', 0)} are third-party `alpaca`/`finviz` news proxies only); "
        "no dated XNYS membership or permanent CIK archive covers dates after 2026-07-08; Market Predictor SIP bars end 2026-07-08."
    )
    lines.append(
        "- **Underlying Price Basis & Corporate Actions:** `stock_bars.parquet` uses `adjustment='all'` (total-return adjusted) and "
        "`swing_corporate_action_sources_canonical` has `accounting_eligible=false, absence_of_actions_proven=false`."
    )

    lines.extend(
        [
            "",
            "## 3. Breakdown by Catalyst Source (Combined Local Denominator)",
            "",
            "| Catalyst Source | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B | Arm C | Arm D |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for src, vals in report["combined"]["by_catalyst_source"].items():
        lines.append(
            f"| `{src}` | {vals['total']} | {vals['diag_overnight']} | {vals['diag_gap_vix']} | "
            f"{vals['eligible_window']} | {vals['arm_a']} | {vals['arm_b']} | {vals['arm_c']} | {vals['arm_d']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Breakdown by Liquidity / Market-Cap Bucket (Combined Local Denominator)",
            "",
            "| Liquidity Bucket | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B | Arm C | Arm D |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bkt, vals in report["combined"]["by_liquidity_bucket"].items():
        lines.append(
            f"| `{bkt}` | {vals['total']} | {vals['diag_overnight']} | {vals['diag_gap_vix']} | "
            f"{vals['eligible_window']} | {vals['arm_a']} | {vals['arm_b']} | {vals['arm_c']} | {vals['arm_d']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Breakdown by Month (Combined Local Denominator)",
            "",
            "| Month | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B | Arm C | Arm D |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for month, vals in report["combined"]["by_month"].items():
        lines.append(
            f"| `{month}` | {vals['total']} | {vals['diag_overnight']} | {vals['diag_gap_vix']} | "
            f"{vals['eligible_window']} | {vals['arm_a']} | {vals['arm_b']} | {vals['arm_c']} | {vals['arm_d']} |"
        )

    lines.extend(
        [
            "",
            "## 6. Independent Source & Qualification Status Counts (Combined)",
            "",
        ]
    )
    for field_name, counts in report["combined"]["status_counts"].items():
        lines.append(f"- **`{field_name}`:** `{json.dumps(counts, sort_keys=True)}`")

    lines.extend(
        [
            "",
            "## 7. Archive Provenance Inventory (SHA-256 Bound)",
            "",
            "| Category | Source Type | Clock Semantics | Rows | Date Range | SHA-256 (prefix) |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for item in report["archive_inventory"]:
        dr = item.get("date_range") or {}
        dr_str = f"{dr.get('min') or '-'} .. {dr.get('max') or '-'}"
        sha_short = (item.get("sha256") or "none")[:16]
        rc = item.get("row_count")
        rc_str = str(rc) if rc is not None else "-"
        lines.append(
            f"| `{item['category']}` | `{item['source_type']}` | `{item['clock_semantics']}` | {rc_str} | {dr_str} | `{sha_short}` |"
        )

    return "\n".join(lines) + "\n"


def run_offline_archive_audit(
    *,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    option_quote_roots: Sequence[Path] | None = None,
    output_dir: Path | None = None,
    config: FeatureConfig | None = None,
) -> dict[str, Any]:
    """Execute the full strictly read-only Milestone 1 coverage audit and optionally persist artifacts."""
    cfg = config or FeatureConfig()
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    mp_data = resolved_mp / "data"
    tf_data = resolved_tf / "data"

    uninspected_boundaries: list[Path] = []
    if option_quote_roots is not None:
        surveyed_roots = [Path(p) for p in option_quote_roots]
    else:
        raw_root = mp_data / "raw"
        surveyed_raw_subdirs = [
            raw_root / "edge_rebuild_intraday_microstructure_sip_20230410_20260708_v1",
            raw_root / "option_quotes",
        ]
        surveyed_raw_resolved = {p.resolve() for p in surveyed_raw_subdirs}
        if raw_root.exists():
            for child in sorted(raw_root.iterdir(), key=lambda p: p.name):
                if child.is_dir() and child.resolve() not in surveyed_raw_resolved:
                    uninspected_boundaries.append(child)
        surveyed_roots = [
            mp_data / "research/research_lane",
            *surveyed_raw_subdirs,
            tf_data / "research",
        ]

    quotes_by_td, spots_by_td, opt_prov, quote_assessment = discover_and_load_option_quote_archives(
        surveyed_roots,
        uninspected_boundaries=uninspected_boundaries,
    )
    no_quotes_reason = (
        "no_option_quotes_for_event"
        if quote_assessment["raw_two_sided_option_quote_archives_found"] > 0
        else "blocked_no_raw_quote_archive_in_surveyed_roots"
    )

    vix_map, vix_prov = _load_vix_lookup(mp_data)
    bars_map, bars_prov = _load_sip_bars_lookup(mp_data)
    (
        membership_by_sec_id,
        membership_by_ticker,
        identity_by_sec_id,
        identity_by_ticker,
        id_prov,
    ) = _audit_identity_and_membership(mp_data)

    tf_rows, tf_prov, tf_meta = _audit_tradingflow_earnings_cohort(
        tf_data,
        membership_by_ticker,
        identity_by_ticker,
        bars_map,
        quotes_by_td,
        spots_by_td,
        vix_map,
        cfg,
        no_quotes_reason=no_quotes_reason,
    )
    mp_rows, mp_prov, mp_meta = _audit_mp_sp500_earnings_cohort(
        mp_data,
        membership_by_sec_id,
        identity_by_sec_id,
        bars_map,
        quotes_by_td,
        spots_by_td,
        vix_map,
        cfg,
        no_quotes_reason=no_quotes_reason,
    )

    combined_rows = sorted(
        [*mp_rows, *tf_rows],
        key=lambda r: (r.entry_session_date, r.issuer_id, r.event_id),
    )

    inventory = sorted(
        [*tf_prov, *mp_prov, *id_prov, *bars_prov, *opt_prov, *vix_prov],
        key=lambda x: (str(x["category"]), str(x["path"])),
    )

    real_traces = _select_real_traces(mp_rows, tf_rows)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "config": cfg.to_dict(),
        "config_sha256": json_sha256(cfg.to_dict()),
        "read_only_reference_roots": {
            "market_predictor": str(resolved_mp),
            "trading_flow": str(resolved_tf),
        },
        "archive_inventory": inventory,
        "quote_cohort_assessment": quote_assessment,
        "cohort_metadata": {
            "mp_sp500_issuer_earnings_20190709_20260708": mp_meta,
            "tradingflow_finviz_calendar_20260616_20261116": tf_meta,
        },
        "cohorts": {
            "mp_sp500_issuer_earnings_20190709_20260708": _summarize_rows(mp_rows),
            "tradingflow_finviz_calendar_20260616_20261116": _summarize_rows(tf_rows),
        },
        "combined": _summarize_rows(combined_rows),
        "real_traces": real_traces,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "archive_inventory.json").write_bytes(json.dumps(inventory, indent=2, sort_keys=True).encode("utf-8") + b"\n")
        (output_dir / "coverage_report.json").write_bytes(json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n")
        (output_dir / "coverage_report.md").write_text(render_coverage_markdown(report), encoding="utf-8")
        (output_dir / "real_traces.json").write_bytes(json.dumps(real_traces, indent=2, sort_keys=True).encode("utf-8") + b"\n")
        (output_dir / "quote_capture_spec.md").write_text(build_quote_capture_specification(), encoding="utf-8")
        jsonl_lines = [canonical_json_bytes(r.to_dict()) for r in combined_rows]
        (output_dir / "event_feature_rows.jsonl").write_bytes(b"\n".join(jsonl_lines) + (b"\n" if jsonl_lines else b""))

    return report
