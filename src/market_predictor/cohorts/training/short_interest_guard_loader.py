"""Strictly causal FINRA short-interest days-to-cover (DTC) veto loader for mid-cap portfolios."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256
from market_predictor.features.short_interest import build_causal_finra_short_interest_features

FREE_FEEDS_FINRA_SHORT_DIR: Final[Path] = Path("data/raw/free_feeds/finra_short")
CONSOLIDATED_SI_DIR: Final[Path] = Path("data/raw/free_feeds/finra_short/historical_consolidated_si")
CONSOLIDATED_SI_GLOB: Final[str] = "midcap_consolidated_si_*.parquet"
DEFAULT_CONSOLIDATED_SI_REL_PATH: Final[Path] = CONSOLIDATED_SI_DIR / "midcap_consolidated_si_2019_2026.parquet"
COLLECTOR_SI_GLOB: Final[str] = "short_interest/*/equity_short_interest.parquet"
FALLBACK_SI_GLOB: Final[str] = "short_interest_*.parquet"
UNAVAILABLE_REASON_MISSING: Final[str] = "free_feeds_finra_si_missing"
UNAVAILABLE_REASON_CORRUPT: Final[str] = "free_feeds_finra_si_corrupt_or_invalid"
UNAVAILABLE_REASON_NO_COVERAGE: Final[str] = "free_feeds_finra_si_no_coverage"


def _unavailable_audit(*, max_days_to_cover: float, reason: str = UNAVAILABLE_REASON_MISSING) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "max_days_to_cover": float(max_days_to_cover),
        "input_sha256": {},
        "row_count": 0,
        "veto_pair_count": 0,
        "covered_decision_date_count": 0,
        "source_paths": [],
    }


def _resolve_candidate_paths(root: Path, short_interest_parquet: Path | None) -> list[Path]:
    if short_interest_parquet is not None:
        resolved = short_interest_parquet if short_interest_parquet.is_absolute() else root / short_interest_parquet
        return [resolved] if resolved.is_file() else []

    consolidated_dir = root / CONSOLIDATED_SI_DIR
    if consolidated_dir.is_dir():
        consolidated = sorted(p for p in consolidated_dir.glob(CONSOLIDATED_SI_GLOB) if p.is_file())
        if consolidated:
            return consolidated

    finra_dir = root / FREE_FEEDS_FINRA_SHORT_DIR
    if not finra_dir.is_dir():
        return []
    fallback_paths = {p for p in finra_dir.glob(COLLECTOR_SI_GLOB) if p.is_file()} | {
        p for p in finra_dir.rglob(FALLBACK_SI_GLOB) if p.is_file()
    }
    return sorted(fallback_paths)


def _coalesce_alias_column(df: pd.DataFrame, *, canonical: str, alias: str) -> None:
    if canonical not in df.columns:
        df[canonical] = df[alias]
    elif alias in df.columns:
        df[canonical] = df[canonical].combine_first(df[alias])


def _read_and_normalize_si_frame(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    except (OSError, ValueError, pa.ArrowException):
        return None
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None

    cols = set(df.columns)
    has_required_ids = {"symbol", "dissemination_date", "settlement_date"}.issubset(cols)
    has_dtc = "days_to_cover_quantity" in cols or "days_to_cover" in cols
    has_shares = "current_short_position_quantity" in cols or "short_interest_shares" in cols
    if not (has_required_ids and has_dtc and has_shares):
        return None

    needs_dtc_norm = "days_to_cover" in cols
    needs_shares_norm = "short_interest_shares" in cols
    if needs_dtc_norm or needs_shares_norm:
        normalized = df.copy()
        if needs_dtc_norm:
            _coalesce_alias_column(normalized, canonical="days_to_cover_quantity", alias="days_to_cover")
        if needs_shares_norm:
            _coalesce_alias_column(
                normalized,
                canonical="current_short_position_quantity",
                alias="short_interest_shares",
            )
        return normalized
    return df


def _hash_key_for_path(path: Path, used_keys: set[str]) -> str:
    base = f"finra_short_interest_{path.stem.lower()}_sha256"
    if base not in used_keys:
        used_keys.add(base)
        return base
    idx = 2
    while f"finra_short_interest_{path.stem.lower()}_{idx}_sha256" in used_keys:
        idx += 1
    key = f"finra_short_interest_{path.stem.lower()}_{idx}_sha256"
    used_keys.add(key)
    return key


def load_causal_midcap_dtc_veto_keys(
    root: Path,
    *,
    decision_dates: Sequence[date],
    max_days_to_cover: float = 10.0,
    short_interest_parquet: Path | None = None,
) -> tuple[frozenset[tuple[str, str]], dict[str, Any]]:
    """Load strictly causal ``(decision_date_iso, UPPER_SYMBOL)`` FINRA high-DTC veto keys.

    Alignment strictly enforces ``dissemination_date <= decision_date`` via
    ``build_causal_finra_short_interest_features`` (never ``settlement_date``). Fails closed with
    ``available=False`` when source parquets are missing (``free_feeds_finra_si_missing``), when
    any candidate parquet is unreadable/corrupt/schema-invalid (``free_feeds_finra_si_corrupt_or_invalid``),
    or when zero requested decision dates have finite DTC coverage (``free_feeds_finra_si_no_coverage``).
    """
    if isinstance(max_days_to_cover, bool) or not isinstance(max_days_to_cover, (int, float)):
        raise ValueError(f"max_days_to_cover must be a positive finite float, got {max_days_to_cover!r}")
    threshold = float(max_days_to_cover)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"max_days_to_cover must be finite and > 0.0, got {max_days_to_cover!r}")

    candidate_paths = _resolve_candidate_paths(root, short_interest_parquet)
    if not candidate_paths:
        return frozenset(), _unavailable_audit(max_days_to_cover=threshold, reason=UNAVAILABLE_REASON_MISSING)

    loaded_frames: list[pd.DataFrame] = []
    loaded_paths: list[Path] = []
    input_hashes: dict[str, str] = {}
    used_hash_keys: set[str] = set()
    for path in candidate_paths:
        frame = _read_and_normalize_si_frame(path)
        if frame is None:
            return frozenset(), _unavailable_audit(max_days_to_cover=threshold, reason=UNAVAILABLE_REASON_CORRUPT)
        loaded_frames.append(frame)
        loaded_paths.append(path)
        input_hashes[_hash_key_for_path(path, used_hash_keys)] = file_sha256(path)

    combined_df = loaded_frames[0] if len(loaded_frames) == 1 else pd.concat(loaded_frames, ignore_index=True)
    ordered_dates = sorted(dict.fromkeys(decision_dates))
    veto_pairs: set[tuple[str, str]] = set()
    covered_dates: set[str] = set()

    if ordered_dates:
        try:
            features_df = build_causal_finra_short_interest_features(
                combined_df,
                decision_dates=ordered_dates,
            )
        except DataReadinessError:
            return frozenset(), _unavailable_audit(max_days_to_cover=threshold, reason=UNAVAILABLE_REASON_CORRUPT)

        if not features_df.empty:
            dtc_numeric = pd.to_numeric(features_df["days_to_cover"], errors="coerce")
            dtc_arr = dtc_numeric.to_numpy(dtype=np.float64, copy=False)
            finite_mask = np.isfinite(dtc_arr)
            if bool(finite_mask.any()):
                finite_df = features_df.loc[finite_mask]
                covered_dates = {
                    item.isoformat() if isinstance(item, date) else str(item)[:10]
                    for item in finite_df["decision_date"].tolist()
                }
                veto_mask = finite_mask & (dtc_arr > threshold)
                if bool(veto_mask.any()):
                    veto_df = features_df.loc[veto_mask]
                    for raw_dec, raw_sym in zip(
                        veto_df["decision_date"].tolist(),
                        veto_df["symbol"].tolist(),
                        strict=True,
                    ):
                        sym = str(raw_sym).strip().upper()
                        if sym:
                            dec_iso = raw_dec.isoformat() if isinstance(raw_dec, date) else str(raw_dec)[:10]
                            veto_pairs.add((dec_iso, sym))

        if not covered_dates:
            return frozenset(), _unavailable_audit(
                max_days_to_cover=threshold,
                reason=UNAVAILABLE_REASON_NO_COVERAGE,
            )

    veto_keys = frozenset(veto_pairs)
    return veto_keys, {
        "available": True,
        "reason": None,
        "max_days_to_cover": threshold,
        "input_sha256": input_hashes,
        "row_count": int(len(combined_df)),
        "veto_pair_count": len(veto_keys),
        "covered_decision_date_count": len(covered_dates),
        "source_paths": [p.as_posix() for p in loaded_paths],
    }


__all__ = [
    "COLLECTOR_SI_GLOB",
    "CONSOLIDATED_SI_DIR",
    "CONSOLIDATED_SI_GLOB",
    "DEFAULT_CONSOLIDATED_SI_REL_PATH",
    "FALLBACK_SI_GLOB",
    "FREE_FEEDS_FINRA_SHORT_DIR",
    "UNAVAILABLE_REASON_CORRUPT",
    "UNAVAILABLE_REASON_MISSING",
    "UNAVAILABLE_REASON_NO_COVERAGE",
    "load_causal_midcap_dtc_veto_keys",
]
