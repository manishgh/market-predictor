"""Causal FINRA daily short-sale volume and bi-weekly short-interest feature builders."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.core.calendar import ensure_utc, parse_utc_timestamp
from market_predictor.core.errors import DataReadinessError


def _parse_required_date(raw: object, *, label: str) -> date:
    if isinstance(raw, pd.Timestamp):
        if pd.isna(raw):
            raise DataReadinessError(f"{label} contains missing date value")
        return date(int(raw.year), int(raw.month), int(raw.day))
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw if raw is not None else "").strip()
    if not text or text.lower() in {"nat", "none", "nan"}:
        raise DataReadinessError(f"{label} contains missing date value")
    try:
        return date.fromisoformat(text[:10])
    except ValueError as exc:
        raise DataReadinessError(f"{label} contains invalid date {text!r}") from exc


def _parse_required_utc(raw: object, *, label: str) -> datetime:
    if isinstance(raw, pd.Timestamp):
        if pd.isna(raw):
            raise DataReadinessError(f"{label} contains missing timestamp")
        py_dt = raw.to_pydatetime()
        return ensure_utc(py_dt)
    if isinstance(raw, datetime):
        return ensure_utc(raw)
    if isinstance(raw, str):
        parsed = parse_utc_timestamp(raw)
        if parsed is None:
            raise DataReadinessError(f"{label} contains empty timestamp")
        return parsed
    raise DataReadinessError(f"{label} contains unsupported timestamp {raw!r}")


def _to_finite_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def build_causal_finra_short_volume_features(
    short_volume_df: pd.DataFrame,
    *,
    decision_cutoffs: Mapping[date, datetime] | Sequence[tuple[date, datetime]],
    rolling_window: int = 20,
    zscore_window: int = 60,
    min_ratio_periods: int = 5,
    min_zscore_periods: int = 20,
) -> pd.DataFrame:
    """Compute causal FINRA daily short-volume features strictly using ``available_at_utc <= decision_cutoff_utc``."""
    columns = [
        "decision_date",
        "symbol",
        "short_vol_ratio_latest",
        "short_vol_ratio_20d",
        "short_vol_ratio_zscore_60d",
        "short_vol_observations_used",
        "latest_short_vol_session_date",
    ]
    cutoff_pairs = (
        sorted(decision_cutoffs.items(), key=lambda item: item[0])
        if isinstance(decision_cutoffs, Mapping)
        else sorted(decision_cutoffs, key=lambda item: item[0])
    )
    if not cutoff_pairs or short_volume_df.empty:
        return pd.DataFrame(columns=columns)

    required = {"symbol", "session_date", "short_volume", "total_volume", "available_at_utc"}
    missing = required.difference(short_volume_df.columns)
    if missing:
        raise DataReadinessError(f"FINRA short volume frame is missing required columns: {sorted(missing)}")

    # Parse and group by symbol once; validate strict UTC availability on every row.
    by_symbol: dict[str, list[tuple[date, datetime, float]]] = {}
    for row in short_volume_df.to_dict(orient="records"):
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        sess_day = _parse_required_date(row.get("session_date"), label="short_volume.session_date")
        avail_utc = _parse_required_utc(row.get("available_at_utc"), label="short_volume.available_at_utc")
        short_vol = _to_finite_float(row.get("short_volume"))
        total_vol = _to_finite_float(row.get("total_volume"))
        ratio_raw = _to_finite_float(row.get("short_volume_ratio")) if "short_volume_ratio" in row else None
        if ratio_raw is not None:
            ratio = ratio_raw
        elif short_vol is not None and total_vol is not None and total_vol > 0.0 and short_vol >= 0.0:
            ratio = short_vol / total_vol
        else:
            continue
        by_symbol.setdefault(symbol, []).append((sess_day, avail_utc, ratio))

    for sym in by_symbol:
        by_symbol[sym].sort(key=lambda item: (item[0], item[1]))

    out_rows: list[dict[str, Any]] = []
    for dec_date, raw_cutoff in cutoff_pairs:
        cutoff_utc = ensure_utc(raw_cutoff).astimezone(UTC)
        for symbol in sorted(by_symbol):
            visible = [item for item in by_symbol[symbol] if item[1] <= cutoff_utc]
            if not visible:
                continue
            # Deduplicate by session_date keeping latest visible revision.
            dedup: dict[date, float] = {}
            for sess_day, _, ratio in visible:
                dedup[sess_day] = ratio
            ordered_days = sorted(dedup)
            ratios = np.array([dedup[d] for d in ordered_days], dtype=np.float64)
            latest_ratio = float(ratios[-1])
            latest_day = ordered_days[-1]

            win_20 = ratios[-rolling_window:]
            ratio_20d = float(np.mean(win_20)) if len(win_20) >= min_ratio_periods else float("nan")

            win_60 = ratios[-zscore_window:]
            zscore_60d = float("nan")
            if len(win_60) >= min_zscore_periods:
                sd = float(np.std(win_60, ddof=1))
                if sd > 1e-12:
                    zscore_60d = float((latest_ratio - float(np.mean(win_60))) / sd)

            out_rows.append(
                {
                    "decision_date": dec_date,
                    "symbol": symbol,
                    "short_vol_ratio_latest": latest_ratio,
                    "short_vol_ratio_20d": ratio_20d,
                    "short_vol_ratio_zscore_60d": zscore_60d,
                    "short_vol_observations_used": len(win_60),
                    "latest_short_vol_session_date": latest_day,
                }
            )

    return pd.DataFrame(out_rows, columns=columns)


def build_causal_finra_short_interest_features(
    short_interest_df: pd.DataFrame,
    *,
    decision_dates: Sequence[date],
) -> pd.DataFrame:
    """Compute causal bi-weekly FINRA short interest strictly using ``dissemination_date <= decision_date``."""
    columns = [
        "decision_date",
        "symbol",
        "short_interest_shares",
        "short_interest_change_pct",
        "days_to_cover",
        "short_interest_settlement_date",
        "short_interest_dissemination_date",
    ]
    ordered_dates = sorted(dict.fromkeys(decision_dates))
    if not ordered_dates or short_interest_df.empty:
        return pd.DataFrame(columns=columns)

    if "dissemination_date" not in short_interest_df.columns:
        raise DataReadinessError(
            "FINRA short interest frame must contain an explicit dissemination_date column; "
            "refusing to substitute settlement_date."
        )
    if "symbol" not in short_interest_df.columns or "settlement_date" not in short_interest_df.columns:
        raise DataReadinessError("FINRA short interest frame requires symbol and settlement_date columns")

    shares_col = (
        "current_short_position_quantity"
        if "current_short_position_quantity" in short_interest_df.columns
        else "short_interest_shares"
    )
    if shares_col not in short_interest_df.columns:
        raise DataReadinessError(
            "FINRA short interest frame requires current_short_position_quantity or short_interest_shares"
        )

    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for row in short_interest_df.to_dict(orient="records"):
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        settlement = _parse_required_date(row.get("settlement_date"), label="short_interest.settlement_date")
        dissemination = _parse_required_date(row.get("dissemination_date"), label="short_interest.dissemination_date")
        if dissemination < settlement:
            raise DataReadinessError(
                f"FINRA short interest row for {symbol} has dissemination_date {dissemination.isoformat()} "
                f"< settlement_date {settlement.isoformat()}"
            )
        shares = _to_finite_float(row.get(shares_col))
        if shares is None or shares < 0.0:
            continue
        by_symbol.setdefault(symbol, []).append(
            {
                "settlement_date": settlement,
                "dissemination_date": dissemination,
                "shares": shares,
                "prev_shares": _to_finite_float(row.get("previous_short_position_quantity")),
                "adv": _to_finite_float(row.get("average_daily_volume_quantity")),
                "dtc": _to_finite_float(row.get("days_to_cover_quantity")),
                "change_pct": _to_finite_float(row.get("change_percent")),
            }
        )

    for sym in by_symbol:
        deduped: dict[tuple[date, date], dict[str, Any]] = {}
        for item in by_symbol[sym]:
            deduped[(item["dissemination_date"], item["settlement_date"])] = item
        by_symbol[sym] = [deduped[key] for key in sorted(deduped)]

    out_rows: list[dict[str, Any]] = []
    for dec_date in ordered_dates:
        for symbol in sorted(by_symbol):
            visible = [item for item in by_symbol[symbol] if item["dissemination_date"] <= dec_date]
            if not visible:
                continue
            latest = visible[-1]
            curr_shares = float(latest["shares"])
            change_pct = latest["change_pct"]
            if change_pct is None:
                prev_shares = latest["prev_shares"]
                if prev_shares is None and len(visible) >= 2:
                    prev_shares = float(visible[-2]["shares"])
                if prev_shares is not None and prev_shares > 0.0:
                    change_pct = float((curr_shares - prev_shares) / prev_shares * 100.0)
                else:
                    change_pct = float("nan")

            dtc = latest["dtc"]
            if dtc is None:
                adv = latest["adv"]
                dtc = float(curr_shares / adv) if adv is not None and adv > 0.0 else float("nan")

            out_rows.append(
                {
                    "decision_date": dec_date,
                    "symbol": symbol,
                    "short_interest_shares": curr_shares,
                    "short_interest_change_pct": float(change_pct),
                    "days_to_cover": float(dtc),
                    "short_interest_settlement_date": latest["settlement_date"],
                    "short_interest_dissemination_date": latest["dissemination_date"],
                }
            )

    return pd.DataFrame(out_rows, columns=columns)


__all__ = [
    "build_causal_finra_short_interest_features",
    "build_causal_finra_short_volume_features",
]
