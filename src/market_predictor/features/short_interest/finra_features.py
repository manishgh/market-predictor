"""Causal FINRA daily short-sale volume and bi-weekly short-interest feature builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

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


def _to_finite_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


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

    # Every value of a report is fixed once published, so each decision day only has to find its latest report.
    days = np.asarray([day.toordinal() for day in ordered_dates], dtype=np.int64)
    reports: list[tuple[Any, ...]] = []
    day_index: list[npt.NDArray[np.int64]] = []
    report_index: list[npt.NDArray[np.int64]] = []
    for symbol in sorted(by_symbol):
        items = by_symbol[symbol]
        published = np.asarray([item["dissemination_date"].toordinal() for item in items], dtype=np.int64)
        latest = np.searchsorted(published, days, side="right") - 1
        seen = np.flatnonzero(latest >= 0)
        day_index.append(seen)
        report_index.append(latest[seen] + len(reports))
        for position, item in enumerate(items):
            shares, change_pct, dtc = float(item["shares"]), item["change_pct"], item["dtc"]
            if change_pct is None:
                prev_shares = item["prev_shares"]
                if prev_shares is None and position > 0:
                    prev_shares = float(items[position - 1]["shares"])
                known = prev_shares is not None and prev_shares > 0.0
                change_pct = float((shares - prev_shares) / prev_shares * 100.0) if known else float("nan")
            if dtc is None:
                adv = item["adv"]
                dtc = float(shares / adv) if adv is not None and adv > 0.0 else float("nan")
            reports.append((symbol, shares, float(change_pct), float(dtc), item["settlement_date"], item["dissemination_date"]))
    if not reports or not sum(index.size for index in day_index):
        return pd.DataFrame(columns=columns)
    all_days, all_reports = np.concatenate(day_index), np.concatenate(report_index)
    order = np.argsort(all_days, kind="stable")  # by day, then by symbol
    table = pd.DataFrame(reports, columns=columns[1:]).take(all_reports[order]).reset_index(drop=True)
    table.insert(0, "decision_date", np.asarray(ordered_dates, dtype=object)[all_days[order]])
    return table


__all__ = ["build_causal_finra_short_interest_features"]
