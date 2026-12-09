"""Single-session and vectorized batch Day-1 confirmation builders with strict causal checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.features.intraday.gap_features import (
    DAY1_CONFIRMATION_FEATURE_NAMES,
    TRAILING_WINDOW_SESSIONS,
    Day1ConfirmationFeatures,
    DecisionMode,
    FloatArray,
    SessionBar,
    compute_day1_confirmation_arrays,
    opt_finite_float,
    opt_nonnegative_float,
    opt_positive_float,
    parse_utc_timestamp,
    to_nan_if_none,
    to_none_if_nan,
    validate_decision_mode,
)

_REQUIRED_BAR_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")


def _resolve_single_decision_price(bar: SessionBar, decision_mode: DecisionMode) -> float | None:
    if decision_mode == "close":
        close_v = opt_positive_float(bar.close)
        if bar.decision_price is not None:
            dec_v = opt_positive_float(bar.decision_price)
            if close_v is None or dec_v is None or dec_v != close_v:
                raise ValueError(
                    "decision_mode='close' received a decision_price that differs from current_bar.close"
                )
        return close_v
    return opt_positive_float(bar.decision_price)


def compute_day1_confirmation_single(
    *,
    current_bar: SessionBar,
    trailing_bars: Sequence[SessionBar],
    decision_cutoff_utc: datetime | str,
    decision_mode: DecisionMode = "close",
    implied_move: float | None = None,
    implied_move_available_at_utc: datetime | str | None = None,
) -> Day1ConfirmationFeatures:
    """Compute Day-1 confirmation features for one live/event session with strict causal clock checks."""
    mode = validate_decision_mode(decision_mode)
    cutoff_dt = parse_utc_timestamp(decision_cutoff_utc, label="decision_cutoff_utc")
    current_ts = parse_utc_timestamp(current_bar.bar_timestamp_utc, label="current_bar.bar_timestamp_utc")
    if current_ts > cutoff_dt:
        raise ValueError(
            f"future bar leakage: current_bar.bar_timestamp_utc ({current_ts.isoformat()}) "
            f"> decision_cutoff_utc ({cutoff_dt.isoformat()})"
        )

    prev_ts: datetime | None = None
    for idx, bar in enumerate(trailing_bars):
        ts = parse_utc_timestamp(bar.bar_timestamp_utc, label=f"trailing_bars[{idx}].bar_timestamp_utc")
        if ts > cutoff_dt:
            raise ValueError(
                f"future bar leakage: trailing_bars[{idx}].bar_timestamp_utc ({ts.isoformat()}) "
                f"> decision_cutoff_utc ({cutoff_dt.isoformat()})"
            )
        if ts >= current_ts:
            raise ValueError(
                f"trailing_bars[{idx}].bar_timestamp_utc ({ts.isoformat()}) must strictly precede "
                f"current_bar.bar_timestamp_utc ({current_ts.isoformat()})"
            )
        if prev_ts is not None and ts <= prev_ts:
            raise ValueError(
                f"trailing_bars must be strictly increasing in time; index {idx} ({ts.isoformat()}) "
                f"<= index {idx - 1} ({prev_ts.isoformat()})"
            )
        prev_ts = ts

    if implied_move_available_at_utc is not None:
        im_ts = parse_utc_timestamp(implied_move_available_at_utc, label="implied_move_available_at_utc")
        if im_ts > cutoff_dt:
            raise ValueError(
                f"future implied_move leakage: implied_move_available_at_utc ({im_ts.isoformat()}) "
                f"> decision_cutoff_utc ({cutoff_dt.isoformat()})"
            )

    current_decision = _resolve_single_decision_price(current_bar, mode)
    window_trailing = trailing_bars[-(TRAILING_WINDOW_SESSIONS + 1) :]
    k = len(window_trailing)
    n = k + 1

    open_arr = np.full(n, np.nan, dtype=np.float64)
    high_arr = np.full(n, np.nan, dtype=np.float64)
    low_arr = np.full(n, np.nan, dtype=np.float64)
    close_arr = np.full(n, np.nan, dtype=np.float64)
    volume_arr = np.full(n, np.nan, dtype=np.float64)
    decision_arr = np.full(n, np.nan, dtype=np.float64)
    implied_move_arr = np.full(n, np.nan, dtype=np.float64)

    for i, bar in enumerate(window_trailing):
        close_arr[i] = to_nan_if_none(opt_positive_float(bar.close))
        volume_arr[i] = to_nan_if_none(opt_nonnegative_float(bar.volume))

    open_arr[k] = to_nan_if_none(opt_positive_float(current_bar.open))
    high_arr[k] = to_nan_if_none(opt_positive_float(current_bar.high))
    low_arr[k] = to_nan_if_none(opt_positive_float(current_bar.low))
    close_arr[k] = to_nan_if_none(opt_positive_float(current_bar.close))
    volume_arr[k] = to_nan_if_none(opt_nonnegative_float(current_bar.volume))
    decision_arr[k] = to_nan_if_none(current_decision)
    implied_move_arr[k] = to_nan_if_none(opt_positive_float(implied_move))

    computed = compute_day1_confirmation_arrays(
        open_arr=open_arr,
        high_arr=high_arr,
        low_arr=low_arr,
        close_arr=close_arr,
        volume_arr=volume_arr,
        decision_arr=decision_arr,
        implied_move_arr=implied_move_arr,
    )

    return Day1ConfirmationFeatures(
        signed_overnight_gap=to_none_if_nan(float(computed["signed_overnight_gap"][k])),
        abs_overnight_gap=to_none_if_nan(float(computed["abs_overnight_gap"][k])),
        intraday_follow_through=to_none_if_nan(float(computed["intraday_follow_through"][k])),
        close_location_in_range=to_none_if_nan(float(computed["close_location_in_range"][k])),
        day1_volume_surge=to_none_if_nan(float(computed["day1_volume_surge"][k])),
        gap_held_flag=to_none_if_nan(float(computed["gap_held_flag"][k])),
        vol_scaled_total_shock=to_none_if_nan(float(computed["vol_scaled_total_shock"][k])),
        implied_move_available=float(computed["implied_move_available"][k]),
        shock_to_implied_move=to_none_if_nan(float(computed["shock_to_implied_move"][k])),
        feature_available_at_utc=cutoff_dt.isoformat(),
    )


def _resolve_timestamp_column(bars: pd.DataFrame, bar_timestamp_col: str | None) -> str:
    if bar_timestamp_col is not None:
        if bar_timestamp_col not in bars.columns:
            raise ValueError(f"missing required bar timestamp column {bar_timestamp_col!r}")
        return bar_timestamp_col
    for candidate in ("bar_timestamp_utc", "available_at_utc"):
        if candidate in bars.columns:
            return candidate
    raise ValueError("bars DataFrame must include 'bar_timestamp_utc' or 'available_at_utc' column")


def _parse_series_utc(series: pd.Series, *, label: str, allow_missing: bool = False) -> list[datetime | None]:
    out: list[datetime | None] = []
    for pos, raw in enumerate(series.tolist()):
        if allow_missing and (raw is None or (isinstance(raw, float) and math.isnan(raw)) or pd.isna(raw)):
            out.append(None)
            continue
        out.append(parse_utc_timestamp(raw, label=f"{label}[{pos}]"))
    return out


def _numeric_float64(series: pd.Series) -> FloatArray:
    converted = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    return cast(FloatArray, converted)


def compute_day1_confirmation_batch(
    bars: pd.DataFrame,
    *,
    decision_mode: DecisionMode = "close",
    bar_timestamp_col: str | None = None,
    decision_cutoff_col: str | None = None,
    as_of_cutoff_utc: datetime | str | None = None,
    decision_price_col: str | None = None,
    implied_move_col: str | None = None,
    implied_move_available_at_col: str | None = None,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Vectorized DataFrame computation calling the exact same core as ``compute_day1_confirmation_single``."""
    mode = validate_decision_mode(decision_mode)

    missing_req = [col for col in _REQUIRED_BAR_COLUMNS if col not in bars.columns]
    if missing_req:
        raise ValueError(f"bars DataFrame missing required columns: {missing_req}")

    ts_col = _resolve_timestamp_column(bars, bar_timestamp_col)

    resolved_cutoff_col: str | None
    if decision_cutoff_col is not None:
        if decision_cutoff_col not in bars.columns:
            raise ValueError(f"missing decision_cutoff_col {decision_cutoff_col!r}")
        resolved_cutoff_col = decision_cutoff_col
    elif "decision_cutoff_utc" in bars.columns:
        resolved_cutoff_col = "decision_cutoff_utc"
    else:
        resolved_cutoff_col = None

    resolved_dec_col: str
    if mode == "close":
        if decision_price_col is not None:
            if decision_price_col not in bars.columns:
                raise ValueError(f"missing decision_price_col {decision_price_col!r}")
            resolved_dec_col = decision_price_col
        else:
            resolved_dec_col = "close"
    else:
        if decision_price_col is not None:
            if decision_price_col not in bars.columns:
                raise ValueError(f"missing decision_price_col {decision_price_col!r}")
            resolved_dec_col = decision_price_col
        elif "decision_price" in bars.columns:
            resolved_dec_col = "decision_price"
        else:
            raise ValueError(
                "decision_mode='mark_1545_ny' requires an explicit 'decision_price' column "
                "(or decision_price_col); refusing to fall back to close"
            )

    resolved_im_col: str | None
    if implied_move_col is not None:
        if implied_move_col not in bars.columns:
            raise ValueError(f"missing implied_move_col {implied_move_col!r}")
        resolved_im_col = implied_move_col
    elif "implied_move" in bars.columns:
        resolved_im_col = "implied_move"
    else:
        resolved_im_col = None

    resolved_im_ts_col: str | None
    if implied_move_available_at_col is not None:
        if implied_move_available_at_col not in bars.columns:
            raise ValueError(f"missing implied_move_available_at_col {implied_move_available_at_col!r}")
        resolved_im_ts_col = implied_move_available_at_col
    elif "implied_move_available_at_utc" in bars.columns:
        resolved_im_ts_col = "implied_move_available_at_utc"
    else:
        resolved_im_ts_col = None

    if group_col is not None and group_col not in bars.columns:
        raise ValueError(f"missing group_col {group_col!r}")

    global_cutoff = (
        parse_utc_timestamp(as_of_cutoff_utc, label="as_of_cutoff_utc")
        if as_of_cutoff_utc is not None
        else None
    )

    out_cols = [*DAY1_CONFIRMATION_FEATURE_NAMES, "feature_available_at_utc"]
    n_total = len(bars)
    if n_total == 0:
        empty = pd.DataFrame(index=bars.index, columns=out_cols)
        for name in DAY1_CONFIRMATION_FEATURE_NAMES:
            empty[name] = empty[name].astype(np.float64)
        return empty

    bar_ts_list = _parse_series_utc(bars[ts_col], label=ts_col, allow_missing=False)
    cutoff_ts_list = (
        _parse_series_utc(bars[resolved_cutoff_col], label=resolved_cutoff_col, allow_missing=False)
        if resolved_cutoff_col is not None
        else bar_ts_list
    )
    im_ts_list = (
        _parse_series_utc(bars[resolved_im_ts_col], label=resolved_im_ts_col, allow_missing=True)
        if resolved_im_ts_col is not None
        else [None] * n_total
    )

    avail_iso: list[str] = []
    for pos in range(n_total):
        b_ts = bar_ts_list[pos]
        c_ts = cutoff_ts_list[pos]
        assert b_ts is not None and c_ts is not None
        if b_ts > c_ts:
            raise ValueError(
                f"future bar leakage at row {pos}: {ts_col} ({b_ts.isoformat()}) "
                f"> decision_cutoff_utc ({c_ts.isoformat()})"
            )
        if global_cutoff is not None and b_ts > global_cutoff:
            raise ValueError(
                f"future bar leakage at row {pos}: {ts_col} ({b_ts.isoformat()}) "
                f"> as_of_cutoff_utc ({global_cutoff.isoformat()})"
            )
        if global_cutoff is not None and c_ts > global_cutoff:
            raise ValueError(
                f"future cutoff at row {pos}: decision_cutoff_utc ({c_ts.isoformat()}) "
                f"> as_of_cutoff_utc ({global_cutoff.isoformat()})"
            )
        im_ts = im_ts_list[pos]
        if im_ts is not None:
            if im_ts > c_ts:
                raise ValueError(
                    f"future implied_move leakage at row {pos}: {resolved_im_ts_col} ({im_ts.isoformat()}) "
                    f"> decision_cutoff_utc ({c_ts.isoformat()})"
                )
            if global_cutoff is not None and im_ts > global_cutoff:
                raise ValueError(
                    f"future implied_move leakage at row {pos}: {resolved_im_ts_col} ({im_ts.isoformat()}) "
                    f"> as_of_cutoff_utc ({global_cutoff.isoformat()})"
                )
        avail_iso.append(c_ts.isoformat())

    open_all = _numeric_float64(bars["open"])
    high_all = _numeric_float64(bars["high"])
    low_all = _numeric_float64(bars["low"])
    close_all = _numeric_float64(bars["close"])
    volume_all = _numeric_float64(bars["volume"])
    decision_all = _numeric_float64(bars[resolved_dec_col])
    if mode == "close" and resolved_dec_col != "close":
        both_finite = np.isfinite(close_all) & np.isfinite(decision_all)
        mismatch = (np.isfinite(close_all) != np.isfinite(decision_all)) | (
            both_finite & (decision_all != close_all)
        )
        if np.any(mismatch):
            raise ValueError(
                f"decision_mode='close' conflicts with distinct values in {resolved_dec_col!r}"
            )

    implied_move_all = (
        _numeric_float64(bars[resolved_im_col])
        if resolved_im_col is not None
        else np.full(n_total, np.nan, dtype=np.float64)
    )

    result_arrays: dict[str, FloatArray] = {
        name: np.full(n_total, np.nan, dtype=np.float64) for name in DAY1_CONFIRMATION_FEATURE_NAMES
    }

    if group_col is None:
        index_groups: list[npt.NDArray[np.intp]] = [np.arange(n_total, dtype=np.intp)]
    else:
        group_series = bars[group_col]
        if bool(group_series.isna().any()):
            raise ValueError(f"group_col {group_col!r} contains missing values")
        index_groups = [
            np.asarray(positions, dtype=np.intp)
            for positions in bars.groupby(group_col, sort=False).indices.values()
        ]

    for positions in index_groups:
        prev_dt: datetime | None = None
        for pos_i in positions.tolist():
            cur_dt = bar_ts_list[pos_i]
            assert cur_dt is not None
            if prev_dt is not None and cur_dt <= prev_dt:
                raise ValueError(
                    f"bars must be strictly increasing in {ts_col}; row {pos_i} ({cur_dt.isoformat()}) "
                    f"<= prior row ({prev_dt.isoformat()})"
                )
            prev_dt = cur_dt

        computed = compute_day1_confirmation_arrays(
            open_arr=open_all[positions],
            high_arr=high_all[positions],
            low_arr=low_all[positions],
            close_arr=close_all[positions],
            volume_arr=volume_all[positions],
            decision_arr=decision_all[positions],
            implied_move_arr=implied_move_all[positions],
        )
        for name in DAY1_CONFIRMATION_FEATURE_NAMES:
            result_arrays[name][positions] = computed[name]

    out_data: dict[str, Any] = {name: result_arrays[name] for name in DAY1_CONFIRMATION_FEATURE_NAMES}
    out_data["feature_available_at_utc"] = avail_iso
    return pd.DataFrame(out_data, index=bars.index, columns=out_cols)


def row_to_day1_confirmation_features(row: Mapping[str, Any]) -> Day1ConfirmationFeatures:
    """Convert one batch output row mapping into a validated ``Day1ConfirmationFeatures`` record."""
    im_avail_raw = opt_finite_float(row.get("implied_move_available"))
    if im_avail_raw is None:
        raise ValueError("row missing finite implied_move_available")
    return Day1ConfirmationFeatures(
        signed_overnight_gap=opt_finite_float(row.get("signed_overnight_gap")),
        abs_overnight_gap=opt_finite_float(row.get("abs_overnight_gap")),
        intraday_follow_through=opt_finite_float(row.get("intraday_follow_through")),
        close_location_in_range=opt_finite_float(row.get("close_location_in_range")),
        day1_volume_surge=opt_finite_float(row.get("day1_volume_surge")),
        gap_held_flag=opt_finite_float(row.get("gap_held_flag")),
        vol_scaled_total_shock=opt_finite_float(row.get("vol_scaled_total_shock")),
        implied_move_available=float(im_avail_raw),
        shock_to_implied_move=opt_finite_float(row.get("shock_to_implied_move")),
        feature_available_at_utc=str(row.get("feature_available_at_utc", "")),
    )


__all__ = [
    "compute_day1_confirmation_batch",
    "compute_day1_confirmation_single",
    "row_to_day1_confirmation_features",
]
