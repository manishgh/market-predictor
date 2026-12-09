"""Contracts, XNYS cutoff resolver, and shared float64 mathematical core for Day-1 gap confirmation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.core.calendar import resolve_xnys_session_clock

FloatArray = npt.NDArray[np.float64]

DecisionMode = Literal["close", "mark_1545_ny"]

TRAILING_WINDOW_SESSIONS: Final[int] = 20
MARK_1545_OFFSET_MINUTES: Final[int] = 15

DAY1_CONFIRMATION_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "signed_overnight_gap",
    "abs_overnight_gap",
    "intraday_follow_through",
    "close_location_in_range",
    "day1_volume_surge",
    "gap_held_flag",
    "vol_scaled_total_shock",
    "implied_move_available",
    "shock_to_implied_move",
)

VALID_DECISION_MODES: Final[frozenset[str]] = frozenset(("close", "mark_1545_ny"))


def feature_contract_sha256(
    feature_names: tuple[str, ...] = DAY1_CONFIRMATION_FEATURE_NAMES,
) -> str:
    """Deterministic SHA-256 of the ordered Day-1 confirmation feature contract."""
    payload = json.dumps(list(feature_names), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_decision_mode(decision_mode: str) -> DecisionMode:
    if decision_mode not in VALID_DECISION_MODES:
        raise ValueError(
            f"unsupported decision_mode {decision_mode!r}; expected one of {sorted(VALID_DECISION_MODES)}"
        )
    return cast(DecisionMode, decision_mode)


def parse_utc_timestamp(value: object, *, label: str) -> datetime:
    """Parse a timezone-aware timestamp into UTC; fail closed on missing or naive timestamps."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label} must be a timezone-aware UTC timestamp, got {value!r}")
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError(f"{label} is NaT")
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{label} must be timezone-aware, got naive timestamp {value.isoformat()!r}")
        return cast(datetime, value.tz_convert("UTC").to_pydatetime())
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{label} must be timezone-aware, got naive datetime {value.isoformat()!r}")
        return value.astimezone(UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{label} is an empty timestamp string")
        normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"{label} is not a valid ISO-8601 timestamp: {value!r}") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{label} must include an explicit timezone offset, got {value!r}")
        return parsed.astimezone(UTC)
    raise ValueError(f"{label} must be datetime, pandas.Timestamp, or ISO-8601 str, got {type(value).__name__}")


def opt_finite_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(cast(Any, value))
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def opt_positive_float(value: object) -> float | None:
    fv = opt_finite_float(value)
    return fv if (fv is not None and fv > 0.0) else None


def opt_nonnegative_float(value: object) -> float | None:
    fv = opt_finite_float(value)
    return fv if (fv is not None and fv >= 0.0) else None


def to_nan_if_none(value: float | None) -> float:
    return math.nan if value is None else value


def to_none_if_nan(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _sanitize_positive_array(values: npt.ArrayLike) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)


def _sanitize_nonnegative_array(values: npt.ArrayLike) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)


def resolve_decision_cutoff_utc(
    session_date: date,
    decision_mode: DecisionMode = "close",
) -> datetime:
    """Resolve the exact XNYS UTC decision cutoff for ``session_date`` and ``decision_mode``."""
    mode = validate_decision_mode(decision_mode)
    clock = resolve_xnys_session_clock(session_date)
    if mode == "close":
        return clock.session_close_utc.astimezone(UTC)
    return (clock.session_close_utc - timedelta(minutes=MARK_1545_OFFSET_MINUTES)).astimezone(UTC)


@dataclass(frozen=True, slots=True)
class SessionBar:
    """Point-in-time OHLCV bar for one trading session with explicit UTC availability timestamp."""

    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None
    bar_timestamp_utc: datetime | str
    decision_price: float | None = None


@dataclass(frozen=True, slots=True)
class Day1ConfirmationFeatures:
    """Strictly causal Day-1 confirmation and risk-normalization features for a session."""

    signed_overnight_gap: float | None
    abs_overnight_gap: float | None
    intraday_follow_through: float | None
    close_location_in_range: float | None
    day1_volume_surge: float | None
    gap_held_flag: float | None
    vol_scaled_total_shock: float | None
    implied_move_available: float
    shock_to_implied_move: float | None
    feature_available_at_utc: str

    def __post_init__(self) -> None:
        for name in DAY1_CONFIRMATION_FEATURE_NAMES:
            val = getattr(self, name)
            if name == "implied_move_available":
                if not isinstance(val, int | float) or isinstance(val, bool) or val not in (0.0, 1.0):
                    raise ValueError(f"implied_move_available must be 0.0 or 1.0, got {val!r}")
                continue
            if val is not None:
                if not isinstance(val, int | float) or isinstance(val, bool) or not math.isfinite(float(val)):
                    raise ValueError(f"{name} must be a finite float or None, got {val!r}")
        if self.close_location_in_range is not None and not (0.0 <= self.close_location_in_range <= 1.0):
            raise ValueError(
                f"close_location_in_range must lie in [0.0, 1.0], got {self.close_location_in_range!r}"
            )
        if self.gap_held_flag is not None and self.gap_held_flag not in (-1.0, 0.0, 1.0):
            raise ValueError(f"gap_held_flag must be in (-1.0, 0.0, 1.0) or None, got {self.gap_held_flag!r}")
        if self.implied_move_available == 0.0 and self.shock_to_implied_move is not None:
            raise ValueError("shock_to_implied_move must be None when implied_move_available == 0.0")
        parse_utc_timestamp(self.feature_available_at_utc, label="feature_available_at_utc")

    def to_feature_dict(self) -> dict[str, float | None]:
        """Return ordered model features matching ``DAY1_CONFIRMATION_FEATURE_NAMES``."""
        return {name: cast(float | None, getattr(self, name)) for name in DAY1_CONFIRMATION_FEATURE_NAMES}

    def to_feature_array(self) -> FloatArray:
        """Return ordered float64 model feature vector with ``np.nan`` for unavailable values."""
        return np.array(
            [
                math.nan if getattr(self, name) is None else float(getattr(self, name))
                for name in DAY1_CONFIRMATION_FEATURE_NAMES
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, float | str | None]:
        """Return all feature fields plus ``feature_available_at_utc``."""
        out: dict[str, float | str | None] = dict(self.to_feature_dict())
        out["feature_available_at_utc"] = self.feature_available_at_utc
        return out


def _window_std_ddof1(windows: FloatArray) -> FloatArray:
    n_obs = float(windows.shape[-1])
    mean = np.sum(windows, axis=-1, keepdims=True) / n_obs
    diff = windows - mean
    variance = np.sum(diff * diff, axis=-1) / (n_obs - 1.0)
    return cast(FloatArray, np.sqrt(np.maximum(variance, 0.0)))


def compute_day1_confirmation_arrays(
    *,
    open_arr: FloatArray,
    high_arr: FloatArray,
    low_arr: FloatArray,
    close_arr: FloatArray,
    volume_arr: FloatArray,
    decision_arr: FloatArray,
    implied_move_arr: FloatArray,
) -> dict[str, FloatArray]:
    """Shared float64 mathematical core used by both single-event and batch feature builders."""
    n = len(open_arr)
    for name, arr in (
        ("high_arr", high_arr),
        ("low_arr", low_arr),
        ("close_arr", close_arr),
        ("volume_arr", volume_arr),
        ("decision_arr", decision_arr),
        ("implied_move_arr", implied_move_arr),
    ):
        if arr.shape != (n,):
            raise ValueError(f"{name} length {arr.shape} does not match open_arr length {(n,)}")

    if n == 0:
        return {name: np.empty(0, dtype=np.float64) for name in DAY1_CONFIRMATION_FEATURE_NAMES}

    open_p = _sanitize_positive_array(open_arr)
    high_p = _sanitize_positive_array(high_arr)
    low_p = _sanitize_positive_array(low_arr)
    close_p = _sanitize_positive_array(close_arr)
    vol_p = _sanitize_nonnegative_array(volume_arr)
    dec_p = _sanitize_positive_array(decision_arr)
    im_p = _sanitize_positive_array(implied_move_arr)

    prev_close = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        prev_close[1:] = close_p[:-1]

    hist_dollar_vol = close_p * vol_p
    median_dv_20d = np.full(n, np.nan, dtype=np.float64)
    if n > TRAILING_WINDOW_SESSIONS:
        dv_windows = np.lib.stride_tricks.sliding_window_view(hist_dollar_vol[:-1], TRAILING_WINDOW_SESSIONS)
        dv_complete = np.all(np.isfinite(dv_windows), axis=-1)
        if np.any(dv_complete):
            med_vals = np.median(dv_windows[dv_complete], axis=-1)
            med_clean = np.where(np.isfinite(med_vals) & (med_vals > 0.0), med_vals, np.nan)
            target_slice = median_dv_20d[TRAILING_WINDOW_SESSIONS:]
            target_slice[dv_complete] = med_clean

    hist_returns = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            hist_returns[1:] = close_p[1:] / close_p[:-1] - 1.0
    realized_vol_20d = np.full(n, np.nan, dtype=np.float64)
    min_rows_for_vol = TRAILING_WINDOW_SESSIONS + 1
    if n > min_rows_for_vol:
        ret_windows = np.lib.stride_tricks.sliding_window_view(hist_returns[1:-1], TRAILING_WINDOW_SESSIONS)
        ret_complete = np.all(np.isfinite(ret_windows), axis=-1)
        if np.any(ret_complete):
            vol_vals = _window_std_ddof1(ret_windows[ret_complete])
            vol_clean = np.where(np.isfinite(vol_vals) & (vol_vals > 0.0), vol_vals, np.nan)
            target_vol_slice = realized_vol_20d[min_rows_for_vol:]
            target_vol_slice[ret_complete] = vol_clean

    with np.errstate(invalid="ignore", divide="ignore"):
        signed_overnight_gap = open_p / prev_close - 1.0
        abs_overnight_gap = np.abs(signed_overnight_gap)
        intraday_follow_through = dec_p / open_p - 1.0

        bar_range = high_p - low_p
        valid_range = np.isfinite(dec_p) & np.isfinite(high_p) & np.isfinite(low_p) & (bar_range > 0.0)
        safe_range = np.where(valid_range, bar_range, 1.0)
        close_location_in_range = np.where(
            valid_range, np.clip((dec_p - low_p) / safe_range, 0.0, 1.0), np.nan
        )

        curr_dollar_vol = dec_p * vol_p
        valid_dv = np.isfinite(curr_dollar_vol) & np.isfinite(median_dv_20d) & (median_dv_20d > 0.0)
        safe_med_dv = np.where(valid_dv, median_dv_20d, 1.0)
        day1_volume_surge = np.where(valid_dv, curr_dollar_vol / safe_med_dv, np.nan)

        valid_gap = np.isfinite(signed_overnight_gap) & np.isfinite(dec_p) & np.isfinite(open_p)
        gap_held_flag = np.where(
            ~valid_gap,
            np.nan,
            np.where(
                signed_overnight_gap > 0.0,
                np.where(dec_p >= open_p, 1.0, 0.0),
                np.where(signed_overnight_gap < 0.0, np.where(dec_p <= open_p, -1.0, 0.0), 0.0),
            ),
        )

        total_return = dec_p / prev_close - 1.0
        valid_vol_shock = np.isfinite(total_return) & np.isfinite(realized_vol_20d) & (realized_vol_20d > 0.0)
        safe_rvol = np.where(valid_vol_shock, realized_vol_20d, 1.0)
        vol_scaled_total_shock = np.where(valid_vol_shock, total_return / safe_rvol, np.nan)

        has_im = np.isfinite(im_p) & (im_p > 0.0)
        implied_move_available = np.where(has_im, 1.0, 0.0)
        valid_im_shock = has_im & np.isfinite(total_return)
        safe_im = np.where(valid_im_shock, im_p, 1.0)
        shock_to_implied_move = np.where(valid_im_shock, np.abs(total_return) / safe_im, np.nan)

    return {
        "signed_overnight_gap": signed_overnight_gap.astype(np.float64, copy=False),
        "abs_overnight_gap": abs_overnight_gap.astype(np.float64, copy=False),
        "intraday_follow_through": intraday_follow_through.astype(np.float64, copy=False),
        "close_location_in_range": close_location_in_range.astype(np.float64, copy=False),
        "day1_volume_surge": day1_volume_surge.astype(np.float64, copy=False),
        "gap_held_flag": gap_held_flag.astype(np.float64, copy=False),
        "vol_scaled_total_shock": vol_scaled_total_shock.astype(np.float64, copy=False),
        "implied_move_available": implied_move_available.astype(np.float64, copy=False),
        "shock_to_implied_move": shock_to_implied_move.astype(np.float64, copy=False),
    }


__all__ = [
    "DAY1_CONFIRMATION_FEATURE_NAMES",
    "Day1ConfirmationFeatures",
    "DecisionMode",
    "FloatArray",
    "MARK_1545_OFFSET_MINUTES",
    "SessionBar",
    "TRAILING_WINDOW_SESSIONS",
    "VALID_DECISION_MODES",
    "compute_day1_confirmation_arrays",
    "feature_contract_sha256",
    "opt_finite_float",
    "opt_nonnegative_float",
    "opt_positive_float",
    "parse_utc_timestamp",
    "resolve_decision_cutoff_utc",
    "to_nan_if_none",
    "to_none_if_nan",
    "validate_decision_mode",
]
