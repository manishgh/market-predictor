"""Point-in-time Day-1 confirmation and risk-normalization features for overnight catalyst sessions.

Constructs strictly causal, fail-closed Day-1 price/volume confirmation features at a declared
decision clock (either the ``15:45`` America/New_York pre-close mark or the regular session close,
always verified ``<= decision_cutoff_utc``):

1. Overnight gap decomposition (`signed_overnight_gap`, `abs_overnight_gap`) and intraday
   follow-through (`intraday_follow_through`, `close_location_in_range`, `gap_held_flag`).
2. Trailing liquidity and volatility normalization (`day1_volume_surge`, `vol_scaled_total_shock`)
   using strictly trailing sessions ``t-20..t-1`` (never including session ``t``).
3. Explicit pre-release option-implied move normalization (`implied_move_available`,
   `shock_to_implied_move`) so downstream models train and serve identically whether options
   quotes exist or not.

Both live/single-event scoring (`compute_day1_confirmation_single`) and vectorized DataFrame
construction (`compute_day1_confirmation_batch`) execute the exact same float64 mathematical core
(`_compute_day1_confirmation_arrays`) for bit-for-bit batch/live parity.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.research_lane.prospective_contracts import resolve_xnys_session_clock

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

_VALID_DECISION_MODES: Final[frozenset[str]] = frozenset(("close", "mark_1545_ny"))
_REQUIRED_BAR_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")


def feature_contract_sha256(
    feature_names: tuple[str, ...] = DAY1_CONFIRMATION_FEATURE_NAMES,
) -> str:
    """Deterministic SHA-256 of the ordered Day-1 confirmation feature contract."""
    payload = json.dumps(list(feature_names), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_decision_mode(decision_mode: str) -> DecisionMode:
    if decision_mode not in _VALID_DECISION_MODES:
        raise ValueError(
            f"unsupported decision_mode {decision_mode!r}; expected one of {sorted(_VALID_DECISION_MODES)}"
        )
    return cast(DecisionMode, decision_mode)


def _parse_utc_timestamp(value: object, *, label: str) -> datetime:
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


def _opt_finite_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(cast(Any, value))
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _opt_positive_float(value: object) -> float | None:
    fv = _opt_finite_float(value)
    return fv if (fv is not None and fv > 0.0) else None


def _opt_nonnegative_float(value: object) -> float | None:
    fv = _opt_finite_float(value)
    return fv if (fv is not None and fv >= 0.0) else None


def _to_nan_if_none(value: float | None) -> float:
    return math.nan if value is None else value


def _to_none_if_nan(value: float) -> float | None:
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
    """Resolve the exact XNYS UTC decision cutoff for ``session_date`` and ``decision_mode``.

    - ``"close"`` returns the exact XNYS session close in UTC (handles DST and early closes).
    - ``"mark_1545_ny"`` returns 15 minutes prior to the XNYS session close in UTC
      (``15:45`` America/New_York on regular sessions; ``12:45`` on 13:00 early closes).
    """
    mode = _validate_decision_mode(decision_mode)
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
        _parse_utc_timestamp(self.feature_available_at_utc, label="feature_available_at_utc")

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
    """Two-pass float64 sample standard deviation (ddof=1) along axis -1."""
    n_obs = float(windows.shape[-1])
    mean = np.sum(windows, axis=-1, keepdims=True) / n_obs
    diff = windows - mean
    variance = np.sum(diff * diff, axis=-1) / (n_obs - 1.0)
    return cast(FloatArray, np.sqrt(np.maximum(variance, 0.0)))


def _compute_day1_confirmation_arrays(
    *,
    open_arr: FloatArray,
    high_arr: FloatArray,
    low_arr: FloatArray,
    close_arr: FloatArray,
    volume_arr: FloatArray,
    decision_arr: FloatArray,
    implied_move_arr: FloatArray,
) -> dict[str, FloatArray]:
    """Shared float64 mathematical core used by both single-event and batch feature builders.

    Every feature at index ``t`` reads:
    - current session ``t``: ``open[t]``, ``high[t]``, ``low[t]``, ``volume[t]``, ``decision[t]``,
      and ``implied_move[t]`` (never ``close[t]`` directly unless caller passed ``decision_arr = close_arr``);
    - strictly trailing sessions: ``close[t-1]`` for prior close, ``close[t-20..t-1] * volume[t-20..t-1]``
      for trailing 20-session median dollar volume, and close-to-close daily returns over
      ``t-20..t-1`` (requiring 21 trailing positive closes ``t-21..t-1``) for 20-session realized volatility.
    """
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

    # Strictly trailing 20-session median dollar volume over t-20..t-1.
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

    # Strictly trailing 20-session realized daily return volatility (ddof=1) over t-20..t-1.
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
            valid_range,
            np.clip((dec_p - low_p) / safe_range, 0.0, 1.0),
            np.nan,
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
                np.where(
                    signed_overnight_gap < 0.0,
                    np.where(dec_p <= open_p, -1.0, 0.0),
                    0.0,
                ),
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


def _resolve_single_decision_price(bar: SessionBar, decision_mode: DecisionMode) -> float | None:
    if decision_mode == "close":
        close_v = _opt_positive_float(bar.close)
        if bar.decision_price is not None:
            dec_v = _opt_positive_float(bar.decision_price)
            if close_v is None or dec_v is None or dec_v != close_v:
                raise ValueError(
                    "decision_mode='close' received a decision_price that differs from current_bar.close"
                )
        return close_v
    return _opt_positive_float(bar.decision_price)


def compute_day1_confirmation_single(
    *,
    current_bar: SessionBar,
    trailing_bars: Sequence[SessionBar],
    decision_cutoff_utc: datetime | str,
    decision_mode: DecisionMode = "close",
    implied_move: float | None = None,
    implied_move_available_at_utc: datetime | str | None = None,
) -> Day1ConfirmationFeatures:
    """Compute Day-1 confirmation features for one live/event session with strict causal clock checks.

    Raises
    ------
    ValueError
        If any bar timestamp or ``implied_move_available_at_utc`` exceeds ``decision_cutoff_utc``,
        if any timestamp is naive/unparseable, if ``trailing_bars`` are unordered or not strictly
        earlier than ``current_bar``, or if ``decision_mode`` is invalid/conflicting.
    """
    mode = _validate_decision_mode(decision_mode)
    cutoff_dt = _parse_utc_timestamp(decision_cutoff_utc, label="decision_cutoff_utc")
    current_ts = _parse_utc_timestamp(current_bar.bar_timestamp_utc, label="current_bar.bar_timestamp_utc")
    if current_ts > cutoff_dt:
        raise ValueError(
            f"future bar leakage: current_bar.bar_timestamp_utc ({current_ts.isoformat()}) "
            f"> decision_cutoff_utc ({cutoff_dt.isoformat()})"
        )

    prev_ts: datetime | None = None
    for idx, bar in enumerate(trailing_bars):
        ts = _parse_utc_timestamp(bar.bar_timestamp_utc, label=f"trailing_bars[{idx}].bar_timestamp_utc")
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
        im_ts = _parse_utc_timestamp(implied_move_available_at_utc, label="implied_move_available_at_utc")
        if im_ts > cutoff_dt:
            raise ValueError(
                f"future implied_move leakage: implied_move_available_at_utc ({im_ts.isoformat()}) "
                f"> decision_cutoff_utc ({cutoff_dt.isoformat()})"
            )

    current_decision = _resolve_single_decision_price(current_bar, mode)

    # At most 21 trailing bars are needed (t-21..t-1 for 20 trailing daily returns and dollar volumes).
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
        close_arr[i] = _to_nan_if_none(_opt_positive_float(bar.close))
        volume_arr[i] = _to_nan_if_none(_opt_nonnegative_float(bar.volume))

    open_arr[k] = _to_nan_if_none(_opt_positive_float(current_bar.open))
    high_arr[k] = _to_nan_if_none(_opt_positive_float(current_bar.high))
    low_arr[k] = _to_nan_if_none(_opt_positive_float(current_bar.low))
    close_arr[k] = _to_nan_if_none(_opt_positive_float(current_bar.close))
    volume_arr[k] = _to_nan_if_none(_opt_nonnegative_float(current_bar.volume))
    decision_arr[k] = _to_nan_if_none(current_decision)
    implied_move_arr[k] = _to_nan_if_none(_opt_positive_float(implied_move))

    computed = _compute_day1_confirmation_arrays(
        open_arr=open_arr,
        high_arr=high_arr,
        low_arr=low_arr,
        close_arr=close_arr,
        volume_arr=volume_arr,
        decision_arr=decision_arr,
        implied_move_arr=implied_move_arr,
    )

    return Day1ConfirmationFeatures(
        signed_overnight_gap=_to_none_if_nan(float(computed["signed_overnight_gap"][k])),
        abs_overnight_gap=_to_none_if_nan(float(computed["abs_overnight_gap"][k])),
        intraday_follow_through=_to_none_if_nan(float(computed["intraday_follow_through"][k])),
        close_location_in_range=_to_none_if_nan(float(computed["close_location_in_range"][k])),
        day1_volume_surge=_to_none_if_nan(float(computed["day1_volume_surge"][k])),
        gap_held_flag=_to_none_if_nan(float(computed["gap_held_flag"][k])),
        vol_scaled_total_shock=_to_none_if_nan(float(computed["vol_scaled_total_shock"][k])),
        implied_move_available=float(computed["implied_move_available"][k]),
        shock_to_implied_move=_to_none_if_nan(float(computed["shock_to_implied_move"][k])),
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
        out.append(_parse_utc_timestamp(raw, label=f"{label}[{pos}]"))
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
    """Vectorized DataFrame computation calling the exact same core as ``compute_day1_confirmation_single``.

    Validates strict UTC timestamps, strictly increasing bar timestamps within each security,
    and fail-closed causality (``bar_timestamp_utc <= decision_cutoff_utc`` and, if provided,
    ``<= as_of_cutoff_utc`` and ``implied_move_available_at_utc <= decision_cutoff_utc``).
    """
    mode = _validate_decision_mode(decision_mode)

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
        _parse_utc_timestamp(as_of_cutoff_utc, label="as_of_cutoff_utc")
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

    # Validate strict point-in-time causality for every row before computing any feature.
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
        # Enforce strictly increasing timestamps within each security so t-20..t-1 is strictly prior.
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

        computed = _compute_day1_confirmation_arrays(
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
    im_avail_raw = _opt_finite_float(row.get("implied_move_available"))
    if im_avail_raw is None:
        raise ValueError("row missing finite implied_move_available")
    return Day1ConfirmationFeatures(
        signed_overnight_gap=_opt_finite_float(row.get("signed_overnight_gap")),
        abs_overnight_gap=_opt_finite_float(row.get("abs_overnight_gap")),
        intraday_follow_through=_opt_finite_float(row.get("intraday_follow_through")),
        close_location_in_range=_opt_finite_float(row.get("close_location_in_range")),
        day1_volume_surge=_opt_finite_float(row.get("day1_volume_surge")),
        gap_held_flag=_opt_finite_float(row.get("gap_held_flag")),
        vol_scaled_total_shock=_opt_finite_float(row.get("vol_scaled_total_shock")),
        implied_move_available=float(im_avail_raw),
        shock_to_implied_move=_opt_finite_float(row.get("shock_to_implied_move")),
        feature_available_at_utc=str(row.get("feature_available_at_utc", "")),
    )


__all__ = [
    "DAY1_CONFIRMATION_FEATURE_NAMES",
    "DecisionMode",
    "Day1ConfirmationFeatures",
    "MARK_1545_OFFSET_MINUTES",
    "SessionBar",
    "TRAILING_WINDOW_SESSIONS",
    "compute_day1_confirmation_batch",
    "compute_day1_confirmation_single",
    "feature_contract_sha256",
    "resolve_decision_cutoff_utc",
    "row_to_day1_confirmation_features",
]
