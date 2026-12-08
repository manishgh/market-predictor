"""Comprehensive unit, causal-clock, batch/live parity, and real-data tests for Day-1 confirmation features."""
from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from market_predictor.research_lane.intraday_confirmation import (
    DAY1_CONFIRMATION_FEATURE_NAMES,
    TRAILING_WINDOW_SESSIONS,
    Day1ConfirmationFeatures,
    SessionBar,
    compute_day1_confirmation_batch,
    compute_day1_confirmation_single,
    feature_contract_sha256,
    resolve_decision_cutoff_utc,
    row_to_day1_confirmation_features,
)
from market_predictor.research_lane.panel import BAR_MANIFEST, DEFAULT_DEVELOPMENT_END, PANEL_DIRECTORY


def _make_utc_series(count: int, *, hour: int = 20, minute: int = 0) -> list[datetime]:
    """Generate ``count`` strictly increasing weekday UTC timestamps."""
    out: list[datetime] = []
    cur = datetime(2024, 1, 2, hour, minute, tzinfo=UTC)
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_trailing_bars(
    closes: list[float],
    volumes: list[float],
    timestamps: list[datetime],
) -> list[SessionBar]:
    bars: list[SessionBar] = []
    for c, v, ts in zip(closes, volumes, timestamps, strict=True):
        bars.append(
            SessionBar(
                open=c * 0.998,
                high=c * 1.01,
                low=c * 0.99,
                close=c,
                volume=v,
                bar_timestamp_utc=ts,
            )
        )
    return bars


def _build_reference_trailing() -> tuple[list[SessionBar], datetime, float, float]:
    """Return 21 deterministic trailing bars, next session timestamp, expected median DV, and expected realized vol."""
    timestamps = _make_utc_series(22, hour=20, minute=0)
    # 21 trailing closes with deterministic alternating returns so realized_vol_20d > 0.
    closes = [100.0]
    for i in range(1, 21):
        step = 0.012 if i % 2 == 1 else -0.008
        closes.append(closes[-1] * (1.0 + step))
    # Force last trailing close (prev_close[t-1]) to exact 100.0 for clean mental arithmetic.
    scale = 100.0 / closes[-1]
    closes = [c * scale for c in closes]
    volumes = [1_000_000.0 + 50_000.0 * i for i in range(21)]

    trailing = _make_trailing_bars(closes, volumes, timestamps[:21])

    # Expected trailing stats strictly over t-20..t-1 (indices 1..20 of closes/volumes).
    dv_20 = np.array([closes[i] * volumes[i] for i in range(1, 21)], dtype=np.float64)
    expected_med_dv = float(np.median(dv_20))
    ret_20 = np.array([closes[i] / closes[i - 1] - 1.0 for i in range(1, 21)], dtype=np.float64)
    expected_rvol = float(np.std(ret_20, ddof=1))
    return trailing, timestamps[21], expected_med_dv, expected_rvol


def test_exact_gap_and_go_numerical_values() -> None:
    trailing, ts_t, expected_med_dv, expected_rvol = _build_reference_trailing()
    current = SessionBar(
        open=108.0,
        high=115.0,
        low=107.0,
        close=113.0,
        volume=3_000_000.0,
        bar_timestamp_utc=ts_t,
    )
    feats = compute_day1_confirmation_single(
        current_bar=current,
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
        decision_mode="close",
        implied_move=0.065,
        implied_move_available_at_utc=ts_t - timedelta(hours=18),
    )

    assert feats.signed_overnight_gap == pytest.approx(0.08, abs=1e-12)
    assert feats.abs_overnight_gap == pytest.approx(0.08, abs=1e-12)
    assert feats.intraday_follow_through == pytest.approx(113.0 / 108.0 - 1.0, abs=1e-12)
    assert feats.close_location_in_range == pytest.approx(0.75, abs=1e-12)
    assert feats.day1_volume_surge == pytest.approx((113.0 * 3_000_000.0) / expected_med_dv, abs=1e-12)
    assert feats.gap_held_flag == 1.0
    assert feats.vol_scaled_total_shock == pytest.approx(0.13 / expected_rvol, abs=1e-12)
    assert feats.implied_move_available == 1.0
    assert feats.shock_to_implied_move == pytest.approx(0.13 / 0.065, abs=1e-12)
    assert feats.feature_available_at_utc == ts_t.isoformat()


def test_gap_and_fade_and_down_gap_branches() -> None:
    trailing, ts_t, _, expected_rvol = _build_reference_trailing()

    # Up-gap fade: open > prev_close (100), decision < open -> gap_held_flag == 0.0.
    up_fade = compute_day1_confirmation_single(
        current_bar=SessionBar(open=108.0, high=110.0, low=102.0, close=103.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
    )
    assert up_fade.signed_overnight_gap == pytest.approx(0.08, abs=1e-12)
    assert up_fade.intraday_follow_through is not None and up_fade.intraday_follow_through < 0.0
    assert up_fade.gap_held_flag == 0.0

    # Up-gap flat hold: decision == open -> gap_held_flag == 1.0.
    up_exact = compute_day1_confirmation_single(
        current_bar=SessionBar(open=108.0, high=110.0, low=107.0, close=108.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
    )
    assert up_exact.gap_held_flag == 1.0

    # Down-gap held: open < prev_close, decision <= open -> gap_held_flag == -1.0.
    down_held = compute_day1_confirmation_single(
        current_bar=SessionBar(open=92.0, high=93.0, low=88.0, close=89.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
        implied_move=0.055,
    )
    assert down_held.signed_overnight_gap == pytest.approx(-0.08, abs=1e-12)
    assert down_held.abs_overnight_gap == pytest.approx(0.08, abs=1e-12)
    assert down_held.gap_held_flag == -1.0
    assert down_held.vol_scaled_total_shock == pytest.approx(-0.11 / expected_rvol, abs=1e-12)
    assert down_held.shock_to_implied_move == pytest.approx(0.11 / 0.055, abs=1e-12)

    # Down-gap exact hold: decision == open -> gap_held_flag == -1.0.
    down_exact = compute_day1_confirmation_single(
        current_bar=SessionBar(open=92.0, high=93.0, low=91.0, close=92.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
    )
    assert down_exact.gap_held_flag == -1.0

    # Down-gap fade: open < prev_close, decision > open -> gap_held_flag == 0.0.
    down_fade = compute_day1_confirmation_single(
        current_bar=SessionBar(open=92.0, high=97.0, low=91.0, close=96.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
    )
    assert down_fade.gap_held_flag == 0.0

    # Zero gap: open == prev_close -> gap_held_flag == 0.0.
    zero_gap = compute_day1_confirmation_single(
        current_bar=SessionBar(open=100.0, high=102.0, low=99.0, close=101.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
    )
    assert zero_gap.signed_overnight_gap == pytest.approx(0.0, abs=1e-15)
    assert zero_gap.gap_held_flag == 0.0


def test_flat_range_and_missing_implied_move_fail_closed() -> None:
    trailing, ts_t, _, _ = _build_reference_trailing()

    # Flat range (high == low) -> close_location_in_range is None; missing implied move -> 0.0 & None.
    flat = compute_day1_confirmation_single(
        current_bar=SessionBar(open=105.0, high=105.0, low=105.0, close=105.0, volume=2e6, bar_timestamp_utc=ts_t),
        trailing_bars=trailing,
        decision_cutoff_utc=ts_t,
        implied_move=None,
    )
    assert flat.close_location_in_range is None
    assert flat.implied_move_available == 0.0
    assert flat.shock_to_implied_move is None

    # Inverted range (high < low) and non-positive/NaN implied moves stay fail-closed.
    for bad_im in (0.0, -0.04, float("nan"), float("inf")):
        bad = compute_day1_confirmation_single(
            current_bar=SessionBar(open=105.0, high=103.0, low=106.0, close=105.0, volume=2e6, bar_timestamp_utc=ts_t),
            trailing_bars=trailing,
            decision_cutoff_utc=ts_t,
            implied_move=bad_im,
        )
        assert bad.close_location_in_range is None
        assert bad.implied_move_available == 0.0
        assert bad.shock_to_implied_move is None


def test_trailing_window_boundaries_and_degenerate_denominators() -> None:
    trailing_21, ts_t, _, _ = _build_reference_trailing()
    cur = SessionBar(open=104.0, high=106.0, low=103.0, close=105.0, volume=2e6, bar_timestamp_utc=ts_t)

    # 19 trailing bars: neither 20d median DV nor 20d realized vol is available.
    f19 = compute_day1_confirmation_single(
        current_bar=cur, trailing_bars=trailing_21[-19:], decision_cutoff_utc=ts_t
    )
    assert f19.signed_overnight_gap is not None
    assert f19.day1_volume_surge is None
    assert f19.vol_scaled_total_shock is None

    # 20 trailing bars: 20 trailing DVs exist -> day1_volume_surge computed; only 19 returns -> vol_scaled None.
    f20 = compute_day1_confirmation_single(
        current_bar=cur, trailing_bars=trailing_21[-20:], decision_cutoff_utc=ts_t
    )
    assert f20.day1_volume_surge is not None
    assert f20.vol_scaled_total_shock is None

    # 21 trailing bars: both computed.
    f21 = compute_day1_confirmation_single(
        current_bar=cur, trailing_bars=trailing_21, decision_cutoff_utc=ts_t
    )
    assert f21.day1_volume_surge is not None
    assert f21.vol_scaled_total_shock is not None

    # Zero trailing median dollar volume -> day1_volume_surge is None.
    zero_vol_trailing = [
        SessionBar(open=b.open, high=b.high, low=b.low, close=b.close, volume=0.0, bar_timestamp_utc=b.bar_timestamp_utc)
        for b in trailing_21
    ]
    f_zero_dv = compute_day1_confirmation_single(
        current_bar=cur, trailing_bars=zero_vol_trailing, decision_cutoff_utc=ts_t
    )
    assert f_zero_dv.day1_volume_surge is None
    assert f_zero_dv.vol_scaled_total_shock is not None

    # Zero trailing volatility (all closes equal) -> vol_scaled_total_shock is None.
    flat_close_trailing = [
        SessionBar(open=100.0, high=101.0, low=99.0, close=100.0, volume=1e6, bar_timestamp_utc=b.bar_timestamp_utc)
        for b in trailing_21
    ]
    f_zero_vol = compute_day1_confirmation_single(
        current_bar=cur, trailing_bars=flat_close_trailing, decision_cutoff_utc=ts_t
    )
    assert f_zero_vol.day1_volume_surge is not None
    assert f_zero_vol.vol_scaled_total_shock is None

    # Missing volume in one of the 20 trailing bars -> day1_volume_surge is None (no partial window).
    gapped = list(trailing_21)
    gapped[5] = SessionBar(
        open=gapped[5].open,
        high=gapped[5].high,
        low=gapped[5].low,
        close=gapped[5].close,
        volume=None,
        bar_timestamp_utc=gapped[5].bar_timestamp_utc,
    )
    f_gapped = compute_day1_confirmation_single(current_bar=cur, trailing_bars=gapped, decision_cutoff_utc=ts_t)
    assert f_gapped.day1_volume_surge is None
    assert f_gapped.vol_scaled_total_shock is not None


def test_mark_1545_mode_and_calendar_cutoff() -> None:
    # Regular EDT session (2024-05-01 closes 16:00 EDT = 20:00 UTC; 15:45 EDT = 19:45 UTC).
    assert resolve_decision_cutoff_utc(date(2024, 5, 1), "close") == datetime(2024, 5, 1, 20, 0, tzinfo=UTC)
    assert resolve_decision_cutoff_utc(date(2024, 5, 1), "mark_1545_ny") == datetime(2024, 5, 1, 19, 45, tzinfo=UTC)
    # Regular EST session (2024-01-10 closes 16:00 EST = 21:00 UTC; 15:45 EST = 20:45 UTC).
    assert resolve_decision_cutoff_utc(date(2024, 1, 10), "close") == datetime(2024, 1, 10, 21, 0, tzinfo=UTC)
    assert resolve_decision_cutoff_utc(date(2024, 1, 10), "mark_1545_ny") == datetime(2024, 1, 10, 20, 45, tzinfo=UTC)
    # Early close (Black Friday 2023-11-24 closes 13:00 EST = 18:00 UTC; -15m = 17:45 UTC).
    assert resolve_decision_cutoff_utc(date(2023, 11, 24), "close") == datetime(2023, 11, 24, 18, 0, tzinfo=UTC)
    assert resolve_decision_cutoff_utc(date(2023, 11, 24), "mark_1545_ny") == datetime(2023, 11, 24, 17, 45, tzinfo=UTC)

    trailing, ts_t, _, _ = _build_reference_trailing()
    cutoff_1545 = ts_t - timedelta(minutes=15)

    # In mark_1545_ny mode, close[t] can be None (has not occurred yet) and is never read.
    live_bar = SessionBar(
        open=105.0,
        high=109.0,
        low=104.0,
        close=None,
        volume=2_500_000.0,
        bar_timestamp_utc=cutoff_1545,
        decision_price=108.0,
    )
    f_mark = compute_day1_confirmation_single(
        current_bar=live_bar,
        trailing_bars=trailing,
        decision_cutoff_utc=cutoff_1545,
        decision_mode="mark_1545_ny",
        implied_move=0.05,
    )
    assert f_mark.intraday_follow_through == pytest.approx(108.0 / 105.0 - 1.0, abs=1e-12)
    assert f_mark.close_location_in_range == pytest.approx((108.0 - 104.0) / 5.0, abs=1e-12)
    assert f_mark.gap_held_flag == 1.0
    assert f_mark.shock_to_implied_move == pytest.approx(0.08 / 0.05, abs=1e-12)

    # Feeding a 16:00 close bar timestamp into a 15:45 cutoff fails closed with ValueError.
    with pytest.raises(ValueError, match="future bar leakage"):
        compute_day1_confirmation_single(
            current_bar=SessionBar(
                open=105.0,
                high=109.0,
                low=104.0,
                close=108.5,
                volume=2_500_000.0,
                bar_timestamp_utc=ts_t,
                decision_price=108.0,
            ),
            trailing_bars=trailing,
            decision_cutoff_utc=cutoff_1545,
            decision_mode="mark_1545_ny",
        )


def test_strict_causal_clock_violations_raise_value_error() -> None:
    trailing, ts_t, _, _ = _build_reference_trailing()
    good_cur = SessionBar(open=101.0, high=102.0, low=100.0, close=101.5, volume=1e6, bar_timestamp_utc=ts_t)

    # 1. Current bar timestamp strictly after decision_cutoff_utc.
    with pytest.raises(ValueError, match="future bar leakage"):
        compute_day1_confirmation_single(
            current_bar=good_cur,
            trailing_bars=trailing,
            decision_cutoff_utc=ts_t - timedelta(seconds=1),
        )

    # 2. Trailing bar timestamp after decision_cutoff_utc (even outside the 20-day window!).
    bad_trailing = list(trailing)
    bad_trailing[0] = SessionBar(
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1e6,
        bar_timestamp_utc=ts_t + timedelta(days=1),
    )
    with pytest.raises(ValueError, match="future bar leakage"):
        compute_day1_confirmation_single(
            current_bar=good_cur,
            trailing_bars=bad_trailing,
            decision_cutoff_utc=ts_t,
        )

    # 3. Post-decision implied_move_available_at_utc.
    with pytest.raises(ValueError, match="future implied_move leakage"):
        compute_day1_confirmation_single(
            current_bar=good_cur,
            trailing_bars=trailing,
            decision_cutoff_utc=ts_t,
            implied_move=0.05,
            implied_move_available_at_utc=ts_t + timedelta(seconds=1),
        )

    # 4. Naive datetime rejected (fail closed).
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_day1_confirmation_single(
            current_bar=good_cur,
            trailing_bars=trailing,
            decision_cutoff_utc=datetime(2024, 2, 1, 20, 0),
        )

    # 5. Unordered trailing bars rejected.
    swapped = list(trailing)
    swapped[10], swapped[11] = swapped[11], swapped[10]
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_day1_confirmation_single(
            current_bar=good_cur,
            trailing_bars=swapped,
            decision_cutoff_utc=ts_t,
        )

    # 6. Batch mode: bar_timestamp_utc > decision_cutoff_utc raises ValueError.
    df = pd.DataFrame(
        {
            "open": [100.0, 102.0],
            "high": [101.0, 103.0],
            "low": [99.0, 101.0],
            "close": [100.5, 102.5],
            "volume": [1e6, 1.5e6],
            "bar_timestamp_utc": [trailing[0].bar_timestamp_utc, ts_t + timedelta(minutes=1)],
            "decision_cutoff_utc": [trailing[0].bar_timestamp_utc, ts_t],
        }
    )
    with pytest.raises(ValueError, match="future bar leakage"):
        compute_day1_confirmation_batch(df)

    # 7. Batch mode: global as_of_cutoff_utc ceiling violated raises ValueError.
    df_valid_per_row = df.copy()
    df_valid_per_row["decision_cutoff_utc"] = df_valid_per_row["bar_timestamp_utc"]
    with pytest.raises(ValueError, match="future bar leakage"):
        compute_day1_confirmation_batch(df_valid_per_row, as_of_cutoff_utc=ts_t)

    # 8. Batch mode: mark_1545_ny without decision_price column raises ValueError.
    with pytest.raises(ValueError, match="refusing to fall back to close"):
        compute_day1_confirmation_batch(df_valid_per_row, decision_mode="mark_1545_ny")

    # 9. Batch mode: implied_move_available_at_utc > decision_cutoff_utc raises ValueError.
    df_bad_im = df_valid_per_row.copy()
    df_bad_im["implied_move"] = [0.05, 0.06]
    df_bad_im["implied_move_available_at_utc"] = [
        trailing[0].bar_timestamp_utc,
        ts_t + timedelta(minutes=5),
    ]
    with pytest.raises(ValueError, match="future implied_move leakage"):
        compute_day1_confirmation_batch(df_bad_im)

    # 10. Close mode rejects conflicting decision_price in both single and batch.
    with pytest.raises(ValueError, match="differs from current_bar.close"):
        compute_day1_confirmation_single(
            current_bar=SessionBar(
                open=101.0,
                high=102.0,
                low=100.0,
                close=101.5,
                volume=1e6,
                bar_timestamp_utc=ts_t,
                decision_price=101.0,
            ),
            trailing_bars=trailing,
            decision_cutoff_utc=ts_t,
            decision_mode="close",
        )
    df_conflict = df_valid_per_row.copy()
    df_conflict["alt_price"] = [100.5, 102.0]
    with pytest.raises(ValueError, match="conflicts with distinct values"):
        compute_day1_confirmation_batch(df_conflict, decision_mode="close", decision_price_col="alt_price")

    # 11. Empty batch DataFrame preserves schema and float64 feature dtypes.
    empty_in = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "bar_timestamp_utc"])
    empty_out = compute_day1_confirmation_batch(empty_in)
    assert len(empty_out) == 0
    assert list(empty_out.columns) == [*DAY1_CONFIRMATION_FEATURE_NAMES, "feature_available_at_utc"]
    for name in DAY1_CONFIRMATION_FEATURE_NAMES:
        assert empty_out[name].dtype == np.float64


def test_future_poison_produces_zero_diff_at_t() -> None:
    rng = np.random.default_rng(42)
    n = 45
    t_idx = 30
    timestamps = _make_utc_series(n, hour=19, minute=45)
    closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=n))
    opens = closes * (1.0 + rng.normal(0.0, 0.006, size=n))
    decision_prices = opens * (1.0 + rng.normal(0.0, 0.008, size=n))
    highs = np.maximum(np.maximum(opens, decision_prices), closes) * (1.0 + rng.uniform(0.001, 0.012, size=n))
    lows = np.minimum(np.minimum(opens, decision_prices), closes) * (1.0 - rng.uniform(0.001, 0.012, size=n))
    volumes = rng.uniform(5e5, 3e6, size=n)
    implied_moves = np.where(rng.random(n) > 0.3, rng.uniform(0.02, 0.09, size=n), np.nan)

    base = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "decision_price": decision_prices,
            "volume": volumes,
            "implied_move": implied_moves,
            "bar_timestamp_utc": timestamps,
            "decision_cutoff_utc": timestamps,
        }
    )

    # Poison t+1..t+10 aggressively across every price, volume, and implied move column.
    poisoned = base.copy()
    poisoned.loc[t_idx + 1 : t_idx + 10, ["open", "high", "low", "close", "decision_price"]] *= 7.5
    poisoned.loc[t_idx + 1 : t_idx + 10, "volume"] *= 25.0
    poisoned.loc[t_idx + 1 : t_idx + 10, "implied_move"] = 0.99

    for mode in ("close", "mark_1545_ny"):
        out_base = compute_day1_confirmation_batch(base, decision_mode=mode)
        out_poison = compute_day1_confirmation_batch(poisoned, decision_mode=mode)
        for col in DAY1_CONFIRMATION_FEATURE_NAMES:
            a = out_base.loc[:t_idx, col].to_numpy(dtype=np.float64)
            b = out_poison.loc[:t_idx, col].to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mask changed for {col} in mode={mode}"
            finite = np.isfinite(a)
            if np.any(finite):
                max_diff = float(np.max(np.abs(a[finite] - b[finite])))
                assert max_diff == 0.0, f"future poison leaked into {col} (max_diff={max_diff})"

    # Extra strict check for mark_1545_ny: poisoning close[t] itself must have 0.0 effect on row t!
    poison_t_close = base.copy()
    poison_t_close.loc[t_idx, "close"] = 999_999.0
    out_mark_base = compute_day1_confirmation_batch(base, decision_mode="mark_1545_ny")
    out_mark_poison_t = compute_day1_confirmation_batch(poison_t_close, decision_mode="mark_1545_ny")
    for col in DAY1_CONFIRMATION_FEATURE_NAMES:
        v0 = float(out_mark_base.loc[t_idx, col])
        v1 = float(out_mark_poison_t.loc[t_idx, col])
        if math.isnan(v0):
            assert math.isnan(v1)
        else:
            assert abs(v0 - v1) == 0.0


def test_exact_batch_vs_live_parity_zero_diff() -> None:
    rng = np.random.default_rng(2026)
    n = 120
    timestamps = _make_utc_series(n, hour=19, minute=45)
    closes = 50.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.02, size=n))
    opens = closes * (1.0 + rng.normal(0.0, 0.015, size=n))
    decision_prices = opens * (1.0 + rng.normal(0.0, 0.012, size=n))
    highs = np.maximum(np.maximum(opens, decision_prices), closes) * (1.0 + rng.uniform(0.002, 0.02, size=n))
    lows = np.minimum(np.minimum(opens, decision_prices), closes) * (1.0 - rng.uniform(0.002, 0.02, size=n))
    volumes = rng.uniform(2e5, 4e6, size=n)
    implied_moves = np.where(rng.random(n) > 0.4, rng.uniform(0.02, 0.12, size=n), np.nan)

    # Inject edge cases: flat range, missing close, missing volume, zero gap, negative/zero implied move.
    highs[35] = lows[35] = decision_prices[35] = closes[35] = opens[35]
    volumes[42] = np.nan
    closes[60] = np.nan
    opens[75] = closes[74]
    implied_moves[80] = 0.0
    implied_moves[81] = -0.03

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "decision_price": decision_prices,
            "volume": volumes,
            "implied_move": implied_moves,
            "bar_timestamp_utc": timestamps,
            "decision_cutoff_utc": timestamps,
        }
    )

    for mode in ("close", "mark_1545_ny"):
        batch_df = compute_day1_confirmation_batch(df, decision_mode=mode)
        bars_seq = [
            SessionBar(
                open=None if math.isnan(float(opens[i])) else float(opens[i]),
                high=None if math.isnan(float(highs[i])) else float(highs[i]),
                low=None if math.isnan(float(lows[i])) else float(lows[i]),
                close=None if math.isnan(float(closes[i])) else float(closes[i]),
                volume=None if math.isnan(float(volumes[i])) else float(volumes[i]),
                bar_timestamp_utc=timestamps[i],
                decision_price=(
                    None
                    if mode == "close" or math.isnan(float(decision_prices[i]))
                    else float(decision_prices[i])
                ),
            )
            for i in range(n)
        ]

        max_abs_diff = 0.0
        for i in range(n):
            im_i = None if math.isnan(float(implied_moves[i])) else float(implied_moves[i])
            live = compute_day1_confirmation_single(
                current_bar=bars_seq[i],
                trailing_bars=bars_seq[:i],
                decision_cutoff_utc=timestamps[i],
                decision_mode=mode,
                implied_move=im_i,
            )
            batch_row = row_to_day1_confirmation_features(batch_df.iloc[i].to_dict())
            assert live.feature_available_at_utc == batch_row.feature_available_at_utc
            for name in DAY1_CONFIRMATION_FEATURE_NAMES:
                lv = getattr(live, name)
                bv = getattr(batch_row, name)
                assert (lv is None) == (bv is None), f"None/NaN mismatch at row {i}, col={name}, mode={mode}"
                if lv is not None and bv is not None:
                    diff = abs(lv - bv)
                    if diff > max_abs_diff:
                        max_abs_diff = diff
        assert max_abs_diff == 0.0, f"batch/live parity failed for mode={mode}: max_abs_diff={max_abs_diff}"


def test_multi_security_batch_group_isolation() -> None:
    timestamps = _make_utc_series(25, hour=20, minute=0)
    rows: list[dict[str, Any]] = []
    for ticker, base_px in (("AAA", 100.0), ("BBB", 250.0)):
        for i, ts in enumerate(timestamps):
            px = base_px + (1.5 * i if ticker == "AAA" else -2.0 * i)
            rows.append(
                {
                    "ticker": ticker,
                    "open": px * 1.005,
                    "high": px * 1.02,
                    "low": px * 0.98,
                    "close": px,
                    "volume": 1_000_000.0 + 10_000.0 * i,
                    "available_at_utc": ts.isoformat(),
                }
            )
    combined = pd.DataFrame(rows)
    # Interleave tickers with a non-default index to verify positional group isolation.
    interleaved = combined.sort_values(["available_at_utc", "ticker"], kind="stable")
    interleaved.index = pd.Index([1000 + 3 * k for k in range(len(interleaved))])
    grouped = compute_day1_confirmation_batch(interleaved, group_col="ticker")
    assert grouped.index.equals(interleaved.index)
    for ticker in ("AAA", "BBB"):
        sub_in = interleaved.loc[interleaved["ticker"] == ticker]
        sub_single = compute_day1_confirmation_batch(sub_in)
        sub_grouped = grouped.loc[sub_in.index]
        pd.testing.assert_frame_equal(sub_grouped, sub_single, check_exact=True)


def test_contract_hash_and_dataclass_invariants() -> None:
    assert len(DAY1_CONFIRMATION_FEATURE_NAMES) == 9
    h1 = feature_contract_sha256()
    h2 = feature_contract_sha256(DAY1_CONFIRMATION_FEATURE_NAMES)
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != feature_contract_sha256(tuple(reversed(DAY1_CONFIRMATION_FEATURE_NAMES)))

    ts_iso = datetime(2024, 5, 1, 20, 0, tzinfo=UTC).isoformat()
    valid = Day1ConfirmationFeatures(
        signed_overnight_gap=0.05,
        abs_overnight_gap=0.05,
        intraday_follow_through=0.02,
        close_location_in_range=0.8,
        day1_volume_surge=2.5,
        gap_held_flag=1.0,
        vol_scaled_total_shock=3.1,
        implied_move_available=0.0,
        shock_to_implied_move=None,
        feature_available_at_utc=ts_iso,
    )
    arr = valid.to_feature_array()
    assert arr.shape == (9,)
    assert math.isnan(float(arr[-1]))
    assert list(valid.to_feature_dict().keys()) == list(DAY1_CONFIRMATION_FEATURE_NAMES)

    # Reject NaN in optional float field.
    with pytest.raises(ValueError, match="finite float or None"):
        Day1ConfirmationFeatures(
            signed_overnight_gap=float("nan"),
            abs_overnight_gap=None,
            intraday_follow_through=None,
            close_location_in_range=None,
            day1_volume_surge=None,
            gap_held_flag=None,
            vol_scaled_total_shock=None,
            implied_move_available=0.0,
            shock_to_implied_move=None,
            feature_available_at_utc=ts_iso,
        )

    # Reject shock_to_implied_move when implied_move_available == 0.0.
    with pytest.raises(ValueError, match="implied_move_available == 0.0"):
        Day1ConfirmationFeatures(
            signed_overnight_gap=0.05,
            abs_overnight_gap=0.05,
            intraday_follow_through=0.01,
            close_location_in_range=0.5,
            day1_volume_surge=1.2,
            gap_held_flag=1.0,
            vol_scaled_total_shock=1.5,
            implied_move_available=0.0,
            shock_to_implied_move=1.1,
            feature_available_at_utc=ts_iso,
        )


def test_real_data_sanity_on_retained_canonical_spy_bars() -> None:
    """Read-only sanity check on retained canonical SPY daily bars strictly <= 2024-05-28."""
    manifest_path = Path(__file__).resolve().parents[1] / PANEL_DIRECTORY / BAR_MANIFEST
    if not manifest_path.exists():
        pytest.skip("retained canonical combined_daily manifest not present")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spy_entry = next((item for item in manifest.get("artifacts", []) if item.get("ticker") == "SPY"), None)
    if spy_entry is None:
        pytest.skip("SPY entry not present in combined_daily manifest")

    spy_parquet = manifest_path.parent / str(spy_entry["path"])
    if not spy_parquet.exists():
        pytest.skip("SPY parquet file not present")

    cutoff_end_utc = datetime(
        DEFAULT_DEVELOPMENT_END.year,
        DEFAULT_DEVELOPMENT_END.month,
        DEFAULT_DEVELOPMENT_END.day,
        23,
        59,
        59,
        tzinfo=UTC,
    )
    table = cast(Any, pq).read_table(
        spy_parquet,
        columns=["open", "high", "low", "close", "volume", "available_at_utc"],
        filters=[("available_at_utc", "<=", pd.Timestamp(cutoff_end_utc))],
    )
    spy_df = table.to_pandas().sort_values("available_at_utc").reset_index(drop=True)
    # Keep last 80 sessions <= 2024-05-28 so the test remains ultra-fast.
    spy_df = spy_df.tail(80).reset_index(drop=True)
    assert len(spy_df) >= TRAILING_WINDOW_SESSIONS + 5

    out = compute_day1_confirmation_batch(
        spy_df,
        decision_mode="close",
        bar_timestamp_col="available_at_utc",
        as_of_cutoff_utc=cutoff_end_utc,
    )
    assert len(out) == len(spy_df)
    # Warm-up window semantics: first 20 rows lack 20d median DV; first 21 lack 20d realized vol.
    assert bool(out["day1_volume_surge"].iloc[:TRAILING_WINDOW_SESSIONS].isna().all())
    assert bool(out["day1_volume_surge"].iloc[TRAILING_WINDOW_SESSIONS:].notna().all())
    assert bool((out["day1_volume_surge"].iloc[TRAILING_WINDOW_SESSIONS:] > 0.0).all())
    assert bool(out["vol_scaled_total_shock"].iloc[: TRAILING_WINDOW_SESSIONS + 1].isna().all())
    assert bool(out["vol_scaled_total_shock"].iloc[TRAILING_WINDOW_SESSIONS + 1 :].notna().all())

    # Range location stays strictly within [0, 1].
    loc = out["close_location_in_range"].dropna()
    assert len(loc) > 0
    assert float(loc.min()) >= 0.0
    assert float(loc.max()) <= 1.0

    # No implied move supplied -> explicit 0.0 indicator and NaN ratio.
    assert bool((out["implied_move_available"] == 0.0).all())
    assert bool(out["shock_to_implied_move"].isna().all())

    # Exact batch/live parity on the last 5 real SPY sessions.
    bar_objs = [
        SessionBar(
            open=float(r.open),
            high=float(r.high),
            low=float(r.low),
            close=float(r.close),
            volume=float(r.volume),
            bar_timestamp_utc=r.available_at_utc,
        )
        for r in spy_df.itertuples(index=False)
    ]
    for idx in range(len(bar_objs) - 5, len(bar_objs)):
        live = compute_day1_confirmation_single(
            current_bar=bar_objs[idx],
            trailing_bars=bar_objs[:idx],
            decision_cutoff_utc=bar_objs[idx].bar_timestamp_utc,
            decision_mode="close",
        )
        batch_row = row_to_day1_confirmation_features(out.iloc[idx].to_dict())
        for name in DAY1_CONFIRMATION_FEATURE_NAMES:
            lv = getattr(live, name)
            bv = getattr(batch_row, name)
            assert (lv is None) == (bv is None)
            if lv is not None and bv is not None:
                assert abs(lv - bv) == 0.0
