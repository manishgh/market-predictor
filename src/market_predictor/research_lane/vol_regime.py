"""Research-lane CBOE volatility collector and Step-5e Core-Satellite policy evaluator.

Pure causal parsing and volatility-regime feature transforms live in
``market_predictor.features.options_regime.vix_term_structure`` and are re-exported here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from market_predictor.core.runtime_memory import guard
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.features.options_regime.vix_term_structure import (
    CBOE_CSV_URLS,
    CBOE_DIRECTORY,
    CBOE_PARQUET_NAME,
    COLLECT_CBOE_COMMAND,
    FloatArray,
    build_causal_vol_regime_features,
    build_r2_adaptive_hedge_signal,
    parse_cboe_csv_truncated,
)
from market_predictor.features.panel import (
    ResearchPanel,
    SealedPeriodError,
    check_development_end,
)
from market_predictor.heavy_jobs import heavy_job_lease, heavy_job_runtime_dir
from market_predictor.research_lane import benchmark_tilt, core_satellite

Float32Array = npt.NDArray[np.float32]


def collect_cboe_vol_indices(
    *,
    root: Path,
    development_end: date,
    data_root: Path | None = None,
    output: Path = CBOE_DIRECTORY,
    unseal_final_test_period: bool = False,
) -> dict[str, Any]:
    """Download public CBOE daily volatility indices (``<= development_end`` strictly) to parquet."""
    check_development_end(development_end, unseal_final_test_period=unseal_final_test_period)
    paths = EvidencePaths(root, data_root)
    root = paths.project_root
    runtime = heavy_job_runtime_dir()

    with heavy_job_lease(COLLECT_CBOE_COMMAND, runtime_dir=runtime if runtime.is_absolute() else root / runtime):
        guard("cboe vol index collection start")
        dest = paths.write(paths.identity(output))
        dest.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "Mozilla/5.0 market-predictor/0.1"}

        merged: pd.DataFrame | None = None
        series_counts: dict[str, int] = {}
        for name, url in CBOE_CSV_URLS.items():
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            part = parse_cboe_csv_truncated(
                resp.text,
                series_name=name,
                development_end=development_end,
                unseal_final_test_period=unseal_final_test_period,
            )
            series_counts[name] = len(part)
            merged = part if merged is None else merged.merge(part, on="session_date", how="outer")

        assert merged is not None
        merged = merged.sort_values("session_date").reset_index(drop=True)
        if len(merged) and str(merged["session_date"].max()) > development_end.isoformat():
            raise SealedPeriodError("CBOE table exceeded development_end")

        out_pq = dest / CBOE_PARQUET_NAME
        cast(Any, pq).write_table(pa.Table.from_pandas(merged, preserve_index=False), out_pq)
        manifest = {
            "collected_at_utc": datetime.now(UTC).isoformat(),
            "development_end": development_end.isoformat(),
            "rows": len(merged),
            "first_date": str(merged["session_date"].min()) if len(merged) else None,
            "last_date": str(merged["session_date"].max()) if len(merged) else None,
            "series_counts": series_counts,
            "urls": dict(CBOE_CSV_URLS),
        }
        (dest / "_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return manifest


def _simulate_r1_backwardation_to_spy(
    *,
    core_mode: str,
    core_weight: float,
    sp_tilt_weights: FloatArray | None,
    mid_sat_weights: FloatArray,
    is_backwardation_at_decisions: npt.NDArray[np.bool_],
    sp_windows: benchmark_tilt.ContinuousWindows,
    mid_windows: benchmark_tilt.ContinuousWindows,
    horizon: int,
) -> dict[str, Any]:
    """Shift satellite weight into ``SPY`` on rebalance dates with front-month IV backwardation."""
    sat_weight = 1.0 - core_weight
    k_len, n_sp = sp_windows.stock_returns.shape
    _, n_mid = mid_windows.stock_returns.shape
    total_cols = n_sp + n_mid + 1
    spy_col = n_sp + n_mid
    w_joint = np.full((k_len, total_cols), np.nan, dtype=np.float64)

    sat_ok = np.isfinite(mid_sat_weights).all(axis=1) & (mid_sat_weights.sum(axis=1) > 0.0)
    spy_ok = np.isfinite(sp_windows.spy_returns)

    if core_mode == "core_spy":
        active = sat_ok & spy_ok
        w_joint[active, :] = 0.0
        cont = active & (~is_backwardation_at_decisions)
        back = active & is_backwardation_at_decisions
        w_joint[cont, n_sp:spy_col] = sat_weight * mid_sat_weights[cont]
        w_joint[cont, spy_col] = core_weight
        w_joint[back, spy_col] = 1.0
    elif core_mode == "core_sp500_tilt":
        if sp_tilt_weights is None:
            raise ValueError("sp_tilt_weights required")
        core_ok = np.isfinite(sp_tilt_weights).all(axis=1) & (sp_tilt_weights.sum(axis=1) > 0.0)
        active = core_ok & sat_ok & spy_ok
        w_joint[active, :] = 0.0
        w_joint[active, :n_sp] = core_weight * sp_tilt_weights[active]
        cont = active & (~is_backwardation_at_decisions)
        back = active & is_backwardation_at_decisions
        w_joint[cont, n_sp:spy_col] = sat_weight * mid_sat_weights[cont]
        w_joint[back, spy_col] = sat_weight
    else:
        raise ValueError(f"unsupported core_mode: {core_mode}")

    active_rows = np.isfinite(w_joint).all(axis=1)
    spy_bench_w = np.full((k_len, total_cols), np.nan, dtype=np.float64)
    spy_bench_w[active_rows, :] = 0.0
    spy_bench_w[active_rows, spy_col] = 1.0
    joint_returns = np.column_stack([sp_windows.stock_returns, mid_windows.stock_returns, sp_windows.spy_returns])
    path = benchmark_tilt.simulate_portfolio_path(w_joint, joint_returns, spy_bench_w)
    res = core_satellite._pack_joint_summary(path, sp_windows.spy_returns, "spy", sp_windows, horizon)
    res["backwardation_rebalance_share"] = (
        float(is_backwardation_at_decisions[active_rows].mean()) if bool(active_rows.any()) else 0.0
    )
    return res


def evaluate_vol_regime_core_satellite(
    *,
    sp500_panel: ResearchPanel,
    sp500_mv: FloatArray,
    sp500_eq24: FloatArray,
    sp500_eq24_news_by_h: Mapping[int, Float32Array],
    mid_panel: ResearchPanel,
    mid_raw_eq24: FloatArray,
    mid_bn_eq24: FloatArray,
    mid_raw_sec_by_h: Mapping[int, Float32Array],
    mid_bn_sec_by_h: Mapping[int, Float32Array],
    mid_rev5_rank: Float32Array,
    vol_feats: Mapping[str, FloatArray],
    stage1_oos_start_row: int,
    stage2_oos_start_row: int,
    horizons: tuple[int, ...] = core_satellite.HORIZONS,
) -> dict[str, Any]:
    """Evaluate ``R1`` and ``R2`` zero-fit volatility-regime Core-Satellite portfolios vs. ``SPY``."""
    is_back = vol_feats["is_backwardation"]
    sat_standalone_2021: dict[str, dict[str, Any]] = {}
    grid_2021_2024: dict[str, dict[str, Any]] = {}
    grid_2020_2024: dict[str, dict[str, Any]] = {}
    passing_specs: list[str] = []
    passing_strict_t3: list[str] = []

    rev5_f64 = mid_rev5_rank.astype(np.float64)
    r2_stage1_sig = build_r2_adaptive_hedge_signal(
        mid_panel,
        raw_score=mid_raw_eq24,
        beta_neutral_score=mid_bn_eq24,
        reversal_5d_rank=rev5_f64,
        is_backwardation=is_back,
    )

    for horizon in horizons:
        h_key = str(horizon)
        sp_win = benchmark_tilt.continuous_rebalance_windows(sp500_panel, stage2_oos_start_row, horizon)
        mid_win = benchmark_tilt.continuous_rebalance_windows(mid_panel, stage2_oos_start_row, horizon)
        back_at_dec = is_back[sp_win.decision_rows] > 0.5

        sp_news_dec, _ = benchmark_tilt.build_cap_tilt_weights(
            sp500_panel, sp500_eq24_news_by_h[horizon].astype(np.float64), sp500_mv, sp_win.decision_rows,
            mode="sector_active_slice",
        )
        sp_news_w = benchmark_tilt._apply_open_fills(sp_news_dec, sp_win.tradable)

        r2_s2_sig = build_r2_adaptive_hedge_signal(
            mid_panel,
            raw_score=mid_raw_sec_by_h[horizon].astype(np.float64),
            beta_neutral_score=mid_bn_sec_by_h[horizon].astype(np.float64),
            reversal_5d_rank=rev5_f64,
            is_backwardation=is_back,
        )
        sat_candidates_2021: dict[str, FloatArray] = {
            "R1_base_bn_sec_xgb": mid_bn_sec_by_h[horizon].astype(np.float64),
            "R2_adaptive_hedge_sec_xgb": r2_s2_sig,
        }
        sat_w_map: dict[str, FloatArray] = {}
        sat_ok_gate: dict[str, bool] = {}

        for s_name, s_mat in sat_candidates_2021.items():
            ws_dec, bs_dec = benchmark_tilt.build_skill_weights(mid_panel, s_mat, mid_win.decision_rows, buffered=True)
            ws = benchmark_tilt._apply_open_fills(ws_dec, mid_win.tradable)
            bs = benchmark_tilt._apply_open_fills(bs_dec, mid_win.tradable)
            ps = benchmark_tilt.simulate_portfolio_path(ws, mid_win.stock_returns, bs)
            bs_g = benchmark_tilt.simulate_portfolio_path(bs, mid_win.stock_returns).gross_returns
            s_sum = core_satellite._pack_joint_summary(ps, bs_g, "equal_weight_mid_small", mid_win, horizon)
            sat_standalone_2021.setdefault(s_name, {})[h_key] = s_sum
            sat_w_map[s_name] = ws
            s_ex = s_sum["vs_matched_benchmark"]["net_excess_20bps_per_period"]
            s_t = s_sum["vs_matched_benchmark"]["newey_west_20bps"]["t"]
            sat_ok_gate[s_name] = bool(
                s_ex is not None and float(s_ex) > 0.0 and s_t is not None and float(s_t) >= core_satellite.REQUIRED_SAT_SKILL_NW_T
            )

        for alloc_tag, c_weight in core_satellite.ALLOCATIONS:
            for core_label, c_mode, sp_w_arg in (
                ("spy", "core_spy", None),
                ("sp500_tilt_news", "core_sp500_tilt", sp_news_w),
            ):
                spec_r1 = f"{alloc_tag}__{core_label}__R1_backwardation_to_spy"
                sum_r1 = _simulate_r1_backwardation_to_spy(
                    core_mode=c_mode,
                    core_weight=c_weight,
                    sp_tilt_weights=sp_w_arg,
                    mid_sat_weights=sat_w_map["R1_base_bn_sec_xgb"],
                    is_backwardation_at_decisions=back_at_dec,
                    sp_windows=sp_win,
                    mid_windows=mid_win,
                    horizon=horizon,
                )
                spec_r2 = f"{alloc_tag}__{core_label}__R2_adaptive_hedge_sec_xgb"
                grid_2021_2024.setdefault(spec_r2, {})[h_key] = core_satellite.simulate_joint_core_satellite(
                    core_mode=c_mode,
                    core_weight=c_weight,
                    sp_tilt_weights=sp_w_arg,
                    mid_sat_weights=sat_w_map["R2_adaptive_hedge_sec_xgb"],
                    sp_windows=sp_win,
                    mid_windows=mid_win,
                    horizon=horizon,
                )
                grid_2021_2024.setdefault(spec_r1, {})[h_key] = sum_r1

                for spec_id, sat_gate_key in (
                    (spec_r1, "R1_base_bn_sec_xgb"),
                    (spec_r2, "R2_adaptive_hedge_sec_xgb"),
                ):
                    entry = grid_2021_2024[spec_id][h_key]
                    spy_ex = entry["vs_spy"]["net_excess_20bps_per_period"]
                    spy_t = entry["vs_spy"]["newey_west_20bps"]["t"]
                    pos_y = int(entry["vs_spy"]["positive_years_20bps"])
                    tot_y = int(entry["vs_spy"]["years_scored"])
                    yr_ok = tot_y > 0 and (pos_y / float(tot_y)) >= 0.75
                    passes = bool(
                        spy_ex is not None
                        and float(spy_ex) > 0.0
                        and spy_t is not None
                        and float(spy_t) >= core_satellite.REQUIRED_SPY_NW_T
                        and yr_ok
                        and sat_ok_gate[sat_gate_key]
                    )
                    passes_t3 = bool(passes and spy_t is not None and float(spy_t) >= core_satellite.STRICT_SPY_NW_T)
                    entry["satellite_passes_gate"] = sat_ok_gate[sat_gate_key]
                    entry["passes_reading_rule"] = passes
                    entry["passes_strict_t3"] = passes_t3
                    if passes:
                        passing_specs.append(f"{spec_id}@h={horizon}")
                    if passes_t3:
                        passing_strict_t3.append(f"{spec_id}@h={horizon}")

        sp_win20 = benchmark_tilt.continuous_rebalance_windows(sp500_panel, stage1_oos_start_row, horizon)
        mid_win20 = benchmark_tilt.continuous_rebalance_windows(mid_panel, stage1_oos_start_row, horizon)
        back_dec20 = is_back[sp_win20.decision_rows] > 0.5
        sp_eq20_dec, _ = benchmark_tilt.build_cap_tilt_weights(
            sp500_panel, sp500_eq24, sp500_mv, sp_win20.decision_rows, mode="sector_active_slice",
        )
        sp_eq20_w = benchmark_tilt._apply_open_fills(sp_eq20_dec, sp_win20.tradable)
        w_bn20_dec, _ = benchmark_tilt.build_skill_weights(mid_panel, mid_bn_eq24, mid_win20.decision_rows, buffered=True)
        w_bn20 = benchmark_tilt._apply_open_fills(w_bn20_dec, mid_win20.tradable)
        w_r2_20_dec, _ = benchmark_tilt.build_skill_weights(mid_panel, r2_stage1_sig, mid_win20.decision_rows, buffered=True)
        w_r2_20 = benchmark_tilt._apply_open_fills(w_r2_20_dec, mid_win20.tradable)

        for alloc_tag, c_weight in core_satellite.ALLOCATIONS:
            for core_label, c_mode, sp_w_arg in (
                ("spy", "core_spy", None),
                ("sp500_tilt_eq24", "core_sp500_tilt", sp_eq20_w),
            ):
                grid_2020_2024.setdefault(f"{alloc_tag}__{core_label}__R1_backwardation_to_spy", {})[h_key] = (
                    _simulate_r1_backwardation_to_spy(
                        core_mode=c_mode,
                        core_weight=c_weight,
                        sp_tilt_weights=sp_w_arg,
                        mid_sat_weights=w_bn20,
                        is_backwardation_at_decisions=back_dec20,
                        sp_windows=sp_win20,
                        mid_windows=mid_win20,
                        horizon=horizon,
                    )
                )
                grid_2020_2024.setdefault(f"{alloc_tag}__{core_label}__R2_adaptive_hedge_eq24", {})[h_key] = (
                    core_satellite.simulate_joint_core_satellite(
                        core_mode=c_mode,
                        core_weight=c_weight,
                        sp_tilt_weights=sp_w_arg,
                        mid_sat_weights=w_r2_20,
                        sp_windows=sp_win20,
                        mid_windows=mid_win20,
                        horizon=horizon,
                    )
                )

    return {
        "satellites_standalone_2021_2024": sat_standalone_2021,
        "vol_regime_2021_2024": grid_2021_2024,
        "vol_regime_2020_2024": grid_2020_2024,
        "reading_summary": {
            "rule": core_satellite.CORE_SATELLITE_READING_RULE,
            "passing_specifications": passing_specs,
            "passing_strict_t3": passing_strict_t3,
            "earns_sealed_period_test": len(passing_specs) > 0,
        },
    }


__all__ = [
    "CBOE_CSV_URLS",
    "CBOE_DIRECTORY",
    "CBOE_PARQUET_NAME",
    "COLLECT_CBOE_COMMAND",
    "build_causal_vol_regime_features",
    "build_r2_adaptive_hedge_signal",
    "collect_cboe_vol_indices",
    "evaluate_vol_regime_core_satellite",
    "parse_cboe_csv_truncated",
]
