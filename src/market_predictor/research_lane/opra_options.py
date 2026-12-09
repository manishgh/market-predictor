"""Research-lane live OPRA option-chain overlay collector delegating pricing & bars to ``features.options_regime``."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, cast

import numpy as np
import pandas as pd
import requests

from market_predictor.config import Settings
from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.core.runtime_memory import guard
from market_predictor.features.options_regime.opra_bars import (
    ALPACA_OPTIONS_BARS_URL,
    ALPACA_STOCKS_BARS_URL,
    fetch_closing_option_5min_bars,
    fetch_closing_underlying_5min_bars,
    fetch_contracts_for_symbol,
    fetch_session_option_bars,
    pair_synchronized_close_contracts,
)
from market_predictor.features.options_regime.opra_pricing import (
    CLOSE_OBSERVATION_WINDOW_MINUTES,
    DEFAULT_RISK_FREE_RATE,
    FIVE_MIN_BAR_SECONDS,
    HISTORICAL_SEALED_END,
    MAX_CLOSE_STALENESS_SECONDS,
    MAX_SPOT_SKEW_SECONDS,
    OccContract,
    OpraObservationPolicy,
    OpraRegimeState,
    SynchronizedContractObservation,
    bs_price_and_delta,
    compute_symbol_option_metrics,
    compute_symbol_option_metrics_synchronized,
    parse_occ_option_symbol,
    resolve_opra_regime,
    solve_iv_and_delta,
)
from market_predictor.features.panel import ResearchPanel, SealedPeriodError
from market_predictor.features.technical import indicators
from market_predictor.features.technical.predictors import centered_rank
from market_predictor.research_lane import sec_catalyst_model
from market_predictor.research_lane.prospective_contracts import extract_snapshot_opra_regime


def _opt_finite_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(cast(Any, val))
    except (TypeError, ValueError):
        return None
    return fv if np.isfinite(fv) else None


def _fetch_contracts_for_symbol(
    base_trading_url: str,
    headers: dict[str, str],
    symbol: str,
    spot: float,
    as_of_date: date,
    *,
    max_dte: int,
) -> list[OccContract]:
    return fetch_contracts_for_symbol(
        base_trading_url, headers, symbol, spot, as_of_date, max_dte=max_dte, http_get=requests.get
    )


def _fetch_closing_option_5min_bars(
    headers: dict[str, str],
    contracts: list[OccContract],
    as_of_date: date,
    *,
    session_close_utc: datetime,
    unseal_final_test_period: bool = False,
) -> dict[str, tuple[float, int, datetime]]:
    return fetch_closing_option_5min_bars(
        headers,
        contracts,
        as_of_date,
        session_close_utc=session_close_utc,
        unseal_final_test_period=unseal_final_test_period,
        http_get=requests.get,
    )


def _fetch_closing_underlying_5min_bars(
    headers: dict[str, str],
    symbols: list[str],
    as_of_date: date,
    *,
    session_close_utc: datetime,
    stock_feed: str = "sip",
    unseal_final_test_period: bool = False,
) -> dict[str, dict[datetime, float]]:
    return fetch_closing_underlying_5min_bars(
        headers,
        symbols,
        as_of_date,
        session_close_utc=session_close_utc,
        stock_feed=stock_feed,
        unseal_final_test_period=unseal_final_test_period,
        http_get=requests.get,
    )


def _fetch_session_option_bars(
    headers: dict[str, str],
    contracts: list[OccContract],
    as_of_date: date,
    *,
    unseal_final_test_period: bool = False,
) -> dict[str, tuple[float, int]]:
    return fetch_session_option_bars(
        headers,
        contracts,
        as_of_date,
        unseal_final_test_period=unseal_final_test_period,
        http_get=requests.get,
    )


def collect_live_opra_options_overlay(
    panel: ResearchPanel,
    scores_df: pd.DataFrame,
    settings: Settings,
    *,
    options_top_k: int = 100,
    opra_observation_policy: OpraObservationPolicy = "synchronized_close_only",
    unseal_final_test_period: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute point-in-time OPRA SPY/QQQ term structure, ATM Straddle %, 25d Skew & zero-fit vetoes."""
    scored_day = date.fromisoformat(str(scores_df["session_date"].iloc[0]))
    if scored_day <= HISTORICAL_SEALED_END and not unseal_final_test_period:
        raise SealedPeriodError(f"cannot collect OPRA option metrics on or before {HISTORICAL_SEALED_END.isoformat()}")

    enriched = scores_df.copy()
    if not settings.has_alpaca:
        for col in (
            "atm_straddle_pct", "put_call_skew_25d", "atm_iv_30d", "atm_iv_to_atr_ratio",
            "catalyst_shock_to_straddle", "vwap_proxy_atm_straddle_pct", "vwap_proxy_atm_iv_30d",
            "vwap_proxy_put_call_skew_25d", "option_observation_kind",
            "score_reversal_skew_vetoed", "score_r2_opra_conditioned",
            "score_mid_small_bn_sec_xgb_opra_10d", "score_mid_small_bn_sec_xgb_opra_21d",
        ):
            enriched[col] = None
        enriched["falling_knife_put_skew_veto"] = False
        return enriched, pd.DataFrame(), {
            "opra_enabled": False,
            "option_observation_policy": opra_observation_policy,
            "benchmark_observation_kind": "not_collected",
            "opra_regime": "unknown",
            "opra_backwardation": None,
        }

    clock = resolve_xnys_session_clock(scored_day)
    close_utc = clock.session_close_utc
    headers = {
        "APCA-API-KEY-ID": settings.alpaca_api_key_id or "",
        "APCA-API-SECRET-KEY": settings.alpaca_api_secret_value or "",
    }
    ind = indicators.compute_indicators(panel)
    atr_last = ind["atr_pct_14"][-1]
    col_of = {sid: idx for idx, sid in enumerate(panel.security_ids)}

    rank_col = (
        "score_mid_small_bn_sec_xgb_10d"
        if "score_mid_small_bn_sec_xgb_10d" in enriched.columns and enriched["score_mid_small_bn_sec_xgb_10d"].notna().any()
        else (
            "score_beta_neutral_price_12"
            if "score_beta_neutral_price_12" in enriched.columns and enriched["score_beta_neutral_price_12"].notna().any()
            else "score_price_equal_12"
        )
    )
    ordered = enriched.sort_values(rank_col, ascending=False, na_position="last")
    rev_top = enriched.sort_values("score_reversal_short", ascending=False, na_position="last")["security_id"].head(
        max(1, options_top_k // 2)
    )
    cand_sids = list(
        dict.fromkeys([
            *ordered["security_id"].head(max(1, options_top_k)).astype(str).tolist(),
            *rev_top.astype(str).tolist(),
        ])
    )[: max(1, options_top_k)]

    spy_spot = float(panel.spy_close[-1])
    qqq_spot = float(panel.qqq_close[-1])

    contracts_by_sym: dict[str, list[OccContract]] = {}
    spot_by_sym: dict[str, float] = {"SPY": spy_spot, "QQQ": qqq_spot}
    for bench_sym, b_spot in (("SPY", spy_spot), ("QQQ", qqq_spot)):
        if np.isfinite(b_spot) and b_spot > 0.0:
            contracts_by_sym[bench_sym] = _fetch_contracts_for_symbol(
                settings.alpaca_trading_base_url, headers, bench_sym, b_spot, scored_day, max_dte=125
            )

    tk_by_sid_map: dict[str, str] = {}
    if "ticker" in enriched.columns:
        for _, r_tk in enriched[["security_id", "ticker"]].iterrows():
            s_k = str(r_tk["security_id"])
            t_k = str(r_tk["ticker"] or "").upper().strip()
            if t_k:
                tk_by_sid_map[s_k] = t_k

    sid_by_tk: dict[str, str] = {}
    for idx_s, sid in enumerate(cand_sids):
        tk = tk_by_sid_map.get(sid) or (sid.split(":", 1)[1] if ":" in sid else sid)
        c_idx = col_of.get(sid, -1)
        if c_idx < 0:
            continue
        sp_val = float(panel.close[-1, c_idx])
        if not np.isfinite(sp_val) or sp_val <= 0.0:
            continue
        sid_by_tk[tk] = sid
        spot_by_sym[tk] = sp_val
        contracts_by_sym[tk] = _fetch_contracts_for_symbol(
            settings.alpaca_trading_base_url, headers, tk, sp_val, scored_day, max_dte=70
        )
        if (idx_s + 1) % 25 == 0:
            guard("opra contracts query")

    all_contracts = [c for clist in contracts_by_sym.values() for c in clist]
    underlying_syms = sorted(contracts_by_sym.keys())

    opt_5m_map = _fetch_closing_option_5min_bars(
        headers, all_contracts, scored_day, session_close_utc=close_utc, unseal_final_test_period=unseal_final_test_period
    )
    und_5m_map = _fetch_closing_underlying_5min_bars(
        headers,
        underlying_syms,
        scored_day,
        session_close_utc=close_utc,
        stock_feed=settings.alpaca_stock_feed,
        unseal_final_test_period=unseal_final_test_period,
    )
    vwap_px_map = _fetch_session_option_bars(
        headers, all_contracts, scored_day, unseal_final_test_period=unseal_final_test_period
    )
    guard("opra bars fetched")

    use_proxy_for_primary = opra_observation_policy == "allow_daily_vwap_proxy"

    sync_bench_metrics: dict[str, dict[str, Any]] = {}
    vwap_bench_metrics: dict[str, dict[str, Any]] = {}
    for b_sym in ("SPY", "QQQ"):
        b_contracts = contracts_by_sym.get(b_sym, [])
        b_paired = pair_synchronized_close_contracts(b_contracts, opt_5m_map, und_5m_map, session_close_utc=close_utc)
        sync_bench_metrics[b_sym] = compute_symbol_option_metrics_synchronized(b_paired, as_of_date=scored_day)
        b_vwap_list = [
            (c, vwap_px_map[c.symbol][0], vwap_px_map[c.symbol][1]) for c in b_contracts if c.symbol in vwap_px_map
        ]
        vwap_bench_metrics[b_sym] = compute_symbol_option_metrics(
            b_vwap_list, spot_close=spot_by_sym.get(b_sym, 0.0), as_of_date=scored_day
        )

    sync_spy_term = _opt_finite_float(sync_bench_metrics.get("SPY", {}).get("iv_term_30_90"))
    sync_qqq_term = _opt_finite_float(sync_bench_metrics.get("QQQ", {}).get("iv_term_30_90"))
    sync_regime = resolve_opra_regime(sync_spy_term, sync_qqq_term)

    vwap_spy_term = _opt_finite_float(vwap_bench_metrics.get("SPY", {}).get("iv_term_30_90"))
    vwap_qqq_term = _opt_finite_float(vwap_bench_metrics.get("QQQ", {}).get("iv_term_30_90"))
    vwap_regime = resolve_opra_regime(vwap_spy_term, vwap_qqq_term)

    if use_proxy_for_primary and sync_regime == "unknown" and vwap_regime != "unknown":
        active_bench = vwap_bench_metrics
        opra_regime: OpraRegimeState = vwap_regime
        benchmark_obs_kind = "daily_vwap_proxy"
    else:
        active_bench = sync_bench_metrics
        opra_regime = sync_regime
        benchmark_obs_kind = (
            "synchronized_close" if (sync_spy_term is not None or sync_qqq_term is not None) else "unavailable"
        )

    spy_term = _opt_finite_float(active_bench.get("SPY", {}).get("iv_term_30_90"))
    qqq_term = _opt_finite_float(active_bench.get("QQQ", {}).get("iv_term_30_90"))
    opra_backwardation: bool | None = (
        True if opra_regime == "backwardation" else (False if opra_regime == "contango" else None)
    )

    rx_by_sid: dict[str, float | None] = {}
    if "latest_catalyst_rx_1d" in enriched.columns:
        for _, r_row in enriched[["security_id", "latest_catalyst_rx_1d"]].iterrows():
            rv = r_row["latest_catalyst_rx_1d"]
            rx_by_sid[str(r_row["security_id"])] = None if rv is None or pd.isna(rv) else float(rv)

    metrics_by_sid: dict[str, dict[str, Any]] = {}
    vwap_by_sid: dict[str, dict[str, Any]] = {}
    obs_kind_by_sid: dict[str, str] = {}
    chain_rows: list[dict[str, Any]] = []
    for tk, sid in sid_by_tk.items():
        c_idx = col_of[sid]
        atr_v = float(atr_last[c_idx]) if np.isfinite(atr_last[c_idx]) else None
        rx_v = rx_by_sid.get(sid)
        tk_contracts = contracts_by_sym.get(tk, [])

        tk_paired = pair_synchronized_close_contracts(tk_contracts, opt_5m_map, und_5m_map, session_close_utc=close_utc)
        m_sync = compute_symbol_option_metrics_synchronized(
            tk_paired, as_of_date=scored_day, atr_pct_14=atr_v, latest_catalyst_rx_1d=rx_v
        )
        s_vwap_contracts = [
            (c, vwap_px_map[c.symbol][0], vwap_px_map[c.symbol][1]) for c in tk_contracts if c.symbol in vwap_px_map
        ]
        m_vwap = compute_symbol_option_metrics(
            s_vwap_contracts, spot_close=spot_by_sym[tk], as_of_date=scored_day, atr_pct_14=atr_v, latest_catalyst_rx_1d=rx_v
        )
        vwap_by_sid[sid] = m_vwap

        has_sync = int(m_sync["synchronized_contracts_used"]) > 0
        has_vwap = any(m_vwap.get(k) is not None for k in ("atm_straddle_pct", "iv_30d", "put_call_skew_25d"))
        if has_sync:
            m_primary = m_sync
            s_obs_kind = "synchronized_close"
        elif use_proxy_for_primary and has_vwap:
            m_primary = {
                **m_vwap,
                "synchronized_contracts_used": 0,
                "latest_option_bar_utc": None,
                "max_spot_skew_seconds": None,
                "max_close_staleness_seconds": None,
            }
            s_obs_kind = "daily_vwap_proxy"
        else:
            m_primary = m_sync
            s_obs_kind = "daily_vwap_proxy_only" if has_vwap else "unavailable"

        metrics_by_sid[sid] = m_primary
        obs_kind_by_sid[sid] = s_obs_kind
        chain_rows.append({
            "session_date": str(scored_day),
            "security_id": sid,
            "ticker": tk,
            "spot_close": spot_by_sym[tk],
            "option_observation_kind": s_obs_kind,
            **m_primary,
            "vwap_proxy_atm_straddle_pct": m_vwap.get("atm_straddle_pct"),
            "vwap_proxy_atm_iv_30d": m_vwap.get("iv_30d"),
            "vwap_proxy_put_call_skew_25d": m_vwap.get("put_call_skew_25d"),
        })

    valid_skews = np.asarray(
        [
            float(m["put_call_skew_25d"])
            for m in metrics_by_sid.values()
            if m["put_call_skew_25d"] is not None and np.isfinite(m["put_call_skew_25d"])
        ],
        dtype=np.float64,
    )
    skew_p90 = float(np.percentile(valid_skews, 90.0)) if valid_skews.size >= 5 else 0.10
    veto_cutoff = max(0.05, skew_p90)

    sids_all = enriched["security_id"].astype(str).tolist()
    enriched["atm_straddle_pct"] = [metrics_by_sid.get(s, {}).get("atm_straddle_pct") for s in sids_all]
    enriched["atm_iv_30d"] = [metrics_by_sid.get(s, {}).get("iv_30d") for s in sids_all]
    enriched["put_call_skew_25d"] = [metrics_by_sid.get(s, {}).get("put_call_skew_25d") for s in sids_all]
    enriched["atm_iv_to_atr_ratio"] = [metrics_by_sid.get(s, {}).get("atm_iv_to_atr_ratio") for s in sids_all]
    enriched["catalyst_shock_to_straddle"] = [metrics_by_sid.get(s, {}).get("catalyst_shock_to_straddle") for s in sids_all]
    enriched["option_observation_kind"] = [obs_kind_by_sid.get(s) for s in sids_all]
    enriched["vwap_proxy_atm_straddle_pct"] = [vwap_by_sid.get(s, {}).get("atm_straddle_pct") for s in sids_all]
    enriched["vwap_proxy_atm_iv_30d"] = [vwap_by_sid.get(s, {}).get("iv_30d") for s in sids_all]
    enriched["vwap_proxy_put_call_skew_25d"] = [vwap_by_sid.get(s, {}).get("put_call_skew_25d") for s in sids_all]

    veto_flags: list[bool] = []
    vetoed_rev: list[float | None] = []
    for s, rev_val in zip(sids_all, enriched["score_reversal_short"], strict=False):
        sk = metrics_by_sid.get(s, {}).get("put_call_skew_25d")
        is_veto = bool(sk is not None and np.isfinite(sk) and float(sk) >= veto_cutoff)
        veto_flags.append(is_veto)
        if is_veto or rev_val is None or pd.isna(rev_val):
            vetoed_rev.append(None)
        else:
            vetoed_rev.append(float(rev_val))
    enriched["falling_knife_put_skew_veto"] = veto_flags
    enriched["score_reversal_skew_vetoed"] = vetoed_rev

    raw_arr = pd.to_numeric(enriched["score_price_equal_12"], errors="coerce").to_numpy(dtype=np.float64)
    bn_arr = pd.to_numeric(enriched["score_beta_neutral_price_12"], errors="coerce").to_numpy(dtype=np.float64)
    rv_arr = pd.to_numeric(enriched["score_reversal_skew_vetoed"], errors="coerce").to_numpy(dtype=np.float64)
    if opra_regime == "backwardation":
        blend_1d = np.where(np.isfinite(bn_arr), 0.70 * bn_arr + 0.30 * np.nan_to_num(rv_arr, nan=0.0), np.nan)
        r2_vals = centered_rank(blend_1d[None, :], np.isfinite(blend_1d)[None, :])[0]
        enriched["score_r2_opra_conditioned"] = [None if not np.isfinite(v) else float(v) for v in r2_vals]
    elif opra_regime == "contango":
        enriched["score_r2_opra_conditioned"] = [None if not np.isfinite(v) else float(v) for v in raw_arr]
    else:
        enriched["score_r2_opra_conditioned"] = [None] * len(enriched)

    for h_tag in ("10d", "21d"):
        src_c = f"score_mid_small_bn_sec_xgb_{h_tag}"
        dst_c = f"score_mid_small_bn_sec_xgb_opra_{h_tag}"
        if src_c in enriched.columns:
            if opra_regime == "unknown":
                enriched[dst_c] = [None] * len(enriched)
            else:
                enriched[dst_c] = sec_catalyst_model.apply_opra_straddle_skew_overlay(
                    enriched, base_col=src_c, out_col=dst_c
                )

    shock_gt_straddle = sum(
        1 for m in metrics_by_sid.values()
        if m["catalyst_shock_to_straddle"] is not None and float(m["catalyst_shock_to_straddle"]) > 1.0
    )
    summary = {
        "opra_enabled": True,
        "as_of_date": scored_day.isoformat(),
        "session_close_utc": close_utc.isoformat(),
        "option_observation_policy": opra_observation_policy,
        "benchmark_observation_kind": benchmark_obs_kind,
        "close_observation_window_minutes": CLOSE_OBSERVATION_WINDOW_MINUTES,
        "max_allowed_spot_skew_seconds": MAX_SPOT_SKEW_SECONDS,
        "max_allowed_close_staleness_seconds": MAX_CLOSE_STALENESS_SECONDS,
        "candidates_queried": len(sid_by_tk),
        "contracts_queried": len(all_contracts),
        "contracts_with_closing_5m_bars": len(opt_5m_map),
        "underlyings_with_closing_5m_bars": len(und_5m_map),
        "contracts_with_daily_vwap_proxy_bars": len(vwap_px_map),
        "contracts_with_session_bars": len(opt_5m_map),
        "stocks_with_synchronized_close": sum(1 for v in obs_kind_by_sid.values() if v == "synchronized_close"),
        "stocks_with_daily_vwap_proxy_only": sum(1 for v in obs_kind_by_sid.values() if v == "daily_vwap_proxy_only"),
        "stocks_with_atm_straddle": sum(1 for m in metrics_by_sid.values() if m["atm_straddle_pct"] is not None),
        "stocks_with_25d_skew": int(valid_skews.size),
        "falling_knife_veto_cutoff": veto_cutoff,
        "falling_knife_vetoed_count": int(sum(veto_flags)),
        "catalyst_shock_exceeds_straddle_count": shock_gt_straddle,
        "spy_iv_30d": active_bench.get("SPY", {}).get("iv_30d"),
        "spy_iv_90d": active_bench.get("SPY", {}).get("iv_90d"),
        "spy_iv_term_30_90": spy_term,
        "spy_latest_option_bar_utc": active_bench.get("SPY", {}).get("latest_option_bar_utc"),
        "spy_max_spot_skew_seconds": active_bench.get("SPY", {}).get("max_spot_skew_seconds"),
        "qqq_iv_30d": active_bench.get("QQQ", {}).get("iv_30d"),
        "qqq_iv_90d": active_bench.get("QQQ", {}).get("iv_90d"),
        "qqq_iv_term_30_90": qqq_term,
        "qqq_latest_option_bar_utc": active_bench.get("QQQ", {}).get("latest_option_bar_utc"),
        "qqq_max_spot_skew_seconds": active_bench.get("QQQ", {}).get("max_spot_skew_seconds"),
        "opra_regime": opra_regime,
        "opra_backwardation": opra_backwardation,
        "vwap_proxy_spy_iv_term_30_90": vwap_spy_term,
        "vwap_proxy_qqq_iv_term_30_90": vwap_qqq_term,
        "vwap_proxy_opra_regime": vwap_regime,
    }
    return enriched, pd.DataFrame(chain_rows), summary


__all__ = [
    "ALPACA_OPTIONS_BARS_URL",
    "ALPACA_STOCKS_BARS_URL",
    "CLOSE_OBSERVATION_WINDOW_MINUTES",
    "DEFAULT_RISK_FREE_RATE",
    "FIVE_MIN_BAR_SECONDS",
    "HISTORICAL_SEALED_END",
    "MAX_CLOSE_STALENESS_SECONDS",
    "MAX_SPOT_SKEW_SECONDS",
    "OccContract",
    "SynchronizedContractObservation",
    "bs_price_and_delta",
    "collect_live_opra_options_overlay",
    "compute_symbol_option_metrics",
    "compute_symbol_option_metrics_synchronized",
    "extract_snapshot_opra_regime",
    "pair_synchronized_close_contracts",
    "parse_occ_option_symbol",
    "resolve_opra_regime",
    "solve_iv_and_delta",
]
