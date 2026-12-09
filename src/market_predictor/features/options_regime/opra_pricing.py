"""OCC option symbol parsing, Black-Scholes IV/delta inversion, and ATM straddle / 25d skew metrics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final, Literal

import numpy as np

HISTORICAL_SEALED_END: Final = date(2026, 7, 8)
DEFAULT_RISK_FREE_RATE: Final = 0.043
CLOSE_OBSERVATION_WINDOW_MINUTES: Final = 15
FIVE_MIN_BAR_SECONDS: Final = 300
MAX_SPOT_SKEW_SECONDS: Final = 300.0
MAX_CLOSE_STALENESS_SECONDS: Final = 900.0
_OCC_SYMBOL_RE: Final = re.compile(r"^([A-Z][A-Z0-9.]{0,5})\s*(\d{6})([CP])(\d{8})$")

OpraRegimeState = Literal["backwardation", "contango", "unknown"]
OpraObservationPolicy = Literal["not_applicable", "synchronized_close_only", "allow_daily_vwap_proxy"]


@dataclass(frozen=True, slots=True)
class OccContract:
    symbol: str
    underlying: str
    expiration: date
    option_type: str  # "call" or "put"
    strike: float


@dataclass(frozen=True, slots=True)
class SynchronizedContractObservation:
    """Closing-window ``5Min`` option close paired with timestamp-aligned ``5Min`` underlying spot."""

    contract: OccContract
    option_price: float
    trade_count: int
    underlying_spot: float
    option_bar_start_utc: datetime
    underlying_bar_start_utc: datetime
    spot_skew_seconds: float
    close_staleness_seconds: float


def resolve_opra_regime(
    spy_term: float | None,
    qqq_term: float | None,
) -> OpraRegimeState:
    """Evaluate the frozen either-index (``SPY`` or ``QQQ`` ``30d/90d > 1.0``) term-structure rule in tri-state logic."""
    spy_v = float(spy_term) if spy_term is not None and np.isfinite(spy_term) and float(spy_term) > 0.0 else None
    qqq_v = float(qqq_term) if qqq_term is not None and np.isfinite(qqq_term) and float(qqq_term) > 0.0 else None
    if (spy_v is not None and spy_v > 1.0) or (qqq_v is not None and qqq_v > 1.0):
        return "backwardation"
    if spy_v is not None and qqq_v is not None and spy_v <= 1.0 and qqq_v <= 1.0:
        return "contango"
    return "unknown"


def parse_occ_option_symbol(occ_symbol: str) -> OccContract | None:
    """Decode standard 21-char OCC option symbol (``CROX261218C00100000``) into structured fields."""
    m = _OCC_SYMBOL_RE.match(occ_symbol.strip().upper())
    if m is None:
        return None
    und, yymmdd, cp, strike_8 = m.groups()
    try:
        exp = datetime.strptime(yymmdd, "%y%m%d").date()
    except ValueError:
        return None
    strike = int(strike_8) / 1000.0
    if strike <= 0.0:
        return None
    return OccContract(
        symbol=occ_symbol.strip().upper(),
        underlying=und,
        expiration=exp,
        option_type="call" if cp == "C" else "put",
        strike=strike,
    )


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price_and_delta(
    spot: float,
    strike: float,
    t_years: float,
    sigma: float,
    *,
    option_type: str,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> tuple[float, float]:
    """Analytic Black-Scholes European price and delta (``(0, 1)`` for call, ``(-1, 0)`` for put)."""
    if spot <= 0.0 or strike <= 0.0 or t_years <= 0.0 or sigma <= 0.0:
        return 0.0, 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    df = math.exp(-r * t_years)
    nd1 = _norm_cdf(d1)
    if option_type == "call":
        return spot * nd1 - strike * df * _norm_cdf(d2), nd1
    return strike * df * _norm_cdf(-d2) - spot * (1.0 - nd1), nd1 - 1.0


def solve_iv_and_delta(
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    *,
    option_type: str,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> tuple[float | None, float | None]:
    """Safeguarded Newton-Raphson + bisection Black-Scholes IV solver over ``[0.01, 5.00]``."""
    if market_price <= 0.0 or spot <= 0.0 or strike <= 0.0 or t_years <= 1.0 / 3650.0:
        return None, None
    df = math.exp(-r * t_years)
    if option_type == "call":
        intrinsic = max(0.0, spot - strike * df)
        upper = spot
    else:
        intrinsic = max(0.0, strike * df - spot)
        upper = strike * df

    if market_price <= intrinsic + 1e-5 or market_price >= upper - 1e-5:
        return None, None

    lo, hi = 0.01, 5.00
    p_lo, _ = bs_price_and_delta(spot, strike, t_years, lo, option_type=option_type, r=r)
    p_hi, _ = bs_price_and_delta(spot, strike, t_years, hi, option_type=option_type, r=r)
    if market_price < p_lo or market_price > p_hi:
        return None, None

    sigma = min(max(math.sqrt(2.0 * math.pi / t_years) * (market_price / spot), lo), hi)
    sqrt_t = math.sqrt(t_years)
    for _ in range(36):
        price, delta = bs_price_and_delta(spot, strike, t_years, sigma, option_type=option_type, r=r)
        diff = price - market_price
        if abs(diff) <= 1e-7:
            return sigma, delta
        if diff < 0.0:
            lo = max(lo, sigma)
        else:
            hi = min(hi, sigma)
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
        vega = spot * _norm_pdf(d1) * sqrt_t
        if vega > 1e-8:
            cand = sigma - diff / vega
            sigma = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            sigma = 0.5 * (lo + hi)

    _, final_delta = bs_price_and_delta(spot, strike, t_years, sigma, option_type=option_type, r=r)
    return sigma, final_delta


def interpolate_constant_maturity_iv(
    atm_by_dte: list[tuple[int, float]],
    target_dte: int,
    *,
    min_dte: int,
    max_dte: int,
) -> float | None:
    """Variance-linear interpolation (``sigma^2 * T``) for constant-maturity ATM IV (e.g., 30d or 90d)."""
    pts = sorted((d, iv) for d, iv in atm_by_dte if min_dte <= d <= max_dte and np.isfinite(iv) and iv > 0.0)
    if not pts:
        return None
    below = [p for p in pts if p[0] <= target_dte]
    above = [p for p in pts if p[0] >= target_dte]
    if below and above:
        d1, iv1 = below[-1]
        d2, iv2 = above[0]
        if d1 == d2:
            return float(iv1)
        t1, t2, tt = d1 / 365.0, d2 / 365.0, target_dte / 365.0
        var1, var2 = iv1 * iv1 * t1, iv2 * iv2 * t2
        w = (tt - t1) / (t2 - t1)
        var_t = max(1e-10, var1 + w * (var2 - var1))
        return float(math.sqrt(var_t / tt))
    nearest = min(pts, key=lambda p: abs(p[0] - target_dte))
    return float(nearest[1])


def _summarize_solved_surface(
    solved_rows: list[tuple[int, str, float, float, float, float]],
    *,
    straddle_pct: float | None,
    straddle_dte: int | None,
    atr_pct_14: float | None,
    latest_catalyst_rx_1d: float | None,
) -> dict[str, Any]:
    atm_by_exp: dict[int, list[tuple[float, float]]] = {}
    for dte, _, k, sp_row, iv, _ in solved_rows:
        if sp_row > 0.0 and abs(k / sp_row - 1.0) <= 0.08:
            atm_by_exp.setdefault(dte, []).append((abs(k - sp_row), iv))
    atm_dte_iv: list[tuple[int, float]] = []
    for dte, cand_ivs in atm_by_exp.items():
        cand_ivs.sort(key=lambda x: x[0])
        top_k = [v for _, v in cand_ivs[:2]]
        atm_dte_iv.append((dte, float(sum(top_k) / len(top_k))))

    iv_30d = interpolate_constant_maturity_iv(atm_dte_iv, 30, min_dte=10, max_dte=55)
    iv_90d = interpolate_constant_maturity_iv(atm_dte_iv, 90, min_dte=55, max_dte=130)
    iv_term = float(iv_30d / iv_90d) if (iv_30d is not None and iv_90d is not None and iv_90d > 0.0) else None

    put_cands = [
        (abs(delta - (-0.25)), abs(dte - 30), iv)
        for dte, otype, _, _, iv, delta in solved_rows
        if otype == "put" and 14 <= dte <= 65 and -0.45 <= delta <= -0.10
    ]
    call_cands = [
        (abs(delta - 0.25), abs(dte - 30), iv)
        for dte, otype, _, _, iv, delta in solved_rows
        if otype == "call" and 14 <= dte <= 65 and 0.10 <= delta <= 0.45
    ]
    iv_put_25 = float(min(put_cands, key=lambda x: (x[0], x[1]))[2]) if put_cands else None
    iv_call_25 = float(min(call_cands, key=lambda x: (x[0], x[1]))[2]) if call_cands else None
    skew_25 = float(iv_put_25 - iv_call_25) if (iv_put_25 is not None and iv_call_25 is not None) else None

    iv_to_atr: float | None = None
    if iv_30d is not None and atr_pct_14 is not None and np.isfinite(atr_pct_14) and atr_pct_14 > 1e-6:
        iv_to_atr = float((iv_30d / math.sqrt(252.0)) / atr_pct_14)

    shock_ratio: float | None = None
    if (
        straddle_pct is not None
        and straddle_pct > 1e-5
        and latest_catalyst_rx_1d is not None
        and np.isfinite(latest_catalyst_rx_1d)
    ):
        shock_ratio = float(abs(latest_catalyst_rx_1d) / straddle_pct)

    return {
        "atm_straddle_pct": straddle_pct,
        "atm_straddle_dte": straddle_dte,
        "iv_30d": iv_30d,
        "iv_90d": iv_90d,
        "iv_term_30_90": iv_term,
        "iv_put_25d": iv_put_25,
        "iv_call_25d": iv_call_25,
        "put_call_skew_25d": skew_25,
        "atm_iv_to_atr_ratio": iv_to_atr,
        "catalyst_shock_to_straddle": shock_ratio,
    }


def compute_symbol_option_metrics(
    contracts_with_prices: list[tuple[OccContract, float, int]],
    *,
    spot_close: float,
    as_of_date: date,
    atr_pct_14: float | None = None,
    latest_catalyst_rx_1d: float | None = None,
) -> dict[str, Any]:
    """Compute front-week ATM Straddle %, 25d Put-Call IV Skew, and 30d/90d ATM IV from ``as_of_date`` bars."""
    if spot_close <= 0.0 or not contracts_with_prices:
        return _summarize_solved_surface(
            [], straddle_pct=None, straddle_dte=None, atr_pct_14=atr_pct_14, latest_catalyst_rx_1d=latest_catalyst_rx_1d
        )

    by_exp_strike: dict[tuple[date, float], dict[str, float]] = {}
    solved_rows: list[tuple[int, str, float, float, float, float]] = []
    for occ, px, n_trades in contracts_with_prices:
        if px <= 0.0 or n_trades < 1:
            continue
        dte = (occ.expiration - as_of_date).days
        if dte < 2 or dte > 130:
            continue
        by_exp_strike.setdefault((occ.expiration, occ.strike), {})[occ.option_type] = px
        iv, delta = solve_iv_and_delta(px, spot_close, occ.strike, dte / 365.0, option_type=occ.option_type)
        if iv is not None and delta is not None:
            solved_rows.append((dte, occ.option_type, occ.strike, spot_close, iv, delta))

    straddle_pct: float | None = None
    straddle_dte: int | None = None
    front_exps = sorted({exp for (exp, _) in by_exp_strike if 2 <= (exp - as_of_date).days <= 35})
    for exp in front_exps:
        both_strikes = [
            (abs(k - spot_close), k, sides["call"], sides["put"])
            for (e_k, k), sides in by_exp_strike.items()
            if e_k == exp and "call" in sides and "put" in sides and abs(k / spot_close - 1.0) <= 0.08
        ]
        if both_strikes:
            both_strikes.sort(key=lambda item: item[0])
            _, _, c_px, p_px = both_strikes[0]
            straddle_pct = float((c_px + p_px) / spot_close)
            straddle_dte = (exp - as_of_date).days
            break

    return _summarize_solved_surface(
        solved_rows,
        straddle_pct=straddle_pct,
        straddle_dte=straddle_dte,
        atr_pct_14=atr_pct_14,
        latest_catalyst_rx_1d=latest_catalyst_rx_1d,
    )


def compute_symbol_option_metrics_synchronized(
    observations: list[SynchronizedContractObservation],
    *,
    as_of_date: date,
    atr_pct_14: float | None = None,
    latest_catalyst_rx_1d: float | None = None,
) -> dict[str, Any]:
    """Compute option metrics strictly from timestamp-synchronized closing ``5Min`` option & underlying pairs."""
    empty_sync = {
        **_summarize_solved_surface(
            [], straddle_pct=None, straddle_dte=None, atr_pct_14=atr_pct_14, latest_catalyst_rx_1d=latest_catalyst_rx_1d
        ),
        "synchronized_contracts_used": 0,
        "latest_option_bar_utc": None,
        "max_spot_skew_seconds": None,
        "max_close_staleness_seconds": None,
    }
    if not observations:
        return empty_sync

    by_exp_strike: dict[tuple[date, float], dict[str, SynchronizedContractObservation]] = {}
    solved_rows: list[tuple[int, str, float, float, float, float]] = []
    used: list[SynchronizedContractObservation] = []

    for obs in observations:
        occ = obs.contract
        if obs.option_price <= 0.0 or obs.trade_count < 1 or obs.underlying_spot <= 0.0:
            continue
        dte = (occ.expiration - as_of_date).days
        if dte < 2 or dte > 130:
            continue
        used.append(obs)
        by_exp_strike.setdefault((occ.expiration, occ.strike), {})[occ.option_type] = obs
        iv, delta = solve_iv_and_delta(
            obs.option_price, obs.underlying_spot, occ.strike, dte / 365.0, option_type=occ.option_type
        )
        if iv is not None and delta is not None:
            solved_rows.append((dte, occ.option_type, occ.strike, obs.underlying_spot, iv, delta))

    if not used:
        return empty_sync

    straddle_pct: float | None = None
    straddle_dte: int | None = None
    front_exps = sorted({exp for (exp, _) in by_exp_strike if 2 <= (exp - as_of_date).days <= 35})
    for exp in front_exps:
        both_strikes: list[tuple[float, float, float, float]] = []
        for (e_k, k), sides in by_exp_strike.items():
            if e_k != exp or "call" not in sides or "put" not in sides:
                continue
            c_obs, p_obs = sides["call"], sides["put"]
            if abs((c_obs.option_bar_start_utc - p_obs.option_bar_start_utc).total_seconds()) > MAX_SPOT_SKEW_SECONDS:
                continue
            avg_spot = 0.5 * (c_obs.underlying_spot + p_obs.underlying_spot)
            if avg_spot > 0.0 and abs(k / avg_spot - 1.0) <= 0.08:
                both_strikes.append((abs(k - avg_spot), k, c_obs.option_price + p_obs.option_price, avg_spot))
        if both_strikes:
            both_strikes.sort(key=lambda item: item[0])
            _, _, tot_px, avg_sp = both_strikes[0]
            straddle_pct = float(tot_px / avg_sp)
            straddle_dte = (exp - as_of_date).days
            break

    return {
        **_summarize_solved_surface(
            solved_rows,
            straddle_pct=straddle_pct,
            straddle_dte=straddle_dte,
            atr_pct_14=atr_pct_14,
            latest_catalyst_rx_1d=latest_catalyst_rx_1d,
        ),
        "synchronized_contracts_used": len(used),
        "latest_option_bar_utc": max(o.option_bar_start_utc for o in used).isoformat(),
        "max_spot_skew_seconds": float(max(o.spot_skew_seconds for o in used)),
        "max_close_staleness_seconds": float(max(o.close_staleness_seconds for o in used)),
    }


__all__ = [
    "CLOSE_OBSERVATION_WINDOW_MINUTES", "DEFAULT_RISK_FREE_RATE", "FIVE_MIN_BAR_SECONDS",
    "HISTORICAL_SEALED_END", "MAX_CLOSE_STALENESS_SECONDS", "MAX_SPOT_SKEW_SECONDS",
    "OccContract", "OpraObservationPolicy", "OpraRegimeState", "SynchronizedContractObservation",
    "bs_price_and_delta", "compute_symbol_option_metrics", "compute_symbol_option_metrics_synchronized",
    "interpolate_constant_maturity_iv", "parse_occ_option_symbol", "resolve_opra_regime", "solve_iv_and_delta",
]
