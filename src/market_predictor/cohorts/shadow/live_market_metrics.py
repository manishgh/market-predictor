"""Causal OHLCV technical metrics, earnings-binary classifier, and 16-category news summaries."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, cast

import numpy as np
import pandas as pd

from market_predictor.catalysts.issuer_events.catalyst_decay import CatalystDecaySummary
from market_predictor.catalysts.issuer_events.earnings_surprise_parser import (
    extract_structured_earnings_surprise,
)
from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.catalysts.issuer_events.news_classifier.market_events import MarketEvents, market_events


@dataclass(frozen=True, slots=True)
class LiveTickerMetrics:
    """Per-ticker causal technical, liquidity, and Day-1 earnings metrics from OHLCV bars."""

    ref_close_usd: float | None = None
    median_dollar_volume_20d: float | None = None
    atr_14_pct: float | None = None
    realized_vol_20d: float | None = None
    mom_126d: float | None = None
    mom_252d: float | None = None
    prox_52w: float | None = None
    above_sma50: bool | None = None
    above_sma200: bool | None = None
    single_day_excess_return: float | None = None
    volume_ratio_20d: float | None = None
    day1_gap_pct: float | None = None
    day1_intraday_follow_through: float | None = None
    day1_close_location: float | None = None
    day1_high_usd: float | None = None
    day1_low_usd: float | None = None
    day1_midpoint_usd: float | None = None
    bars_available: bool = False
    has_decision_day_bar: bool = False


@dataclass(frozen=True, slots=True)
class LiveNewsSummary:
    """Per-ticker causal 16-category news catalyst and structured earnings-surprise summary."""

    negative_news_flag: bool | None = None
    positive_news_flag: bool | None = None
    fresh_earnings_news_catalyst: bool | None = None
    guidance_cut_or_miss: bool | None = None
    net_catalyst_sentiment_5d: float | None = None
    eps_surprise_pct: float | None = None
    revenue_surprise_pct: float | None = None
    double_beat: bool | None = None
    big_double_beat: bool | None = None
    guidance_raise: bool | None = None
    events: MarketEvents | None = None
    decay_summary: CatalystDecaySummary | None = None
    hard_negative_news_flag: bool | None = None
    soft_negative_news_weight: float | None = None
    net_decayed_catalyst_score: float | None = None


def _opt_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _opt_date(raw: object) -> date | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, pd.Timestamp):
        return None if pd.isna(raw) else date(int(raw.year), int(raw.month), int(raw.day))
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _clean_text(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return None
    text = str(raw).strip()
    return None if (not text or text.lower() in {"nan", "none", "nat", "-"}) else text


def compute_ticker_technical_metrics(
    bars_df: pd.DataFrame | None,
    *,
    decision_date: date,
) -> dict[str, LiveTickerMetrics]:
    """Compute strictly causal per-ticker OHLCV metrics from bars with ``bar_date <= decision_date``."""
    if bars_df is None or bars_df.empty:
        return {}
    df = bars_df.copy()
    sym_col = "symbol" if "symbol" in df.columns else ("ticker" if "ticker" in df.columns else None)
    d_col = "date" if "date" in df.columns else ("session_date" if "session_date" in df.columns else None)
    if sym_col is None or d_col is None or "close" not in df.columns:
        return {}
    df["_sym"] = df[sym_col].astype(str).str.strip().str.upper()
    df["_date"] = pd.to_datetime(df[d_col], errors="coerce").dt.date
    df = df.loc[df["_sym"].ne("") & df["_date"].notna() & (df["_date"] <= decision_date)].copy()
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    df = df.sort_values(["_sym", "_date"], kind="mergesort").drop_duplicates(["_sym", "_date"], keep="last")

    spy_ret_1d: float | None = None
    spy_sub = df.loc[df["_sym"] == "SPY"]
    if len(spy_sub) >= 2 and spy_sub["_date"].iloc[-1] == decision_date:
        c0, c1 = _opt_float(spy_sub["close"].iloc[-2]), _opt_float(spy_sub["close"].iloc[-1])
        if c0 is not None and c1 is not None and c0 > 0.0:
            spy_ret_1d = c1 / c0 - 1.0

    out: dict[str, LiveTickerMetrics] = {}
    for sym, grp in df.groupby("_sym", sort=False):
        closes = grp["close"].to_numpy(dtype=np.float64)
        highs = grp["high"].to_numpy(dtype=np.float64)
        lows = grp["low"].to_numpy(dtype=np.float64)
        opens = grp["open"].to_numpy(dtype=np.float64)
        vols = grp["volume"].to_numpy(dtype=np.float64)
        dates_arr = grp["_date"].tolist()
        ref_close = float(closes[-1]) if (len(closes) > 0 and np.isfinite(closes[-1]) and closes[-1] > 0.0) else None
        if ref_close is None or (decision_date - dates_arr[-1]).days > 7:
            continue

        is_exact_decision_bar = bool(dates_arr[-1] == decision_date)

        dv_20 = (closes * vols)[-20:]
        dv_fin = dv_20[np.isfinite(dv_20) & (dv_20 > 0.0)]
        med_dv = float(np.median(dv_fin)) if len(dv_fin) >= 5 else None

        atr_pct: float | None = None
        if len(closes) >= 15:
            prev_c, h14, l14 = closes[-15:-1], highs[-14:], lows[-14:]
            if np.all(np.isfinite(h14)) and np.all(np.isfinite(l14)) and np.all(np.isfinite(prev_c)):
                tr = np.maximum(h14 - l14, np.maximum(np.abs(h14 - prev_c), np.abs(l14 - prev_c)))
                atr_pct = float(np.mean(tr) / ref_close)

        rvol_20: float | None = None
        if len(closes) >= 16:
            tail = closes[-21:]
            if np.all(np.isfinite(tail)) and np.all(tail > 0.0):
                rets = tail[1:] / tail[:-1] - 1.0
                if len(rets) >= 15:
                    rvol_20 = float(np.std(rets, ddof=1))

        c127 = closes[-127] if len(closes) >= 127 else math.nan
        c253 = closes[-253] if len(closes) >= 253 else math.nan
        mom_126 = float(ref_close / c127 - 1.0) if (np.isfinite(c127) and c127 > 0.0) else None
        mom_252 = float(ref_close / c253 - 1.0) if (np.isfinite(c253) and c253 > 0.0) else None
        prox_52w: float | None = None
        if len(closes) >= 200:
            w252 = closes[-252:]
            w252_f = w252[np.isfinite(w252) & (w252 > 0.0)]
            if len(w252_f) >= 200 and float(np.max(w252_f)) > 0.0:
                prox_52w = float(ref_close / float(np.max(w252_f)))
        above_50 = bool(ref_close > float(np.mean(closes[-50:]))) if (len(closes) >= 50 and np.all(np.isfinite(closes[-50:]))) else None
        above_200 = bool(ref_close > float(np.mean(closes[-200:]))) if (len(closes) >= 200 and np.all(np.isfinite(closes[-200:]))) else None

        prev_close = closes[-2] if len(closes) >= 2 else math.nan
        has_prev = bool(np.isfinite(prev_close) and prev_close > 0.0)
        excess_1d = (
            float((ref_close / prev_close - 1.0) - spy_ret_1d)
            if (is_exact_decision_bar and has_prev and spy_ret_1d is not None)
            else None
        )
        vol_ratio: float | None = None
        if is_exact_decision_bar and len(vols) >= 21 and np.isfinite(vols[-1]) and np.all(np.isfinite(vols[-21:-1])):
            avg_prev = float(np.mean(vols[-21:-1]))
            if avg_prev > 0.0:
                vol_ratio = float(vols[-1] / avg_prev)

        o_last, h_last, l_last = opens[-1], highs[-1], lows[-1]
        gap_pct = float(o_last / prev_close - 1.0) if (is_exact_decision_bar and has_prev and np.isfinite(o_last)) else None
        follow = float(ref_close / o_last - 1.0) if (is_exact_decision_bar and np.isfinite(o_last) and o_last > 0.0) else None
        has_hl = bool(is_exact_decision_bar and np.isfinite(h_last) and np.isfinite(l_last) and h_last > l_last)
        cloc = float((ref_close - l_last) / (h_last - l_last)) if has_hl else None
        d1_hi = float(h_last) if (is_exact_decision_bar and np.isfinite(h_last) and h_last > 0.0) else None
        d1_lo = float(l_last) if (is_exact_decision_bar and np.isfinite(l_last) and l_last > 0.0) else None
        d1_mid = float((d1_hi + d1_lo) / 2.0) if (d1_hi is not None and d1_lo is not None) else None

        out[str(sym)] = LiveTickerMetrics(
            ref_close_usd=ref_close, median_dollar_volume_20d=med_dv, atr_14_pct=atr_pct,
            realized_vol_20d=rvol_20, mom_126d=mom_126, mom_252d=mom_252, prox_52w=prox_52w,
            above_sma50=above_50, above_sma200=above_200, single_day_excess_return=excess_1d,
            volume_ratio_20d=vol_ratio, day1_gap_pct=gap_pct, day1_intraday_follow_through=follow,
            day1_close_location=cloc, day1_high_usd=d1_hi, day1_low_usd=d1_lo, day1_midpoint_usd=d1_mid,
            bars_available=True, has_decision_day_bar=is_exact_decision_bar,
        )
    return out


def classify_overnight_earnings_binary(
    earnings_date_raw: object,
    earnings_session_raw: object,
    *,
    decision_date: date,
    intended_entry_date: date,
    session_after_entry_date: date,
) -> tuple[bool | None, str | None]:
    """Return ``(overnight_earnings_binary, upcoming_earnings_date_iso)``; fail-closed on UNKNOWN session."""
    ed = _opt_date(earnings_date_raw)
    if ed is None:
        return None, None
    sess = (_clean_text(earnings_session_raw) or "UNKNOWN").upper()
    upcoming_iso = ed.isoformat() if ed >= decision_date else None
    is_binary = bool(
        (ed == decision_date and sess in {"AMC", "UNKNOWN"})
        or (ed == intended_entry_date)
        or (ed == session_after_entry_date and sess == "BMO")
    )
    return is_binary, upcoming_iso


def is_binary_biotech_stock(industry_raw: object) -> bool:
    """Flag binary clinical biotechnology issuers from observed industry taxonomy."""
    ind = (_clean_text(industry_raw) or "").lower()
    return "biotechnology" in ind or "biotech" in ind


def summarize_causal_news_by_ticker(
    articles: Sequence[NewsArticleRecord],
    *,
    decision_cutoff_utc: datetime,
) -> dict[str, LiveNewsSummary]:
    """Classify per-ticker direct-issuer news strictly pre-cutoff using the 16-category classifier."""
    if not articles:
        return {}
    by_tk: dict[str, list[NewsArticleRecord]] = {}
    for art in articles:
        if art.available_at_utc > decision_cutoff_utc or (art.first_observed_utc and art.first_observed_utc > decision_cutoff_utc):
            continue
        by_tk.setdefault(art.ticker.strip().upper(), []).append(art)
    summaries: dict[str, LiveNewsSummary] = {}
    for tk, tk_articles in by_tk.items():
        events = market_events(tk_articles, ticker=tk, cutoff=decision_cutoff_utc)
        pos_5d, neg_5d = events.positive_count, events.negative_count
        earn_cats = {"earnings_beat", "earnings_miss", "guidance_raise", "guidance_cut"}
        neg_earn_cats = {"earnings_miss", "guidance_cut"}
        has_refined_earn = bool((set(events.positives) | set(events.negatives)) & earn_cats)
        has_refined_neg_earn = bool(set(events.negatives) & neg_earn_cats)
        surp = extract_structured_earnings_surprise(tk_articles, decision_cutoff_utc=decision_cutoff_utc)
        has_struct = (
            surp.eps_surprise_pct is not None
            or surp.revenue_surprise_pct is not None
            or surp.eps_beat
            or surp.revenue_beat
            or surp.eps_miss
            or surp.revenue_miss
            or surp.guidance_raise
            or surp.guidance_cut
        )
        summaries[tk] = LiveNewsSummary(
            negative_news_flag=neg_5d > 0.0,
            positive_news_flag=pos_5d > 0.0,
            fresh_earnings_news_catalyst=has_refined_earn or has_struct,
            guidance_cut_or_miss=has_refined_neg_earn or surp.guidance_cut or surp.eps_miss or surp.revenue_miss,
            events=events,
            net_catalyst_sentiment_5d=float(pos_5d - neg_5d),
            eps_surprise_pct=surp.eps_surprise_pct,
            revenue_surprise_pct=surp.revenue_surprise_pct,
            double_beat=surp.double_beat if has_struct else None,
            big_double_beat=surp.big_double_beat if has_struct else None,
            guidance_raise=surp.guidance_raise if has_struct else None,
        )
    return summaries


__all__ = [
    "LiveNewsSummary",
    "LiveTickerMetrics",
    "_clean_text",
    "_opt_date",
    "_opt_float",
    "classify_overnight_earnings_binary",
    "compute_ticker_technical_metrics",
    "is_binary_biotech_stock",
    "summarize_causal_news_by_ticker",
]
