"""Per-cohort live scoring engines for sp500, midcap_liquid, and catalyst_earnings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from market_predictor.cohorts.shadow.contracts import (
    DEFAULT_MAX_CHASE_GAP_PCT,
    DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
    ShadowCandidateRow,
)
from market_predictor.cohorts.shadow.live_data_loader import LiveSnapshotInputs
from market_predictor.cohorts.shadow.live_market_metrics import (
    LiveNewsSummary,
    LiveTickerMetrics,
    _clean_text,
    _opt_date,
    _opt_float,
    classify_overnight_earnings_binary,
    is_binary_biotech_stock,
)
from market_predictor.core.run_config import MidcapLiquidRunConfig, Sp500TwoSignalRunConfig
from market_predictor.features.signals import (
    combine_two_signals,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR


def _pct_ranks(values: Mapping[str, float]) -> dict[str, float]:
    if not values:
        return {}
    ranked = pd.Series(values, dtype="float64").rank(method="average", pct=True)
    return {str(k): float(v) for k, v in ranked.items()}


def _finviz_perf_fallback(row: Mapping[str, Any]) -> float | None:
    vals = [v for k in ("perf_half_year", "perf_year", "perf_quarter", "perf_month") if (v := _opt_float(row.get(k))) is not None]
    if vals:
        return float(sum(vals) / len(vals))
    tp, px = _opt_float(row.get("target_price")), _opt_float(row.get("price"))
    return float(tp / px - 1.0) if (tp is not None and px is not None and px > 0.0) else None


def _base_record(
    *,
    inputs: LiveSnapshotInputs, cohort: str, ticker: str, security_id: str, sector: str,
    score: float, rank_pct: float | None, binary_biotech: bool, metrics: LiveTickerMetrics,
    ref_close: float | None, overnight_binary: bool | None, upcoming_ed: str | None,
    finra_dtc: float | None, finra_veto: bool | None, tech_sig: dict[str, Any],
    cat_sig: dict[str, Any], action: str, explanation: str, unavailable: list[str],
) -> dict[str, Any]:
    return {
        "decision_date": inputs.decision_date.isoformat(),
        "intended_entry_date": inputs.intended_entry_date.isoformat(),
        "cohort": cohort, "security_id": security_id, "ticker": ticker,
        "sector": sector or UNKNOWN_SECTOR, "score": float(score), "momentum_rank_pct": rank_pct,
        "binary_biotech": bool(binary_biotech), "ref_close_usd": ref_close,
        "median_dollar_volume_20d": metrics.median_dollar_volume_20d,
        "atr_14_pct": metrics.atr_14_pct, "realized_vol_20d": metrics.realized_vol_20d,
        "max_unfavorable_gap_pct": DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
        "max_chase_gap_pct": DEFAULT_MAX_CHASE_GAP_PCT,
        "macro_2of3_stress": inputs.macro_state.macro_2of3_stress,
        "vix_backwardation": inputs.macro_state.vix_backwardation,
        "finra_days_to_cover": finra_dtc, "finra_dtc_veto": finra_veto,
        "overnight_earnings_binary": overnight_binary, "upcoming_earnings_date": upcoming_ed,
        "target_weight": 0.0, "technical_signal": tech_sig, "catalyst_news_signal": cat_sig,
        "combined_signal_action": action, "explanation": explanation,
        "unavailable_features": sorted(dict.fromkeys(unavailable)), "actionable": False,
    }


def _to_candidate_rows(records: Sequence[Mapping[str, Any]], *, top_k: int, buy_actions: frozenset[str]) -> tuple[ShadowCandidateRow, ...]:
    selected = list(records[:top_k])
    buy_idx = {i for i, r in enumerate(selected) if str(r["combined_signal_action"]) in buy_actions}
    equal_w = (1.0 / float(len(buy_idx))) if buy_idx else 0.0
    rows: list[ShadowCandidateRow] = []
    for rank_idx, rec in enumerate(selected, start=1):
        w = equal_w if (rank_idx - 1) in buy_idx else 0.0
        if isinstance(rec, dict):
            rec["target_weight"] = w
        rows.append(
            ShadowCandidateRow(
                rank=rank_idx, security_id=str(rec["security_id"]), ticker=str(rec["ticker"]),
                cohort=str(rec["cohort"]), sector=str(rec["sector"]), score=float(rec["score"]),
                binary_biotech=bool(rec["binary_biotech"]),
                median_dollar_volume_20d=_opt_float(rec.get("median_dollar_volume_20d")),
                target_weight=w, actionable=False,
                technical_signal=dict(rec["technical_signal"]),
                catalyst_news_signal=dict(rec["catalyst_news_signal"]),
                combined_signal_action=str(rec["combined_signal_action"]),
                ref_close_usd=_opt_float(rec.get("ref_close_usd")),
                atr_14_pct=_opt_float(rec.get("atr_14_pct")),
                max_unfavorable_gap_pct=_opt_float(rec.get("max_unfavorable_gap_pct")),
                max_chase_gap_pct=_opt_float(rec.get("max_chase_gap_pct")),
                macro_2of3_stress=rec.get("macro_2of3_stress"),
                vix_backwardation=rec.get("vix_backwardation"),
                finra_days_to_cover=_opt_float(rec.get("finra_days_to_cover")),
                finra_dtc_veto=rec.get("finra_dtc_veto"),
                overnight_earnings_binary=rec.get("overnight_earnings_binary"),
                upcoming_earnings_date=rec.get("upcoming_earnings_date"),
            )
        )
    return tuple(rows)


def score_sp500_live(
    inputs: LiveSnapshotInputs, cfg: Sp500TwoSignalRunConfig, top_k: int, screener_by_tk: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score active, non-excluded S&P 500 constituents using Two-Signal momentum + VIX panic + earnings guard."""
    mom126: dict[str, float] = {}
    mom252: dict[str, float] = {}
    prox52: dict[str, float] = {}
    fb_mom: dict[str, float] = {}
    pre_rows: list[tuple[str, LiveTickerMetrics, float, Mapping[str, Any]]] = []
    for tk in sorted(inputs.sp500_tickers - inputs.excluded_tickers):
        sc_row = screener_by_tk.get(tk, {})
        m = inputs.metrics_by_ticker.get(tk, LiveTickerMetrics())
        ref_close = m.ref_close_usd if m.ref_close_usd is not None else _opt_float(sc_row.get("price"))
        if ref_close is None or ref_close < 5.0:
            continue
        pre_rows.append((tk, m, ref_close, sc_row))
        if m.mom_126d is not None:
            mom126[tk] = m.mom_126d
        if m.mom_252d is not None:
            mom252[tk] = m.mom_252d
        if m.prox_52w is not None:
            prox52[tk] = m.prox_52w
        if m.mom_126d is None and m.mom_252d is None and (fv := _finviz_perf_fallback(sc_row)) is not None:
            fb_mom[tk] = fv

    r126, r252, rprox, rfb = _pct_ranks(mom126), _pct_ranks(mom252), _pct_ranks(prox52), _pct_ranks(fb_mom)
    raw_scores: dict[str, float] = {}
    for tk, _m, _px, _sc in pre_rows:
        parts = [v for v in (r126.get(tk), r252.get(tk), rprox.get(tk)) if v is not None]
        base = float(sum(parts) / len(parts)) if parts else rfb.get(tk)
        if base is None:
            continue
        if inputs.news_by_ticker.get(tk, LiveNewsSummary()).positive_news_flag is True:
            base += cfg.positive_precursor_news_boost
        raw_scores[tk] = base
    rank_pcts = _pct_ranks(raw_scores)

    scored: list[dict[str, Any]] = []
    for tk, m, ref_close, sc_row in pre_rows:
        if tk not in raw_scores:
            continue
        meta = inputs.sp500_meta.get(tk, {})
        sid = meta.get("security_id") or f"ticker:{tk}"
        sector = _clean_text(sc_row.get("sector")) or meta.get("sector") or UNKNOWN_SECTOR
        biotech = is_binary_biotech_stock(sc_row.get("industry") or meta.get("industry"))
        news = inputs.news_by_ticker.get(tk, LiveNewsSummary())
        unavail = (
            ["bars_ohlcv", "median_dollar_volume_20d", "atr_14_pct", "mom_126d", "mom_252d"]
            if not m.bars_available
            else [
                nm
                for nm, val in (
                    ("mom_126d", m.mom_126d), ("mom_252d", m.mom_252d),
                    ("atr_14_pct", m.atr_14_pct), ("median_dollar_volume_20d", m.median_dollar_volume_20d),
                )
                if val is None
            ]
        )
        if inputs.macro_state.vix_backwardation is None:
            unavail.append("vix_backwardation")
        ov_bin, up_ed = classify_overnight_earnings_binary(
            sc_row.get("earnings_date"), sc_row.get("earnings_session"),
            decision_date=inputs.decision_date, intended_entry_date=inputs.intended_entry_date,
            session_after_entry_date=inputs.session_after_entry_date,
        )
        dtc = inputs.finra_dtc_by_symbol.get(tk)
        dtc_veto = (tk in inputs.finra_dtc_veto_symbols) if dtc is not None else None
        tech = evaluate_technical_signal(
            score=raw_scores[tk], momentum_rank_pct=rank_pcts.get(tk),
            above_sma50=m.above_sma50, above_sma200=m.above_sma200,
            buy_rank_threshold=cfg.buy_rank_threshold, hold_rank_threshold=cfg.hold_rank_threshold,
        )
        cat = evaluate_catalyst_news_signal(
            negative_news_flag=news.negative_news_flag if cfg.enable_negative_news_exit else None,
            positive_news_flag=news.positive_news_flag,
            single_day_excess_return=m.single_day_excess_return, volume_ratio_20d=m.volume_ratio_20d,
            vix_backwardation=inputs.macro_state.vix_backwardation if cfg.enable_vix_panic_shield else None,
            binary_biotech=biotech, shock_drop_threshold=cfg.shock_drop_threshold, shock_volume_ratio=cfg.shock_volume_ratio,
        )
        dec = combine_two_signals(tech, cat)
        action, explanation = str(dec.combined_action), dec.explanation
        if action == "SELL_MACRO_PANIC":
            explanation = f"{explanation} Defensive asset target: {cfg.defensive_asset}."
        elif ov_bin is True and action == "BUY":
            action = "AVOID_OVERNIGHT_BINARY"
            explanation = f"Avoid new entry before upcoming earnings print ({up_ed}); {explanation}"
        scored.append(_base_record(
            inputs=inputs, cohort="sp500", ticker=tk, security_id=sid, sector=sector,
            score=raw_scores[tk], rank_pct=rank_pcts.get(tk), binary_biotech=biotech,
            metrics=m, ref_close=ref_close, overnight_binary=ov_bin, upcoming_ed=up_ed,
            finra_dtc=dtc, finra_veto=dtc_veto, tech_sig=tech.to_dict(), cat_sig=cat.to_dict(),
            action=action, explanation=explanation, unavailable=unavail,
        ))

    scored.sort(key=lambda r: (-float(r["score"]), str(r["security_id"])))
    return scored, _to_candidate_rows(scored, top_k=top_k, buy_actions=frozenset({"BUY"}))


def score_midcap_live(
    inputs: LiveSnapshotInputs, cfg: MidcapLiquidRunConfig, top_k: int, screener_by_tk: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score liquid ex-S&P 500 mid-caps with sector/vol neutralization, FINRA DTC veto, and 2-of-3 macro shield."""
    elig_items: list[tuple[str, LiveTickerMetrics, float, Mapping[str, Any], str, bool]] = []
    vol_adj_mom: dict[str, float] = {}
    qual_val: dict[str, float] = {}
    for tk, sc_row in sorted(screener_by_tk.items()):
        if tk in inputs.sp500_tickers or tk in inputs.excluded_tickers:
            continue
        mcap = _opt_float(sc_row.get("market_cap_usd"))
        if mcap is None or mcap < cfg.min_market_cap_usd:
            continue
        m = inputs.metrics_by_ticker.get(tk, LiveTickerMetrics())
        ref_close = m.ref_close_usd if m.ref_close_usd is not None else _opt_float(sc_row.get("price"))
        if ref_close is None or ref_close < cfg.min_close_price_usd:
            continue
        if m.bars_available:
            if m.median_dollar_volume_20d is None or m.median_dollar_volume_20d < cfg.min_adv_20d_usd:
                continue
            if m.realized_vol_20d is not None and m.realized_vol_20d < cfg.min_realized_vol_20d:
                continue
        else:
            vol_sc = _opt_float(sc_row.get("volume"))
            if vol_sc is None or (ref_close * vol_sc) < cfg.min_adv_20d_usd:
                continue
        biotech = is_binary_biotech_stock(sc_row.get("industry"))
        if cfg.exclude_binary_biotech and biotech:
            continue
        sector = _clean_text(sc_row.get("sector")) or UNKNOWN_SECTOR
        elig_items.append((tk, m, ref_close, sc_row, sector, biotech))

        mom_parts = [v for v in (m.mom_126d, m.mom_252d) if v is not None]
        raw_mom = float(sum(mom_parts) / len(mom_parts)) if mom_parts else _finviz_perf_fallback(sc_row)
        if raw_mom is not None:
            vol_adj_mom[tk] = raw_mom / (max(m.realized_vol_20d, 0.01) if m.realized_vol_20d is not None else 0.02)
        if (fpe := _opt_float(sc_row.get("forward_pe"))) is not None and fpe > 0.0:
            qual_val[tk] = 1.0 / fpe

    rmom, rqual = _pct_ranks(vol_adj_mom), _pct_ranks(qual_val)
    by_sector: dict[str, list[tuple[str, float]]] = {}
    for tk, _m, _px, sc_row, sector, _bio in elig_items:
        parts = [v for v in (rmom.get(tk), rqual.get(tk)) if v is not None]
        if not parts:
            continue
        comp = float(sum(parts) / len(parts))
        if (sent := inputs.news_by_ticker.get(tk, LiveNewsSummary()).net_catalyst_sentiment_5d) is not None:
            comp += 0.03 * max(-1.0, min(1.0, sent))
        if (eps_s := _opt_float(sc_row.get("eps_surprise_pct"))) is not None:
            comp += 0.02 * max(-1.0, min(1.0, eps_s / 20.0))
        by_sector.setdefault(sector, []).append((tk, comp))

    neutral_scores: dict[str, float] = {}
    for pairs in by_sector.values():
        mean_val = sum(v for _, v in pairs) / len(pairs) if len(pairs) >= 2 else 0.0
        for tk, val in pairs:
            neutral_scores[tk] = val - mean_val
    rank_pcts = _pct_ranks(neutral_scores)

    shield_mode = cfg.effective_macro_shield_mode
    macro_park = bool(
        (shield_mode == "macro_2of3" and inputs.macro_state.macro_2of3_stress is True)
        or (shield_mode == "vix_1d" and inputs.macro_state.vix_backwardation is True)
    )

    scored: list[dict[str, Any]] = []
    for tk, m, ref_close, sc_row, sector, biotech in elig_items:
        if tk not in neutral_scores:
            continue
        news = inputs.news_by_ticker.get(tk, LiveNewsSummary())
        unavail = [] if m.bars_available else ["bars_ohlcv", "median_dollar_volume_20d", "atr_14_pct", "realized_vol_20d"]
        dtc = inputs.finra_dtc_by_symbol.get(tk)
        if dtc is None:
            unavail.append("finra_days_to_cover")
        dtc_veto = (tk in inputs.finra_dtc_veto_symbols) if dtc is not None else None
        ov_bin, up_ed = classify_overnight_earnings_binary(
            sc_row.get("earnings_date"), sc_row.get("earnings_session"), decision_date=inputs.decision_date,
            intended_entry_date=inputs.intended_entry_date, session_after_entry_date=inputs.session_after_entry_date,
        )
        tech = evaluate_technical_signal(
            score=neutral_scores[tk], momentum_rank_pct=rank_pcts.get(tk),
            above_sma50=m.above_sma50, above_sma200=m.above_sma200,
        )
        cat = evaluate_catalyst_news_signal(
            negative_news_flag=news.negative_news_flag, positive_news_flag=news.positive_news_flag,
            single_day_excess_return=m.single_day_excess_return, volume_ratio_20d=m.volume_ratio_20d,
            vix_backwardation=inputs.macro_state.vix_backwardation, binary_biotech=biotech,
        )
        dec = combine_two_signals(tech, cat)
        action, explanation = str(dec.combined_action), dec.explanation
        if macro_park:
            action = "PARK_SPY_STRESS"
            explanation = f"Macro {shield_mode} stress shield active; park in {cfg.defensive_asset}."
        elif dtc_veto is True:
            action = "VETO_HIGH_DTC"
            max_dtc = cfg.max_finra_days_to_cover
            explanation = (
                f"Causal FINRA short-interest veto: DTC={dtc:.2f} > {max_dtc:.1f}d."
                if (dtc is not None and max_dtc is not None)
                else "Causal FINRA high days-to-cover veto active."
            )
        elif ov_bin is True and action in {"BUY", "HOLD"}:
            action, explanation = "AVOID_OVERNIGHT_BINARY", f"Avoid entry ahead of imminent earnings print ({up_ed})."
        scored.append(_base_record(
            inputs=inputs, cohort="midcap_liquid", ticker=tk, security_id=f"ticker:{tk}", sector=sector,
            score=neutral_scores[tk], rank_pct=rank_pcts.get(tk), binary_biotech=biotech,
            metrics=m, ref_close=ref_close, overnight_binary=ov_bin, upcoming_ed=up_ed,
            finra_dtc=dtc, finra_veto=dtc_veto, tech_sig=tech.to_dict(), cat_sig=cat.to_dict(),
            action=action, explanation=explanation, unavailable=unavail,
        ))

    scored.sort(key=lambda r: (-float(r["score"]), str(r["security_id"])))
    shortlist_pool = [r for r in scored if r["combined_signal_action"] != "VETO_HIGH_DTC"]
    return scored, _to_candidate_rows(shortlist_pool, top_k=top_k, buy_actions=frozenset({"BUY"}))


def score_catalyst_earnings_live(
    inputs: LiveSnapshotInputs, top_k: int, screener_by_tk: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score fresh Day-1 earnings confirmation events vs. upcoming unannounced prints (AVOID_OVERNIGHT_BINARY)."""
    scored: list[dict[str, Any]] = []
    for tk in sorted((set(screener_by_tk) | set(inputs.news_by_ticker)) - inputs.excluded_tickers):
        sc_row = screener_by_tk.get(tk, {})
        m = inputs.metrics_by_ticker.get(tk, LiveTickerMetrics())
        ref_close = m.ref_close_usd if m.ref_close_usd is not None else _opt_float(sc_row.get("price"))
        if ref_close is None or ref_close < 5.0:
            continue
        ed = _opt_date(sc_row.get("earnings_date"))
        esess = (_clean_text(sc_row.get("earnings_session")) or "UNKNOWN").upper()
        news = inputs.news_by_ticker.get(tk, LiveNewsSummary())
        ov_bin, up_ed = classify_overnight_earnings_binary(
            ed, esess, decision_date=inputs.decision_date,
            intended_entry_date=inputs.intended_entry_date, session_after_entry_date=inputs.session_after_entry_date,
        )
        fresh = bool(
            (ed == inputs.decision_date and esess == "BMO")
            or (ed == inputs.prior_session_date and esess == "AMC")
            or (news.fresh_earnings_news_catalyst is True)
        )
        if not fresh and ov_bin is not True:
            continue

        biotech = is_binary_biotech_stock(sc_row.get("industry"))
        sector = _clean_text(sc_row.get("sector")) or UNKNOWN_SECTOR
        eps_s, gap = _opt_float(sc_row.get("eps_surprise_pct")), m.day1_gap_pct
        follow, cloc = m.day1_intraday_follow_through, m.day1_close_location
        dtc = inputs.finra_dtc_by_symbol.get(tk)
        dtc_veto = (tk in inputs.finra_dtc_veto_symbols) if dtc is not None else None

        score = (
            (4.0 * max(-0.20, min(0.20, gap)) if gap is not None else 0.0)
            + (0.5 * (cloc - 0.5) if cloc is not None else 0.0)
            + (0.3 * max(-1.0, min(1.0, eps_s / 15.0)) if eps_s is not None else 0.0)
            + (0.25 if news.positive_news_flag is True else 0.0)
            - (0.75 if (news.guidance_cut_or_miss is True or news.negative_news_flag is True) else 0.0)
        )
        if ov_bin is True:
            action, explanation, score = "AVOID_OVERNIGHT_BINARY", f"Upcoming unannounced earnings print ({up_ed}).", min(score, -0.5)
        elif news.guidance_cut_or_miss is True or news.negative_news_flag is True or (gap is not None and gap <= -0.05) or biotech:
            action, score = "VETO_NEGATIVE_CATALYST", min(score, -0.25)
            explanation = "Guidance cut, earnings miss, negative gap, or binary biotech veto."
        else:
            pos = (gap is not None and gap >= 0.02) or (eps_s is not None and eps_s > 0.0) or (news.positive_news_flag is True)
            if pos and follow is not None and follow <= 0.0 and (cloc is None or cloc >= 0.35):
                action = "BUY_PULLBACK_EARNINGS_CONFIRMATION"
                explanation = "Positive earnings catalyst with constructive Day-1 intraday pullback."
            elif pos:
                action, explanation = "BUY_POST_EARNINGS_DRIFT", "Positive earnings confirmation for post-earnings drift."
            else:
                action, explanation = "HOLD", "Fresh earnings event without positive Day-1 confirmation threshold."

        tech = evaluate_technical_signal(score=score, above_sma50=m.above_sma50, above_sma200=m.above_sma200)
        has_neg_input = news.guidance_cut_or_miss is not None or news.negative_news_flag is not None
        neg_flag = (news.guidance_cut_or_miss is True or news.negative_news_flag is True) if has_neg_input else None
        cat = evaluate_catalyst_news_signal(
            negative_news_flag=neg_flag, positive_news_flag=news.positive_news_flag,
            sec_8k_202_reaction=gap, vix_backwardation=inputs.macro_state.vix_backwardation, binary_biotech=biotech,
        )
        scored.append(_base_record(
            inputs=inputs, cohort="catalyst_earnings", ticker=tk, security_id=f"ticker:{tk}", sector=sector,
            score=score, rank_pct=None, binary_biotech=biotech, metrics=m, ref_close=ref_close,
            overnight_binary=ov_bin, upcoming_ed=up_ed, finra_dtc=dtc, finra_veto=dtc_veto,
            tech_sig=tech.to_dict(), cat_sig=cat.to_dict(), action=action, explanation=explanation,
            unavailable=[] if m.bars_available else ["bars_ohlcv", "median_dollar_volume_20d", "atr_14_pct"],
        ))

    buy_set = frozenset({"BUY_PULLBACK_EARNINGS_CONFIRMATION", "BUY_POST_EARNINGS_DRIFT"})
    scored.sort(key=lambda r: (0 if r["combined_signal_action"] in buy_set else 1, -float(r["score"]), str(r["security_id"])))
    return scored, _to_candidate_rows(scored, top_k=top_k, buy_actions=buy_set)


__all__ = ["score_catalyst_earnings_live", "score_midcap_live", "score_sp500_live"]
