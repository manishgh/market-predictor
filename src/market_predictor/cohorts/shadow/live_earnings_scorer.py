"""Strictly causal advisory Desk scorer for fresh earnings prints (Big Double Beats & pullback zones)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from market_predictor.catalysts.issuer_events.catalyst_decay import SOFT_NEGATIVE_SELL_THRESHOLD
from market_predictor.cohorts.shadow.contracts import ShadowCandidateRow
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
from market_predictor.features.signals import (
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)
from market_predictor.universe.sectors import UNKNOWN_SECTOR

MIN_EARNINGS_DESK_ADV_USD = 50_000_000.0


def score_catalyst_earnings_live(
    inputs: LiveSnapshotInputs,
    top_k: int,
    screener_by_tk: Mapping[str, Mapping[str, Any]],
    *,
    build_base_record: Any,
    to_candidate_rows: Any,
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score fresh Day-1 earnings prints prioritizing real Big Double Beats & Stage-2 pullback zones."""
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
        eps_s = news.eps_surprise_pct if news.eps_surprise_pct is not None else _opt_float(sc_row.get("eps_surprise_pct"))
        rev_s = news.revenue_surprise_pct
        gap, follow, cloc = m.day1_gap_pct, m.day1_intraday_follow_through, m.day1_close_location
        dtc = inputs.finra_dtc_by_symbol.get(tk)
        dtc_veto = (tk in inputs.finra_dtc_veto_symbols) if dtc is not None else None
        big_beat = news.big_double_beat is True
        dbl_beat = news.double_beat is True
        stage2_ok = m.has_decision_day_bar and m.above_sma200 is True
        liq_ok = (
            m.has_decision_day_bar
            and m.median_dollar_volume_20d is not None
            and m.median_dollar_volume_20d >= MIN_EARNINGS_DESK_ADV_USD
        )

        has_decay = news.hard_negative_news_flag is not None or news.soft_negative_news_weight is not None
        active_neg_news = (
            bool(
                news.hard_negative_news_flag is True
                or (
                    news.soft_negative_news_weight is not None
                    and news.soft_negative_news_weight >= SOFT_NEGATIVE_SELL_THRESHOLD
                )
            )
            if has_decay
            else bool(news.negative_news_flag is True)
        )
        score = (
            (1.0 if big_beat else (0.5 if dbl_beat else 0.0))
            + (0.25 if news.guidance_raise is True else 0.0)
            + (3.0 * max(-0.20, min(0.12, gap)) if gap is not None else 0.0)
            + (0.4 * (cloc - 0.5) if cloc is not None else 0.0)
            + (0.3 * max(-1.0, min(1.0, eps_s / 15.0)) if eps_s is not None else 0.0)
            + (0.2 * max(-1.0, min(1.0, rev_s / 5.0)) if rev_s is not None else 0.0)
            + (0.15 if news.positive_news_flag is True else 0.0)
            - (0.75 if (news.guidance_cut_or_miss is True or active_neg_news) else 0.0)
        )
        zone = (
            f" Pullback zone (D1 mid): ${m.day1_midpoint_usd:.2f}, D1 low: ${m.day1_low_usd:.2f}."
            if (m.day1_midpoint_usd is not None and m.day1_low_usd is not None)
            else ""
        )
        beat_lbl = (
            f"Big Double Beat (EPS {eps_s:+.1f}%, Rev {rev_s:+.1f}%)"
            if (big_beat and eps_s is not None and rev_s is not None)
            else ("Double Beat" if dbl_beat else "Positive earnings catalyst")
        )
        if ov_bin is True:
            action, explanation, score = "AVOID_OVERNIGHT_BINARY", f"Upcoming unannounced earnings print ({up_ed}).", min(score, -0.5)
        elif news.guidance_cut_or_miss is True or active_neg_news or (gap is not None and gap <= -0.05) or biotech:
            action, score = "VETO_NEGATIVE_CATALYST", min(score, -0.25)
            explanation = "Guidance cut, earnings/revenue miss, negative gap, or binary biotech veto."
        elif dtc_veto is True:
            action, score = "VETO_HIGH_DTC", min(score, -0.20)
            explanation = f"High FINRA short-interest trap veto (DTC={dtc:.1f}d > 10d)." if dtc is not None else "High FINRA DTC veto."
        else:
            pos = big_beat or dbl_beat or (eps_s is not None and eps_s > 0.0)
            if pos and stage2_ok and liq_ok and follow is not None and follow <= 0.0 and (cloc is None or cloc >= 0.35):
                action = "BUY_PULLBACK_EARNINGS_CONFIRMATION"
                explanation = f"{beat_lbl} with constructive Day-1 pullback (advisory Desk alert).{zone}"
            elif pos and stage2_ok and liq_ok:
                action = "BUY_POST_EARNINGS_DRIFT"
                explanation = f"{beat_lbl} in Stage-2 uptrend (advisory Desk alert; wide stop, 30-45d hold).{zone}"
            else:
                action, explanation = "HOLD", f"Earnings print did not pass Double-Beat / Stage-2 / $50M ADV Desk filter.{zone}"

        tech = evaluate_technical_signal(score=score, above_sma50=m.above_sma50, above_sma200=m.above_sma200)
        has_neg_input = news.guidance_cut_or_miss is not None or news.negative_news_flag is not None or has_decay
        neg_flag = (news.guidance_cut_or_miss is True or active_neg_news) if has_neg_input else None
        hard_neg = (
            bool(news.hard_negative_news_flag is True or news.guidance_cut_or_miss is True)
            if (has_decay or news.guidance_cut_or_miss is not None)
            else None
        )
        cat = evaluate_catalyst_news_signal(
            negative_news_flag=neg_flag, positive_news_flag=news.positive_news_flag,
            hard_negative_news_flag=hard_neg,
            soft_negative_news_weight=news.soft_negative_news_weight if has_decay else None,
            absorbed_catalyst_reasons=news.decay_summary.absorbed_reasons if news.decay_summary else (),
            # A daily opening gap is not verified evidence of an Item 2.02 filing reaction.
            sec_8k_202_reaction=None, vix_backwardation=inputs.macro_state.vix_backwardation, binary_biotech=biotech,
        )
        scored.append(build_base_record(
            inputs=inputs, cohort="catalyst_earnings", ticker=tk, security_id=f"ticker:{tk}", sector=sector,
            score=score, rank_pct=None, binary_biotech=biotech, metrics=m, ref_close=ref_close,
            overnight_binary=ov_bin, upcoming_ed=up_ed, finra_dtc=dtc, finra_veto=dtc_veto,
            tech_sig=tech.to_dict(), cat_sig=cat.to_dict(), action=action, explanation=explanation,
            unavailable=[] if m.bars_available else ["bars_ohlcv", "median_dollar_volume_20d", "atr_14_pct"],
        ))

    buy_set = frozenset({"BUY_PULLBACK_EARNINGS_CONFIRMATION", "BUY_POST_EARNINGS_DRIFT"})
    scored.sort(key=lambda r: (0 if r["combined_signal_action"] in buy_set else 1, -float(r["score"]), str(r["security_id"])))
    return scored, to_candidate_rows(scored, top_k=top_k, buy_actions=buy_set)


__all__ = ["MIN_EARNINGS_DESK_ADV_USD", "score_catalyst_earnings_live"]
