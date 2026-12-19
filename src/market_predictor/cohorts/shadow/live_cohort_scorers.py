"""Per-cohort live scoring engines using verified ``three_cohort_v1`` ``.joblib`` estimators + causal features."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from market_predictor.cohorts.shadow.bundle_estimator_scorer import VerifiedCohortEstimator
from market_predictor.cohorts.shadow.contracts import (
    DEFAULT_MAX_CHASE_GAP_PCT,
    DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
    ShadowCandidateRow,
)
from market_predictor.cohorts.shadow.live_data_loader import LiveSnapshotInputs
from market_predictor.cohorts.shadow.live_earnings_scorer import (
    score_catalyst_earnings_live as _score_catalyst_earnings_live_impl,
)
from market_predictor.cohorts.shadow.live_market_metrics import (
    LiveNewsSummary,
    LiveTickerMetrics,
    _opt_float,
    classify_overnight_earnings_binary,
)
from market_predictor.core.run_config import MidcapLiquidRunConfig, Sp500TwoSignalRunConfig
from market_predictor.features.live_cohorts import (
    LiveCrossSectionalRow,
    LiveCrossSectionalSlice,
    build_live_cross_sectional_slice_from_bars,
)
from market_predictor.features.signals import (
    TechnicalSignal,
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


def _feat_flag(features: Mapping[str, float], key: str) -> bool | None:
    raw = features.get(key)
    if raw is None or not math.isfinite(raw):
        return None
    return bool(float(raw) >= 1.0)


def _feat_float(features: Mapping[str, float], key: str) -> float | None:
    raw = features.get(key)
    return float(raw) if (raw is not None and math.isfinite(raw)) else None


def _base_record(
    *,
    inputs: LiveSnapshotInputs, cohort: str, ticker: str, security_id: str, sector: str,
    score: float, rank_pct: float | None, binary_biotech: bool, metrics: LiveTickerMetrics,
    ref_close: float | None, overnight_binary: bool | None, upcoming_ed: str | None,
    finra_dtc: float | None, finra_veto: bool | None, tech_sig: dict[str, Any],
    cat_sig: dict[str, Any], action: str, explanation: str, unavailable: Sequence[str],
    adv_override: float | None = None, atr_override: float | None = None, rvol_override: float | None = None,
) -> dict[str, Any]:
    return {
        "decision_date": inputs.decision_date.isoformat(),
        "intended_entry_date": inputs.intended_entry_date.isoformat(),
        "cohort": cohort, "security_id": security_id, "ticker": ticker,
        "sector": sector or UNKNOWN_SECTOR, "score": float(score), "momentum_rank_pct": rank_pct,
        "binary_biotech": bool(binary_biotech), "ref_close_usd": ref_close,
        "median_dollar_volume_20d": adv_override if adv_override is not None else metrics.median_dollar_volume_20d,
        "atr_14_pct": atr_override if atr_override is not None else metrics.atr_14_pct,
        "realized_vol_20d": rvol_override if rvol_override is not None else metrics.realized_vol_20d,
        "max_unfavorable_gap_pct": DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
        "max_chase_gap_pct": DEFAULT_MAX_CHASE_GAP_PCT,
        "macro_2of3_stress": inputs.macro_state.macro_2of3_stress,
        "vix_backwardation": inputs.macro_state.vix_backwardation,
        "finra_days_to_cover": finra_dtc, "finra_dtc_veto": finra_veto,
        "overnight_earnings_binary": overnight_binary, "upcoming_earnings_date": upcoming_ed,
        "target_weight": 0.0, "technical_signal": tech_sig,
        "catalyst_news_signal": {
            **cat_sig,
            "market_context": inputs.market_by_ticker.get(ticker),
            "catalyst_decay": (
                news_decay.to_dict()
                if (news_summary := inputs.news_by_ticker.get(ticker)) is not None
                and (news_decay := news_summary.decay_summary) is not None
                else None
            ),
        },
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


def build_live_cohort_feature_slice(
    inputs: LiveSnapshotInputs,
    *,
    mid_cfg: MidcapLiquidRunConfig,
    screener_by_tk: Mapping[str, Mapping[str, Any]],
    allow_screener_market_cap_fallback: bool = True,
) -> LiveCrossSectionalSlice:
    """Build causal ``sp500`` and ``midcap_liquid`` feature vectors strictly ``<= decision_date``."""
    return build_live_cross_sectional_slice_from_bars(
        inputs.bars_df,
        decision_date=inputs.decision_date,
        sp500_tickers=inputs.sp500_tickers,
        sp500_meta=inputs.sp500_meta,
        screener_by_tk=screener_by_tk,
        excluded_tickers=inputs.excluded_tickers,
        sec_corpus=inputs.sec_corpus,
        allow_screener_market_cap_fallback=allow_screener_market_cap_fallback,
        min_price_usd=mid_cfg.min_close_price_usd,
        min_adv_usd=mid_cfg.min_adv_20d_usd,
        min_market_cap_2b_usd=mid_cfg.min_market_cap_usd,
        min_realized_vol_20d=mid_cfg.min_realized_vol_20d,
        exclude_binary_biotech_from_midcap=mid_cfg.exclude_binary_biotech,
    )


def score_sp500_live(
    inputs: LiveSnapshotInputs,
    cfg: Sp500TwoSignalRunConfig,
    top_k: int,
    screener_by_tk: Mapping[str, Mapping[str, Any]],
    *,
    sp500_estimator: VerifiedCohortEstimator,
    feature_slice: LiveCrossSectionalSlice,
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score active, non-excluded S&P 500 constituents with verified ``sp500/model.joblib``; fail closed on missing bars."""
    rows_raw, x_mat = feature_slice.build_estimator_matrix(
        "sp500",
        sp500_estimator.feature_names,
        cohort_vocabulary=sp500_estimator.cohort_vocabulary,
    )
    preds = sp500_estimator.predict_scores(x_mat)
    valid_entries: list[tuple[LiveCrossSectionalRow, float, LiveTickerMetrics]] = []
    for row, sc in zip(rows_raw, preds.tolist(), strict=True):
        if not math.isfinite(sc):
            continue
        m = inputs.metrics_by_ticker.get(row.ticker, LiveTickerMetrics())
        if not m.bars_available or not m.has_decision_day_bar:
            continue
        if row.ref_close_usd < 5.0 or row.median_dollar_volume_20d is None or row.atr_14_pct is None:
            continue
        valid_entries.append((row, float(sc), m))

    rank_pcts = _pct_ranks({row.security_id: sc for row, sc, _ in valid_entries})
    scored: list[dict[str, Any]] = []
    for row, sc, m in valid_entries:
        tk, sid = row.ticker, row.security_id
        sc_row = screener_by_tk.get(tk, {})
        news = inputs.news_by_ticker.get(tk, LiveNewsSummary())
        unavail = [nm for nm in sp500_estimator.feature_names if nm in row.unavailable_features]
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
            score=sc, momentum_rank_pct=rank_pcts.get(sid),
            above_sma50=row.above_sma50, above_sma200=row.above_sma200,
            buy_rank_threshold=cfg.buy_rank_threshold, hold_rank_threshold=cfg.hold_rank_threshold,
        )
        cat = evaluate_catalyst_news_signal(
            dilutive_offering=_feat_flag(row.features, "dilutive_offering_flag_60d"),
            accounting_distress=_feat_flag(row.features, "accounting_distress_flag_60d"),
            activist_13d=_feat_flag(row.features, "activist_13d_flag_60d"),
            sec_8k_202_reaction=_feat_float(row.features, "sec_8k_202_reaction_21d"),
            negative_news_flag=news.negative_news_flag if cfg.enable_negative_news_exit else None,
            positive_news_flag=news.positive_news_flag,
            hard_negative_news_flag=news.hard_negative_news_flag if cfg.enable_negative_news_exit else None,
            soft_negative_news_weight=news.soft_negative_news_weight if cfg.enable_negative_news_exit else None,
            absorbed_catalyst_reasons=news.decay_summary.absorbed_reasons if news.decay_summary else (),
            single_day_excess_return=row.single_day_excess_return if news.negative_news_flag is not None else None,
            volume_ratio_20d=row.volume_ratio_20d if news.negative_news_flag is not None else None,
            vix_backwardation=inputs.macro_state.vix_backwardation if cfg.enable_vix_panic_shield else None,
            binary_biotech=row.binary_biotech,
            shock_drop_threshold=cfg.shock_drop_threshold, shock_volume_ratio=cfg.shock_volume_ratio,
        )
        dec = combine_two_signals(tech, cat)
        action, explanation = str(dec.combined_action), dec.explanation
        if action == "SELL_MACRO_PANIC":
            explanation = f"{explanation} Defensive asset target: {cfg.defensive_asset}."
        elif ov_bin is True and action == "BUY":
            action = "AVOID_OVERNIGHT_BINARY"
            explanation = f"Avoid new entry before upcoming earnings print ({up_ed}); {explanation}"
        scored.append(_base_record(
            inputs=inputs, cohort="sp500", ticker=tk, security_id=sid, sector=row.sector,
            score=sc, rank_pct=rank_pcts.get(sid), binary_biotech=row.binary_biotech,
            metrics=m, ref_close=row.ref_close_usd, overnight_binary=ov_bin, upcoming_ed=up_ed,
            finra_dtc=dtc, finra_veto=dtc_veto, tech_sig=tech.to_dict(), cat_sig=cat.to_dict(),
            action=action, explanation=explanation, unavailable=unavail,
            adv_override=row.median_dollar_volume_20d, atr_override=row.atr_14_pct, rvol_override=row.realized_vol_20d,
        ))

    scored.sort(key=lambda r: (-float(r["score"]), str(r["security_id"])))
    return scored, _to_candidate_rows(scored, top_k=top_k, buy_actions=frozenset({"BUY"}))


def _midcap_stage2_technical_signal(
    *,
    score: float,
    rank_pct: float | None,
    above_sma50: bool | None,
    above_sma200: bool | None,
    rank_pos: int,
    top_k: int,
    hold_buffer: int,
) -> TechnicalSignal:
    if rank_pos <= top_k:
        return TechnicalSignal(
            score=score, momentum_rank_pct=rank_pct, above_sma50=above_sma50, above_sma200=above_sma200,
            action="BUY", reason=f"Stage-2 factor-neutral rank #{rank_pos} is within top-{top_k} buy basket.",
        )
    if rank_pos <= hold_buffer:
        return TechnicalSignal(
            score=score, momentum_rank_pct=rank_pct, above_sma50=above_sma50, above_sma200=above_sma200,
            action="HOLD", reason=f"Stage-2 factor-neutral rank #{rank_pos} is within hold buffer ({hold_buffer}).",
        )
    return TechnicalSignal(
        score=score, momentum_rank_pct=rank_pct, above_sma50=above_sma50, above_sma200=above_sma200,
        action="SELL", reason=f"Stage-2 factor-neutral rank #{rank_pos} is outside hold buffer ({hold_buffer}).",
    )


def score_midcap_live(
    inputs: LiveSnapshotInputs,
    cfg: MidcapLiquidRunConfig,
    top_k: int,
    screener_by_tk: Mapping[str, Mapping[str, Any]],
    *,
    midcap_estimator: VerifiedCohortEstimator,
    feature_slice: LiveCrossSectionalSlice,
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score liquid ex-S&P 500 mid-caps with verified ``midcap_liquid/model.joblib``; fail closed on bars or FINRA DTC."""
    rows_raw, x_mat = feature_slice.build_estimator_matrix(
        "midcap_liquid",
        midcap_estimator.feature_names,
        cohort_vocabulary=midcap_estimator.cohort_vocabulary,
    )
    preds = midcap_estimator.predict_scores(x_mat)
    valid_entries: list[tuple[LiveCrossSectionalRow, float, LiveTickerMetrics]] = []
    for row, sc in zip(rows_raw, preds.tolist(), strict=True):
        if not math.isfinite(sc):
            continue
        m = inputs.metrics_by_ticker.get(row.ticker, LiveTickerMetrics())
        if not m.bars_available or not m.has_decision_day_bar:
            continue
        if row.ref_close_usd < cfg.min_close_price_usd:
            continue
        if row.median_dollar_volume_20d is None or row.median_dollar_volume_20d < cfg.min_adv_20d_usd:
            continue
        if row.realized_vol_20d is None or row.realized_vol_20d < cfg.min_realized_vol_20d:
            continue
        if row.atr_14_pct is None:
            continue
        valid_entries.append((row, float(sc), m))

    valid_entries.sort(key=lambda item: (-item[1], item[0].security_id))
    rank_pcts = _pct_ranks({row.security_id: sc for row, sc, _ in valid_entries})
    shield_mode = cfg.effective_macro_shield_mode
    macro_park = bool(
        (shield_mode == "macro_2of3" and inputs.macro_state.macro_2of3_stress is True)
        or (shield_mode == "vix_1d" and inputs.macro_state.vix_backwardation is True)
    )

    scored: list[dict[str, Any]] = []
    eligible_dtc_rank = 0
    for all_idx, (row, sc, m) in enumerate(valid_entries, start=1):
        tk, sid = row.ticker, row.security_id
        sc_row = screener_by_tk.get(tk, {})
        news = inputs.news_by_ticker.get(tk, LiveNewsSummary())
        unavail = [nm for nm in midcap_estimator.feature_names if nm in row.unavailable_features]
        dtc = inputs.finra_dtc_by_symbol.get(tk)
        if dtc is None:
            unavail.append("finra_days_to_cover")
        dtc_veto = (tk in inputs.finra_dtc_veto_symbols) if dtc is not None else None
        dtc_ok = (cfg.max_finra_days_to_cover is None) or (dtc is not None and dtc_veto is not True)
        if dtc_ok:
            eligible_dtc_rank += 1
        eff_rank = eligible_dtc_rank if dtc_ok else all_idx

        ov_bin, up_ed = classify_overnight_earnings_binary(
            sc_row.get("earnings_date"), sc_row.get("earnings_session"), decision_date=inputs.decision_date,
            intended_entry_date=inputs.intended_entry_date, session_after_entry_date=inputs.session_after_entry_date,
        )
        tech = _midcap_stage2_technical_signal(
            score=sc, rank_pct=rank_pcts.get(sid), above_sma50=row.above_sma50, above_sma200=row.above_sma200,
            rank_pos=eff_rank, top_k=top_k, hold_buffer=max(top_k, cfg.hold_rank_buffer),
        )
        cat = evaluate_catalyst_news_signal(
            accounting_distress=_feat_flag(row.features, "accounting_distress_flag_60d"),
            negative_news_flag=news.negative_news_flag, positive_news_flag=news.positive_news_flag,
            hard_negative_news_flag=news.hard_negative_news_flag,
            soft_negative_news_weight=news.soft_negative_news_weight,
            absorbed_catalyst_reasons=news.decay_summary.absorbed_reasons if news.decay_summary else (),
            vix_backwardation=inputs.macro_state.vix_backwardation if shield_mode == "vix_1d" else None,
            binary_biotech=row.binary_biotech,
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
        elif cfg.max_finra_days_to_cover is not None and dtc is None and action in {"BUY", "HOLD"}:
            action = "HOLD_MISSING_FINRA_DTC"
            explanation = "Withhold target weight: causal FINRA days-to-cover unavailable."
        elif ov_bin is True and action in {"BUY", "HOLD"}:
            action, explanation = "AVOID_OVERNIGHT_BINARY", f"Avoid entry ahead of imminent earnings print ({up_ed})."
        scored.append(_base_record(
            inputs=inputs, cohort="midcap_liquid", ticker=tk, security_id=sid, sector=row.sector,
            score=sc, rank_pct=rank_pcts.get(sid), binary_biotech=row.binary_biotech,
            metrics=m, ref_close=row.ref_close_usd, overnight_binary=ov_bin, upcoming_ed=up_ed,
            finra_dtc=dtc, finra_veto=dtc_veto, tech_sig=tech.to_dict(), cat_sig=cat.to_dict(),
            action=action, explanation=explanation, unavailable=unavail,
            adv_override=row.median_dollar_volume_20d, atr_override=row.atr_14_pct, rvol_override=row.realized_vol_20d,
        ))

    scored.sort(key=lambda r: (-float(r["score"]), str(r["security_id"])))
    shortlist_pool = [
        r for r in scored if r["combined_signal_action"] not in {"VETO_HIGH_DTC", "HOLD_MISSING_FINRA_DTC"}
    ]
    return scored, _to_candidate_rows(shortlist_pool, top_k=top_k, buy_actions=frozenset({"BUY"}))


def score_catalyst_earnings_live(
    inputs: LiveSnapshotInputs, top_k: int, screener_by_tk: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], tuple[ShadowCandidateRow, ...]]:
    """Score fresh Day-1 earnings prints prioritizing real Big Double Beats & Stage-2 pullback zones."""
    return _score_catalyst_earnings_live_impl(
        inputs, top_k, screener_by_tk, build_base_record=_base_record, to_candidate_rows=_to_candidate_rows,
    )


__all__ = [
    "build_live_cohort_feature_slice",
    "score_catalyst_earnings_live",
    "score_midcap_live",
    "score_sp500_live",
]
