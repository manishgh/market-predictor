"""Record one pre-open snapshot (model scores for mid-caps, S&P 500 momentum picks), or stop if any input is stale."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import pandas as pd

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.bundle_estimator_scorer import VerifiedCohortEstimator, load_verified_midcap_estimator
from market_predictor.cohorts.shadow.contracts import (
    DEFAULT_MAX_CHASE_GAP_PCT,
    DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
    DEFAULT_SHADOW_DIR,
    INDEX_MOMENTUM_FILENAME,
    LIVE_SCORES_FILENAME,
    SHADOW_SNAPSHOT_SCHEMA,
    ShadowCandidateRow,
    _json_safe,
    _require_aware_utc,
)
from market_predictor.cohorts.shadow.live_data_loader import (
    LiveBarsFetcher,
    LiveNewsFetcher,
    LiveSnapshotInputs,
    load_live_snapshot_inputs,
)
from market_predictor.cohorts.shadow.live_index_momentum import rank_index_momentum
from market_predictor.cohorts.shadow.live_market_metrics import (
    LiveNewsSummary,
    LiveTickerMetrics,
    classify_overnight_earnings_binary,
)
from market_predictor.cohorts.shadow.live_midcap_features import LiveMidcapSlice, build_live_midcap_slice
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.cohorts.shadow.snapshot_writer import record_three_cohort_shadow_snapshot
from market_predictor.core.calendar import latest_settled_xnys_session, resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import MidcapLiquidRunConfig
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.signals import combine_signals, evaluate_catalyst_news_signal, rank_signal
from market_predictor.modeling.bundles.contracts import DEFAULT_BUNDLE_DIR

LIVE_SCORES_COLUMNS: Final[tuple[str, ...]] = (
    "decision_date", "intended_entry_date", "cohort", "security_id", "ticker", "sector", "score",
    "momentum_rank_pct", "binary_biotech", "ref_close_usd", "median_dollar_volume_20d", "atr_14_pct",
    "realized_vol_20d", "max_unfavorable_gap_pct", "max_chase_gap_pct", "macro_2of3_stress",
    "vix_backwardation", "finra_days_to_cover", "finra_dtc_veto", "overnight_earnings_binary",
    "upcoming_earnings_date", "target_weight", "technical_signal", "catalyst_news_signal",
    "combined_signal_action", "explanation", "unavailable_features", "actionable",
)
_JSON_COLUMNS: Final = ("technical_signal", "catalyst_news_signal", "unavailable_features")
_NOT_TRADABLE: Final = frozenset({"VETO_HIGH_DTC", "HOLD_MISSING_FINRA_DTC"})


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _score_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    frame = pd.DataFrame(list(records), columns=list(LIVE_SCORES_COLUMNS))
    for column in _JSON_COLUMNS:
        frame[column] = [json.dumps(_json_safe(value), sort_keys=True, allow_nan=False) for value in frame[column]]
    return _parquet_bytes(frame.rename(columns={column: f"{column}_json" for column in _JSON_COLUMNS}))


def _flag(value: float) -> bool | None:
    return bool(value >= 1.0) if math.isfinite(value) else None


def score_midcaps(
    inputs: LiveSnapshotInputs, config: MidcapLiquidRunConfig, model: VerifiedCohortEstimator, stocks: LiveMidcapSlice,
) -> list[dict[str, Any]]:
    """One record per eligible stock, best score first, with the action and the reason for it."""
    column = {name: i for i, name in enumerate(model.feature_names)}
    scores = model.predict_scores(stocks.features)
    ranked = sorted(
        (
            (float(score), sid, i)
            for i, (score, sid) in enumerate(zip(scores, stocks.security_ids, strict=True))
            if math.isfinite(score) and (m := inputs.metrics_by_ticker.get(stocks.tickers[i])) is not None
            and m.has_decision_day_bar and m.atr_14_pct is not None
        ),
        key=lambda item: (-item[0], item[1]),
    )
    screener = {str(row["ticker"]).upper(): row for row in inputs.screener_df.to_dict(orient="records")}
    macro = inputs.macro_state
    shield = config.macro_stress_shield_mode
    park = (shield == "macro_2of3" and macro.macro_2of3_stress is True) or (shield == "vix_1d" and macro.vix_backwardation is True)
    records: list[dict[str, Any]] = []
    rank = 0
    for position, (score, sid, i) in enumerate(ranked):
        ticker = stocks.tickers[i]
        metrics = inputs.metrics_by_ticker.get(ticker, LiveTickerMetrics())
        news = inputs.news_by_ticker.get(ticker, LiveNewsSummary())
        missing = [name for name, at in column.items() if not math.isfinite(stocks.features[i, at])]
        finra_name = ticker.replace("-", "")  # FINRA writes MOGA for MOG-A
        borrow_days = inputs.finra_dtc_by_symbol.get(finra_name)
        crowded = (finra_name in inputs.finra_dtc_veto_symbols) if borrow_days is not None else None
        allowed = config.max_finra_days_to_cover is None or crowded is False
        rank += allowed
        listing = screener.get(ticker, {})
        report_due, report_day = classify_overnight_earnings_binary(
            listing.get("earnings_date"), listing.get("earnings_session"), decision_date=inputs.decision_date,
            intended_entry_date=inputs.intended_entry_date, session_after_entry_date=inputs.session_after_entry_date,
        )
        by_rank = rank_signal(
            score=score, rank=rank if allowed else position + 1, rank_pct=1.0 - position / len(ranked),
            buy_rank=config.top_k, hold_rank=max(config.top_k, config.hold_rank_buffer),
            above_sma50=metrics.above_sma50, above_sma200=metrics.above_sma200,
        )
        risk = evaluate_catalyst_news_signal(
            accounting_distress=_flag(stocks.features[i, column["accounting_distress_flag_60d"]]),
            negative_news_flag=news.negative_news_flag, hard_negative_news_flag=news.hard_negative_news_flag,
            soft_negative_news_weight=news.soft_negative_news_weight,
            absorbed_catalyst_reasons=news.decay_summary.absorbed_reasons if news.decay_summary else (),
            vix_backwardation=macro.vix_backwardation if shield == "vix_1d" else None,
        )
        action, why = combine_signals(by_rank, risk)
        if park:
            action, why = "PARK_SPY_STRESS", f"Market stress rule is active; hold {config.defensive_asset} instead."
        elif crowded:
            action, why = "VETO_HIGH_DTC", f"Short sellers would need {borrow_days:.1f} days to buy back."
        elif not allowed and action in {"BUY", "HOLD"}:
            action, why = "HOLD_MISSING_FINRA_DTC", "Short-interest data is missing for this stock."
        elif report_due and action in {"BUY", "HOLD"}:
            action, why = "AVOID_OVERNIGHT_BINARY", f"Earnings report due {report_day}."
        if borrow_days is None:
            missing.append("finra_days_to_cover")
        records.append({
            "decision_date": inputs.decision_date.isoformat(), "intended_entry_date": inputs.intended_entry_date.isoformat(),
            "cohort": "midcap_liquid", "security_id": sid, "ticker": ticker, "sector": stocks.sectors[i], "score": score,
            "momentum_rank_pct": by_rank.momentum_rank_pct, "binary_biotech": False, "ref_close_usd": metrics.ref_close_usd,
            "median_dollar_volume_20d": metrics.median_dollar_volume_20d, "atr_14_pct": metrics.atr_14_pct,
            "realized_vol_20d": metrics.realized_vol_20d, "max_unfavorable_gap_pct": DEFAULT_MAX_UNFAVORABLE_GAP_PCT,
            "max_chase_gap_pct": DEFAULT_MAX_CHASE_GAP_PCT, "macro_2of3_stress": macro.macro_2of3_stress,
            "vix_backwardation": macro.vix_backwardation, "finra_days_to_cover": borrow_days, "finra_dtc_veto": crowded,
            "overnight_earnings_binary": report_due, "upcoming_earnings_date": report_day, "target_weight": 0.0,
            "technical_signal": by_rank.to_dict(),
            "catalyst_news_signal": {
                **risk.to_dict(), "catalyst_decay": news.decay_summary.to_dict() if news.decay_summary else None,
            },
            "combined_signal_action": action, "explanation": why, "unavailable_features": sorted(missing), "actionable": False,
        })
    return records


def shortlist(records: Sequence[dict[str, Any]], top_k: int) -> tuple[ShadowCandidateRow, ...]:
    """Top stocks that may be traded; the BUY ones share the weight equally."""
    chosen = [r for r in records if r["combined_signal_action"] not in _NOT_TRADABLE][:top_k]
    buys = sum(r["combined_signal_action"] == "BUY" for r in chosen)
    fields = set(ShadowCandidateRow.__dataclass_fields__)
    rows: list[ShadowCandidateRow] = []
    for rank, record in enumerate(chosen, start=1):
        record["target_weight"] = 1.0 / buys if record["combined_signal_action"] == "BUY" else 0.0
        rows.append(ShadowCandidateRow(rank=rank, **{k: v for k, v in record.items() if k in fields}))
    return tuple(rows)


def stale_input_problems(inputs: LiveSnapshotInputs, *, require_borrow_data: bool) -> list[str]:
    """Every reason, in plain words, why tonight's data must not be scored."""
    day = inputs.decision_date
    problems = list(inputs.sec_problems)
    if inputs.screener_day is not None and inputs.screener_day != day:
        problems.append(f"the stock screener snapshot is from {inputs.screener_day}, not {day}")
    if inputs.screener_df.empty:
        problems.append("the stock screener snapshot is missing")
    if index_problem := inputs.sp500.problem(day):
        problems.append(index_problem)
    fresh = sum(m.has_decision_day_bar for m in inputs.metrics_by_ticker.values())
    if not fresh or fresh < 0.95 * inputs.symbols_requested:
        problems.append(f"only {fresh} of {inputs.symbols_requested} stocks have a price bar for {day}")
    if not inputs.macro_state.available:
        problems.append(f"market stress data is not usable: {inputs.macro_state.reason}")
    if require_borrow_data and not inputs.finra_dtc_by_symbol:
        problems.append("short-interest data is missing or too old")
    return problems


def run_live_shadow(
    *,
    root: Path = Path("."),
    bundle_dir: Path | None = None,
    output_dir: Path | None = None,
    decision_date: date | None = None,
    midcap_config: MidcapLiquidRunConfig | None = None,
    exclusions_config: Path | None = None,
    bars_fetcher: LiveBarsFetcher | None = None,
    news_fetcher: LiveNewsFetcher | None = None,
    bars_df: pd.DataFrame | None = None,
    news_articles: Sequence[NewsArticleRecord] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Score the latest closed session before the next open. There is no replay mode: a missed night stays missed."""
    config = midcap_config or MidcapLiquidRunConfig()
    bundle = resolve_relocatable_path(root, bundle_dir or DEFAULT_BUNDLE_DIR)
    output = resolve_relocatable_path(root, output_dir or DEFAULT_SHADOW_DIR)
    recorded_at = datetime.now(UTC) if now is None else _require_aware_utc(now, field_name="now")
    day = decision_date or latest_settled_xnys_session(recorded_at).as_of_date
    clock = resolve_xnys_session_clock(day)
    entry_open = clock.next_tradable_open_utc.astimezone(UTC)
    if recorded_at >= entry_open:
        raise DataReadinessError(f"{day} can no longer be scored: the market opened at {entry_open.isoformat()}")
    model = load_verified_midcap_estimator(bundle)
    inputs = load_live_snapshot_inputs(
        root, decision_date=day, max_finra_days_to_cover=config.max_finra_days_to_cover, exclusions_path=exclusions_config,
        bars_fetcher=bars_fetcher, news_fetcher=news_fetcher, bars_df=bars_df, news_articles=news_articles,
    )
    problems = stale_input_problems(inputs, require_borrow_data=config.max_finra_days_to_cover is not None)
    if problems:
        raise DataReadinessError(f"No scores recorded for {day}. " + "; ".join(problems) + ".")
    stocks = build_live_midcap_slice(
        inputs.bars_df, decision_date=day, sp500_tickers=inputs.sp500.tickers, corpus=inputs.sec_corpus,
        industries=inputs.industries, excluded_tickers=inputs.excluded_tickers,
    )
    records = score_midcaps(inputs, config, model, stocks)
    if not records:
        raise DataReadinessError(f"No mid-cap passed the eligibility rules on {day}")
    candidates = shortlist(records, config.top_k)
    momentum = rank_index_momentum(
        inputs.bars_df, decision_date=day, entry_date=inputs.intended_entry_date,
        companies=[own for own in inputs.sp500.companies if not inputs.excluded_tickers & set(own)],
        ticker_to_cik=inputs.sec_corpus.ticker_to_cik, top_k=config.top_k,
    )
    summary = {
        **inputs.macro_state.to_dict(),
        "bars_audit": dict(inputs.bars_audit), "news_audit": dict(inputs.news_audit), "sec_audit": dict(inputs.sec_audit),
        "stocks_scored": len(records), "exclusions_sha256": inputs.exclusions_sha256,
        "sp500_list_as_of": str(inputs.sp500.as_of), "sp500_companies_ranked": len(momentum),
    }
    recorded = record_three_cohort_shadow_snapshot(
        bundle_dir=bundle, output_dir=output, decision_date=day.isoformat(),
        intended_entry_date=inputs.intended_entry_date.isoformat(), cohort_candidates={"midcap_liquid": candidates},
        recorded_at_utc=recorded_at, intended_entry_open_utc=entry_open,
        expected_bundle_manifest_sha256=model.bundle_manifest_sha256, midcap_macro_shield_mode=config.macro_stress_shield_mode,
        midcap_max_finra_days_to_cover=config.max_finra_days_to_cover,
        tables={LIVE_SCORES_FILENAME: _score_bytes(records), INDEX_MOMENTUM_FILENAME: _parquet_bytes(momentum)},
        macro_regime_summary=summary,
    )
    verified = verify_shadow_snapshot(Path(recorded["snapshot_dir"]), expected_bundle_manifest_sha256=model.bundle_manifest_sha256)
    return {
        "schema": SHADOW_SNAPSHOT_SCHEMA, "research_only": True, "actionable": False, "decision_date": day.isoformat(),
        "intended_entry_date": inputs.intended_entry_date.isoformat(), "stocks_scored": len(records),
        "candidate_counts": verified["candidate_counts"], "snapshot_dir": recorded["snapshot_dir"],
        "snapshot_manifest_sha256": verified["snapshot_manifest_sha256"], "sec_audit": summary["sec_audit"],
        "sp500_momentum_picks": momentum.loc[momentum["picked"], "ticker"].tolist(), "sp500_list_as_of": summary["sp500_list_as_of"],
    }


__all__ = ["run_live_shadow", "score_midcaps", "shortlist", "stale_input_problems"]
