"""Strictly causal nightly live-date shadow orchestrator across sp500, midcap_liquid, and catalyst_earnings."""

from __future__ import annotations

import io
import json
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.bundle_estimator_scorer import (
    load_verified_bundle_cross_sectional_estimators,
)
from market_predictor.cohorts.shadow.contracts import (
    DEFAULT_SHADOW_DIR,
    SHADOW_SNAPSHOT_SCHEMA,
    _json_safe,
    _require_aware_utc,
    _require_iso_date,
)
from market_predictor.cohorts.shadow.fillability_contracts import ProposedOrder
from market_predictor.cohorts.shadow.fillability_guard import evaluate_fillability_guard
from market_predictor.cohorts.shadow.live_cohort_scorers import (
    build_live_cohort_feature_slice,
    score_catalyst_earnings_live,
    score_midcap_live,
    score_sp500_live,
)
from market_predictor.cohorts.shadow.live_data_loader import (
    LiveBarsFetcher,
    LiveMacroState,
    LiveNewsFetcher,
    load_live_snapshot_inputs,
)
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.cohorts.shadow.snapshot_writer import record_three_cohort_shadow_snapshot
from market_predictor.core.calendar import latest_settled_xnys_session, resolve_xnys_session_clock
from market_predictor.core.run_config import MidcapLiquidRunConfig, Sp500TwoSignalRunConfig
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.features.live_cohorts import LiveCrossSectionalSlice, LiveSecCorpus
from market_predictor.modeling.bundles.contracts import DEFAULT_BUNDLE_DIR

LIVE_SCORES_COLUMNS: tuple[str, ...] = (
    "decision_date", "intended_entry_date", "cohort", "security_id", "ticker", "sector", "score",
    "momentum_rank_pct", "binary_biotech", "ref_close_usd", "median_dollar_volume_20d", "atr_14_pct",
    "realized_vol_20d", "max_unfavorable_gap_pct", "max_chase_gap_pct", "macro_2of3_stress",
    "vix_backwardation", "finra_days_to_cover", "finra_dtc_veto", "overnight_earnings_binary",
    "upcoming_earnings_date", "target_weight", "technical_signal_json", "catalyst_news_signal_json",
    "combined_signal_action", "explanation", "unavailable_features_json", "actionable",
)


def _records_to_live_scores_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    json_cols = {"technical_signal_json", "catalyst_news_signal_json", "unavailable_features_json"}
    rows = [
        {
            **{k: r.get(k) for k in LIVE_SCORES_COLUMNS if k not in json_cols},
            "technical_signal_json": json.dumps(_json_safe(r["technical_signal"]), sort_keys=True, allow_nan=False),
            "catalyst_news_signal_json": json.dumps(_json_safe(r["catalyst_news_signal"]), sort_keys=True, allow_nan=False),
            "unavailable_features_json": json.dumps(_json_safe(r["unavailable_features"]), sort_keys=True, allow_nan=False),
        }
        for r in records
    ]
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=list(LIVE_SCORES_COLUMNS)).to_parquet(buf, index=False)
    return buf.getvalue()


def run_live_three_cohort_shadow(
    *,
    root: Path = Path("."),
    bundle_dir: Path | None = None,
    output_dir: Path | None = None,
    decision_date: str | date | None = None,
    top_k: int | None = None,
    notional_per_order_usd: float = 2_000.0,
    midcap_config: MidcapLiquidRunConfig | None = None,
    sp500_config: Sp500TwoSignalRunConfig | None = None,
    exclusions_config: Path | None = None,
    fetch_live_bars: bool = False,
    bars_fetcher: LiveBarsFetcher | None = None,
    fetch_live_news: bool = False,
    news_fetcher: LiveNewsFetcher | None = None,
    recorded_at_utc: datetime | None = None,
    allow_retrospective_replay: bool = False,
    finviz_parquet: Path | None = None,
    finviz_df: pd.DataFrame | None = None,
    bars_df: pd.DataFrame | None = None,
    sp500_membership_parquet: Path | None = None,
    sp500_tickers: Collection[str] | None = None,
    short_interest_parquet: Path | None = None,
    short_interest_df: pd.DataFrame | None = None,
    vix_parquet: Path | None = None,
    macro_override: LiveMacroState | None = None,
    news_articles: Sequence[NewsArticleRecord] = (),
    sec_corpus: LiveSecCorpus | None = None,
    feature_slice_override: LiveCrossSectionalSlice | None = None,
    allow_screener_market_cap_fallback: bool = True,
) -> dict[str, Any]:
    """Score today's settled XNYS session across all 3 cohorts with verified bundle ``.joblib`` estimators."""
    mid_cfg = midcap_config or MidcapLiquidRunConfig()
    sp_cfg = sp500_config or Sp500TwoSignalRunConfig()
    resolved_bundle = (
        (bundle_dir if bundle_dir.is_absolute() else resolve_relocatable_path(root, bundle_dir))
        if bundle_dir is not None
        else resolve_relocatable_path(root, DEFAULT_BUNDLE_DIR)
    )
    resolved_output = (
        (output_dir if output_dir.is_absolute() else resolve_relocatable_path(root, output_dir))
        if output_dir is not None
        else resolve_relocatable_path(root, DEFAULT_SHADOW_DIR)
    )

    now_or_recorded = datetime.now(UTC) if recorded_at_utc is None else _require_aware_utc(recorded_at_utc, field_name="recorded_at_utc")
    if decision_date is None:
        dec_day = latest_settled_xnys_session(now_or_recorded).as_of_date
    elif isinstance(decision_date, date):
        dec_day = decision_date
    else:
        dec_day = _require_iso_date(decision_date, field_name="decision_date")

    clock = resolve_xnys_session_clock(dec_day)
    intended_entry_open_utc = clock.next_tradable_open_utc.astimezone(UTC)
    if not allow_retrospective_replay:
        if now_or_recorded >= intended_entry_open_utc:
            raise ValueError(
                f"Pre-entry clock violation: recorded_at_utc ({now_or_recorded.isoformat()}) >= "
                f"intended_entry_open_utc ({intended_entry_open_utc.isoformat()}) for {clock.next_tradable_session.isoformat()}. "
                "Pass allow_retrospective_replay=True explicitly for historical audit replay."
            )
        effective_recorded_at = now_or_recorded
    else:
        effective_recorded_at = now_or_recorded if now_or_recorded < intended_entry_open_utc else clock.settlement_ready_utc.astimezone(UTC)

    bundle_scorers = load_verified_bundle_cross_sectional_estimators(resolved_bundle)
    bundle_manifest_sha = bundle_scorers.bundle_manifest_sha256

    inputs = load_live_snapshot_inputs(
        root,
        decision_date=dec_day,
        max_finra_days_to_cover=mid_cfg.max_finra_days_to_cover,
        exclusions_path=exclusions_config,
        fetch_live_bars=fetch_live_bars,
        bars_fetcher=bars_fetcher,
        fetch_live_news=fetch_live_news,
        news_fetcher=news_fetcher,
        finviz_parquet=finviz_parquet,
        finviz_df=finviz_df,
        bars_df=bars_df,
        sp500_membership_parquet=sp500_membership_parquet,
        sp500_tickers=sp500_tickers,
        short_interest_parquet=short_interest_parquet,
        short_interest_df=short_interest_df,
        vix_parquet=vix_parquet,
        macro_override=macro_override,
        news_articles=news_articles,
        sec_corpus=sec_corpus,
    )
    screener_by_tk = (
        {str(r["ticker"]).upper(): r for r in inputs.screener_df.to_dict(orient="records")}
        if not inputs.screener_df.empty
        else {}
    )
    feature_slice = (
        feature_slice_override
        if feature_slice_override is not None
        else build_live_cohort_feature_slice(
            inputs,
            mid_cfg=mid_cfg,
            screener_by_tk=screener_by_tk,
            allow_screener_market_cap_fallback=allow_screener_market_cap_fallback,
        )
    )

    sp_all, sp_rows = score_sp500_live(
        inputs, sp_cfg, top_k or sp_cfg.top_k, screener_by_tk,
        sp500_estimator=bundle_scorers.sp500, feature_slice=feature_slice,
    )
    mid_all, mid_rows = score_midcap_live(
        inputs, mid_cfg, top_k or mid_cfg.top_k, screener_by_tk,
        midcap_estimator=bundle_scorers.midcap_liquid, feature_slice=feature_slice,
    )
    earn_all, earn_rows = score_catalyst_earnings_live(inputs, top_k or 15, screener_by_tk)

    cohort_candidates = {"sp500": sp_rows, "midcap_liquid": mid_rows, "catalyst_earnings": earn_rows}
    all_live_records = [*sp_all, *mid_all, *earn_all]
    live_scores_bytes = _records_to_live_scores_bytes(all_live_records)

    proposed_orders = [
        ProposedOrder(
            security_id=c.security_id, ticker=c.ticker, cohort=c.cohort,
            target_usd=notional_per_order_usd, median_dollar_volume_20d=c.median_dollar_volume_20d,
            binary_biotech=c.binary_biotech,
        )
        for rows in cohort_candidates.values()
        for c in rows
        if c.target_weight > 0.0
    ]
    guard_report = evaluate_fillability_guard(
        orders=proposed_orders, actionable_flag=False, roster_fresh=True, sec_coverage_complete=True,
    )
    if guard_report.admitted:
        raise RuntimeError("Fillability guard unexpectedly admitted orders while actionable_flag=False")

    macro_summary = {
        **inputs.macro_state.to_dict(),
        "bars_source": inputs.bars_source,
        "bars_audit": dict(inputs.bars_audit),
        "news_source": inputs.news_source,
        "news_audit": dict(inputs.news_audit or {}),
        "scorer_identity": {
            "sp500": f"three_cohort_v1:{bundle_scorers.sp500.model_name}",
            "midcap_liquid": f"three_cohort_v1:{bundle_scorers.midcap_liquid.model_name}",
            "catalyst_earnings": "live_structured_big_double_beat_advisory_v1",
        },
        "bundle_estimator_sha256": {
            "sp500": bundle_scorers.sp500.model_sha256,
            "midcap_liquid": bundle_scorers.midcap_liquid.model_sha256,
        },
        "bundle_feature_contract_sha256": {
            "sp500": bundle_scorers.sp500.feature_contract_sha256,
            "midcap_liquid": bundle_scorers.midcap_liquid.feature_contract_sha256,
        },
        "bundle_scorer_parity": True,
        "retrospective_replay": bool(allow_retrospective_replay),
        "finra_dtc_covered_symbols": len(inputs.finra_dtc_by_symbol),
        "finra_dtc_veto_count": len(inputs.finra_dtc_veto_symbols),
        "active_exclusions_count": len(inputs.excluded_tickers),
        "exclusions_sha256": inputs.exclusions_sha256,
    }
    recorded = record_three_cohort_shadow_snapshot(
        bundle_dir=resolved_bundle,
        output_dir=resolved_output,
        decision_date=dec_day.isoformat(),
        intended_entry_date=inputs.intended_entry_date.isoformat(),
        cohort_candidates=cohort_candidates,
        recorded_at_utc=effective_recorded_at,
        intended_entry_open_utc=intended_entry_open_utc,
        expected_bundle_manifest_sha256=bundle_manifest_sha,
        midcap_macro_shield_mode=mid_cfg.effective_macro_shield_mode,
        sp500_defensive_asset=sp_cfg.defensive_asset,
        midcap_max_finra_days_to_cover=mid_cfg.max_finra_days_to_cover,
        live_scores_parquet_bytes=live_scores_bytes,
        macro_regime_summary=macro_summary,
        fillability_guard=guard_report.to_dict(),
    )
    snapshot_dir = resolved_output / dec_day.isoformat()
    verified = verify_shadow_snapshot(snapshot_dir, expected_bundle_manifest_sha256=bundle_manifest_sha)
    return {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "mode": "live",
        "research_only": True,
        "actionable": False,
        "decision_date": dec_day.isoformat(),
        "intended_entry_date": inputs.intended_entry_date.isoformat(),
        "bundle_manifest_sha256": bundle_manifest_sha,
        "snapshot_dir": snapshot_dir.as_posix(),
        "live_scores_rows": len(all_live_records),
        "recorded_snapshot": recorded,
        "verification": verified,
        "macro_regime_summary": macro_summary,
        "fillability_guard": guard_report.to_dict(),
        "policy_provenance": verified.get("policy_provenance", {}),
    }


__all__ = ["LIVE_SCORES_COLUMNS", "run_live_three_cohort_shadow"]
