"""Read-only bundle shadow snapshot builder and two-signal annotation pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.shadow.contracts import (
    SHADOW_SNAPSHOT_SCHEMA,
    ShadowCandidateRow,
    _opt_positive_finite_float,
    _require_iso_date,
    _resolve_contained_file,
)
from market_predictor.cohorts.shadow.fillability_contracts import ProposedOrder
from market_predictor.cohorts.shadow.fillability_guard import evaluate_fillability_guard
from market_predictor.cohorts.shadow.snapshot_reader import verify_shadow_snapshot
from market_predictor.cohorts.shadow.snapshot_writer import record_three_cohort_shadow_snapshot
from market_predictor.core.calendar import resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import (
    DefensiveAsset,
    MacroStressShieldMode,
    MidcapLiquidRunConfig,
    Sp500TwoSignalRunConfig,
)
from market_predictor.evidence.hashing import file_sha256
from market_predictor.features.signals import (
    combine_two_signals,
    evaluate_catalyst_news_signal,
    evaluate_technical_signal,
)
from market_predictor.modeling.bundles.contracts import THREE_COHORT_NAMES
from market_predictor.modeling.bundles.manifest_verifier import verify_three_cohort_bundle
from market_predictor.universe.sectors import UNKNOWN_SECTOR


def _extract_raw_adv_from_oos_row(row: Mapping[str, Any]) -> float | None:
    """Extract raw USD 20-day median dollar volume when explicitly available; never invert normalized ranks."""
    direct = _opt_positive_finite_float(row.get("median_dollar_volume_20d"))
    if direct is not None:
        return direct
    raw_snap = row.get("feature_snapshot_json")
    if isinstance(raw_snap, str) and raw_snap.strip():
        try:
            snap = json.loads(raw_snap)
        except json.JSONDecodeError:
            return None
        if isinstance(snap, Mapping):
            snap_direct = _opt_positive_finite_float(snap.get("median_dollar_volume_20d"))
            if snap_direct is not None:
                return snap_direct
            log_dv = snap.get("log_trailing_dollar_volume_20d")
            if isinstance(log_dv, (int, float)) and not isinstance(log_dv, bool) and math.isfinite(log_dv) and log_dv > 0.0:
                try:
                    recovered = math.exp(float(log_dv))
                except OverflowError:
                    return None
                if math.isfinite(recovered) and recovered > 0.0:
                    return recovered
    return None


def _clean_sector(raw: object) -> str:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return UNKNOWN_SECTOR


def _parse_feature_snapshot(raw_snap: object) -> dict[str, Any]:
    if not isinstance(raw_snap, str) or not raw_snap.strip():
        return {}
    try:
        parsed = json.loads(raw_snap)
    except json.JSONDecodeError:
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _snapshot_optional_float(snapshot: Mapping[str, Any], key: str) -> float | None:
    if key not in snapshot:
        return None
    raw = snapshot[key]
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _snapshot_optional_flag(snapshot: Mapping[str, Any], primary_key: str, fallback_key: str) -> bool | None:
    if primary_key in snapshot:
        raw = snapshot[primary_key]
    elif fallback_key in snapshot:
        raw = snapshot[fallback_key]
    else:
        return None
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    try:
        val = float(cast(Any, raw))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val > 0.0


def _compute_cohort_rank_percentiles(values_by_id: Mapping[str, float]) -> dict[str, float]:
    if not values_by_id:
        return {}
    series = pd.Series(values_by_id, dtype="float64")
    ranked = series.rank(method="average", pct=True)
    return {str(sid): float(val) for sid, val in ranked.items()}


def run_shadow_smoke_check_from_bundle(
    bundle_dir: Path,
    output_dir: Path,
    *,
    decision_date: str | None = None,
    top_k: int = 5,
    notional_per_order_usd: float = 2_000.0,
    midcap_config: MidcapLiquidRunConfig | None = None,
    sp500_config: Sp500TwoSignalRunConfig | None = None,
    midcap_macro_shield_mode: MacroStressShieldMode | None = None,
    sp500_defensive_asset: DefensiveAsset | None = None,
    midcap_max_finra_days_to_cover: float | None = None,
) -> dict[str, Any]:
    """Read-only bundle smoke check: build, record, verify a shadow snapshot and run the shadow-mode guard."""
    if isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    if isinstance(notional_per_order_usd, bool) or not math.isfinite(notional_per_order_usd) or notional_per_order_usd <= 0.0:
        raise ValueError(f"notional_per_order_usd must be a positive finite float, got {notional_per_order_usd!r}")

    resolved_midcap_shield: MacroStressShieldMode | None = (
        midcap_macro_shield_mode
        if midcap_macro_shield_mode is not None
        else (midcap_config.effective_macro_shield_mode if midcap_config is not None else None)
    )
    resolved_sp500_defensive: DefensiveAsset | None = (
        sp500_defensive_asset
        if sp500_defensive_asset is not None
        else (sp500_config.defensive_asset if sp500_config is not None else None)
    )
    resolved_midcap_max_dtc: float | None = (
        midcap_max_finra_days_to_cover
        if midcap_max_finra_days_to_cover is not None
        else (midcap_config.max_finra_days_to_cover if midcap_config is not None else None)
    )

    verify_three_cohort_bundle(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    bundle_manifest_sha256 = file_sha256(manifest_path)
    top_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cohorts_manifest = cast(Mapping[str, Mapping[str, Any]], top_manifest["cohorts"])

    frames: dict[str, pd.DataFrame] = {}
    dates_by_cohort: dict[str, set[str]] = {}
    for cohort_name in THREE_COHORT_NAMES:
        oos_rel = str(cohorts_manifest[cohort_name]["oos_predictions_path"])
        oos_path = _resolve_contained_file(bundle_dir, oos_rel, label=f"{cohort_name}.oos_predictions_path")
        df = cast(Any, pq).read_table(oos_path, use_threads=False).to_pandas()
        frames[cohort_name] = df
        valid_dates = {
            str(d).strip()
            for d in df["decision_date"].dropna().astype(str).tolist()
            if str(d).strip()
        }
        dates_by_cohort[cohort_name] = valid_dates

    if decision_date is not None:
        selected_day = _require_iso_date(decision_date, field_name="decision_date")
        selected_date_str = selected_day.isoformat()
        missing_date_cohorts = [c for c in THREE_COHORT_NAMES if selected_date_str not in dates_by_cohort[c]]
        if missing_date_cohorts:
            raise ValueError(
                f"decision_date {selected_date_str} is absent from oos_predictions.parquet in cohorts: "
                f"{missing_date_cohorts!r}"
            )
    else:
        common_dates = sorted(
            dates_by_cohort[THREE_COHORT_NAMES[0]]
            & dates_by_cohort[THREE_COHORT_NAMES[1]]
            & dates_by_cohort[THREE_COHORT_NAMES[2]]
        )
        if not common_dates:
            raise ValueError(
                "No common decision_date exists across all three cohorts in oos_predictions.parquet; "
                "specify decision_date explicitly or inspect cohort date coverage."
            )
        selected_date_str = common_dates[-1]
        selected_day = _require_iso_date(selected_date_str, field_name="decision_date")

    try:
        decision_clock = resolve_xnys_session_clock(selected_day)
    except DataReadinessError as exc:
        raise ValueError(f"Selected decision_date {selected_date_str} is not a valid XNYS session: {exc}") from exc

    intended_entry_date = decision_clock.next_tradable_session.isoformat()
    intended_entry_open_utc = decision_clock.next_tradable_open_utc.astimezone(UTC)
    recorded_at_utc = decision_clock.settlement_ready_utc.astimezone(UTC)

    cohort_candidates: dict[str, tuple[ShadowCandidateRow, ...]] = {}
    proposed_orders: list[ProposedOrder] = []
    for cohort_name in THREE_COHORT_NAMES:
        df = frames[cohort_name]
        sub_all = df.loc[df["decision_date"].astype(str) == selected_date_str].copy()
        sub_all["score"] = pd.to_numeric(sub_all["score"], errors="coerce")
        sub_all = sub_all.loc[sub_all["score"].notna()].copy()
        sub_all = sub_all.sort_values(by=["score", "security_id"], ascending=[False, True], kind="mergesort")
        sub_all = sub_all.drop_duplicates(subset=["security_id"], keep="first")

        all_records = [cast(Mapping[str, Any], rec) for rec in sub_all.to_dict(orient="records")]
        snapshots_by_sid: dict[str, dict[str, Any]] = {}
        mom_by_sid: dict[str, float] = {}
        score_by_sid: dict[str, float] = {}
        for rec_map in all_records:
            sid = str(rec_map["security_id"])
            snap = _parse_feature_snapshot(rec_map.get("feature_snapshot_json"))
            snapshots_by_sid[sid] = snap
            score_by_sid[sid] = float(rec_map["score"])
            mom_val = _snapshot_optional_float(snap, "px_mom_12_1")
            if mom_val is not None:
                mom_by_sid[sid] = mom_val

        rank_pct_by_sid = (
            _compute_cohort_rank_percentiles(mom_by_sid)
            if mom_by_sid
            else _compute_cohort_rank_percentiles(score_by_sid)
        )

        selected_records = all_records[:top_k]
        n_selected = len(selected_records)
        if n_selected == 0:
            raise ValueError(
                f"Cohort {cohort_name!r} has zero finite-score rows on decision_date {selected_date_str}"
            )
        weight = 1.0 / float(n_selected)
        rows: list[ShadowCandidateRow] = []
        for rank_idx, rec_map in enumerate(selected_records, start=1):
            sid = str(rec_map["security_id"])
            adv_val = _extract_raw_adv_from_oos_row(rec_map)
            snap = snapshots_by_sid[sid]
            is_biotech = bool(rec_map["binary_biotech"])

            dist_sma50 = _snapshot_optional_float(snap, "ind_dist_sma_50")
            above_sma50 = (dist_sma50 > 0.0) if dist_sma50 is not None else None
            dist_sma200 = _snapshot_optional_float(snap, "ind_dist_sma_200")
            above_sma200 = (dist_sma200 > 0.0) if dist_sma200 is not None else None

            tech_sig = evaluate_technical_signal(
                score=float(rec_map["score"]),
                momentum_rank_pct=rank_pct_by_sid.get(sid),
                above_sma50=above_sma50,
                above_sma200=above_sma200,
            )
            cat_sig = evaluate_catalyst_news_signal(
                dilutive_offering=_snapshot_optional_flag(snap, "dilutive_offering_flag_60d", "dilutive_offering"),
                accounting_distress=_snapshot_optional_flag(
                    snap, "accounting_distress_flag_60d", "accounting_distress"
                ),
                activist_13d=_snapshot_optional_flag(snap, "activist_13d_flag_60d", "activist_13d"),
                sec_8k_202_reaction=_snapshot_optional_float(snap, "sec_8k_202_reaction_21d"),
                binary_biotech=is_biotech,
            )
            decision = combine_two_signals(tech_sig, cat_sig)

            cand = ShadowCandidateRow(
                rank=rank_idx,
                security_id=sid,
                ticker=str(rec_map["ticker"]),
                cohort=cohort_name,
                sector=_clean_sector(rec_map.get("sector")),
                score=float(rec_map["score"]),
                binary_biotech=is_biotech,
                median_dollar_volume_20d=adv_val,
                target_weight=weight,
                actionable=False,
                technical_signal=tech_sig.to_dict(),
                catalyst_news_signal=cat_sig.to_dict(),
                combined_signal_action=decision.combined_action,
            )
            rows.append(cand)
            proposed_orders.append(
                ProposedOrder(
                    security_id=cand.security_id,
                    ticker=cand.ticker,
                    cohort=cand.cohort,
                    target_usd=notional_per_order_usd,
                    median_dollar_volume_20d=cand.median_dollar_volume_20d,
                    binary_biotech=cand.binary_biotech,
                )
            )
        cohort_candidates[cohort_name] = tuple(rows)

    recorded = record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir,
        output_dir=output_dir,
        decision_date=selected_date_str,
        intended_entry_date=intended_entry_date,
        cohort_candidates=cohort_candidates,
        recorded_at_utc=recorded_at_utc,
        intended_entry_open_utc=intended_entry_open_utc,
        expected_bundle_manifest_sha256=bundle_manifest_sha256,
        midcap_macro_shield_mode=resolved_midcap_shield,
        sp500_defensive_asset=resolved_sp500_defensive,
        midcap_max_finra_days_to_cover=resolved_midcap_max_dtc,
    )
    snapshot_dir = output_dir / selected_date_str
    verified = verify_shadow_snapshot(
        snapshot_dir,
        expected_bundle_manifest_sha256=bundle_manifest_sha256,
    )
    guard_report = evaluate_fillability_guard(
        orders=proposed_orders,
        actionable_flag=False,
        roster_fresh=True,
        sec_coverage_complete=True,
    )
    if guard_report.admitted:
        raise RuntimeError("Fillability guard unexpectedly admitted orders while actionable_flag=False")

    payload: dict[str, Any] = {
        "schema": SHADOW_SNAPSHOT_SCHEMA,
        "decision_date": selected_date_str,
        "intended_entry_date": intended_entry_date,
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "snapshot_dir": snapshot_dir.as_posix(),
        "recorded_snapshot": recorded,
        "verification": verified,
        "fillability_guard": guard_report.to_dict(),
    }
    if "policy_provenance" in verified:
        payload["policy_provenance"] = verified["policy_provenance"]
    return payload


__all__ = ["run_shadow_smoke_check_from_bundle"]
