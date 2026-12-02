"""Pre-W6 outcome-blind breadth, coverage, and 80%-power sample-size governance (Item 8).

Implements the frozen pre-outcome decision rule governing whether Catalyst Model Lab's
prospective S&P 500 capture can lock a sample size (`W4`) or must remain open / branch a
separate Nasdaq top-1,000 study (`continuous_catalyst_research_plan_20261130.md`):

1. Outcome-blindness: rejects any input containing realized return / post-entry outcome keys.
2. Denominator completeness: retains all zero-event sessions and unconfirmed scheduled events.
3. Breadth & concentration metrics:
   - Timely overnight release capture ratio (`confirmed_overnight / total_verified_or_scheduled`),
   - Confirmed-and-usable straddles divided by confirmed overnight events,
   - Issuer and GICS sector Herfindahl-Hirschman concentration (`max_share` & `effective_n`),
   - Common-cohort sessions with `>= 5` eligible stocks AND `>= 6` eligible stocks (at least
     one eligible alternative beyond 5 so `Arm B` can actually change a top-5 choice vs `Arm A`).
4. Power & block-dependence rule:
   - Targets `80%` power (`1 - beta = 0.80`) with familywise multiplicity adjustment (`alpha / M`)
     under both `20`-session primary and `40`-session sensitivity trading-day blocks.
   - Strictly forbids substituting historical daily-bar `C - A` variance for prospective `B - A`
     variance (`HistoricalVarianceSubstitutionError` / fail-closed `W4` open status).
   - Keeps `W4` open (`prospective_sample_size_locked = False`) whenever defensible development-only
     `B - A` block variance or choice-changing breadth is unavailable.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any, Final

from market_predictor.catalyst_model_lab.hashing import json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import OutcomeBlindnessViolationError

W4_GOVERNANCE_SCHEMA_VERSION: Final = "catalyst_model_lab.w4_breadth_power_governance.v1"
SEPARATE_TOP1000_STUDY_BRIEF_REL: Final = "docs/research_briefs/continuous_catalyst_research_plan_20261130.md"

_FORBIDDEN_OUTCOME_KEYS: Final[frozenset[str]] = frozenset(
    {
        "outcomes",
        "realized_returns",
        "exit_bars",
        "stock_gross_10d_return",
        "stock_net_10d_return_20bps",
        "future_excess_return_10d_vs_spy_20bps",
    }
)


class HistoricalVarianceSubstitutionError(ValueError):
    """Raised when an evaluation attempts to substitute historical C-minus-A variance for B-minus-A."""


@dataclass(frozen=True, slots=True)
class PreW6BreadthGates:
    """Proposed numeric pre-W6 coverage/breadth thresholds (labeled explicitly as proposed gates)."""

    min_timely_release_capture_ratio: float = 0.95
    min_usable_straddle_per_confirmed_ratio: float = 0.70
    min_choice_changing_sessions_per_20d: int = 2  # >= 6 common-cohort eligible stocks
    max_single_issuer_event_share: float = 0.25
    max_single_sector_event_share: float = 0.60
    min_economic_lift_daily_bps: float = 1.50
    target_power: float = 0.80
    one_sided_familywise_alpha: float = 0.05
    primary_comparison_multiplicity: int = 2  # Arm B - Arm A and Arm D - Arm C
    holding_maturity_tail_sessions: int = 10
    thresholds_status: str = "PROPOSED_PRE_W6_FOR_OWNER_SIGNOFF"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _concentration_stats(counts: Mapping[str, int]) -> dict[str, Any]:
    total = sum(counts.values())
    if total <= 0:
        return {"distinct_count": 0, "max_share": 0.0, "hhi": 0.0, "effective_n": 0.0}
    shares = [c / total for c in counts.values() if c > 0]
    hhi = sum(s * s for s in shares)
    return {
        "distinct_count": len(shares),
        "max_share": round(max(shares), 6),
        "hhi": round(hhi, 6),
        "effective_n": round((1.0 / hhi) if hhi > 0.0 else 0.0, 4),
    }


def compute_required_session_blocks_80pct_power(
    *,
    block_length_sessions: int,
    block_mean_std_daily_bps: float,
    min_economic_lift_daily_bps: float,
    target_power: float = 0.80,
    one_sided_familywise_alpha: float = 0.05,
    multiplicity: int = 2,
) -> dict[str, Any]:
    """Derive required independent session blocks and total sessions at 80% power with multiplicity."""
    if block_length_sessions <= 0 or multiplicity <= 0:
        raise ValueError("block_length_sessions and multiplicity must be positive integers")
    if block_mean_std_daily_bps <= 0.0 or min_economic_lift_daily_bps <= 0.0:
        raise ValueError("block_mean_std_daily_bps and min_economic_lift_daily_bps must be strictly positive")
    if not (0.50 <= target_power < 1.0) or not (0.0 < one_sided_familywise_alpha < 0.50):
        raise ValueError("Invalid target_power or one_sided_familywise_alpha")

    norm = NormalDist()
    alpha_per_comparison = one_sided_familywise_alpha / multiplicity
    z_alpha = norm.inv_cdf(1.0 - alpha_per_comparison)
    z_power = norm.inv_cdf(target_power)

    # `block_mean_std_daily_bps` is the SD of a single B-session block's mean daily return lift (in bps/day).
    raw_blocks = ((z_alpha + z_power) * block_mean_std_daily_bps / min_economic_lift_daily_bps) ** 2
    required_blocks = max(2, math.ceil(raw_blocks))
    required_decision_sessions = required_blocks * block_length_sessions
    return {
        "block_length_sessions": block_length_sessions,
        "alpha_per_comparison": round(alpha_per_comparison, 6),
        "z_alpha": round(z_alpha, 6),
        "z_power": round(z_power, 6),
        "block_mean_std_daily_bps": round(block_mean_std_daily_bps, 6),
        "min_economic_lift_daily_bps": round(min_economic_lift_daily_bps, 6),
        "required_blocks": required_blocks,
        "required_decision_sessions": required_decision_sessions,
    }


def evaluate_pre_w6_breadth_and_power_rule(
    *,
    prospective_coverage_report: Mapping[str, Any],
    feature_rows: Sequence[Mapping[str, Any]],
    sector_by_issuer_id: Mapping[str, str] | None = None,
    development_b_minus_a_variance: Mapping[str, Any] | None = None,
    gates: PreW6BreadthGates | None = None,
) -> dict[str, Any]:
    """Evaluate outcome-blind breadth gates and W4 sample-size lock eligibility before reading outcomes."""
    forbidden_top = sorted(_FORBIDDEN_OUTCOME_KEYS & set(prospective_coverage_report.keys()))
    if forbidden_top or prospective_coverage_report.get("outcomes_read") is not False:
        raise OutcomeBlindnessViolationError(
            f"Pre-W6 breadth and power evaluation must run strictly before outcomes are read; got {forbidden_top}"
        )
    for idx, row in enumerate(feature_rows):
        bad_row_keys = sorted(_FORBIDDEN_OUTCOME_KEYS & set(row.keys()))
        if bad_row_keys:
            raise OutcomeBlindnessViolationError(f"Feature row {idx} contains forbidden outcome keys: {bad_row_keys}")

    cfg = gates or PreW6BreadthGates()
    ds_summary = dict(prospective_coverage_report.get("decision_session_summary") or {})
    total_sessions = int(ds_summary.get("total_decision_sessions") or 0)
    zero_sched_sessions = int(ds_summary.get("sessions_with_zero_scheduled_events") or 0)

    total_events = len(feature_rows)
    unconfirmed_scheduled = 0
    timely_confirmed = 0
    late_confirmed = 0
    confirmed_usable_straddle = 0
    common_eligible_by_session: Counter[str] = Counter()
    issuer_counts: Counter[str] = Counter()
    sector_counts: Counter[str] = Counter()
    sec_lookup = dict(sector_by_issuer_id or {})

    for r in feature_rows:
        ev_status = str(r.get("event_status") or "")
        opt_status = str(r.get("options_status") or "")
        sess_s = str(r.get("entry_session_date") or "")
        iid = str(r.get("issuer_id") or r.get("ticker") or "unknown")
        if ev_status == "eligible_window":
            timely_confirmed += 1
            if opt_status == "valid":
                confirmed_usable_straddle += 1
        elif ev_status == "delayed_receipt_after_cutoff":
            late_confirmed += 1
        elif ev_status == "unconfirmed_release":
            unconfirmed_scheduled += 1

        if bool(r.get("eligible_arm_b")):
            common_eligible_by_session[sess_s] += 1
            issuer_counts[iid] += 1
            sector_counts[str(sec_lookup.get(iid) or r.get("sector") or "unspecified")] += 1

    verified_overnight_total = timely_confirmed + late_confirmed
    timely_capture_ratio = (
        timely_confirmed / verified_overnight_total if verified_overnight_total > 0 else 0.0
    )
    usable_per_confirmed_ratio = (
        confirmed_usable_straddle / timely_confirmed if timely_confirmed > 0 else 0.0
    )

    sessions_ge_5_common = sum(1 for c in common_eligible_by_session.values() if c >= 5)
    # Choice-changing session requires >= 6 eligible common-cohort stocks (at least 1 alternative to swap into top-5!)
    sessions_ge_6_choice_changing = sum(1 for c in common_eligible_by_session.values() if c >= 6)

    issuer_conc = _concentration_stats(issuer_counts)
    sector_conc = _concentration_stats(sector_counts)

    scaled_min_choice_sessions = (
        max(1, math.ceil(cfg.min_choice_changing_sessions_per_20d * (total_sessions / 20.0)))
        if total_sessions > 0
        else cfg.min_choice_changing_sessions_per_20d
    )

    breadth_blockers: list[str] = []
    if verified_overnight_total == 0 or timely_capture_ratio < cfg.min_timely_release_capture_ratio:
        breadth_blockers.append("timely_release_capture_below_threshold")
    if timely_confirmed == 0 or usable_per_confirmed_ratio < cfg.min_usable_straddle_per_confirmed_ratio:
        breadth_blockers.append("usable_straddle_coverage_below_threshold")
    if sessions_ge_6_choice_changing < scaled_min_choice_sessions:
        breadth_blockers.append("insufficient_choice_changing_sessions_ge_6_common_cohort")
    if issuer_conc["distinct_count"] > 0 and issuer_conc["max_share"] > cfg.max_single_issuer_event_share:
        breadth_blockers.append("excessive_single_issuer_concentration")
    if sector_conc["distinct_count"] > 0 and sector_conc["max_share"] > cfg.max_single_sector_event_share:
        breadth_blockers.append("excessive_single_sector_concentration")

    # Evaluate development-only B-minus-A block variance (NEVER historical C-minus-A!)
    power_plan: dict[str, Any] | None = None
    variance_status = "MISSING_DEVELOPMENT_B_MINUS_A_VARIANCE"
    if development_b_minus_a_variance is not None:
        src = str(development_b_minus_a_variance.get("variance_source") or "").strip().lower()
        if "c_minus_a" in src or "historical_vix" in src:
            raise HistoricalVarianceSubstitutionError(
                "Historical daily-bar C-minus-A variance must NEVER be substituted to size prospective B-minus-A!"
            )
        if src == "development_only_b_minus_a" and bool(development_b_minus_a_variance.get("supportable")):
            sd_20 = float(development_b_minus_a_variance["block_20d_mean_std_daily_bps"])
            sd_40 = float(development_b_minus_a_variance["block_40d_mean_std_daily_bps"])
            plan_20 = compute_required_session_blocks_80pct_power(
                block_length_sessions=20,
                block_mean_std_daily_bps=sd_20,
                min_economic_lift_daily_bps=cfg.min_economic_lift_daily_bps,
                target_power=cfg.target_power,
                one_sided_familywise_alpha=cfg.one_sided_familywise_alpha,
                multiplicity=cfg.primary_comparison_multiplicity,
            )
            plan_40 = compute_required_session_blocks_80pct_power(
                block_length_sessions=40,
                block_mean_std_daily_bps=sd_40,
                min_economic_lift_daily_bps=cfg.min_economic_lift_daily_bps,
                target_power=cfg.target_power,
                one_sided_familywise_alpha=cfg.one_sided_familywise_alpha,
                multiplicity=cfg.primary_comparison_multiplicity,
            )
            binding_sessions = max(plan_20["required_decision_sessions"], plan_40["required_decision_sessions"])
            variance_status = "VERIFIED_DEVELOPMENT_ONLY_B_MINUS_A_VARIANCE"
            power_plan = {
                "variance_source": src,
                "primary_20d_block_plan": plan_20,
                "sensitivity_40d_block_plan": plan_40,
                "binding_required_decision_sessions": binding_sessions,
                "required_maturity_tail_sessions": cfg.holding_maturity_tail_sessions,
                "total_calendar_xnys_sessions_with_tail": binding_sessions + cfg.holding_maturity_tail_sessions,
            }
        else:
            variance_status = "UNSUPPORTED_OR_UNVERIFIED_VARIANCE_SOURCE"

    can_propose_frozen_horizon = (len(breadth_blockers) == 0) and (power_plan is not None)
    w4_status = (
        "READY_TO_PROPOSE_FROZEN_SP500_HORIZON_FOR_OWNER_SIGNOFF"
        if can_propose_frozen_horizon
        else "OPEN_PENDING_B_MINUS_A_EVIDENCE_AND_BREADTH"
    )

    result_body: dict[str, Any] = {
        "schema_version": W4_GOVERNANCE_SCHEMA_VERSION,
        "outcomes_read": False,
        "w4_status": w4_status,
        "prospective_sample_size_locked": False,  # Owner sign-off required even after proposal!
        "can_propose_frozen_sp500_horizon": can_propose_frozen_horizon,
        "gates_and_assumptions": cfg.to_dict(),
        "denominator_and_coverage": {
            "total_decision_sessions": total_sessions,
            "zero_scheduled_event_sessions_retained": zero_sched_sessions,
            "total_scheduled_and_captured_events_retained": total_events,
            "unconfirmed_scheduled_events_retained": unconfirmed_scheduled,
            "independently_verified_overnight_events": verified_overnight_total,
            "timely_confirmed_overnight_events": timely_confirmed,
            "late_confirmed_after_cutoff_events": late_confirmed,
            "timely_release_capture_ratio": round(timely_capture_ratio, 6),
            "confirmed_usable_straddle_events": confirmed_usable_straddle,
            "usable_straddle_per_confirmed_ratio": round(usable_per_confirmed_ratio, 6),
        },
        "selection_breadth_and_concentration": {
            "sessions_ge_5_eligible_common_cohort": sessions_ge_5_common,
            "sessions_ge_6_choice_changing_common_cohort": sessions_ge_6_choice_changing,
            "required_choice_changing_sessions_for_window": scaled_min_choice_sessions,
            "issuer_concentration": issuer_conc,
            "sector_concentration": sector_conc,
        },
        "breadth_blockers": breadth_blockers,
        "variance_and_power_assessment": {
            "variance_status": variance_status,
            "historical_c_minus_a_substitution_prohibited": True,
            "power_plan": power_plan,
        },
        "fallback_governance": {
            "if_sp500_breadth_or_variance_insufficient": (
                "Keep W4 open; either continue outcome-blind S&P 500 capture or propose a strictly separate "
                "top-1,000 Nasdaq trailing-60-session median dollar-volume study."
            ),
            "separate_top1000_study_authority": SEPARATE_TOP1000_STUDY_BRIEF_REL,
            "separate_universe_dates_trial_budget_and_results_required": True,
        },
    }
    return {**result_body, "governance_sha256": json_sha256(result_body)}
