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
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from statistics import NormalDist, pstdev
from typing import Any, Final, cast

from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import (
    PROSPECTIVE_COVERAGE_SCHEMA_VERSION,
    OutcomeBlindnessViolationError,
    _validate_and_resolve_decision_sessions,
)

W4_GOVERNANCE_SCHEMA_VERSION: Final = "catalyst_model_lab.w4_breadth_power_governance.v1"
SEPARATE_TOP1000_STUDY_BRIEF_REL: Final = "docs/research_briefs/continuous_catalyst_research_plan_20261130.md"
_DIGEST: Final = re.compile(r"[0-9a-f]{64}")
_PERMANENT_ISSUER: Final = re.compile(r"cik:(?!0{10}$)[0-9]{10}")
_BLOCK_LENGTHS: Final = (20, 40)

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
    if not all(math.isfinite(x) and x > 0 for x in (block_mean_std_daily_bps, min_economic_lift_daily_bps)):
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


def _digest_matches(document: Mapping[str, Any], digest_key: str) -> bool:
    return document.get(digest_key) == json_sha256({k: v for k, v in document.items() if k != digest_key})


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None and value != "0" * 64


def _verify_denominator(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> tuple[list[date], int]:
    if report.get("schema_version") != PROSPECTIVE_COVERAGE_SCHEMA_VERSION or not _digest_matches(report, "report_sha256"):
        raise ValueError("Coverage report schema or SHA-256 does not match")
    rows_digest = bytes_sha256(b"".join(canonical_json_bytes(row) + b"\n" for row in rows))
    if report.get("feature_rows_jsonl_sha256") != rows_digest:
        raise ValueError("Coverage report feature rows SHA-256 does not match")

    manifests = report.get("manifests_by_session_sha256")
    if (not isinstance(manifests, dict) or not all(_is_digest(digest) for digest in manifests.values())
            or report.get("manifest_sha256") != json_sha256(manifests)):
        raise ValueError("Coverage report session manifest hashes do not match")
    sessions = _validate_and_resolve_decision_sessions(list(manifests), expected_session_count=20)
    session_keys = {d.isoformat() for d in sessions}
    seen_events: set[str] = set()
    scheduled_dates: set[str] = set()
    for row in rows:
        event_id = row.get("event_id")
        session = row.get("entry_session_date")
        if not isinstance(event_id, str) or not event_id.strip() or event_id in seen_events:
            raise ValueError(f"Coverage feature row has a missing or duplicate event ID {event_id!r}")
        if not isinstance(session, str) or session not in session_keys:
            raise ValueError(f"Coverage feature row {event_id!r} falls outside the XNYS decision grid")
        if (not isinstance(row.get("event_status"), str) or not isinstance(row.get("options_status"), str)
                or not isinstance(row.get("eligible_arm_a"), bool) or not isinstance(row.get("eligible_arm_b"), bool)):
            raise ValueError(f"Coverage feature row {event_id!r} has invalid event or eligibility fields")
        if row["eligible_arm_b"]:
            issuer = row.get("issuer_id")
            if (not isinstance(issuer, str) or not _PERMANENT_ISSUER.fullmatch(issuer)
                    or not row["eligible_arm_a"] or row["event_status"] != "eligible_window"
                    or row["options_status"] != "valid"):
                raise ValueError(f"Coverage feature row {event_id!r} lacks verified common-cohort eligibility or issuer identity")
        seen_events.add(event_id)
        scheduled_dates.add(session)

    zero_event_count = len(sessions) - len(scheduled_dates)
    summary = report.get("decision_session_summary")
    expected_summary = {
        "total_decision_sessions": len(sessions),
        "first_decision_session": sessions[0].isoformat(),
        "last_decision_session": sessions[-1].isoformat(),
        "sessions_with_zero_scheduled_events": zero_event_count,
    }
    if not isinstance(summary, dict) or any(summary.get(k) != v for k, v in expected_summary.items()):
        raise ValueError("Coverage report session denominator does not match the retained XNYS grid and event rows")

    event_counts = Counter(row["event_status"] for row in rows)
    options_counts = Counter(row["options_status"] for row in rows)
    expected_coverage = {
        "total_scheduled_and_captured_events": len(rows),
        "confirmed_overnight_events": event_counts["eligible_window"],
        "events_with_usable_straddle_quotes": options_counts["valid"],
        "confirmed_events_with_usable_straddle_quotes": sum(
            row["event_status"] == "eligible_window" and row["options_status"] == "valid" for row in rows
        ),
        "eligible_arm_a_count": sum(row["eligible_arm_a"] for row in rows),
        "eligible_arm_b_count": sum(row["eligible_arm_b"] for row in rows),
        "event_status_breakdown": dict(event_counts),
        "options_status_breakdown": dict(options_counts),
    }
    event_coverage = report.get("event_denominator_and_quote_coverage")
    if not isinstance(event_coverage, dict) or any(event_coverage.get(k) != v for k, v in expected_coverage.items()):
        raise ValueError("Coverage report event counts do not match the retained feature rows")
    return sessions, zero_event_count


def _development_block_scales(
    evidence: Mapping[str, Any], *, before_session: date, gates: PreW6BreadthGates,
) -> tuple[float, float] | None:
    reference = evidence.get("development_run_reference")
    family = evidence.get("trial_family")
    if (evidence.get("supportable") is not True or not _digest_matches(evidence, "evidence_sha256")
            or not isinstance(reference, str) or not reference.strip() or not _is_digest(evidence.get("development_input_sha256"))
            or not isinstance(family, dict)):
        return None
    trials = family.get("registered_trial_ids")
    expected_family = {
        "primary_comparisons": ["B-A", "D-C"],
        "one_sided_familywise_alpha": 0.05,
        "target_power": 0.80,
        "dependence_block_lengths_sessions": list(_BLOCK_LENGTHS),
    }
    if (not isinstance(trials, list) or not trials or not all(isinstance(item, str) and item.strip() for item in trials)
            or len(set(trials)) != len(trials) or any(family.get(k) != v for k, v in expected_family.items())
            or gates.primary_comparison_multiplicity != 2 * len(trials)
            or gates.one_sided_familywise_alpha != 0.05 or gates.target_power != 0.80):
        return None

    pairs = evidence.get("paired_development_daily_net_bps")
    if (
        not isinstance(pairs, list) or len(pairs) < 2 * max(_BLOCK_LENGTHS)
        or evidence.get("development_input_sha256") != json_sha256(pairs)
    ):
        return None
    dates: list[str] = []
    lifts: list[float] = []
    for row in pairs:
        if not isinstance(row, dict) or not isinstance(row.get("session_date"), str):
            return None
        arm_a, arm_b = row.get("arm_a"), row.get("arm_b")
        if type(arm_a) not in (int, float) or type(arm_b) not in (int, float):
            return None
        lift = float(cast("int | float", arm_b)) - float(cast("int | float", arm_a))
        if not math.isfinite(lift):
            return None
        dates.append(row["session_date"])
        lifts.append(lift)
    try:
        sessions = _validate_and_resolve_decision_sessions(dates)
    except ValueError:
        return None
    if sessions[-1] >= before_session or dates != [d.isoformat() for d in sessions]:
        return None

    scale_20, scale_40 = (
        pstdev(sum(lifts[i:i + length]) / length for i in range(len(lifts) - length + 1))
        for length in _BLOCK_LENGTHS
    )
    if not all(math.isfinite(scale) and scale > 0 for scale in (scale_20, scale_40)):
        return None
    return scale_20, scale_40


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

    evidence = development_b_minus_a_variance
    src = str(evidence.get("variance_source", "") if evidence is not None else "").strip().lower()
    if "c_minus_a" in src or "historical_vix" in src:
        raise HistoricalVarianceSubstitutionError("Historical C-minus-A variance cannot size prospective B-minus-A")

    cfg = gates or PreW6BreadthGates()
    sessions, zero_sched_sessions = _verify_denominator(prospective_coverage_report, feature_rows)
    total_sessions = len(sessions)

    total_events = len(feature_rows)
    unconfirmed_scheduled = 0
    timely_confirmed = 0
    late_confirmed = 0
    confirmed_usable_straddle = 0
    common_eligible_by_session: dict[str, set[str]] = {}
    issuer_counts: Counter[str] = Counter()
    sector_counts: Counter[str] = Counter()
    sec_lookup = dict(sector_by_issuer_id or {})

    for r in feature_rows:
        ev_status = str(r.get("event_status") or "")
        opt_status = str(r.get("options_status") or "")
        sess_s = str(r.get("entry_session_date") or "")
        if ev_status == "eligible_window":
            timely_confirmed += 1
            if opt_status == "valid":
                confirmed_usable_straddle += 1
        elif ev_status == "delayed_receipt_after_cutoff":
            late_confirmed += 1
        elif ev_status == "unconfirmed_release":
            unconfirmed_scheduled += 1

        if r["eligible_arm_b"]:
            iid = str(r["issuer_id"])
            common_eligible_by_session.setdefault(sess_s, set()).add(iid)
            issuer_counts[iid] += 1
            sector_counts[str(sec_lookup.get(iid) or r.get("sector") or "unspecified")] += 1

    verified_overnight_total = timely_confirmed + late_confirmed
    timely_capture_ratio = (
        timely_confirmed / verified_overnight_total if verified_overnight_total > 0 else 0.0
    )
    usable_per_confirmed_ratio = (
        confirmed_usable_straddle / timely_confirmed if timely_confirmed > 0 else 0.0
    )

    sessions_ge_5_common = sum(len(issuers) >= 5 for issuers in common_eligible_by_session.values())
    # Choice-changing session requires >= 6 eligible common-cohort stocks (at least 1 alternative to swap into top-5!)
    sessions_ge_6_choice_changing = sum(len(issuers) >= 6 for issuers in common_eligible_by_session.values())

    issuer_conc = _concentration_stats(issuer_counts)
    sector_conc = _concentration_stats(sector_counts)

    scaled_min_choice_sessions = max(1, cfg.min_choice_changing_sessions_per_20d)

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
    if evidence is not None:
        scales = _development_block_scales(evidence, before_session=sessions[0], gates=cfg) if src == "development_only_b_minus_a" else None
        if scales is not None:
            sd_20, sd_40 = scales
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
                "variance_evidence_sha256": evidence["evidence_sha256"],
                "development_run_reference": evidence["development_run_reference"],
                "development_input_sha256": evidence["development_input_sha256"],
                "trial_family": evidence["trial_family"],
                "power_method": "bonferroni_one_sided_normal_approximation",
                "block_sd_method": "empirical_moving_block_mean_standard_deviation",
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
        "coverage_report_sha256": prospective_coverage_report["report_sha256"],
        "feature_rows_jsonl_sha256": prospective_coverage_report["feature_rows_jsonl_sha256"],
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
