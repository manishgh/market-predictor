"""Regression tests for Item 8 pre-W6 breadth, concentration, and 80%-power governance rule."""

from __future__ import annotations

from collections import Counter
from typing import Any

import exchange_calendars as xcals
import pytest

from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import (
    PROSPECTIVE_COVERAGE_SCHEMA_VERSION,
    OutcomeBlindnessViolationError,
)
from market_predictor.catalyst_model_lab.w4_power_governance import (
    HistoricalVarianceSubstitutionError,
    PreW6BreadthGates,
    compute_required_session_blocks_80pct_power,
    evaluate_pre_w6_breadth_and_power_rule,
)

_SESSIONS = tuple(s.date().isoformat() for s in xcals.get_calendar("XNYS").sessions_in_range("2026-07-01", "2026-07-29"))


def _coverage(rows: list[dict[str, Any]], sessions: tuple[str, ...] = _SESSIONS) -> dict[str, Any]:
    event_counts = Counter(row["event_status"] for row in rows)
    options_counts = Counter(row["options_status"] for row in rows)
    body = {
        "schema_version": PROSPECTIVE_COVERAGE_SCHEMA_VERSION,
        "outcomes_read": False,
        "manifests_by_session_sha256": {d: "a" * 64 for d in sessions},
        "decision_session_summary": {
            "total_decision_sessions": len(sessions),
            "first_decision_session": sessions[0],
            "last_decision_session": sessions[-1],
            "sessions_with_zero_scheduled_events": len(set(sessions) - {row["entry_session_date"] for row in rows}),
        },
        "event_denominator_and_quote_coverage": {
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
        },
        "feature_rows_jsonl_sha256": bytes_sha256(b"".join(canonical_json_bytes(row) + b"\n" for row in rows)),
    }
    body["manifest_sha256"] = json_sha256(body["manifests_by_session_sha256"])
    return {**body, "report_sha256": json_sha256(body)}


def _variance_evidence() -> dict[str, Any]:
    development_sessions = xcals.get_calendar("XNYS").sessions_in_range("2024-01-02", "2024-05-28")
    paired_daily_rows = [
        {"session_date": day.date().isoformat(), "arm_a": 0.8, "arm_b": 0.8 + (i % 45) / 5}
        for i, day in enumerate(development_sessions)
    ]
    body = {
        "variance_source": "development_only_b_minus_a",
        "supportable": True,
        "development_run_reference": "synthetic-development-paired-b-minus-a",
        "development_input_sha256": json_sha256(paired_daily_rows),
        "trial_family": {
            "primary_comparisons": ["B-A", "D-C"],
            "registered_trial_ids": ["synthetic-trial"],
            "one_sided_familywise_alpha": 0.05,
            "target_power": 0.80,
            "dependence_block_lengths_sessions": [20, 40],
        },
        "paired_development_daily_net_bps": paired_daily_rows,
    }
    return {**body, "evidence_sha256": json_sha256(body)}


def _make_feature_row(
    ticker: str,
    entry_date: str,
    *,
    sector: str = "Information Technology",
    event_status: str = "eligible_window",
    options_status: str = "valid",
    eligible_b: bool = True,
) -> dict[str, Any]:
    return {
        "event_id": f"ev:{ticker}:{entry_date}",
        "issuer_id": f"cik:{int(json_sha256(ticker)[:8], 16):010d}",
        "ticker": ticker,
        "sector": sector,
        "entry_session_date": entry_date,
        "event_status": event_status,
        "options_status": options_status,
        "eligible_arm_a": event_status == "eligible_window",
        "eligible_arm_b": eligible_b and event_status == "eligible_window" and options_status == "valid",
    }


def test_w4_governance_rejects_outcomes_and_prohibits_historical_c_minus_a_variance() -> None:
    """Verify outcome-blindness and hard rejection of historical C-minus-A variance substitution."""
    cov_rep = {
        "outcomes_read": False,
        "decision_session_summary": {"total_decision_sessions": 20, "sessions_with_zero_scheduled_events": 16},
    }
    rows = [_make_feature_row("AAPL", "2026-07-08")]

    with pytest.raises(OutcomeBlindnessViolationError):
        evaluate_pre_w6_breadth_and_power_rule(
            prospective_coverage_report={**cov_rep, "outcomes": []},
            feature_rows=rows,
        )

    with pytest.raises(OutcomeBlindnessViolationError):
        evaluate_pre_w6_breadth_and_power_rule(
            prospective_coverage_report=cov_rep,
            feature_rows=[{**rows[0], "future_excess_return_10d_vs_spy_20bps": 0.02}],
        )

    with pytest.raises(HistoricalVarianceSubstitutionError):
        evaluate_pre_w6_breadth_and_power_rule(
            prospective_coverage_report=cov_rep,
            feature_rows=rows,
            development_b_minus_a_variance={
                "variance_source": "historical_c_minus_a_daily_bars",
                "supportable": True,
                "block_20d_mean_std_daily_bps": 4.0,
                "block_40d_mean_std_daily_bps": 3.5,
            },
        )


def test_w4_governance_keeps_w4_open_without_b_minus_a_variance_or_choice_changing_breadth() -> None:
    """Verify 5-stock sessions without a 6th alternative or missing B-minus-A variance keep W4 open."""
    sectors = ["Information Technology", "Health Care", "Financials", "Industrials", "Consumer Staples"]
    # 5 eligible stocks on 2 sessions -> sessions_ge_5 == 2, but sessions_ge_6_choice_changing == 0!
    rows = [
        *[_make_feature_row(f"T1_{i}", "2026-07-01", sector=sectors[i]) for i in range(5)],
        *[_make_feature_row(f"T2_{i}", "2026-07-08", sector=sectors[i]) for i in range(5)],
        # Unconfirmed scheduled event retained in denominator
        _make_feature_row("ORCL", "2026-07-06", event_status="unconfirmed_release", options_status="no_option_quotes", eligible_b=False),
    ]
    res_open = evaluate_pre_w6_breadth_and_power_rule(
        prospective_coverage_report=_coverage(rows),
        feature_rows=rows,
        development_b_minus_a_variance=None,
    )
    assert res_open["w4_status"] == "OPEN_PENDING_B_MINUS_A_EVIDENCE_AND_BREADTH"
    assert res_open["prospective_sample_size_locked"] is False
    assert res_open["can_propose_frozen_sp500_horizon"] is False
    assert res_open["denominator_and_coverage"]["zero_scheduled_event_sessions_retained"] == 17
    assert res_open["denominator_and_coverage"]["unconfirmed_scheduled_events_retained"] == 1
    assert res_open["selection_breadth_and_concentration"]["sessions_ge_5_eligible_common_cohort"] == 2
    assert res_open["selection_breadth_and_concentration"]["sessions_ge_6_choice_changing_common_cohort"] == 0
    assert "insufficient_choice_changing_sessions_ge_6_common_cohort" in res_open["breadth_blockers"]
    assert res_open["fallback_governance"]["separate_universe_dates_trial_budget_and_results_required"] is True


def test_w4_governance_computes_20d_40d_80pct_power_and_maturity_tail_when_breadth_and_dev_variance_pass() -> None:
    """Verify passing >=6-stock breadth + supportable development-only B-minus-A variance derives binding 20d/40d horizon + 10d tail."""
    sectors = ["Information Technology", "Health Care", "Financials", "Industrials", "Consumer Staples", "Utilities"]
    # Two sessions each with 6 diversified eligible common-cohort stocks (>= 6 choice-changing!)
    rows = [
        *[_make_feature_row(f"S1_{i}", "2026-07-01", sector=sectors[i]) for i in range(6)],
        *[_make_feature_row(f"S2_{i}", "2026-07-08", sector=sectors[i]) for i in range(6)],
    ]
    res_ready = evaluate_pre_w6_breadth_and_power_rule(
        prospective_coverage_report=_coverage(rows),
        feature_rows=rows,
        development_b_minus_a_variance=_variance_evidence(),
        gates=PreW6BreadthGates(),
    )
    assert res_ready["breadth_blockers"] == []
    assert res_ready["can_propose_frozen_sp500_horizon"] is True
    assert res_ready["prospective_sample_size_locked"] is False  # Still awaits explicit owner sign-off!
    pp = res_ready["variance_and_power_assessment"]["power_plan"]
    assert pp is not None
    assert pp["power_method"] == "bonferroni_one_sided_normal_approximation"
    assert pp["block_sd_method"] == "empirical_moving_block_mean_standard_deviation"
    assert pp["required_maturity_tail_sessions"] == 10
    assert pp["binding_required_decision_sessions"] == max(
        pp["primary_20d_block_plan"]["required_decision_sessions"],
        pp["sensitivity_40d_block_plan"]["required_decision_sessions"],
    )
    assert pp["total_calendar_xnys_sessions_with_tail"] == pp["binding_required_decision_sessions"] + 10

    direct = compute_required_session_blocks_80pct_power(
        block_length_sessions=20,
        block_mean_std_daily_bps=2.50,
        min_economic_lift_daily_bps=1.50,
    )
    assert direct["required_blocks"] >= 22
    assert direct["required_decision_sessions"] == direct["required_blocks"] * 20


@pytest.mark.parametrize("mutation", ["sunday", "gap", "coverage_hash", "rows_hash", "zero_count", "duplicate_event"])
def test_w4_governance_rejects_bad_denominator_evidence(mutation: str) -> None:
    sessions = _SESSIONS
    if mutation == "sunday":
        sessions = ("2026-07-05",)
    elif mutation == "gap":
        sessions = (*_SESSIONS[:3], *_SESSIONS[4:], "2026-07-30")
    rows = [_make_feature_row("AAPL", sessions[0])]
    if mutation == "duplicate_event":
        rows.append(rows[0].copy())
    report = _coverage(rows, sessions)
    if mutation == "coverage_hash":
        report["report_sha256"] = "0" * 64
    elif mutation == "rows_hash":
        rows[0]["sector"] = "Health Care"
    elif mutation == "zero_count":
        report["decision_session_summary"]["sessions_with_zero_scheduled_events"] = 0
        report["report_sha256"] = json_sha256({k: v for k, v in report.items() if k != "report_sha256"})

    with pytest.raises(ValueError):
        evaluate_pre_w6_breadth_and_power_rule(prospective_coverage_report=report, feature_rows=rows)


def test_w4_governance_counts_distinct_common_issuers_and_requires_traceable_variance() -> None:
    rows = [
        {**_make_feature_row(f"Q{i}", day, sector=f"sector-{i}"), "event_id": f"{day}-{i}-{j}"}
        for day in _SESSIONS[:2]
        for i in range(4)
        for j in range(2)
    ]
    evidence = {"variance_source": "development_only_b_minus_a", "supportable": True,
                "block_20d_mean_std_daily_bps": 2.50, "block_40d_mean_std_daily_bps": 2.10}
    result = evaluate_pre_w6_breadth_and_power_rule(
        prospective_coverage_report=_coverage(rows), feature_rows=rows, development_b_minus_a_variance=evidence,
    )
    assert result["selection_breadth_and_concentration"]["sessions_ge_6_choice_changing_common_cohort"] == 0
    assert result["variance_and_power_assessment"]["power_plan"] is None
    assert not result["can_propose_frozen_sp500_horizon"]
    assert result["prospective_sample_size_locked"] is False


@pytest.mark.parametrize("mutation", ["development_rows_hash", "multiplicity", "missing_40_session_check"])
def test_w4_governance_keeps_w4_open_with_unsupported_variance_despite_qualifying_breadth(mutation: str) -> None:
    rows = [
        _make_feature_row(f"Q{i}", day, sector=f"sector-{i}")
        for day in _SESSIONS[:2]
        for i in range(6)
    ]
    evidence = _variance_evidence()
    if mutation == "development_rows_hash":
        evidence["paired_development_daily_net_bps"][0]["arm_b"] = -0.5
    elif mutation == "multiplicity":
        evidence["trial_family"]["registered_trial_ids"].append("additional-trial")
    else:
        evidence["trial_family"]["dependence_block_lengths_sessions"] = [20]
    evidence["evidence_sha256"] = json_sha256({k: v for k, v in evidence.items() if k != "evidence_sha256"})

    result = evaluate_pre_w6_breadth_and_power_rule(
        prospective_coverage_report=_coverage(rows), feature_rows=rows, development_b_minus_a_variance=evidence,
    )
    assert result["breadth_blockers"] == []
    assert result["variance_and_power_assessment"]["power_plan"] is None
    assert not result["can_propose_frozen_sp500_horizon"]
    assert result["prospective_sample_size_locked"] is False
