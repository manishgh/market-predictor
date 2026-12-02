"""Regression tests for Item 8 pre-W6 breadth, concentration, and 80%-power governance rule."""

from __future__ import annotations

import pytest

from market_predictor.catalyst_model_lab.prospective_collector import OutcomeBlindnessViolationError
from market_predictor.catalyst_model_lab.w4_power_governance import (
    HistoricalVarianceSubstitutionError,
    PreW6BreadthGates,
    compute_required_session_blocks_80pct_power,
    evaluate_pre_w6_breadth_and_power_rule,
)


def _make_feature_row(
    ticker: str,
    entry_date: str,
    *,
    sector: str = "Information Technology",
    event_status: str = "eligible_window",
    options_status: str = "valid",
    eligible_b: bool = True,
) -> dict[str, object]:
    return {
        "event_id": f"ev:{ticker}:{entry_date}",
        "issuer_id": f"cik:{ticker}",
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
    cov_rep = {
        "outcomes_read": False,
        "decision_session_summary": {"total_decision_sessions": 20, "sessions_with_zero_scheduled_events": 17},
    }
    sectors = ["Information Technology", "Health Care", "Financials", "Industrials", "Consumer Staples"]
    # 5 eligible stocks on 2 sessions -> sessions_ge_5 == 2, but sessions_ge_6_choice_changing == 0!
    rows = [
        *[_make_feature_row(f"T1_{i}", "2026-07-01", sector=sectors[i]) for i in range(5)],
        *[_make_feature_row(f"T2_{i}", "2026-07-08", sector=sectors[i]) for i in range(5)],
        # Unconfirmed scheduled event retained in denominator
        _make_feature_row("ORCL", "2026-07-06", event_status="unconfirmed_release", options_status="no_option_quotes", eligible_b=False),
    ]
    res_open = evaluate_pre_w6_breadth_and_power_rule(
        prospective_coverage_report=cov_rep,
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
    cov_rep = {
        "outcomes_read": False,
        "decision_session_summary": {"total_decision_sessions": 20, "sessions_with_zero_scheduled_events": 15},
    }
    sectors = ["Information Technology", "Health Care", "Financials", "Industrials", "Consumer Staples", "Utilities"]
    # Two sessions each with 6 diversified eligible common-cohort stocks (>= 6 choice-changing!)
    rows = [
        *[_make_feature_row(f"S1_{i}", "2026-07-01", sector=sectors[i]) for i in range(6)],
        *[_make_feature_row(f"S2_{i}", "2026-07-08", sector=sectors[i]) for i in range(6)],
    ]
    res_ready = evaluate_pre_w6_breadth_and_power_rule(
        prospective_coverage_report=cov_rep,
        feature_rows=rows,
        development_b_minus_a_variance={
            "variance_source": "development_only_b_minus_a",
            "supportable": True,
            "block_20d_mean_std_daily_bps": 2.50,
            "block_40d_mean_std_daily_bps": 2.10,
        },
        gates=PreW6BreadthGates(),
    )
    assert res_ready["breadth_blockers"] == []
    assert res_ready["can_propose_frozen_sp500_horizon"] is True
    assert res_ready["prospective_sample_size_locked"] is False  # Still awaits explicit owner sign-off!
    pp = res_ready["variance_and_power_assessment"]["power_plan"]
    assert pp is not None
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
