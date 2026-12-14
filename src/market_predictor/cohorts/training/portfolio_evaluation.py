"""Audited funded portfolio evaluation, serialization, and cohort acceptance gates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from market_predictor.cohorts.training.contracts import (
    DEFAULT_MIN_POSITIVE_YEAR_SHARE,
    DEFAULT_MIN_RANK_LIFT_NW_T,
    BoolArray,
    FloatArray,
    PortfolioAuditOutcome,
)
from market_predictor.modeling.portfolio import (
    ConcentrationSensitivityResult,
    CostModel,
    DocumentarySettlement,
    PortfolioSimulationResult,
    ScheduledPosition,
    SleeveConfig,
    UnresolvedExitError,
    simulate_with_concentration_sensitivity,
)
from market_predictor.modeling.purged_cv import (
    CohortEvaluationSlice,
    check_cv_acceptance_gates,
)


def _build_scheduled_positions_from_arrays(
    *,
    entry_dates: Sequence[str],
    exit_dates: Sequence[str],
    security_ids: Sequence[str],
    tickers: Sequence[str],
    cohorts: Sequence[str],
    scores: FloatArray,
    binary_biotech: BoolArray,
    entry_unadjusted_prices: FloatArray,
    entry_atr_14_pcts: FloatArray | None = None,
    cohort_override: str | None = None,
    row_mask: BoolArray | None = None,
) -> list[ScheduledPosition]:
    positions: list[ScheduledPosition] = []
    seen_keys: set[tuple[str, str]] = set()
    for idx in range(len(entry_dates)):
        if row_mask is not None and not bool(row_mask[idx]):
            continue
        sc = float(scores[idx])
        if not math.isfinite(sc):
            continue
        e_d = entry_dates[idx]
        x_d = exit_dates[idx]
        if x_d <= e_d:
            continue
        sid = security_ids[idx]
        if (e_d, sid) in seen_keys:
            continue
        seen_keys.add((e_d, sid))
        raw_px = float(entry_unadjusted_prices[idx])
        unadj_opt = raw_px if (math.isfinite(raw_px) and raw_px > 0.0) else None
        atr_opt: float | None = None
        if entry_atr_14_pcts is not None:
            raw_atr = float(entry_atr_14_pcts[idx])
            if math.isfinite(raw_atr) and raw_atr > 0.0:
                atr_opt = raw_atr
        positions.append(
            ScheduledPosition(
                entry_date=e_d,
                exit_date=x_d,
                security_id=sid,
                ticker=tickers[idx],
                cohort=cohort_override if cohort_override is not None else cohorts[idx],
                score=sc,
                binary_biotech=bool(binary_biotech[idx]),
                entry_unadjusted_price_usd=unadj_opt,
                entry_atr_14_pct=atr_opt,
            )
        )
    return positions


def run_audited_portfolio_simulation(
    *,
    label: str,
    description: str,
    sessions: Sequence[str],
    spy_close: FloatArray,
    security_ids: Sequence[str],
    close_prices: FloatArray,
    candidates: Sequence[ScheduledPosition],
    config: SleeveConfig,
    cost_model: CostModel,
    settlements: Sequence[DocumentarySettlement] = (),
    regime_park_dates: frozenset[str] = frozenset(),
    run_2x_cost_stress: bool = True,
    max_unresolved_audit_iterations: int = 50,
    open_prices: FloatArray | None = None,
    spy_open: FloatArray | None = None,
    unadjusted_prices: FloatArray | None = None,
    causal_daily_stress_dates: frozenset[str] = frozenset(),
    adverse_filing_exit_keys: frozenset[tuple[str, str]] = frozenset(),
) -> PortfolioAuditOutcome:
    """Run ``simulate_with_concentration_sensitivity`` with fail-closed unresolved-exit auditing."""
    try:
        sens = simulate_with_concentration_sensitivity(
            sessions=sessions, spy_close=spy_close, security_ids=security_ids, close_prices=close_prices,
            candidates=candidates, config=config, cost_model=cost_model, settlements=settlements,
            regime_park_dates=regime_park_dates, run_2x_cost_stress=run_2x_cost_stress,
            open_prices=open_prices, spy_open=spy_open, unadjusted_prices=unadjusted_prices,
            causal_daily_stress_dates=causal_daily_stress_dates,
            adverse_filing_exit_keys=adverse_filing_exit_keys,
        )
        return PortfolioAuditOutcome(
            label=label, description=description, config=config, cost_model=cost_model,
            sensitivity=sens, portfolio_complete=True, unresolved_exits=(), diagnostic_ex_unresolved=None,
        )
    except UnresolvedExitError as first_err:
        unresolved: list[dict[str, str]] = [
            {
                "security_id": first_err.security_id, "entry_date": first_err.entry_date,
                "exit_date": first_err.exit_date, "reason": first_err.reason,
            }
        ]
        excluded_unresolved: set[str] = {first_err.security_id}
        diag_sens: ConcentrationSensitivityResult | None = None
        for _ in range(max_unresolved_audit_iterations):
            try:
                diag_sens = simulate_with_concentration_sensitivity(
                    sessions=sessions, spy_close=spy_close, security_ids=security_ids, close_prices=close_prices,
                    candidates=candidates, config=config, cost_model=cost_model, settlements=settlements,
                    excluded_security_ids=frozenset(excluded_unresolved), regime_park_dates=regime_park_dates,
                    run_2x_cost_stress=run_2x_cost_stress, open_prices=open_prices, spy_open=spy_open,
                    unadjusted_prices=unadjusted_prices,
                    causal_daily_stress_dates=causal_daily_stress_dates,
                    adverse_filing_exit_keys=adverse_filing_exit_keys,
                )
                break
            except UnresolvedExitError as next_err:
                if next_err.security_id in excluded_unresolved:
                    break
                excluded_unresolved.add(next_err.security_id)
                unresolved.append(
                    {
                        "security_id": next_err.security_id, "entry_date": next_err.entry_date,
                        "exit_date": next_err.exit_date, "reason": next_err.reason,
                    }
                )
        return PortfolioAuditOutcome(
            label=label, description=description, config=config, cost_model=cost_model,
            sensitivity=None, portfolio_complete=False, unresolved_exits=tuple(unresolved),
            diagnostic_ex_unresolved=diag_sens,
        )


def _portfolio_result_to_dict(res: PortfolioSimulationResult) -> dict[str, Any]:
    return {
        "sessions_count": len(res.sessions),
        "first_session": res.sessions[0] if res.sessions else None,
        "last_session": res.sessions[-1] if res.sessions else None,
        "initial_capital_usd": res.config.initial_capital_usd,
        "final_nav_usd": float(res.daily_nav_usd[-1]) if res.daily_nav_usd.size else None,
        "total_return": res.total_return,
        "annualized_return": res.annualized_return,
        "daily_close_max_drawdown": res.daily_close_max_drawdown,
        "spy_buy_hold_gross_return": res.spy_buy_hold_gross_return,
        "spy_buy_hold_net_return": res.spy_buy_hold_net_return,
        "spy_buy_hold_max_drawdown": res.spy_buy_hold_max_drawdown,
        "excess_return_vs_spy": res.excess_return_vs_spy,
        "positive_excess_year_share": res.positive_excess_year_share,
        "total_transaction_costs_usd": res.total_transaction_costs_usd,
        "total_turnover_notional_usd": res.total_turnover_notional_usd,
        "average_stock_weight": res.average_stock_weight,
        "average_spy_weight": res.average_spy_weight,
        "average_cash_weight": res.average_cash_weight,
        "total_trades": res.total_trades,
        "settlement_events_applied": res.settlement_events_applied,
        "calendar_year_returns": [
            {
                "year": cy.year,
                "sessions_count": cy.sessions_count,
                "portfolio_return": cy.portfolio_return,
                "spy_return": cy.spy_return,
                "excess_return": cy.excess_return,
            }
            for cy in res.calendar_year_returns
        ],
        "top_contributors": [{"security_id": sid, "pnl_usd": pnl} for sid, pnl in res.top_contributors[:5]],
        "bottom_contributors": [{"security_id": sid, "pnl_usd": pnl} for sid, pnl in res.bottom_contributors[:5]],
        "excluded_security_ids": sorted(res.excluded_security_ids),
    }


def _sensitivity_to_dict(sens: ConcentrationSensitivityResult) -> dict[str, Any]:
    return {
        "base": _portfolio_result_to_dict(sens.base),
        "ex_top_1": _portfolio_result_to_dict(sens.ex_top_1),
        "ex_top_3": _portfolio_result_to_dict(sens.ex_top_3),
        "top_1_excluded_ids": list(sens.top_1_excluded_ids),
        "top_3_excluded_ids": list(sens.top_3_excluded_ids),
        "cost_stress_2x": None if sens.cost_stress_2x is None else _portfolio_result_to_dict(sens.cost_stress_2x),
    }


def portfolio_audit_to_dict(outcome: PortfolioAuditOutcome) -> dict[str, Any]:
    return {
        "label": outcome.label,
        "description": outcome.description,
        "portfolio_complete": outcome.portfolio_complete,
        "unresolved_exits_count": len(outcome.unresolved_exits),
        "unresolved_exits": list(outcome.unresolved_exits),
        "config": {
            "initial_capital_usd": outcome.config.initial_capital_usd,
            "idle_mode": outcome.config.idle_mode,
            "core_spy_weight": outcome.config.core_spy_weight,
            "max_names": outcome.config.max_names,
            "max_single_name_weight": outcome.config.max_single_name_weight,
            "max_binary_biotech_weight": outcome.config.max_binary_biotech_weight,
            "overlapping_tranches": outcome.config.overlapping_tranches,
            "hold_rank_buffer": outcome.config.hold_rank_buffer,
            "enable_mid_tranche_regime_exit": outcome.config.enable_mid_tranche_regime_exit,
            "stop_loss_atr_multiple": outcome.config.stop_loss_atr_multiple,
            "enable_mid_hold_adverse_filing_exit": outcome.config.enable_mid_hold_adverse_filing_exit,
        },
        "cost_model": {
            "sp500_cost_bps": outcome.cost_model.sp500_cost_bps,
            "midcap_cost_bps": outcome.cost_model.midcap_cost_bps,
            "catalyst_earnings_cost_bps": outcome.cost_model.catalyst_earnings_cost_bps,
            "spy_cost_bps": outcome.cost_model.spy_cost_bps,
            "cost_multiplier": outcome.cost_model.cost_multiplier,
        },
        "results": None if outcome.sensitivity is None else _sensitivity_to_dict(outcome.sensitivity),
        "diagnostic_excluding_unresolved_exits": (
            None if outcome.diagnostic_ex_unresolved is None else _sensitivity_to_dict(outcome.diagnostic_ex_unresolved)
        ),
    }


def _evaluate_single_funded_tier(
    cohort: str,
    portfolio_audit: PortfolioAuditOutcome | None,
    *,
    min_positive_year_share: float,
    policy_key: str | None = None,
) -> dict[str, Any]:
    failures: list[str] = []
    funded_complete = False
    base_excess_pos = False
    year_share_ok = False
    ex_top_1_pos = False
    observed_base_excess: float | None = None
    observed_year_share: float | None = None
    observed_ex_top_1_excess: float | None = None

    if portfolio_audit is None:
        key_note = f" ({policy_key})" if policy_key else ""
        failures.append(f"Cohort '{cohort}' required funded portfolio evidence{key_note} is unavailable.")
    elif not portfolio_audit.portfolio_complete or portfolio_audit.sensitivity is None:
        failures.append(
            f"Cohort '{cohort}' funded portfolio simulation ({portfolio_audit.label}) had "
            f"{len(portfolio_audit.unresolved_exits)} unresolved delisted exit(s) lacking documentary settlement."
        )
    else:
        funded_complete = True
        sens = portfolio_audit.sensitivity
        observed_base_excess = float(sens.base.excess_return_vs_spy)
        observed_year_share = float(sens.base.positive_excess_year_share)
        observed_ex_top_1_excess = float(sens.ex_top_1.excess_return_vs_spy)

        base_excess_pos = observed_base_excess > 0.0
        if not base_excess_pos:
            failures.append(
                f"Cohort '{cohort}' funded net excess return vs SPY ({portfolio_audit.label}) was "
                f"{100.0 * observed_base_excess:.2f}%, which is not positive."
            )
        year_share_ok = observed_year_share >= min_positive_year_share
        if not year_share_ok:
            failures.append(
                f"Cohort '{cohort}' funded net excess return vs SPY ({portfolio_audit.label}) was positive in "
                f"{100.0 * observed_year_share:.1f}% of calendar years, below {100.0 * min_positive_year_share:.1f}%."
            )
        ex_top_1_pos = observed_ex_top_1_excess > 0.0
        if not ex_top_1_pos:
            failures.append(
                f"Cohort '{cohort}' funded ex-top-1-winner excess return vs SPY ({portfolio_audit.label}) was "
                f"{100.0 * observed_ex_top_1_excess:.2f}%, which is not positive."
            )

    passed = funded_complete and base_excess_pos and year_share_ok and ex_top_1_pos
    return {
        "policy_key": policy_key or (portfolio_audit.label if portfolio_audit is not None else None),
        "passed": passed,
        "portfolio_complete": funded_complete,
        "base_excess_vs_spy": observed_base_excess,
        "base_excess_positive": base_excess_pos,
        "positive_excess_year_share": observed_year_share,
        "required_positive_year_share": min_positive_year_share,
        "positive_year_share_passed": year_share_ok,
        "ex_top_1_excess_vs_spy": observed_ex_top_1_excess,
        "ex_top_1_positive": ex_top_1_pos,
        "failures": failures,
    }


def evaluate_cohort_acceptance_gates(
    *,
    cohort: str,
    time_block_slice: CohortEvaluationSlice,
    unseen_issuer_slice: CohortEvaluationSlice,
    portfolio_audit: PortfolioAuditOutcome | None,
    walk_forward_slice: CohortEvaluationSlice | None = None,
    stress_portfolio_audit: PortfolioAuditOutcome | None = None,
    policy_key: str | None = None,
    stress_policy_key: str | None = None,
    min_rank_lift_nw_t: float = DEFAULT_MIN_RANK_LIFT_NW_T,
    min_positive_year_share: float = DEFAULT_MIN_POSITIVE_YEAR_SHARE,
) -> dict[str, Any]:
    """Evaluate pre-registered CV + funded portfolio acceptance gates for one cohort."""
    tb_gate = check_cv_acceptance_gates(
        time_block_slice,
        min_rank_lift_nw_t=min_rank_lift_nw_t,
        min_positive_year_share=min_positive_year_share,
    )
    iss_gate = check_cv_acceptance_gates(
        unseen_issuer_slice,
        min_rank_lift_nw_t=min_rank_lift_nw_t,
        min_positive_year_share=min_positive_year_share,
    )
    wf_gate = (
        check_cv_acceptance_gates(
            walk_forward_slice,
            min_rank_lift_nw_t=min_rank_lift_nw_t,
            min_positive_year_share=min_positive_year_share,
        )
        if walk_forward_slice is not None
        else None
    )

    funded_tier = _evaluate_single_funded_tier(
        cohort,
        portfolio_audit,
        min_positive_year_share=min_positive_year_share,
        policy_key=policy_key,
    )
    stress_tier = (
        _evaluate_single_funded_tier(
            cohort,
            stress_portfolio_audit,
            min_positive_year_share=min_positive_year_share,
            policy_key=stress_policy_key,
        )
        if (stress_portfolio_audit is not None or stress_policy_key is not None)
        else None
    )

    funded_passed = bool(funded_tier["passed"]) and (True if stress_tier is None else bool(stress_tier["passed"]))
    overall_passed = bool(tb_gate["passed"]) and bool(iss_gate["passed"]) and funded_passed

    all_failures = [*tb_gate["failures"], *iss_gate["failures"], *funded_tier["failures"]]
    if stress_tier is not None:
        all_failures.extend(stress_tier["failures"])

    out: dict[str, Any] = {
        "cohort": cohort,
        "passed": overall_passed,
        "actionable": False,
        "actionable_note": "Always false in research lane until prospective shadow tracking passes governance.",
        "time_block_cv": tb_gate,
        "unseen_issuer_cv": iss_gate,
        "expanding_walk_forward_cv": wf_gate,
        "funded_portfolio": funded_tier,
        "failures": all_failures,
    }
    if stress_tier is not None:
        out["stress_25bps_funded_portfolio"] = stress_tier
    return out


__all__ = [
    "_build_scheduled_positions_from_arrays",
    "_portfolio_result_to_dict",
    "_sensitivity_to_dict",
    "evaluate_cohort_acceptance_gates",
    "portfolio_audit_to_dict",
    "run_audited_portfolio_simulation",
]
