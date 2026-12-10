"""Funded Core-Satellite, hysteresis-buffered, VIX-shield, and earnings portfolio suite."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from market_predictor.cohorts.training.contracts import (
    BoolArray,
    CrossSectionalDataset,
    EarningsDataset,
    FloatArray,
    ModelCVOutcome,
    PortfolioAuditOutcome,
)
from market_predictor.cohorts.training.portfolio_evaluation import (
    _build_scheduled_positions_from_arrays,
    run_audited_portfolio_simulation,
)
from market_predictor.modeling.portfolio import (
    CostModel,
    DocumentarySettlement,
    ScheduledPosition,
    SleeveConfig,
)


def evaluate_cross_sectional_portfolios(
    *,
    sim_sessions: Sequence[str],
    sim_spy_close: FloatArray,
    security_ids: Sequence[str],
    sim_close: FloatArray,
    cs_21_dataset: CrossSectionalDataset,
    best_sp500: ModelCVOutcome,
    best_midcap: ModelCVOutcome,
    best_pooled: ModelCVOutcome,
    sp500_mask: BoolArray,
    mid2b_mask: BoolArray,
    mid5b_mask: BoolArray,
    settlements: Sequence[DocumentarySettlement],
    vix_backwardation_dates: frozenset[str],
    macro_2of3_stress_dates: frozenset[str] | None = None,
    midcap_dtc_veto_keys: frozenset[tuple[str, str]] | None = None,
) -> dict[str, PortfolioAuditOutcome]:
    """Run all standalone, Core-70/30, hysteresis-buffered, VIX-shield, macro-shield, and DTC-veto portfolios."""
    cost_cs = CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, spy_cost_bps=2.0)

    def _cs_cfg(
        *,
        core_spy_weight: float,
        max_single_name_weight: float,
        max_binary_biotech_weight: float,
        hold_rank_buffer: int | None = None,
    ) -> SleeveConfig:
        return SleeveConfig(
            initial_capital_usd=10_000.0,
            idle_mode="spy",
            core_spy_weight=core_spy_weight,
            max_names=15,
            max_single_name_weight=max_single_name_weight,
            max_binary_biotech_weight=max_binary_biotech_weight,
            overlapping_tranches=1,
            hold_rank_buffer=hold_rank_buffer,
        )

    midcap_core_buffered_cfg = _cs_cfg(
        core_spy_weight=0.70,
        max_single_name_weight=0.05,
        max_binary_biotech_weight=0.0,
        hold_rank_buffer=50,
    )

    sp500_candidates = _build_scheduled_positions_from_arrays(
        entry_dates=cs_21_dataset.entry_dates,
        exit_dates=cs_21_dataset.exit_dates,
        security_ids=cs_21_dataset.security_ids,
        tickers=cs_21_dataset.tickers,
        cohorts=cs_21_dataset.cohorts,
        scores=best_sp500.oos_time_block_scores,
        binary_biotech=cs_21_dataset.binary_biotech,
        entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
        row_mask=sp500_mask,
    )
    mid2b_candidates = _build_scheduled_positions_from_arrays(
        entry_dates=cs_21_dataset.entry_dates,
        exit_dates=cs_21_dataset.exit_dates,
        security_ids=cs_21_dataset.security_ids,
        tickers=cs_21_dataset.tickers,
        cohorts=cs_21_dataset.cohorts,
        scores=best_midcap.oos_time_block_scores,
        binary_biotech=cs_21_dataset.binary_biotech,
        entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
        row_mask=mid2b_mask,
    )
    mid5b_candidates = _build_scheduled_positions_from_arrays(
        entry_dates=cs_21_dataset.entry_dates,
        exit_dates=cs_21_dataset.exit_dates,
        security_ids=cs_21_dataset.security_ids,
        tickers=cs_21_dataset.tickers,
        cohorts=cs_21_dataset.cohorts,
        scores=best_midcap.oos_time_block_scores,
        binary_biotech=cs_21_dataset.binary_biotech,
        entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
        row_mask=mid5b_mask,
    )
    pooled_candidates = _build_scheduled_positions_from_arrays(
        entry_dates=cs_21_dataset.entry_dates,
        exit_dates=cs_21_dataset.exit_dates,
        security_ids=cs_21_dataset.security_ids,
        tickers=cs_21_dataset.tickers,
        cohorts=cs_21_dataset.cohorts,
        scores=best_pooled.oos_time_block_scores,
        binary_biotech=cs_21_dataset.binary_biotech,
        entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
    )

    portfolios: dict[str, PortfolioAuditOutcome] = {}
    specs: list[tuple[str, str, list[ScheduledPosition], SleeveConfig, frozenset[str]]] = [
        (
            "standalone_sp500",
            (
                f"Standalone S&P 500 21-session sleeve ({best_sp500.model_name}), "
                "selling each position at market close 21 trading sessions after entry."
            ),
            sp500_candidates,
            _cs_cfg(core_spy_weight=0.0, max_single_name_weight=0.08, max_binary_biotech_weight=1.0),
            frozenset(),
        ),
        (
            "standalone_midcap_liquid_2b",
            (
                f"Standalone mid-cap liquid ($2B floor) 21-session sleeve ({best_midcap.model_name}), "
                "excluding binary biotech and selling 21 trading sessions later."
            ),
            mid2b_candidates,
            _cs_cfg(core_spy_weight=0.0, max_single_name_weight=0.08, max_binary_biotech_weight=0.0),
            frozenset(),
        ),
        (
            "standalone_midcap_liquid_5b_sensitivity",
            (
                f"Sensitivity slice: standalone mid-cap liquid ($5B floor) 21-session sleeve "
                f"({best_midcap.model_name}), excluding binary biotech and selling 21 trading sessions later."
            ),
            mid5b_candidates,
            _cs_cfg(core_spy_weight=0.0, max_single_name_weight=0.08, max_binary_biotech_weight=0.0),
            frozenset(),
        ),
        (
            "core_70_spy_30_midcap_liquid",
            (
                f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session catalyst sleeve "
                f"({best_midcap.model_name}), selling stock holdings at market close 21 trading sessions later."
            ),
            mid2b_candidates,
            _cs_cfg(core_spy_weight=0.70, max_single_name_weight=0.05, max_binary_biotech_weight=0.0),
            frozenset(),
        ),
        (
            "core_70_spy_30_pooled_sp500_midcap",
            (
                f"Core 70% SPY plus 30% pooled S&P 500 + mid-cap liquid 21-session sleeve "
                f"({best_pooled.model_name}), selling stock holdings at market close 21 trading sessions later."
            ),
            pooled_candidates,
            _cs_cfg(core_spy_weight=0.70, max_single_name_weight=0.05, max_binary_biotech_weight=0.0),
            frozenset(),
        ),
        (
            "buffered_midcap_liquid_2b",
            (
                f"Standalone mid-cap liquid ($2B floor) 21-session hysteresis-buffered sleeve "
                f"({best_midcap.model_name}, hold_rank_buffer=50), excluding binary biotech."
            ),
            mid2b_candidates,
            _cs_cfg(
                core_spy_weight=0.0,
                max_single_name_weight=0.08,
                max_binary_biotech_weight=0.0,
                hold_rank_buffer=50,
            ),
            frozenset(),
        ),
        (
            "core_70_spy_30_midcap_buffered",
            (
                f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session hysteresis-buffered sleeve "
                f"({best_midcap.model_name}, hold_rank_buffer=50), excluding binary biotech."
            ),
            mid2b_candidates,
            midcap_core_buffered_cfg,
            frozenset(),
        ),
        (
            "core_70_spy_30_midcap_buffered_vix_shield",
            (
                f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session hysteresis-buffered sleeve "
                f"({best_midcap.model_name}, hold_rank_buffer=50) with VIX > VIX3M regime shield "
                "parking new sleeve entries in SPY during volatility backwardation."
            ),
            mid2b_candidates,
            midcap_core_buffered_cfg,
            vix_backwardation_dates,
        ),
        (
            "core_70_spy_30_sp500_buffered_vix_shield",
            (
                f"Core 70% SPY plus 30% S&P 500 21-session hysteresis-buffered sleeve "
                f"({best_sp500.model_name}, hold_rank_buffer=50) with VIX > VIX3M regime shield "
                "parking new sleeve entries in SPY during volatility backwardation."
            ),
            sp500_candidates,
            _cs_cfg(
                core_spy_weight=0.70,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=1.0,
                hold_rank_buffer=50,
            ),
            vix_backwardation_dates,
        ),
    ]
    if macro_2of3_stress_dates is not None:
        specs.append(
            (
                "core_70_spy_30_midcap_buffered_macro_2of3_shield",
                (
                    f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session hysteresis-buffered sleeve "
                    f"({best_midcap.model_name}, hold_rank_buffer=50) with causal 2-of-3 macro stress "
                    "shield parking new sleeve entries in SPY during confirmed macro stress."
                ),
                mid2b_candidates,
                midcap_core_buffered_cfg,
                macro_2of3_stress_dates,
            )
        )
        if midcap_dtc_veto_keys is not None:
            dtc_veto_mask = np.asarray(
                [
                    (dec_d, tk.strip().upper()) in midcap_dtc_veto_keys
                    for dec_d, tk in zip(cs_21_dataset.decision_dates, cs_21_dataset.tickers, strict=True)
                ],
                dtype=bool,
            )
            mid2b_dtc_vetoed_candidates = _build_scheduled_positions_from_arrays(
                entry_dates=cs_21_dataset.entry_dates,
                exit_dates=cs_21_dataset.exit_dates,
                security_ids=cs_21_dataset.security_ids,
                tickers=cs_21_dataset.tickers,
                cohorts=cs_21_dataset.cohorts,
                scores=best_midcap.oos_time_block_scores,
                binary_biotech=cs_21_dataset.binary_biotech,
                entry_unadjusted_prices=cs_21_dataset.entry_unadjusted_prices,
                row_mask=mid2b_mask & ~dtc_veto_mask,
            )
            specs.append(
                (
                    "core_70_spy_30_midcap_buffered_macro_2of3_dtc_veto",
                    (
                        f"Core 70% SPY plus 30% mid-cap liquid ($2B) 21-session hysteresis-buffered sleeve "
                        f"({best_midcap.model_name}, hold_rank_buffer=50) with causal 2-of-3 macro stress "
                        "shield and FINRA high days-to-cover veto excluding crowded shorts."
                    ),
                    mid2b_dtc_vetoed_candidates,
                    midcap_core_buffered_cfg,
                    macro_2of3_stress_dates,
                )
            )

    for label, desc, cands, cfg, park_dates in specs:
        portfolios[label] = run_audited_portfolio_simulation(
            label=label,
            description=desc,
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=security_ids,
            close_prices=sim_close,
            candidates=cands,
            config=cfg,
            cost_model=cost_cs,
            settlements=settlements,
            regime_park_dates=park_dates,
            run_2x_cost_stress=True,
        )
    return portfolios


def evaluate_earnings_portfolios(
    *,
    sim_sessions: Sequence[str],
    sim_spy_close: FloatArray,
    security_ids: Sequence[str],
    sim_close: FloatArray,
    earn_dev_dataset: EarningsDataset,
    best_earnings: ModelCVOutcome,
    settlements: Sequence[DocumentarySettlement],
) -> dict[str, PortfolioAuditOutcome]:
    """Run rolling-tranche and Core-70/30 funded portfolio simulations for overnight earnings."""
    panel_sid_set = set(security_ids)
    earn_in_panel_mask = np.asarray([sid in panel_sid_set for sid in earn_dev_dataset.security_ids], dtype=bool)
    earn_candidates = _build_scheduled_positions_from_arrays(
        entry_dates=earn_dev_dataset.entry_dates,
        exit_dates=earn_dev_dataset.exit_dates,
        security_ids=earn_dev_dataset.security_ids,
        tickers=earn_dev_dataset.tickers,
        cohorts=earn_dev_dataset.cohorts,
        scores=best_earnings.oos_time_block_scores,
        binary_biotech=earn_dev_dataset.binary_biotech,
        entry_unadjusted_prices=earn_dev_dataset.entry_unadjusted_prices,
        cohort_override="catalyst_earnings",
        row_mask=earn_in_panel_mask,
    )
    cost_earn = CostModel(sp500_cost_bps=10.0, midcap_cost_bps=25.0, catalyst_earnings_cost_bps=25.0, spy_cost_bps=2.0)

    portfolios: dict[str, PortfolioAuditOutcome] = {}
    specs: list[tuple[str, str, SleeveConfig]] = [
        (
            "earnings_rolling_10d_idle_cash",
            (
                "Overnight earnings 10-session rolling-tranche portfolio (pooled S&P 500 + mid-cap), "
                "selling each position at market close 10 trading sessions after entry."
            ),
            SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="cash",
                core_spy_weight=0.0,
                max_names=5,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=10,
            ),
        ),
        (
            "earnings_rolling_10d_idle_spy",
            (
                "Overnight earnings 10-session rolling-tranche portfolio (pooled S&P 500 + mid-cap), "
                "selling each position at market close 10 trading sessions after entry."
            ),
            SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.0,
                max_names=5,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=10,
            ),
        ),
        (
            "core_70_spy_30_earnings_sleeve",
            (
                "Core 70% SPY plus 30% overnight earnings 10-session rolling-tranche sleeve "
                "(pooled S&P 500 + mid-cap), selling stock holdings at market close 10 trading sessions later."
            ),
            SleeveConfig(
                initial_capital_usd=10_000.0,
                idle_mode="spy",
                core_spy_weight=0.70,
                max_names=5,
                max_single_name_weight=0.05,
                max_binary_biotech_weight=0.0,
                overlapping_tranches=10,
            ),
        ),
    ]
    for label, desc, cfg in specs:
        portfolios[label] = run_audited_portfolio_simulation(
            label=label,
            description=desc,
            sessions=sim_sessions,
            spy_close=sim_spy_close,
            security_ids=security_ids,
            close_prices=sim_close,
            candidates=earn_candidates,
            config=cfg,
            cost_model=cost_earn,
            settlements=settlements,
            run_2x_cost_stress=True,
        )
    return portfolios


__all__ = [
    "evaluate_cross_sectional_portfolios",
    "evaluate_earnings_portfolios",
]
