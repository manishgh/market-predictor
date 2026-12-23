"""Load the historical panel once, judge every strategy on all start days, and save the run in its own folder.

Nothing here fits a deployable model or writes a model bundle, and no price after ``development_end`` is read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from market_predictor.cohorts.training.contracts import PRIMARY_HORIZON_SESSIONS, BoolArray, FloatArray
from market_predictor.cohorts.training.midcap_inputs import MidcapInputs
from market_predictor.core.run_config import StrategyJudgingRunConfig
from market_predictor.core.runtime_memory import guard
from market_predictor.evaluation.costs import TradingCosts
from market_predictor.evaluation.inputs import JudgingInputs, load_judging_inputs, load_ticker_lookup
from market_predictor.evaluation.judge import CostCase, judge_cost_case, selection_skill
from market_predictor.evaluation.reports import ORDERS_NAME, code_sha256, save_quote_requests, save_run
from market_predictor.evaluation.signals import FIRST_FIT_SESSIONS, forward_open_returns
from market_predictor.evaluation.simulator import AccountRules, Market
from market_predictor.evaluation.strategies import ALL_STRATEGIES, STRATEGIES, TradeTime, Universe, strategy_scores
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import EvidencePaths, resolve_relocatable_path
from market_predictor.evidence.trial_log import append_trial, count_experiments
from market_predictor.features.panel import check_development_end
from market_predictor.heavy_jobs import heavy_job_lease

TRIAL_COMMANDS: Final = {
    "selection": "judge-strategies", "reconciliation": "reconcile-strategies", "reserved_period": "judge-reserved-period",
}
QUOTE_SPREADS_NAMES: Final[dict[TradeTime, str]] = {
    "open": "opening_quote_spreads.parquet", "noon": "noon_quote_spreads.parquet",
}


def load_real_quotes(path: Path, sessions: tuple[str, ...], stock_of: Mapping[str, int]) -> FloatArray:
    """Collected half-spreads on the session they were measured, missing elsewhere. They only price orders."""
    out = np.full((len(sessions), len(stock_of)), np.nan)
    if path.is_file():
        frame = cast(Any, pq).read_table(path, columns=["session_date", "security_id", "half_spread"], use_threads=False).to_pandas()
        rows = frame["session_date"].astype(str).map({day: row for row, day in enumerate(sessions)})
        stocks = frame["security_id"].map(stock_of)
        known = (rows.notna() & stocks.notna() & (frame["half_spread"] >= 0.0)).to_numpy()
        out[rows[known].astype(int), stocks[known].astype(int)] = frame["half_spread"].to_numpy(dtype=np.float64)[known]
    return out


def on_panel_rows(values: npt.NDArray[Any], inputs: MidcapInputs, shape: tuple[int, int], fill: Any) -> npt.NDArray[Any]:
    out = np.full(shape, fill, dtype=np.asarray(values).dtype)
    out[inputs.rows] = values
    return out


def cost_cases(config: StrategyJudgingRunConfig, fixed_rate: float | None) -> dict[str, TradingCosts]:
    """Normal and stress decide; the others add one cost at a time to show what each takes."""
    normal = TradingCosts(fee_per_order_usd=config.fee_per_order_usd, impact_coefficient=config.impact_coefficient)
    if fixed_rate is not None:
        normal = replace(normal, fee_per_order_usd=0.0, fixed_rate=fixed_rate)
    nothing = TradingCosts(fee_per_order_usd=0.0, impact_coefficient=0.0, spread_share=0.0)
    fee = replace(nothing, fee_per_order_usd=config.fee_per_order_usd)
    return {
        "normal": normal, "stress": replace(normal, minimum_rate=config.stress_rate_per_side),
        "no_costs": nothing, "fee_only": fee, "fee_and_spread": replace(fee, spread_share=1.0),
    }


def judge_all(
    markets: Mapping[TradeTime, Market], scores: Mapping[str, FloatArray], members: Mapping[Universe, BoolArray], *,
    first_decisions: Mapping[str, int], config: StrategyJudgingRunConfig, parked: BoolArray, adverse: BoolArray,
) -> dict[str, dict[str, CostCase]]:
    out: dict[str, dict[str, CostCase]] = {}
    for name, score in scores.items():
        plan = ALL_STRATEGIES[name]
        rules = AccountRules(
            starting_cash_usd=config.account_usd, names=plan.names or config.names, keep_rank=plan.keep_rank,
            minimum_order_usd=plan.minimum_order_usd or config.minimum_order_usd,
            sell_rules_on_rebalance_days=plan.sell_rules_on_rebalance_days, restart_stop_at_rebalance=plan.restart_stop_at_rebalance,
            unused_money=plan.unused_money, sell_all_on_stress=plan.sell_all_on_stress,
            lowest_score_to_buy=plan.lowest_score_to_buy, sells_between_rebalances=plan.sells_between_rebalances,
        )
        out[name] = {
            label: judge_cost_case(
                markets["open"], score, members[plan.universe], first_decision=first_decisions[name],
                last_row=len(markets["open"].sessions) - 1,
                rules=rules, costs=costs, parked=parked if plan.uses_stress_rule else None, adverse=adverse,
                fills=markets[plan.trade_at],
            )
            for label, costs in cost_cases(config, plan.fixed_cost_rate).items()
        }
    return out


def refuse_a_second_look(trial_log: Path, config: StrategyJudgingRunConfig) -> None:
    """The reserved years may be judged again only with the same strategies, for example once real quotes are collected."""
    if not trial_log.is_file():
        return
    for line in trial_log.read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        if run["command"] == TRIAL_COMMANDS["reserved_period"] and set(run["headline"]) != set(config.strategies):
            raise ValueError(f"the reserved years were already used to judge {sorted(run['headline'])}")


def run_strategy_judging(root: Path, config: StrategyJudgingRunConfig, *, data_root: Path | None = None) -> dict[str, Any]:
    check_development_end(config.development_end, unseal_final_test_period=config.purpose == "reserved_period")
    known = ALL_STRATEGIES if config.purpose == "reconciliation" else STRATEGIES
    if unknown := set(config.strategies) - set(known):
        raise ValueError(f"unknown strategies: {sorted(unknown)}")
    paths = EvidencePaths(root, data_root)
    if config.purpose == "reserved_period":
        refuse_a_second_look(resolve_relocatable_path(paths.project_root, config.trial_log, data_root=paths.data_root), config)
    with heavy_job_lease("judge-strategies") if config.use_heavy_job_lease else nullcontext():
        guard("strategy judging start")
        return judge_strategies(load_judging_inputs(paths, config), paths, config)


def judge_strategies(inputs: JudgingInputs, paths: EvidencePaths, config: StrategyJudgingRunConfig) -> dict[str, Any]:
    project, company, panel = paths.project_root, inputs.company, inputs.panel
    code_hash = code_sha256(project / "src" / "market_predictor")  # before the long run, while it still matches what is loaded
    folder, sessions = project / config.report_dir, inputs.markets["open"].sessions
    stock_of = {sid: i for i, sid in enumerate(panel.security_ids)}
    quote_files = {at: folder / name for at, name in QUOTE_SPREADS_NAMES.items()}
    markets = {
        at: replace(market, quoted_half_spread=load_real_quotes(quote_files[at], sessions, stock_of))
        for at, market in inputs.markets.items()
    }
    market = markets["open"]
    shape = market.close.shape
    plans = {name: ALL_STRATEGIES[name] for name in config.strategies}
    computed = {plan.score: strategy_scores(plan, company, panel) for plan in {plan.score: plan for plan in plans.values()}.values()}
    # Only what was known at the decision may choose a stock, so the collected quotes play no part here.
    estimated = np.isfinite(market.half_spread[company.rows]) & np.isfinite(market.atr_pct[company.rows])
    members: dict[Universe, BoolArray] = {"midcaps": company.eligible}
    if company.index_members is not None:
        members["sp500"] = company.index_members
    usable = {
        # The short-interest limit belongs to the mid-cap rules.
        name: np.where(
            estimated & (inputs.borrowable[plan.short_interest] if plan.universe == "midcaps" else True), computed[plan.score], np.nan
        ) for name, plan in plans.items()
    }
    fitted = {name: plan.training is not None for name, plan in plans.items()}
    wait = {name: config.purpose == "reconciliation" or fitted[name] for name in plans}
    opened = 0 if config.first_decision is None else int(np.searchsorted(sessions, config.first_decision.isoformat()))
    first_decisions = {name: max(opened, int(company.rows[FIRST_FIT_SESSIONS if wait[name] else 0])) for name in plans}
    guard("before the simulated accounts")
    cases = judge_all(
        markets, {name: on_panel_rows(score, company, shape, np.nan) for name, score in usable.items()},
        {name: on_panel_rows(member, company, shape, False) for name, member in members.items()},
        first_decisions=first_decisions, config=config, parked=inputs.parked, adverse=inputs.adverse,
    )
    returns = forward_open_returns(panel, company.rows)
    after = company.rows + 1 + PRIMARY_HORIZON_SESSIONS
    spy = np.full(company.rows.size, np.nan)
    closed = after < len(sessions)
    spy[closed] = market.spy_open[after[closed]] / market.spy_open[company.rows[closed] + 1] - 1.0
    skill = {}
    for name, score in usable.items():
        first = int(np.searchsorted(company.rows, first_decisions[name]))
        skill[name] = selection_skill(
            score[first:], members[plans[name].universe][first:], returns[first:], spy[first:], [sessions[r] for r in company.rows[first:]],
            names=plans[name].names or config.names, lag=PRIMARY_HORIZON_SESSIONS,
        )
    trial_log = resolve_relocatable_path(project, config.trial_log, data_root=paths.data_root)
    ticker_of = load_ticker_lookup(paths, config)
    saved, report = save_run(
        project, cases, config, sessions=sessions, first_decisions=first_decisions, skill=skill,
        scored={name: float(np.isfinite(computed[plan.score][members[plan.universe]]).mean()) for name, plan in plans.items()},
        estimated_half_spreads=market.half_spread[company.rows][inputs.borrowable["all"] & estimated],
        experiments=count_experiments(trial_log, () if config.purpose == "reconciliation" else plans),
        security_ids=panel.security_ids, ticker_of=ticker_of, bar_volume={"noon": inputs.noon.dollar_volume},
        code_hash=code_hash, dropped_companies=inputs.dropped_companies,
        input_sha256=inputs.input_sha256 | {path.name: file_sha256(path) for path in quote_files.values() if path.is_file()},
    )
    save_quote_requests(folder / ORDERS_NAME, cases, sessions, panel.security_ids, ticker_of)
    append_trial(
        trial_log, root=project, command=TRIAL_COMMANDS[config.purpose],
        output=(saved / "report.json").relative_to(project), input_sha256=dict(report["input_sha256"]),
        settings=config.canonical_payload() | {"code_sha256": report["code"]["sha256"], "content_sha256": report["content_sha256"]},
        headline={name: entry["normal"] | entry["verdict"] for name, entry in report["strategies"].items()},
    )
    return report


__all__ = ["QUOTE_SPREADS_NAMES", "cost_cases", "judge_strategies", "load_real_quotes", "run_strategy_judging"]
