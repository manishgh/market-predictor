"""Save one judging run in its own folder, with every order, payout and daily value, and never overwrite it."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from market_predictor.cohorts.training.contracts import FloatArray
from market_predictor.core.run_config import StrategyJudgingRunConfig
from market_predictor.evaluation.judge import CostCase, acceptance
from market_predictor.evaluation.simulator import AccountRun
from market_predictor.evaluation.strategies import ALL_STRATEGIES
from market_predictor.evidence.hashing import file_sha256, json_sha256
from market_predictor.evidence.io import write_json_atomic, write_text_atomic
from market_predictor.evidence.trial_log import git_identity

ORDERS_NAME: Final = "simulated_orders.parquet"
TITLES: Final = {
    "selection": "# Strategy judging", "reconciliation": "# Reconciliation of the 14 December 2026 model",
    "reserved_period": "# One-time check on the years after May 2024",
}
Cases = Mapping[str, Mapping[str, CostCase]]


def code_sha256(package: Path) -> str:
    """One hash over every Python file of the package, so a run names the exact code even before it is committed."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def order_table(
    cases: Cases, sessions: tuple[str, ...], security_ids: tuple[str, ...], ticker_of: Callable[[str, date], str],
    bar_volume: Mapping[str, FloatArray],
) -> pd.DataFrame:
    """Every simulated stock order at normal cost. ``share_of_bar_volume`` exists only where the bar's volume is known."""
    rows: list[dict[str, Any]] = []
    for name, case in cases.items():
        at = ALL_STRATEGIES[name].trade_at
        volume = bar_volume.get(at)
        for run in case["normal"].runs:
            for order in run.orders:
                traded = float("nan") if volume is None else float(volume[order.row, order.stock])
                rows.append({
                    "strategy": name, "start_session": sessions[run.first_row], "time": at, "session_date": sessions[order.row],
                    "security_id": security_ids[order.stock], "side": order.side, "reason": order.reason, "notional_usd": order.notional,
                    "fee_usd": order.cost.fee, "spread_usd": order.cost.spread, "impact_usd": order.cost.impact,
                    "real_quote": order.quoted, "share_of_bar_volume": order.notional / traded if traded > 0.0 else float("nan"),
                })
    frame = pd.DataFrame(rows)
    keys = frame[["session_date", "security_id"]].drop_duplicates()
    keys["ticker"] = [ticker_of(sid, date.fromisoformat(day)) for day, sid in keys.itertuples(index=False)]
    return frame.merge(keys, on=["session_date", "security_id"], how="left")


def payout_table(
    cases: Cases, sessions: tuple[str, ...], security_ids: tuple[str, ...], ticker_of: Callable[[str, date], str],
) -> pd.DataFrame:
    """Every held company whose prices ended: what the account received, when, and on what evidence."""

    def rows_of(name: str, run: AccountRun) -> list[dict[str, Any]]:
        return [
            {
                "strategy": name, "start_session": sessions[run.first_row], "session_date": sessions[p.row],
                "security_id": security_ids[p.stock], "ticker": ticker_of(security_ids[p.stock], date.fromisoformat(sessions[p.row])),
                "value_usd": p.value, "share_of_account": p.value / float(run.value[p.row - run.first_row]),
                "documented": p.documented, "still_held": p in run.frozen, "evidence": p.source,
            }
            for p in (*run.payouts, *run.frozen)
        ]

    columns = [
        "strategy", "start_session", "session_date", "security_id", "ticker", "value_usd", "share_of_account", "documented",
        "still_held", "evidence",
    ]
    return pd.DataFrame(
        [row for name, case in cases.items() for run in case["normal"].runs for row in rows_of(name, run)], columns=columns
    )


def daily_table(cases: Cases, sessions: tuple[str, ...]) -> pd.DataFrame:
    parts = [
        pd.DataFrame({
            "strategy": name, "start_session": sessions[run.first_row], "session_date": sessions[run.first_row :],
            "account_usd": run.value, "stocks_usd": run.in_stocks, "spy_usd": run.in_spy,
            "spy_only": spy, "all_midcaps_only": basket,
        })
        for name, case in cases.items()
        for run, spy, basket in zip(case["normal"].runs, case["normal"].spy_paths, case["normal"].basket_paths, strict=True)
    ]
    return pd.concat(parts, ignore_index=True)


def save_run(
    project: Path, cases: Cases, config: StrategyJudgingRunConfig, *, sessions: tuple[str, ...], first_decisions: Mapping[str, int],
    skill: Mapping[str, Mapping[str, Any]], scored: Mapping[str, float], estimated_half_spreads: FloatArray, experiments: int,
    security_ids: tuple[str, ...], ticker_of: Callable[[str, date], str], bar_volume: Mapping[str, FloatArray],
    input_sha256: Mapping[str, str], code_hash: str, dropped_companies: Sequence[str] = (),
) -> tuple[Path, dict[str, Any]]:
    """Write the run to a new folder and return that folder with the report."""
    now = datetime.now(UTC)
    folder = project / config.report_dir / "runs" / f"{now:%Y%m%dT%H%M%SZ}_{config.purpose}_{code_hash[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    orders = order_table(cases, sessions, security_ids, ticker_of, bar_volume)
    tables = {"orders": orders, "payouts": payout_table(cases, sessions, security_ids, ticker_of), "daily": daily_table(cases, sessions)}
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
    report: dict[str, Any] = {
        "schema": "market_predictor.strategy_judging.v1",
        "recorded_at_utc": now.isoformat(),
        "purpose": config.purpose,
        "research_only": True,
        "actionable": False,
        "code": git_identity(project) | {"sha256": code_hash},
        "settings": config.canonical_payload(),
        "input_sha256": dict(sorted(input_sha256.items())),
        "files_sha256": {f"{name}.parquet": file_sha256(folder / f"{name}.parquet") for name in tables},
        "period": {
            "last_session": sessions[-1], "training": "each score uses only trades already closed when the score was made",
        },
        "costs": {
            "kind": "estimates from public quotes, not fills reported by a broker",
            "fee_per_order_usd": config.fee_per_order_usd,
            "slippage_per_side": "(ask - bid) / 2 / mid + impact",
            "impact": f"{config.impact_coefficient} x daily volatility x sqrt(order / daily dollar volume)",
            "spread_source": "real quotes in the five minutes after the order time, otherwise an estimate from past daily prices",
            "estimated_half_spread_quartiles": [float(q) for q in np.quantile(estimated_half_spreads, [0.25, 0.5, 0.75])],
            "stress": f"at least {config.stress_rate_per_side:.2%} per side",
        },
        "experiments_so_far": experiments,
        "companies_left_out_for_missing_prices": [ticker_of(sid, date.fromisoformat(sessions[0])) for sid in dropped_companies],
        "account": {"start_usd": config.account_usd, "names": config.names, "minimum_order_usd": config.minimum_order_usd},
        "strategies": {
            name: {
                "description": ALL_STRATEGIES[name].description,
                "first_decision": sessions[first_decisions[name]],
                "share_of_eligible_stocks_scored": scored[name],
                "selection_before_costs": dict(skill[name]),
                "verdict": acceptance(case["normal"], case["stress"]),
                **{label: result.to_dict() for label, result in case.items()},
            }
            for name, case in cases.items()
        },
    }
    report["content_sha256"] = json_sha256({key: value for key, value in report.items() if key != "recorded_at_utc"})
    write_json_atomic(folder / "report.json", report)
    write_text_atomic(folder / "report.md", render_report(report))
    return folder, report


def save_quote_requests(
    path: Path, cases: Cases, sessions: tuple[str, ...], security_ids: tuple[str, ...], ticker_of: Callable[[str, date], str],
) -> None:
    """The order days, over all cost cases, for ``python -m market_predictor.collection.quote_spreads``."""
    wanted = sorted({
        (ALL_STRATEGIES[name].trade_at, sessions[order.row], order.stock)
        for name, case in cases.items() for result in case.values() for run in result.runs for order in run.orders
    })
    pd.DataFrame(
        [
            {
                "time": at, "session_date": day, "security_id": security_ids[s],
                "ticker": ticker_of(security_ids[s], date.fromisoformat(day)),
            }
            for at, day, s in wanted
        ],
        columns=["time", "session_date", "security_id", "ticker"],
    ).to_parquet(path, index=False)


def render_report(report: Mapping[str, Any]) -> str:
    lines = [
        TITLES[report["purpose"]],
        "",
        f"All 21 start days, to {report['period']['last_session']}. Scores use past data only. "
        f"Every account starts with ${report['account']['start_usd']:,.0f}.",
        f"Costs are {report['costs']['kind']}: ${report['costs']['fee_per_order_usd']:g} per order, "
        "half the bid-ask spread and market impact.",
        f"Different ideas tried on this data so far: {report['experiments_so_far']}. The more ideas, the likelier a lucky one.",
        "",
        "| Strategy | From | Median return | Worst to best | Before costs | SPY | All mid-caps | Starts beating SPY / mid-caps "
        "| Alpha vs SPY per year (t) | Alpha vs SPY and mid-caps (t) | Drawdown median / worst | Cost per side | Turnover a year "
        "| Real quotes | Undocumented payouts | Passed |",
        "|" + "---|" * 16,
    ]
    for name, entry in report["strategies"].items():
        n = entry["normal"]
        lines.append(
            f"| {name} | {entry['first_decision']} | {n['total_return_median']:+.0%} "
            f"| {n['total_return_worst']:+.0%} to {n['total_return_best']:+.0%} | {entry['no_costs']['total_return_median']:+.0%} "
            f"| {n['spy_total_return_median']:+.0%} | {n['all_midcaps_total_return_median']:+.0%} "
            f"| {n['starts_beating_spy']} / {n['starts_beating_all_midcaps']} of {n['start_days']} "
            f"| {n['alpha_vs_spy_per_year']:+.1%} ({n['alpha_vs_spy_t']:+.2f}) "
            f"| {n['alpha_vs_spy_and_midcaps_per_year']:+.1%} ({n['alpha_vs_spy_and_midcaps_t']:+.2f}) "
            f"| {n['drawdown_median']:.0%} / {n['drawdown_worst']:.0%} | {n['average_cost_per_side']:.2%} "
            f"| {n['yearly_turnover_one_side']:.1f} | {n['share_of_orders_with_real_quotes']:.0%} "
            f"| {n['ended_companies_without_a_documented_payout']} | {'yes' if entry['verdict']['passed'] else 'no'} |"
        )
    return "\n".join([*lines, "", "Research only. Past results do not promise future returns.", ""])


__all__ = ["ORDERS_NAME", "code_sha256", "render_report", "save_quote_requests", "save_run"]
