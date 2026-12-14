"""Plain-English Markdown summary rendering for three-cohort evaluation reports."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from market_predictor.modeling.bundles.contracts import THREE_COHORT_NAMES


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{100.0 * value:.2f}%"


def _fmt_num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def render_plain_english_summary(report: Mapping[str, Any]) -> str:
    """Render a concrete, plain-English Markdown summary following AGENTS.md section 1 rules."""
    lines: list[str] = [
        "# Three-Cohort Research Training and Funded Portfolio Evaluation Summary",
        "",
        "## Scope, Definitions, and Research-Label Notice",
        "",
        "- **Benchmark (SPY):** All comparisons use **SPY**, the exchange-traded fund that tracks the S&P 500 index.",
        (
            "- **Daily-close maximum drawdown:** Defined throughout this report as the largest percentage drop "
            "from a previous portfolio high to a subsequent low, measured at every trading day's market close."
        ),
        (
            "- **Return labels:** Cross-sectional out-of-sample split scores use **executable next-open** "
            "(`open[r+1] -> open[r+1+21]`) research labels built from provider split- and dividend-adjusted "
            "daily prices, and overnight earnings episodes use 10-session labels."
        ),
        (
            "- **Governance status:** Every saved model bundle is marked `research_only = true` and "
            "`actionable = false`. Historical backtests alone do not authorize live trading; prospective "
            "out-of-sample shadow tracking is required first."
        ),
        "",
    ]

    window = report.get("window", {})
    lines.extend(
        [
            "## Evaluation Window and Universe Denominators",
            "",
            (
                f"- **Development scoring window:** `{window.get('decision_start', 'n/a')}` through "
                f"`{window.get('development_end', 'n/a')}` (no bars, filings, or outcomes dated after "
                f"`{window.get('development_end', 'n/a')}` were used to select models or build primary bundles)."
            ),
        ]
    )

    cs_audit = report.get("cross_sectional_audit", {})
    if cs_audit:
        m2b = cs_audit.get("midcap_2b_filter_summary", {})
        m5b = cs_audit.get("midcap_5b_filter_summary", {})
        lines.extend(
            [
                (
                    "- **Primary cross-sectional sample (21-session non-overlapping executable next-open windows):** "
                    f"`{cs_audit.get('sampled_decision_dates_count', 0)}` decision dates from "
                    f"`{cs_audit.get('first_sampled_decision_date', 'n/a')}` to "
                    f"`{cs_audit.get('last_sampled_decision_date', 'n/a')}`."
                ),
                f"- **S&P 500 cohort rows:** `{cs_audit.get('sp500_eligible_issuer_sessions', 0)}` eligible S&P 500 issuer-sessions.",
                (
                    f"- **Mid-cap liquid ($2B floor) cohort rows:** `{m2b.get('eligible_count', 0)}` eligible issuer-sessions "
                    f"out of `{m2b.get('total_evaluated', 0)}` evaluated non-S&P-500 issuer-sessions "
                    f"({_fmt_pct(m2b.get('eligible_share'))}), after excluding non-US/non-operating securities and enforcing "
                    "unadjusted close >= $5.00, trailing 20-session median dollar volume >= $15M, and causal market cap >= $2B."
                ),
                (
                    f"- **Mid-cap liquid ($5B sensitivity) cohort rows:** `{m5b.get('eligible_count', 0)}` eligible issuer-sessions "
                    f"out of `{m5b.get('total_evaluated', 0)}` evaluated non-S&P-500 issuer-sessions "
                    f"({_fmt_pct(m5b.get('eligible_share'))})."
                ),
                (
                    f"- **Binary clinical-biotech tagging:** `{cs_audit.get('binary_biotech_flagged_issuer_sessions', 0)}` "
                    f"issuer-sessions out of `{cs_audit.get('total_pooled_issuer_sessions', 0)}` pooled issuer-sessions "
                    "were tagged as pharma/biotech (SEC SIC 2834/2836 or pre-cutoff clinical/FDA catalyst) "
                    "and capped at 0% in Core+Sleeve portfolios."
                ),
                (
                    f"- **Unknown sector preservation:** `{cs_audit.get('unknown_sector_issuer_sessions', 0)}` pooled "
                    "issuer-sessions remained explicitly labeled `Unknown` rather than being silently assigned to `Industrials`."
                ),
            ]
        )
        reasons = m2b.get("exclusion_reason_counts", {})
        if reasons:
            reason_parts = [f"`{k}`: {v}" for k, v in reasons.items()]
            lines.append(
                "- **Mid-cap ($2B) exclusion counts by reason (unit = non-S&P-500 issuer-sessions):** "
                + ", ".join(reason_parts)
                + "."
            )

    earn_audit = report.get("earnings_audit", {})
    if earn_audit:
        sp_elig = earn_audit.get("sp500_historical_episodes_eligible_pre_2024_05_28", 0)
        sp_tot = earn_audit.get("sp500_historical_episodes_total_rows", 0)
        mc_elig = earn_audit.get("midcap_8k_202_eligible_2b", 0)
        mc_ov = earn_audit.get("midcap_8k_202_strict_overnight", 0)
        mc_cand = earn_audit.get("midcap_8k_202_candidates_in_window", 0)
        dev_tot = earn_audit.get("development_pooled_earnings_episodes", 0)
        ext_tot = earn_audit.get("post_may_2024_extension_episodes", 0)
        lines.extend(
            [
                (
                    f"- **Overnight earnings cohort (development window):** `{sp_elig}` eligible matured "
                    f"S&P 500 episodes out of `{sp_tot}` retained rows, plus `{mc_elig}` eligible mid-cap "
                    f"($2B) strict-overnight 8-K Item 2.02 episodes (from `{mc_ov}` strict-overnight "
                    f"releases out of `{mc_cand}` in-window Item 2.02 releases), totaling `{dev_tot}` "
                    "pooled development earnings episodes."
                ),
                (
                    f"- **Post-May-2024 earnings extension (tracked separately):** `{ext_tot}` "
                    "S&P 500 earnings episodes dated after 2024-05-28."
                ),
            ]
        )

    lines.extend(["", "## Pre-Registered Acceptance Gates by Cohort", ""])
    gates_map = report.get("acceptance_gates", {})
    for cohort_name in THREE_COHORT_NAMES:
        g = gates_map.get(cohort_name)
        if not isinstance(g, Mapping):
            continue
        status_txt = (
            "PASSED (still research_only / actionable=false pending prospective shadow tracking)"
            if g.get("passed")
            else "DID NOT PASS"
        )
        tb_g = g.get("time_block_cv", {}).get("gates", {})
        iss_g = g.get("unseen_issuer_cv", {}).get("gates", {})
        wf_block = g.get("expanding_walk_forward_cv")
        wf_g = wf_block.get("gates", {}) if isinstance(wf_block, Mapping) else {}
        fp_g = g.get("funded_portfolio", {})
        stress_g = g.get("stress_25bps_funded_portfolio")
        wf_clause = (
            f"Expanding Walk-Forward CV rank-lift Newey-West t = {_fmt_num(wf_g.get('rank_lift_nw_t', {}).get('observed'))} "
            f"(positive years = {_fmt_pct(wf_g.get('positive_year_share', {}).get('observed'))}); "
            if wf_g
            else ""
        )
        stress_clause = (
            f"; conservative 25 bps/side stress net excess vs SPY = {_fmt_pct(stress_g.get('base_excess_vs_spy'))} "
            f"(ex-top-1-winner excess = {_fmt_pct(stress_g.get('ex_top_1_excess_vs_spy'))})"
            if isinstance(stress_g, Mapping)
            else ""
        )
        lines.append(
            f"- **{cohort_name}:** {status_txt}. "
            f"Purged Time-Block CV rank-lift Newey-West t = {_fmt_num(tb_g.get('rank_lift_nw_t', {}).get('observed'))} "
            f"(positive years = {_fmt_pct(tb_g.get('positive_year_share', {}).get('observed'))}); "
            f"Unseen-Issuer CV rank-lift Newey-West t = {_fmt_num(iss_g.get('rank_lift_nw_t', {}).get('observed'))} "
            f"(positive years = {_fmt_pct(iss_g.get('positive_year_share', {}).get('observed'))}); "
            f"{wf_clause}"
            f"Funded portfolio net excess vs SPY = {_fmt_pct(fp_g.get('base_excess_vs_spy'))}, "
            f"ex-top-1-winner excess vs SPY = {_fmt_pct(fp_g.get('ex_top_1_excess_vs_spy'))}{stress_clause}."
        )

    lines.extend(["", "## Funded Portfolio Behavior and Outcomes", ""])
    portfolios = report.get("portfolios", {})
    for p_key, p_obj in portfolios.items():
        if not isinstance(p_obj, Mapping):
            continue
        cfg = p_obj.get("config", {})
        desc = str(p_obj.get("description") or p_key)
        complete = bool(p_obj.get("portfolio_complete"))
        unresolved_n = int(p_obj.get("unresolved_exits_count", 0))
        res_block = p_obj.get("results") if complete else p_obj.get("diagnostic_excluding_unresolved_exits")

        idle_phrase = (
            "kept unused money in cash earning 0%"
            if cfg.get("idle_mode") == "cash"
            else "invested unused money in SPY"
        )
        core_w = float(cfg.get("core_spy_weight", 0.0) or 0.0)
        core_phrase = f"held a {100.0 * core_w:.0f}% core SPY allocation and " if core_w > 0.0 else ""
        max_w_pct = 100.0 * float(cfg.get("max_single_name_weight", 0.0))
        bio_w_pct = 100.0 * float(cfg.get("max_binary_biotech_weight", 0.0))
        lines.append(f"### {p_key}")
        lines.append(
            f"- **What the strategy did:** {desc} Specifically, it {core_phrase}bought up to "
            f"{cfg.get('max_names')} highest-ranked eligible stocks (capped at {max_w_pct:.1f}% per stock "
            f"and {bio_w_pct:.1f}% in binary biotech) and {idle_phrase}."
        )
        if not complete:
            lines.append(
                f"- **Unresolved delisted exits notice:** This simulation encountered `{unresolved_n}` active "
                "holding exit(s) with no exchange price and no verified documentary cash settlement. No exit "
                "prices were invented. The numbers below come from the diagnostic re-run excluding those "
                f"`{unresolved_n}` unresolved issuer(s) and cannot pass the funded acceptance gate."
            )
        if isinstance(res_block, Mapping) and isinstance(res_block.get("base"), Mapping):
            base = res_block["base"]
            ex1 = res_block.get("ex_top_1", {})
            ex3 = res_block.get("ex_top_3", {})
            s2x = res_block.get("cost_stress_2x") or {}
            first_s = base.get("first_session")
            last_s = base.get("last_session")
            sess_n = base.get("sessions_count")
            lines.append(
                f"- **Base funded outcome ({first_s} to {last_s}, {sess_n} trading sessions):** "
                f"Total return {_fmt_pct(base.get('total_return'))} vs SPY {_fmt_pct(base.get('spy_buy_hold_gross_return'))} "
                f"(excess {_fmt_pct(base.get('excess_return_vs_spy'))}); "
                f"annualized return {_fmt_pct(base.get('annualized_return'))}; "
                f"daily-close maximum drawdown {_fmt_pct(base.get('daily_close_max_drawdown'))} "
                f"(SPY daily-close maximum drawdown {_fmt_pct(base.get('spy_buy_hold_max_drawdown'))}); "
                f"average weights = {_fmt_pct(base.get('average_stock_weight'))} stocks / "
                f"{_fmt_pct(base.get('average_spy_weight'))} SPY / {_fmt_pct(base.get('average_cash_weight'))} cash; "
                f"positive excess calendar years = {_fmt_pct(base.get('positive_excess_year_share'))}."
            )
            lines.append(
                f"- **Concentration and cost stress:** Excluding top-1 winner excess vs SPY = {_fmt_pct(ex1.get('excess_return_vs_spy'))}; "
                f"excluding top-3 winners excess vs SPY = {_fmt_pct(ex3.get('excess_return_vs_spy'))}; "
                f"at 2x transaction costs excess vs SPY = {_fmt_pct(s2x.get('excess_return_vs_spy'))}."
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


__all__ = ["render_plain_english_summary"]
