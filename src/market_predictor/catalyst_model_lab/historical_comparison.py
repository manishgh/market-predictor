"""Development-only Arm A vs Arm C walk-forward comparison and block-bootstrap diagnostics (W4, OPEN).

Evaluates Arm A (event/market baseline) against Arm C (Arm A + signed_gap * (VIX / VIX3M)) on identical
causally decision-eligible S&P 500 overnight Form 8-K Item 2.02 episodes and identical date-grouped
walk-forward folds (>= 10-session embargo, zero label overlap), simulates funded daily NAV against
dividend-consistent buy-and-hold SPY and exposure-matched SPY, attributes top-5 portfolio swaps,
and estimates paired uncertainty using 20-session and 40-session moving-block percentile bootstraps.

IMPORTANT:
1. Portfolio selection at 09:35 NY uses strictly causal `decision_eligible` episodes; post-entry
   10-session outcomes and holding-window corporate actions NEVER filter `test_rows` or top-5 picks.
2. Daily-bar results are development diagnostics only (not executable after-cost returns), and W4
   remains OPEN: near-zero `C - A` estimates with negative lower bounds are NOT used to lock the
   prospective `B - A` sample size.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from statistics import NormalDist
from typing import Any, Final

import numpy as np
import pandas as pd

from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.historical_cohort import (
    HistoricalEpisodeRow,
    NormalizedCorporateAction,
    build_reconciled_historical_cohort,
)

HISTORICAL_COMPARISON_SCHEMA_VERSION: Final = "catalyst_model_lab.historical_vix_comparison.v2"

EXPOSED_TEST_START: Final = date(2025, 7, 1)
EXPOSED_TEST_END: Final = date(2026, 6, 30)

ARM_A_FEATURES: Final[tuple[str, ...]] = (
    "signed_gap",
    "abs_signed_gap",
    "sector_relative_gap",
    "spy_relative_gap",
    "log_trailing_dollar_volume_20d",
    "realized_vol_20d",
    "prior_return_20d_vs_spy",
)

ARM_C_FEATURES: Final[tuple[str, ...]] = (
    *ARM_A_FEATURES,
    "signed_gap_x_vix_term_ratio",
)

LEARNER_FAMILIES: Final[tuple[str, ...]] = (
    "regularized_linear_return",
    "shallow_boosted_return",
)

DEFAULT_MIN_TRAIN_SESSIONS: Final = 503
DEFAULT_EMBARGO_SESSIONS: Final = 10
DEFAULT_N_SPLITS: Final = 4
DEFAULT_BOOTSTRAP_SAMPLES: Final = 20_000
DEFAULT_PRIMARY_BLOCK_SESSIONS: Final = 20
DEFAULT_SENSITIVITY_BLOCK_SESSIONS: Final = 40
DEFAULT_RANDOM_SEED: Final = 42


@dataclass(frozen=True, slots=True)
class WalkForwardSessionFold:
    """One expanding date-grouped walk-forward fold with explicit session embargo."""

    fold: int
    train_sessions: tuple[str, ...]
    embargo_sessions: tuple[str, ...]
    test_sessions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold": self.fold,
            "train_session_count": len(self.train_sessions),
            "embargo_session_count": len(self.embargo_sessions),
            "test_session_count": len(self.test_sessions),
            "train_start": self.train_sessions[0],
            "train_end": self.train_sessions[-1],
            "embargo_start": self.embargo_sessions[0] if self.embargo_sessions else None,
            "embargo_end": self.embargo_sessions[-1] if self.embargo_sessions else None,
            "test_start": self.test_sessions[0],
            "test_end": self.test_sessions[-1],
        }


def assert_unexposed_sessions(session_strs: list[str] | tuple[str, ...]) -> None:
    """Enforce parent protocol guard forbidding exposed 2025-07-01 .. 2026-06-30 test sessions."""
    if not session_strs:
        raise ValueError("Evaluation requires non-empty session dates")
    parsed = [date.fromisoformat(s) for s in session_strs]
    if sorted(set(parsed)) != parsed:
        raise ValueError("Session dates must be strictly increasing and unique")
    for d in parsed:
        if EXPOSED_TEST_START <= d <= EXPOSED_TEST_END:
            raise ValueError(
                f"Session {d.isoformat()} falls inside exposed historical test window "
                f"{EXPOSED_TEST_START.isoformat()}..{EXPOSED_TEST_END.isoformat()}"
            )


def build_date_grouped_walk_forward_folds(
    decision_sessions: list[date],
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    min_train_sessions: int = DEFAULT_MIN_TRAIN_SESSIONS,
    embargo_sessions: int = DEFAULT_EMBARGO_SESSIONS,
) -> tuple[WalkForwardSessionFold, ...]:
    """Construct expanding whole-session walk-forward folds matching parent SessionPurgedWalkForwardSplit."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if embargo_sessions < 10:
        raise ValueError("embargo_sessions must be >= 10 for 10-session overlapping outcomes")
    ordered = [d.isoformat() for d in sorted(set(decision_sessions))]
    assert_unexposed_sessions(ordered)

    from market_predictor.core.errors import DataReadinessError
    from market_predictor.swing.training.return_validation import return_folds

    ordered_dates = tuple(date.fromisoformat(s) for s in ordered)
    try:
        mp_folds = return_folds(
            ordered_dates,
            count=n_splits,
            minimum_train=min_train_sessions,
            embargo=embargo_sessions,
        )
    except DataReadinessError as exc:
        raise ValueError(str(exc)) from exc
    return tuple(
        WalkForwardSessionFold(
            fold=f.number,
            train_sessions=tuple(d.isoformat() for d in f.train),
            embargo_sessions=tuple(d.isoformat() for d in f.embargo),
            test_sessions=tuple(d.isoformat() for d in f.score),
        )
        for f in mp_folds
    )


def _date_balanced_weights(session_dates: list[str]) -> np.ndarray:
    """Delegate directly to Market Predictor's date_balanced_weights."""
    from market_predictor.swing.training.return_validation import date_balanced_weights

    return date_balanced_weights(pd.Series(session_dates))


def _rows_to_feature_frame(
    rows: list[HistoricalEpisodeRow],
    feature_names: tuple[str, ...],
) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    for fname in feature_names:
        data[fname] = np.array(
            [float(getattr(r, fname)) if getattr(r, fname) is not None else np.nan for r in rows],
            dtype=np.float64,
        )
    return pd.DataFrame(data, columns=list(feature_names))


def _fit_and_predict_fold(
    family: str,
    train_rows: list[HistoricalEpisodeRow],
    test_rows: list[HistoricalEpisodeRow],
    feature_names: tuple[str, ...],
    *,
    target_attr: str = "future_excess_return_10d_vs_spy_20bps",
) -> np.ndarray:
    """Fit frozen parent learner specification via Market Predictor's return_estimators."""
    if not test_rows:
        return np.empty(0, dtype=np.float64)
    from market_predictor.swing.training.return_estimators import fit_return_regressor, predict_return

    y_train = np.array([float(getattr(r, target_attr)) for r in train_rows], dtype=np.float64)
    w_train = _date_balanced_weights([r.entry_session_date for r in train_rows])
    x_train_df = _rows_to_feature_frame(train_rows, feature_names)
    x_test_df = _rows_to_feature_frame(test_rows, feature_names)

    fitted = fit_return_regressor(family, x_train_df, y_train, w_train, historical_learner_parameters(family))
    return predict_return(fitted, x_test_df)


def historical_learner_parameters(family: str) -> dict[str, Any]:
    """Return a fresh copy of the frozen historical development learner settings."""
    if family == "regularized_linear_return":
        return {
            "alpha": 1.0,
            "fit_intercept": True,
            "solver": "lsqr",
            "tol": 1e-6,
            "max_iter": 10000,
        }
    if family == "shallow_boosted_return":
        return {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "max_depth": 3,
            "n_estimators": 200,
            "learning_rate": 0.05,
            "reg_lambda": 10.0,
            "reg_alpha": 0.0,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "n_jobs": 1,
            "random_state": 42,
        }
    raise ValueError(f"Unsupported learner family: {family}")


def moving_block_bootstrap(
    daily_diff: np.ndarray,
    *,
    block_length: int,
    n_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
    bonferroni_trials: tuple[int, ...] = (4, 8),
) -> dict[str, Any]:
    """Exact O(1)-per-block moving-block percentile bootstrap on chronological daily return differences."""
    arr = np.asarray(daily_diff, dtype=np.float64)
    n_obs = int(arr.size)
    if n_obs < block_length or block_length < 1:
        raise ValueError(f"Invalid series length {n_obs} for block_length {block_length}")

    n_valid_starts = n_obs - block_length + 1
    n_full_blocks = n_obs // block_length
    rem = n_obs - n_full_blocks * block_length

    csum = np.empty(n_obs + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(arr, out=csum[1:])

    rng = np.random.default_rng(seed)
    total_draws = n_full_blocks + (1 if rem > 0 else 0)
    starts = rng.integers(0, n_valid_starts, size=(n_samples, total_draws))

    if rem > 0:
        full_starts = starts[:, :n_full_blocks]
        rem_starts = starts[:, -1]
        sums = (csum[full_starts + block_length] - csum[full_starts]).sum(axis=1) + (csum[rem_starts + rem] - csum[rem_starts])
    else:
        sums = (csum[starts + block_length] - csum[starts]).sum(axis=1)

    boot_means = sums / float(n_obs)
    point_mean = float(np.mean(arr))
    boot_se = float(np.std(boot_means, ddof=1))
    implied_daily_block_sd = boot_se * math.sqrt(float(n_obs))

    p05 = float(np.percentile(boot_means, 5.0))
    p025 = float(np.percentile(boot_means, 2.5))
    p975 = float(np.percentile(boot_means, 97.5))

    bonferroni_bounds: dict[str, float] = {}
    for m_trials in bonferroni_trials:
        pct = 100.0 * (0.05 / float(m_trials))
        bonferroni_bounds[f"one_sided_95_lower_m{m_trials}_bps_per_day"] = float(np.percentile(boot_means, pct) * 10_000.0)

    return {
        "n_sessions": n_obs,
        "block_length_sessions": block_length,
        "bootstrap_samples": n_samples,
        "random_seed": seed,
        "mean_daily_diff": point_mean,
        "mean_daily_bps": point_mean * 10_000.0,
        "annualized_diff_pct": point_mean * 252.0 * 100.0,
        "bootstrap_se_daily_bps": boot_se * 10_000.0,
        "implied_single_session_block_sd_bps": implied_daily_block_sd * 10_000.0,
        "one_sided_95_lower_bps_per_day": p05 * 10_000.0,
        "two_sided_95_ci_bps_per_day": [p025 * 10_000.0, p975 * 10_000.0],
        "bonferroni_familywise_bounds": bonferroni_bounds,
    }


def _compute_descriptive_block_scale(
    implied_block_sd_bps_20: float,
    implied_block_sd_bps_40: float,
    *,
    eligible_for_prospective_sample_size_lock: bool = False,
) -> dict[str, Any]:
    """Descriptive block-variance scale from historical daily series (NOT locked for prospective B - A sizing)."""
    nd = NormalDist()
    z_power = nd.inv_cdf(0.80)
    z_unadj = nd.inv_cdf(0.95)
    z_fw4 = nd.inv_cdf(1.0 - 0.05 / 4.0)
    z_fw8 = nd.inv_cdf(1.0 - 0.05 / 8.0)

    worst_sd_bps = max(implied_block_sd_bps_20, implied_block_sd_bps_40)
    horizons: dict[str, Any] = {}
    for n_sess in (252, 504, 756):
        se_20 = implied_block_sd_bps_20 / math.sqrt(float(n_sess))
        se_40 = implied_block_sd_bps_40 / math.sqrt(float(n_sess))
        se_conj = worst_sd_bps / math.sqrt(float(n_sess))
        horizons[f"{n_sess}_sessions"] = {
            "expected_se_20d_block_bps_per_day": se_20,
            "expected_se_40d_block_bps_per_day": se_40,
            "descriptive_mde_80pct_power_one_sided_95_bps_per_day": (z_unadj + z_power) * se_conj,
            "descriptive_mde_80pct_power_bonferroni_m4_bps_per_day": (z_fw4 + z_power) * se_conj,
            "descriptive_mde_80pct_power_bonferroni_m8_bps_per_day": (z_fw8 + z_power) * se_conj,
        }
    return {
        "eligible_for_prospective_sample_size_lock": eligible_for_prospective_sample_size_lock,
        "implied_block_sd_20d_bps": implied_block_sd_bps_20,
        "implied_block_sd_40d_bps": implied_block_sd_bps_40,
        "conservative_conjunctive_sd_bps": worst_sd_bps,
        "descriptive_horizons": horizons,
    }


@dataclass
class _OpenLot:
    episode: HistoricalEpisodeRow
    outlay: float
    shares: float
    spy_shares: float
    cum_split: float = 1.0
    cum_div_per_share: float = 0.0
    spy_cum_split: float = 1.0
    spy_cum_div_per_share: float = 0.0
    last_mark_price: float = 0.0
    last_total_lot_value: float = 0.0
    daughter_holdings: list[list[Any]] = field(default_factory=list)  # [[symbol, units_per_initial_share, last_px]]
    valuation_gaps: list[dict[str, str]] = field(default_factory=list)

    def record_gap(self, session_date: str, reason: str) -> None:
        self.valuation_gaps.append({"session_date": session_date, "reason": reason})


def simulate_funded_daily_nav(
    *,
    eval_sessions: list[str],
    last_entry_session: str,
    scored_by_session: dict[str, list[tuple[HistoricalEpisodeRow, float]]],
    stock_bars_by_sid_tkr: dict[tuple[str, str], dict[str, tuple[float, float, float]]],
    stock_bars_by_sid_any: dict[str, dict[str, tuple[str, float, float, float]]],
    spy_bars: dict[str, tuple[float, float]],
    ca_by_symbol: dict[str, list[NormalizedCorporateAction]],
    cost_bps: float,
    daughter_bars_by_sym: dict[str, dict[str, tuple[float, float]]] | None = None,
    max_picks: int = 5,
    min_score: float = 0.0,
) -> dict[str, Any]:
    """Simulate funded daily NAV matching swing_research.toml & PLAN.md Section 2-3.

    Key causal and accounting guarantees:
    1. Top-5 selection inspects ONLY `sc > min_score` and `entry_open_raw > 0` at 09:35 NY (never future outcomes).
    2. Both buy-and-hold SPY and exposure-matched SPY start at open and accrue SPY splits + cash dividends
       consistently (`retain_cash_no_automatic_reinvestment`, frictionless benchmark comparator).
    3. Stock lots accrue splits, ordinary + special non-due-bill cash dividends, 1:1 reorganizations, and
       evidenced spin-off daughter shares; any unvalued post-entry event is flagged in `valuation_gaps`
       without retroactively altering selection.
    """
    cost_rate = cost_bps / 10_000.0
    d_bars = daughter_bars_by_sym or {}
    cash = 1.0
    pending_proceeds = 0.0
    prior_nav = 1.0
    open_lots: list[_OpenLot] = []

    spy_cash = 1.0
    spy_pending = 0.0
    spy_prior_nav = 1.0

    # Buy-and-hold SPY lot entered at first valuation session open (matching parent accounting.py:246-253)
    spy_bh_open_0 = spy_bars[eval_sessions[0]][0]
    spy_bh_cum_split = 1.0
    spy_bh_cum_div_per_share = 0.0
    spy_bh_prev_equity = 1.0

    # Index corporate actions by (symbol, effective_or_ex_date) for O(1) daily marking
    ca_by_sym_day: dict[tuple[str, str], list[NormalizedCorporateAction]] = defaultdict(list)
    for sym, acts in ca_by_symbol.items():
        for a in acts:
            ca_by_sym_day[(sym, a.ex_date or a.effective_date)].append(a)

    daily_returns: list[float] = []
    spy_bh_returns: list[float] = []
    spy_exp_matched_returns: list[float] = []
    nav_curve: list[float] = []
    selected_by_session: dict[str, list[tuple[HistoricalEpisodeRow, float, float]]] = {}
    realized_lots_by_episode: dict[str, dict[str, Any]] = {}
    trade_pnls: list[tuple[str, float]] = []
    issuer_pnls: dict[str, float] = defaultdict(float)
    portfolio_gaps: list[dict[str, str]] = []
    unresolved_episode_ids: set[str] = set()
    abstention_sessions = 0
    active_candidate_sessions = 0

    for day_idx, s_str in enumerate(eval_sessions):
        # 1. Yesterday's matured proceeds become spendable today
        cash += pending_proceeds
        pending_proceeds = 0.0
        spy_cash += spy_pending
        spy_pending = 0.0

        # Buy-and-hold SPY return for session s_str (accruing SPY splits + all non-due-bill cash dividends for day_idx > 0)
        spy_open_today, spy_close_today = spy_bars[s_str]
        if day_idx > 0:
            for a_spy in ca_by_sym_day.get(("SPY", s_str), []):
                if a_spy.action_code in (1, 2) and a_spy.split_ratio is not None and a_spy.split_ratio > 0.0:
                    spy_bh_cum_split *= a_spy.split_ratio
                elif a_spy.action_code == 4 and not a_spy.has_due_bill and a_spy.cash_amount is not None:
                    spy_bh_cum_div_per_share += a_spy.cash_amount * spy_bh_cum_split

        spy_bh_equity = (spy_bh_cum_split * spy_close_today + spy_bh_cum_div_per_share) / spy_bh_open_0
        spy_r = spy_bh_equity / spy_bh_prev_equity - 1.0
        spy_bh_returns.append(float(spy_r))
        spy_bh_prev_equity = spy_bh_equity

        # 2. Entries before today's exits (100% causal at 09:35 NY: ZERO future outcome checks!)
        cands_today = scored_by_session.get(s_str, [])
        if s_str <= last_entry_session and cands_today:
            active_candidate_sessions += 1
            qualified = [(ep, sc) for ep, sc in cands_today if sc > min_score and ep.entry_open_raw is not None and ep.entry_open_raw > 0.0]
            qualified.sort(key=lambda item: (-item[1], item[0].issuer_id, item[0].episode_id))
            top_picks = qualified[:max_picks]

            if not top_picks:
                abstention_sessions += 1
            else:
                slot_target = (0.10 * prior_nav) / float(max_picks)  # 2% prior-close NAV per slot
                issuer_cap = 0.10 * prior_nav

                # Current exposure by issuer before new entries
                curr_issuer_exp: dict[str, float] = defaultdict(float)
                for lot in open_lots:
                    curr_issuer_exp[lot.episode.issuer_id] += lot.last_total_lot_value

                desired_outlays: list[tuple[HistoricalEpisodeRow, float, float]] = []
                for ep, sc in top_picks:
                    rem_cap = max(0.0, issuer_cap - curr_issuer_exp[ep.issuer_id])
                    w = min(slot_target, rem_cap)
                    if w > 1e-12:
                        curr_issuer_exp[ep.issuer_id] += w
                        desired_outlays.append((ep, sc, w))

                tot_desired = sum(w for _, _, w in desired_outlays)
                scale = min(1.0, cash / tot_desired) if tot_desired > 1e-12 else 0.0
                sess_picks: list[tuple[HistoricalEpisodeRow, float, float]] = []
                for ep, sc, w in desired_outlays:
                    actual_w = w * scale
                    if actual_w <= 1e-12:
                        continue
                    cash -= actual_w
                    spy_cash -= actual_w
                    entry_px = float(ep.entry_open_raw)  # type: ignore[arg-type]
                    shares = actual_w / (entry_px * (1.0 + cost_rate))
                    # Frictionless SPY benchmark comparator (matching spy_10d_return and parent accounting.py:250)
                    spy_sh = actual_w / spy_open_today
                    open_lots.append(
                        _OpenLot(
                            episode=ep,
                            outlay=actual_w,
                            shares=shares,
                            spy_shares=spy_sh,
                            last_mark_price=entry_px,
                            last_total_lot_value=shares * entry_px,
                        )
                    )
                    sess_picks.append((ep, sc, actual_w))
                selected_by_session[s_str] = sess_picks

        # 3. End-of-day mark-to-market & scheduled 10-session exits
        surviving_lots: list[_OpenLot] = []
        open_mark_sum = 0.0
        spy_open_mark_sum = 0.0

        for lot in open_lots:
            ep = lot.episode
            if s_str > ep.entry_session_date:
                # Apply stock corporate actions strictly after entry_session_date
                for a in ca_by_sym_day.get((ep.ticker, s_str), []):
                    if a.action_code in (1, 2) and a.split_ratio is not None and a.split_ratio > 0.0:
                        lot.cum_split *= a.split_ratio
                    elif a.action_code == 4 and not a.has_due_bill and a.cash_amount is not None:
                        lot.cum_div_per_share += a.cash_amount * lot.cum_split
                    elif a.action_code == 11 or a.is_identity_reorg:
                        continue
                    elif (
                        a.action_code == 6
                        and a.spinoff_new_symbol
                        and a.spinoff_new_per_source is not None
                        and a.spinoff_new_per_source > 0.0
                    ):
                        d_bar_ex = d_bars.get(a.spinoff_new_symbol, {}).get(s_str)
                        if d_bar_ex is not None and d_bar_ex[1] > 0.0:
                            lot.daughter_holdings.append([a.spinoff_new_symbol, a.spinoff_new_per_source * lot.cum_split, d_bar_ex[1]])
                        else:
                            lot.record_gap(s_str, f"unvalued_spinoff:{a.provider_action_id}")
                            unresolved_episode_ids.add(ep.episode_id)
                    else:
                        lot.record_gap(s_str, f"unvalued_corporate_action:{a.action_name}:{a.provider_action_id}")
                        unresolved_episode_ids.add(ep.episode_id)

                # Apply SPY corporate actions identically on exposure-matched SPY lot
                for a_spy in ca_by_sym_day.get(("SPY", s_str), []):
                    if a_spy.action_code in (1, 2) and a_spy.split_ratio is not None and a_spy.split_ratio > 0.0:
                        lot.spy_cum_split *= a_spy.split_ratio
                    elif a_spy.action_code == 4 and not a_spy.has_due_bill and a_spy.cash_amount is not None:
                        lot.spy_cum_div_per_share += a_spy.cash_amount * lot.spy_cum_split

            t_bars = stock_bars_by_sid_tkr.get((ep.issuer_id, ep.ticker), {})
            if s_str in t_bars and t_bars[s_str][1] > 0.0:
                close_px = t_bars[s_str][1]
            elif s_str in stock_bars_by_sid_any.get(ep.issuer_id, {}) and stock_bars_by_sid_any[ep.issuer_id][s_str][2] > 0.0:
                close_px = stock_bars_by_sid_any[ep.issuer_id][s_str][2]
            else:
                close_px = lot.last_mark_price
                lot.record_gap(s_str, "missing_stock_daily_close")
                unresolved_episode_ids.add(ep.episode_id)
            lot.last_mark_price = close_px

            daughter_per_share = 0.0
            for d_entry in lot.daughter_holdings:
                dsym_k = str(d_entry[0])
                dunits_k = float(d_entry[1])
                d_bar_k = d_bars.get(dsym_k, {}).get(s_str)
                if d_bar_k is not None and d_bar_k[1] > 0.0:
                    d_entry[2] = d_bar_k[1]
                else:
                    lot.record_gap(s_str, f"missing_spinoff_daughter_close:{dsym_k}")
                    unresolved_episode_ids.add(ep.episode_id)
                daughter_per_share += dunits_k * float(d_entry[2])

            lot_val = lot.shares * (lot.cum_split * close_px + lot.cum_div_per_share + daughter_per_share)
            lot.last_total_lot_value = lot_val
            spy_lot_val = lot.spy_shares * (lot.spy_cum_split * spy_close_today + lot.spy_cum_div_per_share)

            if s_str == ep.exit_session_date:
                if not ep.outcome_matured_and_valued:
                    lot.record_gap(s_str, f"unvalued_episode_outcome:{ep.primary_exclusion_reason or 'unvalued'}")
                    unresolved_episode_ids.add(ep.episode_id)
                for g in lot.valuation_gaps:
                    portfolio_gaps.append({"episode_id": ep.episode_id, "ticker": ep.ticker, **g})
                pending_proceeds += lot_val
                spy_pending += spy_lot_val
                net_pnl = lot_val - lot.outlay
                trade_pnls.append((ep.episode_id, net_pnl))
                issuer_pnls[ep.issuer_id] += net_pnl
                realized_lots_by_episode[ep.episode_id] = {
                    "outlay": lot.outlay,
                    "exit_value": lot_val,
                    "net_pnl": net_pnl,
                    "spy_exit_value": spy_lot_val,
                    "excess_pnl_vs_spy": lot_val - spy_lot_val,
                    "has_valuation_gap": bool(lot.valuation_gaps),
                }
            else:
                if s_str == eval_sessions[-1] and ep.exit_session_date is None:
                    lot.record_gap(s_str, "unmatured_lot_at_terminal_session")
                    unresolved_episode_ids.add(ep.episode_id)
                    for g in lot.valuation_gaps:
                        portfolio_gaps.append({"episode_id": ep.episode_id, "ticker": ep.ticker, **g})
                surviving_lots.append(lot)
                open_mark_sum += lot_val
                spy_open_mark_sum += spy_lot_val

        open_lots = surviving_lots
        nav_today = cash + pending_proceeds + open_mark_sum
        spy_exp_nav_today = spy_cash + spy_pending + spy_open_mark_sum

        daily_returns.append(float(nav_today / prior_nav - 1.0))
        spy_exp_matched_returns.append(float(spy_exp_nav_today / spy_prior_nav - 1.0))
        nav_curve.append(float(nav_today))
        prior_nav = nav_today
        spy_prior_nav = spy_exp_nav_today

    nav_arr = np.array([1.0, *nav_curve], dtype=np.float64)
    peaks = np.maximum.accumulate(nav_arr)
    max_dd = float(np.max(1.0 - nav_arr / peaks))

    spy_bh_nav = float(np.prod(1.0 + np.asarray(spy_bh_returns, dtype=np.float64)))
    years = len(eval_sessions) / 252.0
    cagr = float(prior_nav ** (1.0 / years) - 1.0) if years > 0 and prior_nav > 0 else 0.0
    spy_cagr = float(spy_bh_nav ** (1.0 / years) - 1.0) if years > 0 and spy_bh_nav > 0 else 0.0
    spy_exp_cagr = float(spy_prior_nav ** (1.0 / years) - 1.0) if years > 0 and spy_prior_nav > 0 else 0.0

    # Largest single winning trade & largest single winning issuer removal checks (PLAN.md Section 3)
    largest_win_pnl = max((pnl for _, pnl in trade_pnls), default=0.0)
    nav_ex_largest_winner = float(prior_nav - max(0.0, largest_win_pnl))
    largest_issuer_pnl = max(issuer_pnls.values(), default=0.0)
    nav_ex_largest_issuer = float(prior_nav - max(0.0, largest_issuer_pnl))

    total_selected_lots = sum(len(v) for v in selected_by_session.values())

    return {
        "daily_returns": np.asarray(daily_returns, dtype=np.float64),
        "spy_bh_returns": np.asarray(spy_bh_returns, dtype=np.float64),
        "spy_exposure_matched_returns": np.asarray(spy_exp_matched_returns, dtype=np.float64),
        "selected_by_session": selected_by_session,
        "realized_lots_by_episode": realized_lots_by_episode,
        "valuation_gaps": portfolio_gaps,
        "summary": {
            "eval_sessions": len(eval_sessions),
            "active_candidate_sessions": active_candidate_sessions,
            "abstention_sessions_among_active": abstention_sessions,
            "sessions_with_trades": len(selected_by_session),
            "total_trades_selected": total_selected_lots,
            "total_trades_entered": len(trade_pnls),
            "portfolio_valuation_complete": len(unresolved_episode_ids) == 0,
            "unresolved_selected_lot_count": len(unresolved_episode_ids),
            "terminal_nav": float(prior_nav),
            "terminal_nav_excluding_largest_winner": nav_ex_largest_winner,
            "terminal_nav_excluding_largest_winning_issuer": nav_ex_largest_issuer,
            "spy_buy_and_hold_terminal_nav": spy_bh_nav,
            "spy_exposure_matched_terminal_nav": float(spy_prior_nav),
            "annualized_net_return_pct": cagr * 100.0,
            "spy_buy_and_hold_annualized_pct": spy_cagr * 100.0,
            "spy_exposure_matched_annualized_pct": spy_exp_cagr * 100.0,
            "max_drawdown_pct": max_dd * 100.0,
        },
    }


def _compute_swap_attribution(
    selected_a: dict[str, list[tuple[HistoricalEpisodeRow, float, float]]],
    selected_c: dict[str, list[tuple[HistoricalEpisodeRow, float, float]]],
    realized_a: dict[str, dict[str, Any]],
    realized_c: dict[str, dict[str, Any]],
    *,
    cost_bps: float,
) -> dict[str, Any]:
    """Attribute every session where Arm C altered top-5 selection relative to Arm A (PLAN.md Section 2)."""
    all_dates = sorted(set(selected_a.keys()) | set(selected_c.keys()))
    exc_attr = "future_excess_return_10d_vs_spy_20bps" if cost_bps <= 25.0 else "future_excess_return_10d_vs_spy_40bps"
    net_attr = "stock_net_10d_return_20bps" if cost_bps <= 25.0 else "stock_net_10d_return_40bps"

    swap_records: list[dict[str, Any]] = []
    total_entered_c = 0
    total_left_a = 0
    swap_excess_diffs: list[float] = []
    swap_funded_pnl_diffs: list[float] = []

    for d_s in all_dates:
        map_a = {ep.issuer_id: ep for ep, _, _ in selected_a.get(d_s, [])}
        map_c = {ep.issuer_id: ep for ep, _, _ in selected_c.get(d_s, [])}
        if set(map_a.keys()) == set(map_c.keys()):
            continue

        entered_ids = sorted(set(map_c.keys()) - set(map_a.keys()))
        left_ids = sorted(set(map_a.keys()) - set(map_c.keys()))
        total_entered_c += len(entered_ids)
        total_left_a += len(left_ids)

        pnl_a = sum(float(realized_a.get(ep.episode_id, {}).get("net_pnl", 0.0)) for ep in map_a.values())
        pnl_c = sum(float(realized_c.get(ep.episode_id, {}).get("net_pnl", 0.0)) for ep in map_c.values())
        diff_pnl = pnl_c - pnl_a
        swap_funded_pnl_diffs.append(diff_pnl)

        all_valued = all(getattr(ep, exc_attr) is not None for ep in [*map_a.values(), *map_c.values()])
        diff_exc: float | None = None
        if all_valued:
            cohort_exc_a = sum(float(getattr(ep, exc_attr)) for ep in map_a.values()) / 5.0
            cohort_exc_c = sum(float(getattr(ep, exc_attr)) for ep in map_c.values()) / 5.0
            diff_exc = cohort_exc_c - cohort_exc_a
            swap_excess_diffs.append(diff_exc)

        swap_records.append(
            {
                "entry_session_date": d_s,
                "entered_top5_in_arm_c": [
                    {
                        "issuer_id": iid,
                        "ticker": map_c[iid].ticker,
                        "net_10d_return_pct": (
                            round(float(getattr(map_c[iid], net_attr)) * 100.0, 4) if getattr(map_c[iid], net_attr) is not None else None
                        ),
                        "excess_vs_spy_pct": (
                            round(float(getattr(map_c[iid], exc_attr)) * 100.0, 4) if getattr(map_c[iid], exc_attr) is not None else None
                        ),
                        "funded_post_cost_pnl_bps_of_initial_nav": round(
                            float(realized_c.get(map_c[iid].episode_id, {}).get("net_pnl", 0.0)) * 10_000.0, 3
                        ),
                    }
                    for iid in entered_ids
                ],
                "left_top5_from_arm_a": [
                    {
                        "issuer_id": iid,
                        "ticker": map_a[iid].ticker,
                        "net_10d_return_pct": (
                            round(float(getattr(map_a[iid], net_attr)) * 100.0, 4) if getattr(map_a[iid], net_attr) is not None else None
                        ),
                        "excess_vs_spy_pct": (
                            round(float(getattr(map_a[iid], exc_attr)) * 100.0, 4) if getattr(map_a[iid], exc_attr) is not None else None
                        ),
                        "funded_post_cost_pnl_bps_of_initial_nav": round(
                            float(realized_a.get(map_a[iid].episode_id, {}).get("net_pnl", 0.0)) * 10_000.0, 3
                        ),
                    }
                    for iid in left_ids
                ],
                "funded_post_cost_pnl_diff_c_minus_a_bps": round(diff_pnl * 10_000.0, 3),
                "cohort_5slot_excess_diff_c_minus_a_bps": (round(diff_exc * 10_000.0, 2) if diff_exc is not None else None),
            }
        )

    return {
        "sessions_with_selection_change": len(swap_records),
        "total_issuers_entered_arm_c": total_entered_c,
        "total_issuers_left_arm_a": total_left_a,
        "sum_funded_post_cost_pnl_diff_pct_of_initial_nav": float(np.sum(swap_funded_pnl_diffs) * 100.0),
        "mean_cohort_5slot_excess_diff_bps": (float(np.mean(swap_excess_diffs) * 10_000.0) if swap_excess_diffs else 0.0),
        "sum_cohort_5slot_excess_diff_pct": float(np.sum(swap_excess_diffs) * 100.0),
        "sample_swaps": swap_records[:12],
    }


def _episode_prediction_metrics(
    rows: list[HistoricalEpisodeRow],
    preds_a: np.ndarray,
    preds_c: np.ndarray,
) -> dict[str, Any]:
    """Compute equal-session MSE, MAE, and Spearman Rank IC on known outcomes after causal scoring."""
    if not rows:
        return {"scored_episode_count": 0, "known_outcome_episode_count": 0, "unknown_outcome_episode_count": 0}

    known_indices = [
        idx for idx, r in enumerate(rows) if r.outcome_matured_and_valued and r.future_excess_return_10d_vs_spy_20bps is not None
    ]
    all_sessions_count = len({r.entry_session_date for r in rows})
    if not known_indices:
        return {
            "scored_episode_count": len(rows),
            "known_outcome_episode_count": 0,
            "unknown_outcome_episode_count": len(rows),
            "unique_scored_sessions": all_sessions_count,
            "sessions_with_known_outcomes": 0,
            "paired_rank_ic_sessions": 0,
            "arm_a_mse": None,
            "arm_c_mse": None,
            "arm_a_mae": None,
            "arm_c_mae": None,
            "arm_a_mean_spearman_rank_ic": None,
            "arm_c_mean_spearman_rank_ic": None,
            "c_minus_a_mean_spearman_rank_ic": None,
        }

    k_rows = [rows[i] for i in known_indices]
    actual = np.array(
        [float(val) for r in k_rows if (val := r.future_excess_return_10d_vs_spy_20bps) is not None],
        dtype=np.float64,
    )
    pa_k = preds_a[known_indices]
    pc_k = preds_c[known_indices]
    sessions = [r.entry_session_date for r in k_rows]
    weights = _date_balanced_weights(sessions)

    mse_a = float(np.average((pa_k - actual) ** 2, weights=weights))
    mse_c = float(np.average((pc_k - actual) ** 2, weights=weights))
    mae_a = float(np.average(np.abs(pa_k - actual), weights=weights))
    mae_c = float(np.average(np.abs(pc_k - actual), weights=weights))

    df_ic = pd.DataFrame(
        {
            "session": sessions,
            "actual": actual,
            "pred_a": pa_k,
            "pred_c": pc_k,
        }
    )
    ic_a_list: list[float] = []
    ic_c_list: list[float] = []
    ic_diff_list: list[float] = []
    for _, grp in df_ic.groupby("session", sort=True):
        if len(grp) >= 2 and grp["actual"].nunique() > 1:
            ra = float(grp["actual"].rank().corr(grp["pred_a"].rank())) if grp["pred_a"].nunique() > 1 else None
            rc = float(grp["actual"].rank().corr(grp["pred_c"].rank())) if grp["pred_c"].nunique() > 1 else None
            if ra is not None and math.isfinite(ra):
                ic_a_list.append(ra)
            if rc is not None and math.isfinite(rc):
                ic_c_list.append(rc)
            if ra is not None and rc is not None and math.isfinite(ra) and math.isfinite(rc):
                ic_diff_list.append(rc - ra)

    return {
        "scored_episode_count": len(rows),
        "known_outcome_episode_count": len(k_rows),
        "unknown_outcome_episode_count": len(rows) - len(k_rows),
        "unique_scored_sessions": all_sessions_count,
        "sessions_with_known_outcomes": int(df_ic["session"].nunique()),
        "paired_rank_ic_sessions": len(ic_diff_list),
        "arm_a_mse": mse_a,
        "arm_c_mse": mse_c,
        "arm_a_mae": mae_a,
        "arm_c_mae": mae_c,
        "arm_a_mean_spearman_rank_ic": float(np.mean(ic_a_list)) if ic_a_list else None,
        "arm_c_mean_spearman_rank_ic": float(np.mean(ic_c_list)) if ic_c_list else None,
        "c_minus_a_mean_spearman_rank_ic": float(np.mean(ic_diff_list)) if ic_diff_list else None,
    }


def run_historical_vix_comparison(
    *,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    output_dir: Path | None = None,
    cohort_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the development-only Arm A vs Arm C walk-forward comparison and block-bootstrap analysis."""
    bundle = cohort_bundle or build_reconciled_historical_cohort(
        mp_root=mp_root,
        tf_root=tf_root,
        output_dir=output_dir,
    )
    cohort_report = bundle["report"]
    all_episodes: list[HistoricalEpisodeRow] = bundle["episodes"]
    decision_eligible_episodes: list[HistoricalEpisodeRow] = bundle.get(
        "decision_eligible_episodes",
        [ep for ep in all_episodes if ep.decision_eligible],
    )
    bench_bars: dict[str, dict[str, tuple[float, float]]] = bundle["bench_bars"]
    daughter_bars: dict[str, dict[str, tuple[float, float]]] = bundle.get("daughter_bars", {})
    ca_by_symbol: dict[str, list[NormalizedCorporateAction]] = bundle["ca_by_symbol"]
    stock_bars_by_sid_tkr = bundle["stock_bars_by_sid_tkr"]
    stock_bars_by_sid_any = bundle["stock_bars_by_sid_any"]
    fit_sessions: list[date] = bundle["fit_sessions"]
    last_matured_entry_date: date = bundle["last_matured_entry_date"]

    decision_sessions = [d for d in fit_sessions if d <= last_matured_entry_date]
    folds = build_date_grouped_walk_forward_folds(decision_sessions)

    first_eval_session_str = folds[0].test_sessions[0]
    eval_sessions = [d.isoformat() for d in fit_sessions if d.isoformat() >= first_eval_session_str]
    assert_unexposed_sessions(eval_sessions)

    learner_results: dict[str, Any] = {}
    oof_prediction_rows: list[dict[str, Any]] = []

    for family in LEARNER_FAMILIES:
        all_test_rows: list[HistoricalEpisodeRow] = []
        all_preds_a: list[float] = []
        all_preds_c: list[float] = []

        transfer_test_rows: list[HistoricalEpisodeRow] = []
        transfer_preds_a: list[float] = []
        transfer_preds_c: list[float] = []

        scored_a_by_sess: dict[str, list[tuple[HistoricalEpisodeRow, float]]] = defaultdict(list)
        scored_c_by_sess: dict[str, list[tuple[HistoricalEpisodeRow, float]]] = defaultdict(list)
        fold_audits: list[dict[str, Any]] = []

        for fold in folds:
            train_set = set(fold.train_sessions)
            test_set = set(fold.test_sessions)
            test_start_str = fold.test_sessions[0]

            # Causal maturation purge on training labels: 10-session exit must strictly precede test_start_str
            train_rows = [
                ep
                for ep in decision_eligible_episodes
                if ep.entry_session_date in train_set
                and ep.outcome_matured_and_valued
                and ep.exit_session_date is not None
                and ep.exit_session_date < test_start_str
            ]
            # Strictly causal 09:35 NY selection pool: NEVER filter test_rows by post-entry outcomes or holding actions!
            test_rows = [ep for ep in decision_eligible_episodes if ep.entry_session_date in test_set]

            expected_causal_test = [ep for ep in all_episodes if ep.decision_eligible and ep.entry_session_date in test_set]
            if [ep.episode_id for ep in test_rows] != [ep.episode_id for ep in expected_causal_test]:
                raise AssertionError("Post-entry outcome filtering detected in test_rows")

            if {ep.entry_session_date for ep in train_rows} & {ep.entry_session_date for ep in test_rows}:
                raise AssertionError("Fold session leakage detected")

            preds_a = _fit_and_predict_fold(family, train_rows, test_rows, ARM_A_FEATURES)
            preds_c = _fit_and_predict_fold(family, train_rows, test_rows, ARM_C_FEATURES)

            for ep, pa, pc in zip(test_rows, preds_a.tolist(), preds_c.tolist(), strict=True):
                all_test_rows.append(ep)
                all_preds_a.append(pa)
                all_preds_c.append(pc)
                scored_a_by_sess[ep.entry_session_date].append((ep, pa))
                scored_c_by_sess[ep.entry_session_date].append((ep, pc))
                oof_prediction_rows.append(
                    {
                        "learner_family": family,
                        "fold": fold.fold,
                        "episode_id": ep.episode_id,
                        "entry_session_date": ep.entry_session_date,
                        "issuer_id": ep.issuer_id,
                        "ticker": ep.ticker,
                        "pred_arm_a": pa,
                        "pred_arm_c": pc,
                        "outcome_matured_and_valued": ep.outcome_matured_and_valued,
                        "actual_excess_10d_20bps": ep.future_excess_return_10d_vs_spy_20bps,
                        "unseen_issuer_holdout": ep.unseen_issuer_holdout,
                    }
                )

            # Secondary 20% unseen-issuer holdout scope nested inside identical fold boundaries
            tr_seen = [ep for ep in train_rows if not ep.unseen_issuer_holdout]
            te_unseen = [ep for ep in test_rows if ep.unseen_issuer_holdout]
            if tr_seen and te_unseen:
                tr_pa = _fit_and_predict_fold(family, tr_seen, te_unseen, ARM_A_FEATURES)
                tr_pc = _fit_and_predict_fold(family, tr_seen, te_unseen, ARM_C_FEATURES)
                transfer_test_rows.extend(te_unseen)
                transfer_preds_a.extend(tr_pa.tolist())
                transfer_preds_c.extend(tr_pc.tolist())

            fold_audits.append(
                {
                    **fold.to_dict(),
                    "train_episode_count": len(train_rows),
                    "train_missing_any_20d_feature_count": sum(
                        1
                        for ep in train_rows
                        if ep.log_trailing_dollar_volume_20d is None or ep.realized_vol_20d is None or ep.prior_return_20d_vs_spy is None
                    ),
                    "test_decision_eligible_episode_count": len(test_rows),
                    "test_missing_any_20d_feature_count": sum(
                        1
                        for ep in test_rows
                        if ep.log_trailing_dollar_volume_20d is None or ep.realized_vol_20d is None or ep.prior_return_20d_vs_spy is None
                    ),
                    "test_unvalued_outcome_episode_count": sum(1 for ep in test_rows if not ep.outcome_matured_and_valued),
                    "max_train_exit_session": max(ep.exit_session_date or "" for ep in train_rows),
                }
            )

        temporal_pred_metrics = _episode_prediction_metrics(
            all_test_rows,
            np.asarray(all_preds_a, dtype=np.float64),
            np.asarray(all_preds_c, dtype=np.float64),
        )
        unseen_pred_metrics = _episode_prediction_metrics(
            transfer_test_rows,
            np.asarray(transfer_preds_a, dtype=np.float64),
            np.asarray(transfer_preds_c, dtype=np.float64),
        )

        cost_evaluations: dict[str, Any] = {}
        for cost_bps in (20.0, 40.0):
            sim_a = simulate_funded_daily_nav(
                eval_sessions=eval_sessions,
                last_entry_session=last_matured_entry_date.isoformat(),
                scored_by_session=scored_a_by_sess,
                stock_bars_by_sid_tkr=stock_bars_by_sid_tkr,
                stock_bars_by_sid_any=stock_bars_by_sid_any,
                spy_bars=bench_bars["SPY"],
                ca_by_symbol=ca_by_symbol,
                daughter_bars_by_sym=daughter_bars,
                cost_bps=cost_bps,
            )
            sim_c = simulate_funded_daily_nav(
                eval_sessions=eval_sessions,
                last_entry_session=last_matured_entry_date.isoformat(),
                scored_by_session=scored_c_by_sess,
                stock_bars_by_sid_tkr=stock_bars_by_sid_tkr,
                stock_bars_by_sid_any=stock_bars_by_sid_any,
                spy_bars=bench_bars["SPY"],
                ca_by_symbol=ca_by_symbol,
                daughter_bars_by_sym=daughter_bars,
                cost_bps=cost_bps,
            )

            diff_c_minus_a = sim_c["daily_returns"] - sim_a["daily_returns"]
            diff_a_minus_spy = sim_a["daily_returns"] - sim_a["spy_bh_returns"]
            diff_c_minus_spy = sim_c["daily_returns"] - sim_c["spy_bh_returns"]
            diff_a_minus_exp_spy = sim_a["daily_returns"] - sim_a["spy_exposure_matched_returns"]
            diff_c_minus_exp_spy = sim_c["daily_returns"] - sim_c["spy_exposure_matched_returns"]

            boot_ca_20 = moving_block_bootstrap(diff_c_minus_a, block_length=DEFAULT_PRIMARY_BLOCK_SESSIONS)
            boot_ca_40 = moving_block_bootstrap(diff_c_minus_a, block_length=DEFAULT_SENSITIVITY_BLOCK_SESSIONS)
            boot_a_spy_20 = moving_block_bootstrap(diff_a_minus_spy, block_length=DEFAULT_PRIMARY_BLOCK_SESSIONS)
            boot_a_spy_40 = moving_block_bootstrap(diff_a_minus_spy, block_length=DEFAULT_SENSITIVITY_BLOCK_SESSIONS)
            boot_c_spy_20 = moving_block_bootstrap(diff_c_minus_spy, block_length=DEFAULT_PRIMARY_BLOCK_SESSIONS)
            boot_c_spy_40 = moving_block_bootstrap(diff_c_minus_spy, block_length=DEFAULT_SENSITIVITY_BLOCK_SESSIONS)
            boot_a_expspy_20 = moving_block_bootstrap(diff_a_minus_exp_spy, block_length=DEFAULT_PRIMARY_BLOCK_SESSIONS)
            boot_c_expspy_20 = moving_block_bootstrap(diff_c_minus_exp_spy, block_length=DEFAULT_PRIMARY_BLOCK_SESSIONS)

            swaps = _compute_swap_attribution(
                sim_a["selected_by_session"],
                sim_c["selected_by_session"],
                sim_a["realized_lots_by_episode"],
                sim_c["realized_lots_by_episode"],
                cost_bps=cost_bps,
            )

            desc_scale_ablation = _compute_descriptive_block_scale(
                boot_ca_20["implied_single_session_block_sd_bps"],
                boot_ca_40["implied_single_session_block_sd_bps"],
                eligible_for_prospective_sample_size_lock=False,
            )
            desc_scale_vs_spy = _compute_descriptive_block_scale(
                boot_c_spy_20["implied_single_session_block_sd_bps"],
                boot_c_spy_40["implied_single_session_block_sd_bps"],
                eligible_for_prospective_sample_size_lock=False,
            )

            cost_evaluations[f"cost_{int(cost_bps)}bps"] = {
                "cost_bps": cost_bps,
                "arm_a_portfolio": sim_a["summary"],
                "arm_c_portfolio": sim_c["summary"],
                "paired_c_minus_a_bootstrap": {
                    "block_20d_primary": boot_ca_20,
                    "block_40d_sensitivity": boot_ca_40,
                },
                "paired_arm_a_minus_spy_bootstrap": {
                    "block_20d_primary": boot_a_spy_20,
                    "block_40d_sensitivity": boot_a_spy_40,
                },
                "paired_arm_c_minus_spy_bootstrap": {
                    "block_20d_primary": boot_c_spy_20,
                    "block_40d_sensitivity": boot_c_spy_40,
                },
                "paired_exposure_matched_spy_20d_diagnostics": {
                    "arm_a_minus_exposure_matched_spy": boot_a_expspy_20,
                    "arm_c_minus_exposure_matched_spy": boot_c_expspy_20,
                },
                "top5_swap_attribution": swaps,
                "descriptive_block_variance_diagnostics": {
                    "paired_ablation_c_minus_a": desc_scale_ablation,
                    "portfolio_excess_vs_spy": desc_scale_vs_spy,
                },
            }

        learner_results[family] = {
            "arm_a_features": list(ARM_A_FEATURES),
            "arm_c_features": list(ARM_C_FEATURES),
            "folds": fold_audits,
            "temporal_out_of_fold_prediction_diagnostics": temporal_pred_metrics,
            "unseen_issuer_20pct_holdout_diagnostics": unseen_pred_metrics,
            "cost_regimes": cost_evaluations,
        }

    oof_prediction_rows.sort(key=lambda r: (r["learner_family"], r["entry_session_date"], r["issuer_id"], r["episode_id"]))
    oof_bytes = b"\n".join(canonical_json_bytes(r) for r in oof_prediction_rows) + b"\n"
    oof_sha256 = bytes_sha256(oof_bytes)

    comparison_report: dict[str, Any] = {
        "schema_version": HISTORICAL_COMPARISON_SCHEMA_VERSION,
        "w4_status": "OPEN_PENDING_REVIEW",
        "sample_size_governance": {
            "prospective_sample_size_locked": False,
            "reason": (
                "Hold off on setting prospective B - A sample size from historical C - A estimates: "
                "Arm C - Arm A point lift is near zero with negative one-sided 95% lower bounds across both "
                "learners, and C - A leaves top-5 holdings unchanged on most sessions, which understates the "
                "swap variance of a stock-specific options challenger (Arm B)."
            ),
        },
        "diagnostic_only_disclaimer": (
            "DEVELOPMENT DIAGNOSTICS ONLY (W4 OPEN). Evaluated on 2019-07-09 .. 2024-05-28 "
            "daily raw SIP OHLC bars (missing 09:30-09:35 NY first-5m volume and 09:35-09:40 NY / t+10 SIP NBBO quotes). "
            "Cannot establish executable after-cost trading performance."
        ),
        "cohort_report_sha256": cohort_report["report_sha256"],
        "episodes_jsonl_sha256": cohort_report["episodes_jsonl_sha256"],
        "common_cohort_episodes": len(decision_eligible_episodes),
        "common_cohort_active_sessions": len({ep.entry_session_date for ep in decision_eligible_episodes}),
        "post_entry_unvalued_in_common_cohort": sum(1 for ep in decision_eligible_episodes if not ep.outcome_matured_and_valued),
        "feature_missingness_and_imputation": {
            "decision_eligible_missing_any_20d_history_feature": sum(
                1
                for ep in decision_eligible_episodes
                if ep.log_trailing_dollar_volume_20d is None or ep.realized_vol_20d is None or ep.prior_return_20d_vs_spy is None
            ),
            "decision_eligible_complete_20d_history_features": sum(
                1
                for ep in decision_eligible_episodes
                if ep.log_trailing_dollar_volume_20d is not None
                and ep.realized_vol_20d is not None
                and ep.prior_return_20d_vs_spy is not None
            ),
            "per_feature_missing_counts": {
                fname: sum(1 for ep in decision_eligible_episodes if getattr(ep, fname) is None) for fname in ARM_C_FEATURES
            },
            "imputation_method": "train_fold_only_median_plus_binary_missingness_indicator",
        },
        "out_of_fold_eval_window": {
            "first_scored_session": eval_sessions[0],
            "last_entry_session": last_matured_entry_date.isoformat(),
            "terminal_maturation_session": eval_sessions[-1],
            "total_funded_nav_sessions": len(eval_sessions),
            "embargo_sessions": DEFAULT_EMBARGO_SESSIONS,
            "bootstrap_samples": DEFAULT_BOOTSTRAP_SAMPLES,
            "primary_block_sessions": DEFAULT_PRIMARY_BLOCK_SESSIONS,
            "sensitivity_block_sessions": DEFAULT_SENSITIVITY_BLOCK_SESSIONS,
            "random_seed": DEFAULT_RANDOM_SEED,
        },
        "learners": learner_results,
        "oof_predictions_jsonl_sha256": oof_sha256,
    }
    comparison_report["report_sha256"] = json_sha256(comparison_report)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "oof_predictions.jsonl").write_bytes(oof_bytes)
        (output_dir / "vix_comparison_report.json").write_bytes(
            json.dumps(comparison_report, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        )
        (output_dir / "vix_comparison_report.md").write_text(
            render_vix_comparison_markdown(comparison_report),
            encoding="utf-8",
        )

    return comparison_report


def render_vix_comparison_markdown(report: dict[str, Any]) -> str:
    """Render concise Markdown summary of development Arm C vs Arm A diagnostics and W4 sample-size governance."""
    ew = report["out_of_fold_eval_window"]
    gov = report["sample_size_governance"]
    fm = report["feature_missingness_and_imputation"]
    lines = [
        "# Historical Development Comparison: Arm A (Baseline) vs Arm C (+ VIX Interaction)",
        "",
        f"- **Schema:** `{report['schema_version']}` (`w4_status = {report['w4_status']}`)",
        f"- **Comparison Report SHA-256:** `{report['report_sha256']}`",
        f"- **Bound Cohort Report SHA-256:** `{report['cohort_report_sha256']}`",
        f"- **OOF Predictions JSONL SHA-256:** `{report['oof_predictions_jsonl_sha256']}`",
        (
            f"- **Causal Decision-Eligible Cohort:** `{report['common_cohort_episodes']}` episodes across "
            f"`{report['common_cohort_active_sessions']}` active entry sessions "
            f"(`{report['post_entry_unvalued_in_common_cohort']}` post-entry unvalued)"
        ),
        (
            f"- **20-Session History Missingness & Train-Fold Imputation:** "
            f"`{fm['decision_eligible_missing_any_20d_history_feature']}` of `{report['common_cohort_episodes']}` "
            f"decision-eligible episodes (`{fm['decision_eligible_complete_20d_history_features']}` complete) lack at least "
            f"one 20-session trailing feature and are retained via `{fm['imputation_method']}` inside each walk-forward fold"
        ),
        (
            f"- **Out-of-Fold Funded NAV Span:** `{ew['first_scored_session']} .. {ew['terminal_maturation_session']}` "
            f"(`{ew['total_funded_nav_sessions']}` XNYS sessions; "
            "`10`-session fold embargo + `10`-session terminal maturation tail)"
        ),
        "",
        f"> **Disclaimer:** {report['diagnostic_only_disclaimer']}",
        "",
        "## 1. Out-of-Fold Prediction & Funded Daily NAV Summary",
        "",
        (
            "| Learner | Cost | OOF Rank IC (A -> C) | Unseen-20% Rank IC (A -> C) | Arm A Terminal NAV | "
            "Arm C Terminal NAV | SPY B&H NAV | Exp-Matched SPY NAV (A / C) | Swapped Sessions (`C != A`) |"
        ),
        "| --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]

    for fam, lres in report["learners"].items():
        tp = lres["temporal_out_of_fold_prediction_diagnostics"]
        up = lres["unseen_issuer_20pct_holdout_diagnostics"]
        ic_t = f"{tp['arm_a_mean_spearman_rank_ic']:.4f} -> {tp['arm_c_mean_spearman_rank_ic']:.4f}"
        ic_u = f"{up['arm_a_mean_spearman_rank_ic']:.4f} -> {up['arm_c_mean_spearman_rank_ic']:.4f}"
        for _, cres in lres["cost_regimes"].items():
            cbps = int(cres["cost_bps"])
            pa = cres["arm_a_portfolio"]
            pc = cres["arm_c_portfolio"]
            sw = cres["top5_swap_attribution"]
            lines.append(
                f"| `{fam}` | `{cbps} bps` | `{ic_t}` | `{ic_u}` | "
                f"`{pa['terminal_nav']:.4f}` | `{pc['terminal_nav']:.4f}` | "
                f"`{pc['spy_buy_and_hold_terminal_nav']:.4f}` | "
                f"`{pa['spy_exposure_matched_terminal_nav']:.4f} / {pc['spy_exposure_matched_terminal_nav']:.4f}` | "
                f"`{sw['sessions_with_selection_change']}` |"
            )

    lines.extend(
        [
            "",
            "## 2. Paired Moving-Block Bootstrap Uncertainty (`20,000` Resamples, `seed = 42`)",
            "",
            (
                "| Learner | Cost | Comparison | Mean Diff (bps/d) | 20d SE (bps/d) | 20d 1-Sided 95% LB | "
                "40d SE (bps/d) | 40d 1-Sided 95% LB | Bonferroni LB (`M=8`, 20d / 40d) |"
            ),
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for fam, lres in report["learners"].items():
        for _, cres in lres["cost_regimes"].items():
            cbps = int(cres["cost_bps"])
            for comp_label, bkey in [
                ("`Arm C - Arm A`", "paired_c_minus_a_bootstrap"),
                ("`Arm A - SPY`", "paired_arm_a_minus_spy_bootstrap"),
                ("`Arm C - SPY`", "paired_arm_c_minus_spy_bootstrap"),
            ]:
                b20 = cres[bkey]["block_20d_primary"]
                b40 = cres[bkey]["block_40d_sensitivity"]
                fw20 = b20["bonferroni_familywise_bounds"]["one_sided_95_lower_m8_bps_per_day"]
                fw40 = b40["bonferroni_familywise_bounds"]["one_sided_95_lower_m8_bps_per_day"]
                lines.append(
                    f"| `{fam}` | `{cbps}` | {comp_label} | `{b20['mean_daily_bps']:+.2f}` | "
                    f"`{b20['bootstrap_se_daily_bps']:.2f}` | `{b20['one_sided_95_lower_bps_per_day']:+.2f}` | "
                    f"`{b40['bootstrap_se_daily_bps']:.2f}` | `{b40['one_sided_95_lower_bps_per_day']:+.2f}` | "
                    f"`{fw20:+.2f} / {fw40:+.2f}` |"
                )

    lines.extend(
        [
            "",
            "## 3. Sample-Size Governance (`prospective_sample_size_locked = false`)",
            "",
            f"- **Governance Hold:** {gov['reason']}",
            "- **Descriptive Historical Block SDs (`20 bps` Base Reference, Do Not Extrapolate to `B - A`):**",
            "",
            "| Learner | Series | 20d Block SD (bps/d) | 40d Block SD (bps/d) | Conjunctive Block SD (bps/d) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for fam, lres in report["learners"].items():
        sp = lres["cost_regimes"]["cost_20bps"]["descriptive_block_variance_diagnostics"]
        for est_label, skey in [
            ("Historical `Arm C - Arm A` *(low swap rate)*", "paired_ablation_c_minus_a"),
            ("Historical `Arm C - SPY` *(includes cash weight)*", "portfolio_excess_vs_spy"),
        ]:
            plan_d = sp[skey]
            lines.append(
                f"| `{fam}` | {est_label} | `{plan_d['implied_block_sd_20d_bps']:.2f}` | "
                f"`{plan_d['implied_block_sd_40d_bps']:.2f}` | `{plan_d['conservative_conjunctive_sd_bps']:.2f}` |"
            )

    lines.append("")
    return "\n".join(lines)
