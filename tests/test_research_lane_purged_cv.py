"""Unit tests for purged/embargoed time-block CV, unseen-issuer CV, pooled cohort
features, and cross-sectional CV evaluation in the research lane.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from market_predictor.modeling.purged_cv import (
    DEFAULT_COHORT_VOCABULARY,
    CVEvaluationReport,
    build_pooled_cohort_features,
    check_cv_acceptance_gates,
    evaluate_cv_predictions,
    generate_issuer_group_splits,
    generate_purged_time_block_splits,
)
from market_predictor.modeling.purged_cv.rank_metrics import _spearman_1d, newey_west


def _trading_days(start: date, count: int) -> list[str]:
    """Generate ``count`` consecutive weekday ISO dates starting at or after ``start``."""
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# 1. Purged & Embargoed Time-Block CV
# ---------------------------------------------------------------------------


def test_purged_time_block_zero_leakage_both_sides_multi_session() -> None:
    """Multi-session label windows must be purged on overlap and embargoed on both sides."""
    calendar = _trading_days(date(2020, 1, 2), 140)
    horizon = 21
    n_decision_dates = 100
    stocks_per_date = 3

    entry_dates: list[str] = []
    exit_dates: list[str] = []
    for d_idx in range(n_decision_dates):
        entry = calendar[d_idx]
        exit_ = calendar[d_idx + horizon]
        for _ in range(stocks_per_date):
            entry_dates.append(entry)
            exit_dates.append(exit_)

    embargo = 10
    folds = generate_purged_time_block_splits(
        entry_dates,
        exit_dates,
        n_splits=5,
        embargo_sessions=embargo,
        sessions_calendar=calendar,
    )
    assert len(folds) == 5

    all_val: list[int] = []
    for fold_idx, fold in enumerate(folds):
        assert fold.fold_index == fold_idx
        assert fold.embargo_sessions == embargo
        assert fold.train_indices.dtype == np.int64
        assert fold.val_indices.dtype == np.int64
        assert np.all(fold.train_indices[:-1] < fold.train_indices[1:])
        assert np.all(fold.val_indices[:-1] < fold.val_indices[1:])

        all_val.extend(fold.val_indices.tolist())

        # Exact row accounting
        assert (
            fold.train_indices.size
            + fold.val_indices.size
            + fold.purged_count
            + fold.embargoed_count
            == len(entry_dates)
        )

        # Validation span matches [min(entry[val]), max(exit[val])]
        expected_val_start = min(entry_dates[i] for i in fold.val_indices)
        expected_val_end = max(exit_dates[i] for i in fold.val_indices)
        assert fold.val_start_date == expected_val_start
        assert fold.val_end_date == expected_val_end

        # Embargo bounds match calendar +/- embargo_sessions
        start_pos = calendar.index(expected_val_start)
        end_pos = calendar.index(expected_val_end)
        assert fold.embargo_start_date == calendar[max(0, start_pos - embargo)]
        assert fold.embargo_end_date == calendar[min(len(calendar) - 1, end_pos + embargo)]

        # Zero overlap between train intervals and [embargo_start, embargo_end] AND [val_start, val_end]
        val_set = set(fold.val_indices.tolist())
        for j in fold.train_indices.tolist():
            assert j not in val_set
            assert exit_dates[j] < fold.embargo_start_date or entry_dates[j] > fold.embargo_end_date
            assert exit_dates[j] < fold.val_start_date or entry_dates[j] > fold.val_end_date

        # Middle folds must purge & embargo on BOTH left and right sides
        if 0 < fold_idx < 4:
            left_train = [j for j in fold.train_indices.tolist() if exit_dates[j] < fold.embargo_start_date]
            right_train = [j for j in fold.train_indices.tolist() if entry_dates[j] > fold.embargo_end_date]
            assert len(left_train) > 0 or fold_idx == 1  # fold 1 may have tight left margin
            assert len(right_train) > 0 or fold_idx == 3
            assert fold.purged_count > 0
            assert fold.embargoed_count > 0

    # Specifically verify middle fold (fold 2) has both left-side and right-side purged/embargoed rows
    mid = folds[2]
    # Fold 2 entry dates are calendar[40..59], val_start=calendar[40], val_end=calendar[59+21=80].
    # Left purged entries: calendar[19..39] (21 dates * 3 = 63 rows, since exit=d+21 >= calendar[40]).
    # Right purged entries: calendar[60..80] (21 dates * 3 = 63 rows, since entry <= calendar[80]).
    assert mid.purged_count == (21 + 21) * stocks_per_date
    # Left embargoed: embargo_start=calendar[30]; rows with exit in [30..39] -> entry in [9..18] (10 dates * 3 = 30 rows).
    # Right embargoed: embargo_end=calendar[90]; rows with entry in [81..90] (10 dates * 3 = 30 rows).
    assert mid.embargoed_count == (10 + 10) * stocks_per_date
    # Remaining train rows: entry in [0..8] (9 dates) + entry in [91..99] (9 dates) = 18 * 3 = 54 rows.
    assert mid.train_indices.size == 18 * stocks_per_date

    # Exact partition of all rows across validation folds
    assert sorted(all_val) == list(range(len(entry_dates)))


def test_purged_time_block_zero_embargo_and_inferred_calendar() -> None:
    """embargo_sessions=0 purges overlaps only and embargoed_count must be zero."""
    days = _trading_days(date(2021, 1, 4), 25)
    entry_dates = days[:20]
    exit_dates = [days[i + 5] for i in range(20)]

    folds = generate_purged_time_block_splits(
        entry_dates,
        exit_dates,
        n_splits=4,
        embargo_sessions=0,
    )
    assert len(folds) == 4
    for fold in folds:
        assert fold.embargoed_count == 0
        assert fold.embargo_start_date == fold.val_start_date
        assert fold.embargo_end_date == fold.val_end_date
        for j in fold.train_indices.tolist():
            assert exit_dates[j] < fold.val_start_date or entry_dates[j] > fold.val_end_date


def test_purged_time_block_bisect_with_non_calendar_dates() -> None:
    """Dates lying between calendar sessions still order cleanly and preserve zero overlap."""
    # Calendar has Mondays/Wednesdays/Fridays; some entry/exit dates fall on Tuesdays/Thursdays
    cal = ["2022-01-03", "2022-01-05", "2022-01-07", "2022-01-10", "2022-01-12", "2022-01-14", "2022-01-17"]
    entry_dates = ["2022-01-04", "2022-01-06", "2022-01-11", "2022-01-13"]
    exit_dates = ["2022-01-05", "2022-01-07", "2022-01-12", "2022-01-14"]

    folds = generate_purged_time_block_splits(
        entry_dates,
        exit_dates,
        n_splits=2,
        embargo_sessions=1,
        sessions_calendar=cal,
    )
    assert len(folds) == 2
    for fold in folds:
        assert fold.embargo_start_date <= fold.val_start_date
        assert fold.embargo_end_date >= fold.val_end_date
        for j in fold.train_indices.tolist():
            assert exit_dates[j] < fold.embargo_start_date or entry_dates[j] > fold.embargo_end_date


# ---------------------------------------------------------------------------
# 2. Unseen-Issuer GroupKFold CV
# ---------------------------------------------------------------------------


def test_issuer_group_splits_zero_overlap_exact_partition_and_determinism() -> None:
    """GroupKFold guarantees zero shared issuers, exact row partition, balance, and determinism."""
    # Unbalanced row counts per issuer to exercise greedy (-count, issuer_id) assignment
    issuer_counts = {
        "AAPL": 10,
        "MSFT": 10,
        "GOOG": 8,
        "AMZN": 7,
        "NVDA": 5,
        "META": 4,
        "TSLA": 3,
        "BRK.B": 2,
        "JPM": 1,
    }
    issuer_ids: list[str] = []
    for ticker, count in issuer_counts.items():
        issuer_ids.extend([ticker] * count)

    folds_a = generate_issuer_group_splits(issuer_ids, n_splits=3)
    folds_b = generate_issuer_group_splits(issuer_ids, n_splits=3)
    assert len(folds_a) == 3

    seen_val: list[int] = []
    val_sizes: list[int] = []
    for fa, fb in zip(folds_a, folds_b, strict=True):
        assert np.array_equal(fa.train_indices, fb.train_indices)
        assert np.array_equal(fa.val_indices, fb.val_indices)
        assert fa.train_issuer_count == fb.train_issuer_count
        assert fa.val_issuer_count == fb.val_issuer_count
        assert fa.train_issuer_count + fa.val_issuer_count == len(issuer_counts)

        val_issuers = {issuer_ids[i] for i in fa.val_indices.tolist()}
        train_issuers = {issuer_ids[i] for i in fa.train_indices.tolist()}
        assert val_issuers.isdisjoint(train_issuers)
        assert len(val_issuers) == fa.val_issuer_count
        assert len(train_issuers) == fa.train_issuer_count
        assert fa.train_indices.size + fa.val_indices.size == len(issuer_ids)
        seen_val.extend(fa.val_indices.tolist())
        val_sizes.append(int(fa.val_indices.size))

    # Exact row partition across validation folds
    assert sorted(seen_val) == list(range(len(issuer_ids)))

    # Verify exact greedy assignment:
    # Sorted by (-count, issuer_id):
    # AAPL(10)->f0(10), MSFT(10)->f1(10), GOOG(8)->f2(8), AMZN(7)->f2(15),
    # NVDA(5)->f0(15), META(4)->f1(14), TSLA(3)->f1(17), BRK.B(2)->f0(17), JPM(1)->f2(16).
    assert val_sizes == [17, 17, 16]


# ---------------------------------------------------------------------------
# 3. Future-Poison Invariance Test
# ---------------------------------------------------------------------------


def test_future_poison_invariance_time_block_ridge_fit() -> None:
    """Corrupting val + embargo + future rows leaves train_indices and Ridge fit bit-identical."""
    rng = np.random.default_rng(42)
    calendar = _trading_days(date(2020, 1, 2), 160)
    horizon = 15
    n_dates = 120
    stocks_per_date = 4

    entry_dates: list[str] = []
    exit_dates: list[str] = []
    for d_idx in range(n_dates):
        for _ in range(stocks_per_date):
            entry_dates.append(calendar[d_idx])
            exit_dates.append(calendar[d_idx + horizon])

    n_rows = len(entry_dates)
    X_clean = rng.normal(size=(n_rows, 5))
    true_w = np.array([0.4, -0.3, 0.2, 0.1, -0.15], dtype=np.float64)
    y_clean = X_clean @ true_w + rng.normal(scale=0.05, size=n_rows)

    folds_clean = generate_purged_time_block_splits(
        entry_dates,
        exit_dates,
        n_splits=4,
        embargo_sessions=10,
        sessions_calendar=calendar,
    )
    target_fold = folds_clean[2]
    assert target_fold.train_indices.size > 0

    # Poison every row that is NOT in train_indices (all val, purged, and embargoed rows)
    X_poisoned = X_clean.copy()
    y_poisoned = y_clean.copy()
    non_train_mask = np.ones(n_rows, dtype=np.bool_)
    non_train_mask[target_fold.train_indices] = False
    X_poisoned[non_train_mask] = 1e6
    y_poisoned[non_train_mask] = -1e6

    folds_poisoned = generate_purged_time_block_splits(
        entry_dates,
        exit_dates,
        n_splits=4,
        embargo_sessions=10,
        sessions_calendar=calendar,
    )
    assert np.array_equal(folds_poisoned[2].train_indices, target_fold.train_indices)

    model_clean = Ridge(alpha=1.0).fit(
        X_clean[target_fold.train_indices],
        y_clean[target_fold.train_indices],
    )
    model_poisoned = Ridge(alpha=1.0).fit(
        X_poisoned[folds_poisoned[2].train_indices],
        y_poisoned[folds_poisoned[2].train_indices],
    )

    assert np.array_equal(model_clean.coef_, model_poisoned.coef_)
    assert float(model_clean.intercept_) == float(model_poisoned.intercept_)
    # Predictions on uncorrupted validation features are bit-identical
    pred_clean = model_clean.predict(X_clean[target_fold.val_indices])
    pred_poisoned = model_poisoned.predict(X_clean[target_fold.val_indices])
    assert np.array_equal(pred_clean, pred_poisoned)


# ---------------------------------------------------------------------------
# 4. Pooled Cohort Features
# ---------------------------------------------------------------------------


def test_build_pooled_cohort_features_nan_preservation_and_hash() -> None:
    """log_market_cap preserves NaN strictly, indicators match vocabulary, SHA-256 is deterministic."""
    base = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
    lmc = np.array([25.1, np.nan, 21.4, np.nan], dtype=np.float64)
    cohorts = ["sp500", "midcap_liquid", "catalyst_earnings", "sp500"]

    aug_1, names_1, sha_1 = build_pooled_cohort_features(
        base,
        ["mom_20d", "vol_20d"],
        log_market_cap=lmc,
        cohort_ids=cohorts,
    )
    aug_2, names_2, sha_2 = build_pooled_cohort_features(
        base,
        ["mom_20d", "vol_20d"],
        log_market_cap=lmc,
        cohort_ids=cohorts,
    )

    assert names_1 == (
        "mom_20d",
        "vol_20d",
        "log_market_cap",
        "cohort_is_sp500",
        "cohort_is_midcap_liquid",
        "cohort_is_catalyst_earnings",
    )
    assert names_1 == names_2
    assert sha_1 == sha_2
    assert len(sha_1) == 64
    assert aug_1.shape == (4, 6)
    assert aug_1.dtype == np.float64

    # NaN in log_market_cap must be preserved strictly (never coerced to 0.0)
    assert np.isnan(aug_1[1, 2])
    assert np.isnan(aug_1[3, 2])
    assert aug_1[0, 2] == pytest.approx(25.1)
    assert aug_1[2, 2] == pytest.approx(21.4)
    # NaN in base features also preserved
    assert np.isnan(aug_1[1, 1])

    # Binary indicators
    expected_indicators = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.array_equal(aug_1[:, 3:], expected_indicators)

    # Contract hash changes when feature name or vocabulary changes
    _, _, sha_diff_name = build_pooled_cohort_features(
        base,
        ["mom_21d", "vol_20d"],
        log_market_cap=lmc,
        cohort_ids=cohorts,
    )
    assert sha_diff_name != sha_1

    _, _, sha_diff_vocab = build_pooled_cohort_features(
        base,
        ["mom_20d", "vol_20d"],
        log_market_cap=lmc,
        cohort_ids=cohorts,
        cohort_vocabulary=("catalyst_earnings", "midcap_liquid", "sp500"),
    )
    assert sha_diff_vocab != sha_1
    assert DEFAULT_COHORT_VOCABULARY == ("sp500", "midcap_liquid", "catalyst_earnings")


def test_build_pooled_cohort_features_rejects_invalid_inputs() -> None:
    base = np.ones((2, 2), dtype=np.float64)
    lmc = np.array([22.0, 23.0], dtype=np.float64)

    with pytest.raises(ValueError, match="outside cohort_vocabulary"):
        build_pooled_cohort_features(
            base,
            ["f1", "f2"],
            log_market_cap=lmc,
            cohort_ids=["sp500", "unknown_bucket"],
        )

    with pytest.raises(ValueError, match="must not contain \\+/-inf"):
        build_pooled_cohort_features(
            base,
            ["f1", "f2"],
            log_market_cap=np.array([22.0, np.inf], dtype=np.float64),
            cohort_ids=["sp500", "sp500"],
        )

    with pytest.raises(ValueError, match="collides"):
        build_pooled_cohort_features(
            base,
            ["f1", "log_market_cap"],
            log_market_cap=lmc,
            cohort_ids=["sp500", "sp500"],
        )

    with pytest.raises(ValueError, match="must match feature_matrix columns"):
        build_pooled_cohort_features(
            base,
            ["f1"],
            log_market_cap=lmc,
            cohort_ids=["sp500", "sp500"],
        )


# ---------------------------------------------------------------------------
# 5. Exact Arithmetic Verification of 4 Baselines & Per-Cohort Slicing
# ---------------------------------------------------------------------------


def test_evaluate_cv_predictions_exact_baselines_and_cohort_slicing() -> None:
    """Verify exact arithmetic for all 4 baselines, tie-breaking, NW stats, and cohort slices."""
    # Construct 4 dates across 2 calendar years (2020 and 2021), with 2 cohorts (sp500, midcap_liquid),
    # 5 stocks per cohort per date (10 total per date), top_k=2.
    dates_spec = [
        ("2020-03-02", 0.010, 0),
        ("2020-06-01", 0.020, 0),
        ("2021-03-01", -0.005, 1),
        ("2021-06-01", 0.015, 1),
    ]
    decision_dates: list[str] = []
    cohort_ids: list[str] = []
    issuer_ids: list[str] = []
    predictions: list[float] = []
    forward_returns: list[float] = []
    spy_returns: list[float] = []
    eq24_scores: list[float] = []
    fold_labels: list[int] = []

    # Per-date expected series for sp500 and midcap_liquid
    sp_top_expected: list[float] = []
    sp_peers_expected: list[float] = []
    sp_spy_expected: list[float] = []
    sp_eq24_top_expected: list[float] = []
    sp_ic_expected: list[float] = []
    sp_eq24_ic_expected: list[float] = []

    mc_top_expected: list[float] = []
    mc_peers_expected: list[float] = []
    mc_spy_expected: list[float] = []
    mc_eq24_top_expected: list[float] = []

    for d_idx, (dt, spy_ret, fold_id) in enumerate(dates_spec):
        # sp500: 5 stocks with a deliberate tie at the top (S_B and S_A both score 5.0;
        # deterministic tie-breaking by issuer_id ascending picks S_A before S_B, and with top_k=2 both are picked;
        # we also test top_k=1 tie-break separately below).
        # Let model perfectly order sp500 returns, while eq24 orders them in reverse!
        sp_issuers = ["SP_E", "SP_D", "SP_C", "SP_B", "SP_A"]
        sp_preds = [1.0, 2.0, 3.0, 4.0, 5.0]
        sp_eq24 = [5.0, 4.0, 3.0, 2.0, 1.0]
        offset = 0.002 * d_idx
        sp_fwds = [0.00 + offset, 0.01 + offset, 0.02 + offset, 0.05 + offset, 0.07 + offset]

        for iss, pred, eq, fwd in zip(sp_issuers, sp_preds, sp_eq24, sp_fwds, strict=True):
            decision_dates.append(dt)
            cohort_ids.append("sp500")
            issuer_ids.append(iss)
            predictions.append(pred)
            forward_returns.append(fwd)
            spy_returns.append(spy_ret)
            eq24_scores.append(eq)
            fold_labels.append(fold_id)

        sp_top_expected.append(float(np.mean(sp_fwds[-2:])))  # top 2: SP_A (5.0), SP_B (4.0)
        sp_peers_expected.append(float(np.mean(sp_fwds)))
        sp_spy_expected.append(spy_ret)
        sp_eq24_top_expected.append(float(np.mean(sp_fwds[:2])))  # eq24 top 2: SP_E (5.0), SP_D (4.0)
        sp_ic_expected.append(1.0)
        sp_eq24_ic_expected.append(-1.0)

        # midcap_liquid: model gets NEGATIVE lift in 2020 and POSITIVE lift in 2021
        mc_issuers = ["MC_A", "MC_B", "MC_C", "MC_D", "MC_E"]
        if dt.startswith("2020"):
            mc_preds = [5.0, 4.0, 3.0, 2.0, 1.0]
            mc_fwds = [-0.02, -0.01, 0.00, 0.03, 0.05]  # top 2 avg -0.015 vs peers 0.010 -> lift -0.025
        else:
            mc_preds = [1.0, 2.0, 3.0, 4.0, 5.0]
            mc_fwds = [-0.01, 0.00, 0.01, 0.04, 0.06]  # top 2 avg 0.050 vs peers 0.020 -> lift +0.030
        mc_eq24 = [1.0, 2.0, 3.0, 4.0, 5.0]

        for iss, pred, eq, fwd in zip(mc_issuers, mc_preds, mc_eq24, mc_fwds, strict=True):
            decision_dates.append(dt)
            cohort_ids.append("midcap_liquid")
            issuer_ids.append(iss)
            predictions.append(pred)
            forward_returns.append(fwd)
            spy_returns.append(spy_ret)
            eq24_scores.append(eq)
            fold_labels.append(fold_id)

        mc_top_expected.append(float(np.mean(mc_fwds[:2] if dt.startswith("2020") else mc_fwds[-2:])))
        mc_peers_expected.append(float(np.mean(mc_fwds)))
        mc_spy_expected.append(spy_ret)
        mc_eq24_top_expected.append(float(np.mean(mc_fwds[-2:])))

    report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        predictions,
        forward_returns,
        spy_returns,
        equal_rank_24_scores=eq24_scores,
        top_k=2,
        min_stocks_per_date=5,
        newey_west_lag=2,
        fold_labels=fold_labels,
    )
    assert isinstance(report, CVEvaluationReport)
    assert set(report.cohorts.keys()) == {"sp500", "midcap_liquid"}
    assert set(report.slices.keys()) == {"all", "sp500", "midcap_liquid"}
    assert report.has_equal_rank_24 is True
    assert report.has_fold_labels is True

    # Verify sp500 slice exact arithmetic against scoreboard.newey_west
    sp = report.get_slice("sp500")
    assert sp.scored_dates == 4
    assert sp.total_rows == 20
    assert sp.scored_rows == 20
    assert sp.years_scored == 2
    assert sp.positive_years == 2
    assert sp.positive_year_share == pytest.approx(1.0)

    sp_lift_series = np.asarray(sp_top_expected) - np.asarray(sp_peers_expected)
    sp_excess_spy_series = np.asarray(sp_top_expected) - np.asarray(sp_spy_expected)
    sp_top_minus_eq24_series = np.asarray(sp_top_expected) - np.asarray(sp_eq24_top_expected)
    sp_ic_minus_eq24_series = np.asarray(sp_ic_expected) - np.asarray(sp_eq24_ic_expected)

    assert sp.rank_ic.mean == pytest.approx(1.0)
    assert sp.top_basket_return.mean == pytest.approx(float(np.mean(sp_top_expected)))
    assert sp.equal_weight_peers_return.mean == pytest.approx(float(np.mean(sp_peers_expected)))
    assert sp.rank_lift.mean == pytest.approx(float(np.mean(sp_lift_series)))
    assert sp.matched_spy_return.mean == pytest.approx(float(np.mean(sp_spy_expected)))

    expected_spy_nw = newey_west(sp_excess_spy_series, lag=2)
    assert expected_spy_nw["mean"] is not None
    assert expected_spy_nw["standard_error"] is not None
    assert expected_spy_nw["t"] is not None
    assert sp.excess_vs_spy.mean == pytest.approx(float(expected_spy_nw["mean"]))
    assert sp.excess_vs_spy.standard_error == pytest.approx(float(expected_spy_nw["standard_error"]))
    assert sp.excess_vs_spy.t_stat == pytest.approx(float(expected_spy_nw["t"]))

    assert sp.top_basket_minus_eq24 is not None
    assert sp.ic_minus_eq24 is not None
    assert sp.top_basket_minus_eq24.mean == pytest.approx(float(np.mean(sp_top_minus_eq24_series)))
    assert sp.ic_minus_eq24.mean == pytest.approx(float(np.mean(sp_ic_minus_eq24_series)))  # 1.0 - (-1.0) = 2.0

    # Verify midcap_liquid slice has 1 positive year out of 2 (0.50)
    mc = report.get_slice("midcap_liquid")
    assert mc.scored_dates == 4
    assert mc.years_scored == 2
    assert mc.positive_years == 1
    assert mc.positive_year_share == pytest.approx(0.5)
    assert mc.by_year["2020"]["rank_lift_mean"] == pytest.approx(-0.025)
    assert mc.by_year["2021"]["rank_lift_mean"] == pytest.approx(0.030)
    assert mc.by_fold is not None
    assert set(mc.by_fold.keys()) == {0, 1}
    assert mc.by_fold[0]["rank_lift_mean"] == pytest.approx(-0.025)
    assert mc.by_fold[1]["rank_lift_mean"] == pytest.approx(0.030)

    # Verify serialization works cleanly
    as_dict = report.to_dict()
    assert as_dict["overall"]["cohort_id"] == "all"
    assert "sp500" in as_dict["cohorts"]
    assert "midcap_liquid" in as_dict["cohorts"]


def test_evaluate_cv_predictions_tie_breaking_and_spearman_parity_with_scoreboard() -> None:
    """Tie-breaking must select lowest issuer_id deterministically and Spearman must match scoreboard.py."""
    # Single date, 5 stocks with tied top prediction across ZZZ, BBB, AAA -> top_k=2 must pick AAA and BBB
    decision_dates = ["2022-05-02"] * 5
    cohort_ids = ["sp500"] * 5
    issuer_ids = ["ZZZ", "BBB", "AAA", "CCC", "DDD"]
    predictions = [10.0, 10.0, 10.0, 1.0, 1.0]
    forward_returns = [-0.50, 0.20, 0.40, 0.00, 0.05]
    spy_returns = [0.01] * 5

    report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        predictions,
        forward_returns,
        spy_returns,
        top_k=2,
        min_stocks_per_date=5,
        newey_west_lag=1,
    )
    sl = report.overall
    # Top 2 tied at 10.0: AAA (0.40) and BBB (0.20) -> mean 0.30
    assert sl.top_basket_return.mean == pytest.approx(0.30)
    assert sl.equal_weight_peers_return.mean == pytest.approx(float(np.mean(forward_returns)))
    assert sl.rank_lift.mean == pytest.approx(0.30 - float(np.mean(forward_returns)))

    # Verify Spearman matches exact rank correlation with ties
    expected_ic = _spearman_1d(
        np.asarray(predictions, dtype=np.float64),
        np.asarray(forward_returns, dtype=np.float64),
    )
    assert sl.rank_ic.mean == pytest.approx(float(expected_ic))


def test_check_cv_acceptance_gates_pass_and_fail_plain_english() -> None:
    """Acceptance gates pass on strong consistent lift and explain failures concretely otherwise."""
    rng = np.random.default_rng(7)
    # Spread across 3 years by constructing explicit dates in 2020, 2021, 2022
    multi_year_dates = (
        _trading_days(date(2020, 1, 6), 15)
        + _trading_days(date(2021, 1, 4), 15)
        + _trading_days(date(2022, 1, 3), 15)
    )

    decision_dates: list[str] = []
    cohort_ids: list[str] = []
    issuer_ids: list[str] = []
    preds_good: list[float] = []
    preds_bad: list[float] = []
    fwds: list[float] = []
    spys: list[float] = []

    for dt in multi_year_dates:
        spy_r = float(rng.normal(0.005, 0.01))
        for s_idx in range(10):
            decision_dates.append(dt)
            cohort_ids.append("sp500")
            issuer_ids.append(f"STK{s_idx:02d}")
            signal = float(s_idx)
            noise = float(rng.normal(0.0, 0.005))
            preds_good.append(signal)
            preds_bad.append(-signal)
            fwds.append(0.004 * signal + noise)
            spys.append(spy_r)

    good_report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        preds_good,
        fwds,
        spys,
        top_fraction=0.20,
        min_stocks_per_date=5,
        newey_west_lag=5,
    )
    good_gate = check_cv_acceptance_gates(good_report.get_slice("sp500"))
    assert good_gate["passed"] is True
    assert good_gate["failures"] == []
    assert "passed all CV acceptance gates" in good_gate["summary"]

    bad_report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        preds_bad,
        fwds,
        spys,
        top_fraction=0.20,
        min_stocks_per_date=5,
        newey_west_lag=5,
    )
    bad_gate = check_cv_acceptance_gates(bad_report.get_slice("sp500"))
    assert bad_gate["passed"] is False
    assert len(bad_gate["failures"]) == 2
    assert bad_gate["gates"]["rank_lift_nw_t"]["passed"] is False
    assert bad_gate["gates"]["positive_year_share"]["passed"] is False
    combined = " ".join(bad_gate["failures"])
    assert "Newey-West t-statistic" in combined
    assert "scored calendar years" in combined


# ---------------------------------------------------------------------------
# 6. Fail-Closed Validation Errors
# ---------------------------------------------------------------------------


def test_fail_closed_validation_errors() -> None:
    # Time-block split validation errors
    with pytest.raises(ValueError, match="equal length"):
        generate_purged_time_block_splits(["2020-01-02"], ["2020-01-03", "2020-01-04"], n_splits=2)

    with pytest.raises(ValueError, match="n_splits"):
        generate_purged_time_block_splits(["2020-01-02", "2020-01-03"], ["2020-01-02", "2020-01-03"], n_splits=1)

    with pytest.raises(ValueError, match="embargo_sessions"):
        generate_purged_time_block_splits(
            ["2020-01-02", "2020-01-03"], ["2020-01-02", "2020-01-03"], n_splits=2, embargo_sessions=-1
        )

    with pytest.raises(ValueError, match="invalid ISO YYYY-MM-DD"):
        generate_purged_time_block_splits(["2020/01/02", "2020-01-03"], ["2020-01-02", "2020-01-03"], n_splits=2)

    with pytest.raises(ValueError, match="invalid calendar date"):
        generate_purged_time_block_splits(["2020-02-30", "2020-03-02"], ["2020-03-01", "2020-03-03"], n_splits=2)

    with pytest.raises(ValueError, match="must be <="):
        generate_purged_time_block_splits(["2020-01-05", "2020-01-06"], ["2020-01-04", "2020-01-07"], n_splits=2)

    with pytest.raises(ValueError, match="unique entry_dates"):
        generate_purged_time_block_splits(["2020-01-02", "2020-01-02"], ["2020-01-03", "2020-01-03"], n_splits=2)

    with pytest.raises(ValueError, match="does not cover"):
        generate_purged_time_block_splits(
            ["2020-01-02", "2020-01-10"],
            ["2020-01-05", "2020-01-15"],
            n_splits=2,
            sessions_calendar=["2020-01-03", "2020-01-10"],
        )

    # Issuer-group split validation errors
    with pytest.raises(ValueError, match="non-empty string"):
        generate_issuer_group_splits(["AAPL", "   ", "MSFT"], n_splits=2)

    with pytest.raises(ValueError, match="unique issuer_ids"):
        generate_issuer_group_splits(["AAPL", "AAPL", "MSFT"], n_splits=3)

    with pytest.raises(ValueError, match="n_splits"):
        generate_issuer_group_splits(["AAPL", "MSFT"], n_splits=1)

    # Evaluate CV predictions validation errors
    with pytest.raises(ValueError, match="reserved aggregate label"):
        evaluate_cv_predictions(
            ["2020-01-02", "2020-01-02"],
            ["all", "all"],
            ["A", "B"],
            [1.0, 2.0],
            [0.01, 0.02],
            [0.01, 0.01],
            min_stocks_per_date=2,
        )

    with pytest.raises(ValueError, match="top_fraction"):
        evaluate_cv_predictions(
            ["2020-01-02", "2020-01-02"],
            ["sp500", "sp500"],
            ["A", "B"],
            [1.0, 2.0],
            [0.01, 0.02],
            [0.01, 0.01],
            top_fraction=0.0,
            min_stocks_per_date=2,
        )

    with pytest.raises(ValueError, match="min_stocks_per_date"):
        evaluate_cv_predictions(
            ["2020-01-02", "2020-01-02"],
            ["sp500", "sp500"],
            ["A", "B"],
            [1.0, 2.0],
            [0.01, 0.02],
            [0.01, 0.01],
            min_stocks_per_date=1,
        )


def test_purged_time_block_handles_unsorted_input_rows() -> None:
    """Unsorted input rows still yield sorted train/val indices with identical zero-leakage counts."""
    calendar = _trading_days(date(2020, 1, 2), 60)
    entry_sorted = [calendar[i] for i in range(40)]
    exit_sorted = [calendar[i + 5] for i in range(40)]

    perm = np.random.default_rng(123).permutation(len(entry_sorted))
    entry_shuf = [entry_sorted[int(i)] for i in perm]
    exit_shuf = [exit_sorted[int(i)] for i in perm]

    folds_sorted = generate_purged_time_block_splits(
        entry_sorted, exit_sorted, n_splits=4, embargo_sessions=3, sessions_calendar=calendar
    )
    folds_shuf = generate_purged_time_block_splits(
        entry_shuf, exit_shuf, n_splits=4, embargo_sessions=3, sessions_calendar=calendar
    )
    for fs, fsh in zip(folds_sorted, folds_shuf, strict=True):
        assert fs.val_start_date == fsh.val_start_date
        assert fs.val_end_date == fsh.val_end_date
        assert fs.embargo_start_date == fsh.embargo_start_date
        assert fs.embargo_end_date == fsh.embargo_end_date
        assert fs.purged_count == fsh.purged_count
        assert fs.embargoed_count == fsh.embargoed_count
        assert fs.train_indices.size == fsh.train_indices.size
        assert np.all(fsh.train_indices[:-1] < fsh.train_indices[1:])
        assert np.all(fsh.val_indices[:-1] < fsh.val_indices[1:])
        for j in fsh.train_indices.tolist():
            assert exit_shuf[j] < fsh.embargo_start_date or entry_shuf[j] > fsh.embargo_end_date


def test_evaluate_cv_predictions_nan_filtering_and_zero_scored_dates_gate() -> None:
    """Non-finite rows are excluded (never coerced to zero); insufficient dates fail gates cleanly."""
    decision_dates = ["2021-01-04"] * 5 + ["2021-01-05"] * 5
    cohort_ids = ["sp500"] * 10
    issuer_ids = ["A", "B", "C", "D", "E"] * 2
    # Date 1 has 2 NaNs -> only 3 valid (< min_stocks_per_date=5) -> skipped.
    # Date 2 has all 5 valid -> 1 scored date total -> fails >= 2 scored dates gate.
    predictions = [np.nan, np.nan, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    forward_returns = [0.01, 0.02, 0.03, 0.04, 0.05, 0.00, 0.01, 0.02, 0.03, 0.04]
    spy_returns = [0.01] * 10

    report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        predictions,
        forward_returns,
        spy_returns,
        min_stocks_per_date=5,
        newey_west_lag=2,
    )
    sl = report.overall
    assert sl.scored_dates == 1
    assert sl.scored_rows == 5
    assert sl.equal_rank_24_top_basket_return is None
    assert sl.top_basket_minus_eq24 is None
    assert sl.by_fold is None

    gate = check_cv_acceptance_gates(sl)
    assert gate["passed"] is False
    assert gate["gates"]["has_scored_dates"]["passed"] is False
    assert gate["gates"]["rank_lift_nw_t"]["passed"] is False
    assert "only 1 scored decision date" in gate["failures"][0]


def test_evaluate_cv_predictions_with_unseen_issuer_group_folds() -> None:
    """by_fold works cleanly when fold_labels come from generate_issuer_group_splits."""
    dates = _trading_days(date(2021, 2, 1), 6)
    issuers = [f"ISS{i:02d}" for i in range(10)]
    decision_dates: list[str] = []
    cohort_ids: list[str] = []
    issuer_ids: list[str] = []
    predictions: list[float] = []
    forward_returns: list[float] = []
    spy_returns: list[float] = []

    for dt in dates:
        for i, iss in enumerate(issuers):
            decision_dates.append(dt)
            cohort_ids.append("sp500")
            issuer_ids.append(iss)
            predictions.append(float(i))
            forward_returns.append(0.01 * i)
            spy_returns.append(0.02)

    issuer_folds = generate_issuer_group_splits(issuer_ids, n_splits=2)
    fold_labels = np.full(len(issuer_ids), -1, dtype=np.int64)
    for f in issuer_folds:
        fold_labels[f.val_indices] = f.fold_index

    report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        predictions,
        forward_returns,
        spy_returns,
        top_k=2,
        min_stocks_per_date=5,
        newey_west_lag=2,
        fold_labels=fold_labels.tolist(),
    )
    assert report.overall.by_fold is not None
    assert set(report.overall.by_fold.keys()) == {0, 1}
    for fold_id in (0, 1):
        assert report.overall.by_fold[fold_id]["scored_dates"] == 6
        assert report.overall.by_fold[fold_id]["rank_ic_mean"] == pytest.approx(1.0)


def test_evaluate_cv_predictions_freezes_top_k_before_joining_outcomes() -> None:
    """Missing forward_returns on a top-K pick must NOT backfill rank K+1 and must report unresolved picks."""
    decision_dates = ["2021-03-01"] * 6 + ["2021-03-02"] * 6
    cohort_ids = ["midcap_liquid"] * 12
    issuer_ids = ["I1", "I2", "I3", "I4", "I5", "I6"] * 2
    # On 2021-03-01: I1 (score 10) has NaN outcome, I2 (score 9) has +0.10, I3 (score 8) has +0.90!
    # If rank K+1 (I3) were wrongly backfilled into top_k=2, top_basket on day 1 would be (0.10 + 0.90)/2 = 0.50.
    # With frozen top-K before outcome join, top_k=2 is frozen as {I1, I2}; I1 is unresolved, so day 1 top_basket == 0.10.
    predictions = [10.0, 9.0, 8.0, 3.0, 2.0, 1.0, 10.0, 9.0, 8.0, 3.0, 2.0, 1.0]
    forward_returns = [
        float("nan"), 0.10, 0.90, 0.00, 0.00, 0.00,
        0.20, 0.10, 0.05, 0.00, -0.05, -0.10,
    ]
    spy_returns = [0.01] * 12

    report = evaluate_cv_predictions(
        decision_dates,
        cohort_ids,
        issuer_ids,
        predictions,
        forward_returns,
        spy_returns,
        top_k=2,
        min_stocks_per_date=5,
        newey_west_lag=1,
    )
    sl = report.get_slice("midcap_liquid")
    assert sl.scored_dates == 2
    assert sl.selected_top_picks == 4
    assert sl.unresolved_top_picks_count == 1
    assert sl.unresolved_top_baskets_count == 1
    assert sl.complete_basket_dates == 1
    assert len(sl.unresolved_top_picks) == 1
    assert sl.unresolved_top_picks[0]["decision_date"] == "2021-03-01"
    assert sl.unresolved_top_picks[0]["issuer_id"] == "I1"
    assert sl.unresolved_top_picks[0]["rank"] == 1
    # Day 1 top_basket = 0.10 (NOT 0.50!), Day 2 top_basket = (0.20 + 0.10)/2 = 0.15 -> mean = 0.125
    assert sl.top_basket_return.mean == pytest.approx(0.125)
    # Day 2 (only complete basket): top_basket = 0.15, peers = 0.20/6 = 0.0333333 -> lift = 0.1166667
    assert sl.complete_basket_rank_lift_mean == pytest.approx(0.15 - (0.20 / 6.0))
