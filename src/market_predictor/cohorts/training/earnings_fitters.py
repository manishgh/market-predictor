"""Controlled earnings swing model ablation on Purged Time-Block and Unseen-Issuer CV."""

from __future__ import annotations

from typing import Any

import numpy as np

from market_predictor.cohorts.training.contracts import (
    EARNINGS_DAY1_SUE_COMPOSITE_FEATURES,
    EARNINGS_HORIZON_SESSIONS,
    EarningsDataset,
    FloatArray,
    ModelCVOutcome,
)
from market_predictor.cohorts.training.cross_sectional_fitters import (
    _fit_predict_folds,
    _make_ridge_pipeline,
)
from market_predictor.cohorts.training.earnings_dataset import (
    _concat_earnings_datasets,
    _subset_earnings_dataset,
)
from market_predictor.modeling.bundles import (
    THREE_COHORT_NAMES,
    compute_feature_contract_sha256,
)
from market_predictor.modeling.estimators import (
    MODEL_RANDOM_STATE,
    ZeroFitBaselineEstimator,
    _centered_rank_1d_finite,
)
from market_predictor.modeling.purged_cv import (
    build_pooled_cohort_features,
    evaluate_cv_predictions,
    generate_expanding_walk_forward_splits,
    generate_issuer_group_splits,
    generate_purged_time_block_splits,
)


def run_earnings_ablation(
    dataset: EarningsDataset,
    *,
    extension_dataset: EarningsDataset | None = None,
    n_splits: int = 5,
    embargo_sessions: int = EARNINGS_HORIZON_SESSIONS,
    min_stocks_per_date: int = 2,
    top_k: int = 5,
    newey_west_lag: int = 5,
) -> tuple[dict[str, ModelCVOutcome], dict[str, Any]]:
    """Run controlled earnings ablation on Purged Time-Block CV and Unseen-Issuer GroupKFold CV."""
    if dataset.n_rows == 0:
        raise ValueError("EarningsDataset must be non-empty")

    def _run_one(
        sub: EarningsDataset,
        model_name: str,
        x_mat: FloatArray,
        feat_names: tuple[str, ...],
        cohort_vocab: tuple[str, ...] | None,
        contract_sha: str,
    ) -> ModelCVOutcome:
        y_excess = sub.forward_returns - sub.spy_returns
        tb_folds = generate_purged_time_block_splits(
            sub.entry_dates,
            sub.exit_dates,
            n_splits=n_splits,
            embargo_sessions=embargo_sessions,
            sessions_calendar=sub.sessions_calendar,
        )
        wf_folds = generate_expanding_walk_forward_splits(
            sub.entry_dates,
            sub.exit_dates,
            n_splits=n_splits,
            embargo_sessions=0,
            sessions_calendar=sub.sessions_calendar,
            decision_dates=sub.decision_dates,
        )
        iss_folds = generate_issuer_group_splits(sub.security_ids, n_splits=n_splits)

        tb_scores, tb_lbls, est = _fit_predict_folds(x_mat, y_excess, tb_folds, _make_ridge_pipeline)
        iss_scores, iss_lbls, _ = _fit_predict_folds(x_mat, y_excess, iss_folds, _make_ridge_pipeline)
        wf_scores, wf_lbls, _ = _fit_predict_folds(x_mat, y_excess, wf_folds, _make_ridge_pipeline)

        tb_rep = evaluate_cv_predictions(
            decision_dates=sub.decision_dates,
            cohort_ids=sub.cohorts,
            issuer_ids=sub.security_ids,
            predictions=tb_scores,
            forward_returns=sub.forward_returns,
            spy_returns=sub.spy_returns,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=tb_lbls.tolist(),
        )
        iss_rep = evaluate_cv_predictions(
            decision_dates=sub.decision_dates,
            cohort_ids=sub.cohorts,
            issuer_ids=sub.security_ids,
            predictions=iss_scores,
            forward_returns=sub.forward_returns,
            spy_returns=sub.spy_returns,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=iss_lbls.tolist(),
        )
        wf_rep = evaluate_cv_predictions(
            decision_dates=sub.decision_dates,
            cohort_ids=sub.cohorts,
            issuer_ids=sub.security_ids,
            predictions=wf_scores,
            forward_returns=sub.forward_returns,
            spy_returns=sub.spy_returns,
            top_k=top_k,
            min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag,
            fold_labels=wf_lbls.tolist(),
        )
        return ModelCVOutcome(
            model_name=model_name,
            feature_names=feat_names,
            cohort_vocabulary=cohort_vocab,
            feature_contract_sha256=contract_sha,
            oos_time_block_scores=tb_scores,
            oos_unseen_issuer_scores=iss_scores,
            fold_time_block=tb_lbls,
            fold_unseen_issuer=iss_lbls,
            time_block_report=tb_rep,
            unseen_issuer_report=iss_rep,
            oos_walk_forward_scores=wf_scores,
            fold_walk_forward=wf_lbls,
            walk_forward_report=wf_rep,
            fitted_estimator=est,
            feature_matrix=x_mat,
        )

    outcomes: dict[str, ModelCVOutcome] = {}
    sp500_idx = np.flatnonzero(np.asarray([c == "sp500" for c in dataset.cohorts], dtype=bool))
    sp500_sub = _subset_earnings_dataset(dataset, sp500_idx) if sp500_idx.size > 0 else dataset

    gap_sha = compute_feature_contract_sha256(sp500_sub.gap_feature_names, cohort_vocabulary=None)
    outcomes["sp500_gap_ridge"] = _run_one(
        sp500_sub,
        "sp500_gap_ridge",
        sp500_sub.gap_features,
        sp500_sub.gap_feature_names,
        None,
        gap_sha,
    )

    sp500_d1_mat = np.concatenate([sp500_sub.gap_features, sp500_sub.day1_sec_features], axis=1)
    sp500_d1_names = (*sp500_sub.gap_feature_names, *sp500_sub.day1_sec_feature_names)
    sp500_d1_sha = compute_feature_contract_sha256(sp500_d1_names, cohort_vocabulary=None)
    outcomes["sp500_gap_plus_day1_sec"] = _run_one(
        sp500_sub,
        "sp500_gap_plus_day1_sec",
        sp500_d1_mat,
        sp500_d1_names,
        None,
        sp500_d1_sha,
    )

    pooled_raw = np.concatenate([dataset.gap_features, dataset.day1_sec_features], axis=1)
    pooled_raw_names = (*dataset.gap_feature_names, *dataset.day1_sec_feature_names)
    pooled_x, pooled_names, pooled_sha = build_pooled_cohort_features(
        pooled_raw,
        pooled_raw_names,
        log_market_cap=dataset.log_market_cap,
        cohort_ids=dataset.cohorts,
        cohort_vocabulary=THREE_COHORT_NAMES,
    )
    outcomes["pooled_sp500_midcap_earnings"] = _run_one(
        dataset,
        "pooled_sp500_midcap_earnings",
        pooled_x,
        pooled_names,
        THREE_COHORT_NAMES,
        pooled_sha,
    )

    dil_col = sp500_sub.day1_sec_feature_names.index("dilutive_offering_flag_60d")
    dist_col = sp500_sub.day1_sec_feature_names.index("accounting_distress_flag_60d")
    quality_ok = (sp500_sub.day1_sec_features[:, dil_col] != 1.0) & (
        sp500_sub.day1_sec_features[:, dist_col] != 1.0
    )

    sp500_all_mat = np.concatenate([sp500_sub.gap_features, sp500_sub.day1_sec_features], axis=1)
    sp500_all_names = (*sp500_sub.gap_feature_names, *sp500_sub.day1_sec_feature_names)
    comp_col_indices = [sp500_all_names.index(fname) for fname in EARNINGS_DAY1_SUE_COMPOSITE_FEATURES]
    comp_raw = sp500_all_mat[:, comp_col_indices].astype(np.float64)

    comp_ranked = np.full(comp_raw.shape, np.nan, dtype=np.float64)
    date_groups: dict[str, list[int]] = {}
    for row_i, d_iso in enumerate(sp500_sub.decision_dates):
        if bool(quality_ok[row_i]):
            date_groups.setdefault(d_iso, []).append(row_i)
    for row_indices in date_groups.values():
        idx_arr = np.asarray(row_indices, dtype=np.int64)
        for col_j in range(comp_raw.shape[1]):
            col_vals = comp_raw[idx_arr, col_j]
            fin = np.isfinite(col_vals)
            if int(fin.sum()) >= 2:
                comp_ranked[idx_arr[fin], col_j] = _centered_rank_1d_finite(col_vals[fin])
            elif int(fin.sum()) == 1:
                comp_ranked[idx_arr[fin], col_j] = 0.0

    q_est = ZeroFitBaselineEstimator(
        feature_names=EARNINGS_DAY1_SUE_COMPOSITE_FEATURES,
        random_state=MODEL_RANDOM_STATE,
    )
    q_scores = q_est.predict(comp_ranked)
    q_tb_folds = generate_purged_time_block_splits(
        sp500_sub.entry_dates,
        sp500_sub.exit_dates,
        n_splits=n_splits,
        embargo_sessions=embargo_sessions,
        sessions_calendar=sp500_sub.sessions_calendar,
    )
    q_iss_folds = generate_issuer_group_splits(sp500_sub.security_ids, n_splits=n_splits)
    q_tb_lbls = np.full(sp500_sub.n_rows, -1, dtype=np.int64)
    for q_tb_f in q_tb_folds:
        q_tb_lbls[q_tb_f.val_indices] = int(q_tb_f.fold_index)
    q_iss_lbls = np.full(sp500_sub.n_rows, -1, dtype=np.int64)
    for q_iss_f in q_iss_folds:
        q_iss_lbls[q_iss_f.val_indices] = int(q_iss_f.fold_index)

    q_tb_rep = evaluate_cv_predictions(
        decision_dates=sp500_sub.decision_dates,
        cohort_ids=sp500_sub.cohorts,
        issuer_ids=sp500_sub.security_ids,
        predictions=q_scores,
        forward_returns=sp500_sub.forward_returns,
        spy_returns=sp500_sub.spy_returns,
        top_k=top_k,
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
        fold_labels=q_tb_lbls.tolist(),
    )
    q_iss_rep = evaluate_cv_predictions(
        decision_dates=sp500_sub.decision_dates,
        cohort_ids=sp500_sub.cohorts,
        issuer_ids=sp500_sub.security_ids,
        predictions=q_scores,
        forward_returns=sp500_sub.forward_returns,
        spy_returns=sp500_sub.spy_returns,
        top_k=top_k,
        min_stocks_per_date=min_stocks_per_date,
        newey_west_lag=newey_west_lag,
        fold_labels=q_iss_lbls.tolist(),
    )
    q_sha = compute_feature_contract_sha256(EARNINGS_DAY1_SUE_COMPOSITE_FEATURES, cohort_vocabulary=None)
    outcomes["sp500_day1_sue_quality_gated"] = ModelCVOutcome(
        model_name="sp500_day1_sue_quality_gated",
        feature_names=EARNINGS_DAY1_SUE_COMPOSITE_FEATURES,
        cohort_vocabulary=None,
        feature_contract_sha256=q_sha,
        oos_time_block_scores=q_scores.copy(),
        oos_unseen_issuer_scores=q_scores.copy(),
        fold_time_block=q_tb_lbls,
        fold_unseen_issuer=q_iss_lbls,
        time_block_report=q_tb_rep,
        unseen_issuer_report=q_iss_rep,
        fitted_estimator=q_est,
        feature_matrix=comp_ranked,
    )

    extension_summary: dict[str, Any] = {"included": False}
    if extension_dataset is not None and extension_dataset.n_rows >= n_splits:
        ext_out = _run_one(
            extension_dataset,
            "sp500_gap_ridge_post_may_2024_extension",
            extension_dataset.gap_features,
            extension_dataset.gap_feature_names,
            None,
            gap_sha,
        )
        combined_sp500 = _concat_earnings_datasets(sp500_sub, extension_dataset)
        comb_out = _run_one(
            combined_sp500,
            "sp500_gap_ridge_combined_2019_2026",
            combined_sp500.gap_features,
            combined_sp500.gap_feature_names,
            None,
            gap_sha,
        )
        extension_summary = {
            "included": True,
            "post_may_2024_only": {
                "rows": extension_dataset.n_rows,
                "first_entry_date": min(extension_dataset.entry_dates),
                "last_exit_date": max(extension_dataset.exit_dates),
                "time_block_cv": ext_out.time_block_report.to_dict(),
                "unseen_issuer_cv": ext_out.unseen_issuer_report.to_dict(),
            },
            "combined_2019_2026": {
                "rows": combined_sp500.n_rows,
                "first_entry_date": min(combined_sp500.entry_dates),
                "last_exit_date": max(combined_sp500.exit_dates),
                "time_block_cv": comb_out.time_block_report.to_dict(),
                "unseen_issuer_cv": comb_out.unseen_issuer_report.to_dict(),
            },
        }

    return outcomes, extension_summary


__all__ = ["run_earnings_ablation"]
