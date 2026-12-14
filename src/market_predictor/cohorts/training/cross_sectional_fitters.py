"""Controlled cross-sectional ablation on Purged K-Fold, Unseen-Issuer, and Walk-Forward CV."""

from __future__ import annotations

from typing import Any

import numpy as np

from market_predictor.cohorts.training.contracts import (
    STAGE2_RIDGE_ALPHA,
    AuxiliaryRatePanel,
    CrossSectionalDataset,
    FloatArray,
    IntArray,
    ModelCVOutcome,
)
from market_predictor.cohorts.training.estimator_factories import (
    _fit_predict_folds,
    _fit_predict_stage2_folds,
    _make_hgbr_estimator,
    _make_ridge_pipeline,
    _select_best_model_for_cohort,
)
from market_predictor.features.signals import (
    CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS,
    ContinuousMomentumTwoSignalEstimator,
)
from market_predictor.features.technical import predictors
from market_predictor.modeling.bundles import (
    THREE_COHORT_NAMES,
    compute_feature_contract_sha256,
)
from market_predictor.modeling.estimators import (
    DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    MODEL_RANDOM_STATE,
    NanSafeHistGradientBoostingRegressor,
    Stage2ResidualEstimator,
    ZeroFitBaselineEstimator,
    _FitPredictEstimator,
    compute_cross_sectional_rank_target,
    compute_factor_neutral_rank_target,
)
from market_predictor.modeling.purged_cv import (
    CohortEvaluationSlice,
    build_pooled_cohort_features,
    evaluate_cv_predictions,
    generate_expanding_walk_forward_splits,
    generate_issuer_group_splits,
    generate_purged_time_block_splits,
)


def _evaluate_midcap_5b_slice(
    dataset: CrossSectionalDataset,
    scores: FloatArray,
    fold_labels: IntArray,
    *,
    top_k: int,
    min_stocks_per_date: int,
    newey_west_lag: int,
) -> CohortEvaluationSlice | None:
    idx_5b = np.flatnonzero(dataset.midcap_5b_eligible)
    if idx_5b.size == 0:
        return None
    rep = evaluate_cv_predictions(
        decision_dates=[dataset.decision_dates[int(i)] for i in idx_5b],
        cohort_ids=["midcap_liquid_5b"] * int(idx_5b.size),
        issuer_ids=[dataset.security_ids[int(i)] for i in idx_5b],
        predictions=scores[idx_5b], forward_returns=dataset.forward_returns[idx_5b],
        spy_returns=dataset.spy_returns[idx_5b], equal_rank_24_scores=dataset.equal_rank_24[idx_5b],
        top_k=top_k, min_stocks_per_date=min_stocks_per_date, newey_west_lag=newey_west_lag,
        fold_labels=[int(fold_labels[int(i)]) for i in idx_5b],
    )
    return rep.get_slice("midcap_liquid_5b")


def run_cross_sectional_ablation(
    dataset: CrossSectionalDataset,
    *,
    n_splits: int = 5,
    embargo_sessions: int | None = None,
    min_stocks_per_date: int = 5,
    top_k: int = 15,
    newey_west_lag: int = 3,
    hgbr_min_samples_leaf: int = DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    random_state: int = MODEL_RANDOM_STATE,
    auxiliary_rate_panel: AuxiliaryRatePanel | None = None,
) -> dict[str, ModelCVOutcome]:
    """Run controlled cross-sectional ablation on Purged Time-Block, Unseen-Issuer, and Expanding Walk-Forward CV."""
    if dataset.n_rows == 0:
        raise ValueError("CrossSectionalDataset must be non-empty")

    resolved_embargo = dataset.horizon_sessions if embargo_sessions is None else embargo_sessions
    tb_folds = generate_purged_time_block_splits(
        dataset.entry_dates,
        dataset.exit_dates,
        n_splits=n_splits,
        embargo_sessions=resolved_embargo,
        sessions_calendar=dataset.sessions_calendar,
    )
    wf_folds = generate_expanding_walk_forward_splits(
        dataset.entry_dates,
        dataset.exit_dates,
        n_splits=n_splits,
        embargo_sessions=0,
        sessions_calendar=dataset.sessions_calendar,
        decision_dates=dataset.decision_dates,
    )
    issuer_folds = generate_issuer_group_splits(dataset.security_ids, n_splits=n_splits)

    y_rank = compute_cross_sectional_rank_target(
        dataset.forward_returns,
        dataset.decision_dates,
        dataset.cohorts,
    )

    x_base_pooled, base_names_pooled, base_contract_sha = build_pooled_cohort_features(
        dataset.base_features,
        dataset.base_feature_names,
        log_market_cap=dataset.log_market_cap,
        cohort_ids=dataset.cohorts,
        cohort_vocabulary=THREE_COHORT_NAMES,
    )
    x_full_raw = np.concatenate([dataset.base_features, dataset.sec_features], axis=1)
    full_raw_names = (*dataset.base_feature_names, *dataset.sec_feature_names)
    x_full_pooled, full_names_pooled, full_contract_sha = build_pooled_cohort_features(
        x_full_raw,
        full_raw_names,
        log_market_cap=dataset.log_market_cap,
        cohort_ids=dataset.cohorts,
        cohort_vocabulary=THREE_COHORT_NAMES,
    )

    tb_fold_labels = np.full(dataset.n_rows, -1, dtype=np.int64)
    for tb_f in tb_folds:
        tb_fold_labels[tb_f.val_indices] = int(tb_f.fold_index)
    wf_fold_labels = np.full(dataset.n_rows, -1, dtype=np.int64)
    for wf_f in wf_folds:
        wf_fold_labels[wf_f.val_indices] = int(wf_f.fold_index)
    iss_fold_labels = np.full(dataset.n_rows, -1, dtype=np.int64)
    for iss_f in issuer_folds:
        iss_fold_labels[iss_f.val_indices] = int(iss_f.fold_index)

    def _mask_wf_scores(full_scores: FloatArray) -> FloatArray:
        masked = np.full(dataset.n_rows, np.nan, dtype=np.float64)
        for wf_f in wf_folds:
            masked[wf_f.val_indices] = full_scores[wf_f.val_indices]
        return masked

    def _eval_rep(scores: FloatArray, lbls: IntArray) -> Any:
        return evaluate_cv_predictions(
            decision_dates=dataset.decision_dates, cohort_ids=dataset.cohorts, issuer_ids=dataset.security_ids,
            predictions=scores, forward_returns=dataset.forward_returns, spy_returns=dataset.spy_returns,
            equal_rank_24_scores=dataset.equal_rank_24, top_k=top_k, min_stocks_per_date=min_stocks_per_date,
            newey_west_lag=newey_west_lag, fold_labels=lbls.tolist(),
        )

    def _package(
        model_name: str, feat_names: tuple[str, ...], cohort_vocab: tuple[str, ...] | None,
        contract_sha: str, tb_scores: FloatArray, iss_scores: FloatArray, wf_scores: FloatArray,
        tb_lbls: IntArray, iss_lbls: IntArray, wf_lbls: IntArray, est: Any, feat_mat: FloatArray,
    ) -> ModelCVOutcome:
        tb_rep, iss_rep, wf_rep = _eval_rep(tb_scores, tb_lbls), _eval_rep(iss_scores, iss_lbls), _eval_rep(wf_scores, wf_lbls)
        m5b_kw: dict[str, Any] = {"top_k": top_k, "min_stocks_per_date": min_stocks_per_date, "newey_west_lag": newey_west_lag}
        m5b_tb = _evaluate_midcap_5b_slice(dataset, tb_scores, tb_lbls, **m5b_kw)
        m5b_iss = _evaluate_midcap_5b_slice(dataset, iss_scores, iss_lbls, **m5b_kw)
        m5b_wf = _evaluate_midcap_5b_slice(dataset, wf_scores, wf_lbls, **m5b_kw)
        return ModelCVOutcome(
            model_name=model_name, feature_names=feat_names, cohort_vocabulary=cohort_vocab,
            feature_contract_sha256=contract_sha, oos_time_block_scores=tb_scores, oos_unseen_issuer_scores=iss_scores,
            fold_time_block=tb_lbls, fold_unseen_issuer=iss_lbls, time_block_report=tb_rep, unseen_issuer_report=iss_rep,
            midcap_5b_time_block_slice=m5b_tb, midcap_5b_unseen_issuer_slice=m5b_iss, oos_walk_forward_scores=wf_scores,
            fold_walk_forward=wf_lbls, walk_forward_report=wf_rep, midcap_5b_walk_forward_slice=m5b_wf,
            fitted_estimator=est, feature_matrix=feat_mat,
        )

    outcomes: dict[str, ModelCVOutcome] = {}

    eq_feat_names = tuple(f"px_{n}" for n in predictors.PREDICTOR_NAMES) + ("quality_slow",)
    eq_col_idx = [dataset.base_feature_names.index(n) for n in eq_feat_names]
    eq_mat = dataset.base_features[:, eq_col_idx]
    eq_sha = compute_feature_contract_sha256(eq_feat_names, cohort_vocabulary=None)
    outcomes["equal_rank_24"] = _package(
        "equal_rank_24", eq_feat_names, None, eq_sha, dataset.equal_rank_24.copy(), dataset.equal_rank_24.copy(),
        _mask_wf_scores(dataset.equal_rank_24), tb_fold_labels.copy(), iss_fold_labels.copy(), wf_fold_labels.copy(),
        ZeroFitBaselineEstimator(feature_names=eq_feat_names, random_state=random_state), eq_mat,
    )

    def _rank_target_for_indices(idx: IntArray) -> FloatArray:
        return compute_cross_sectional_rank_target(
            dataset.forward_returns[idx],
            [dataset.decision_dates[int(i)] for i in idx],
            [dataset.cohorts[int(i)] for i in idx],
        )

    tb_rb, tb_rb_lbl, rb_est = _fit_predict_folds(
        x_base_pooled, y_rank, tb_folds, _make_ridge_pipeline, train_target_builder=_rank_target_for_indices
    )
    iss_rb, iss_rb_lbl, _ = _fit_predict_folds(
        x_base_pooled, y_rank, issuer_folds, _make_ridge_pipeline, train_target_builder=_rank_target_for_indices
    )
    wf_rb, wf_rb_lbl, _ = _fit_predict_folds(
        x_base_pooled, y_rank, wf_folds, _make_ridge_pipeline, train_target_builder=_rank_target_for_indices
    )
    outcomes["ridge_base"] = _package(
        "ridge_base", base_names_pooled, THREE_COHORT_NAMES, base_contract_sha,
        tb_rb, iss_rb, wf_rb, tb_rb_lbl, iss_rb_lbl, wf_rb_lbl, rb_est, x_base_pooled,
    )

    tb_rs, tb_rs_lbl, rs_est = _fit_predict_folds(
        x_full_pooled, y_rank, tb_folds, _make_ridge_pipeline, train_target_builder=_rank_target_for_indices
    )
    iss_rs, iss_rs_lbl, _ = _fit_predict_folds(
        x_full_pooled, y_rank, issuer_folds, _make_ridge_pipeline, train_target_builder=_rank_target_for_indices
    )
    wf_rs, wf_rs_lbl, _ = _fit_predict_folds(
        x_full_pooled, y_rank, wf_folds, _make_ridge_pipeline, train_target_builder=_rank_target_for_indices
    )
    outcomes["ridge_sec_content"] = _package(
        "ridge_sec_content", full_names_pooled, THREE_COHORT_NAMES, full_contract_sha,
        tb_rs, iss_rs, wf_rs, tb_rs_lbl, iss_rs_lbl, wf_rs_lbl, rs_est, x_full_pooled,
    )

    def _hgbr_factory() -> _FitPredictEstimator:
        return _make_hgbr_estimator(min_samples_leaf=hgbr_min_samples_leaf, random_state=random_state)

    tb_hb, tb_hb_lbl, hb_est = _fit_predict_folds(
        x_full_pooled, y_rank, tb_folds, _hgbr_factory, train_target_builder=_rank_target_for_indices
    )
    iss_hb, iss_hb_lbl, _ = _fit_predict_folds(
        x_full_pooled, y_rank, issuer_folds, _hgbr_factory, train_target_builder=_rank_target_for_indices
    )
    wf_hb, wf_hb_lbl, _ = _fit_predict_folds(
        x_full_pooled, y_rank, wf_folds, _hgbr_factory, train_target_builder=_rank_target_for_indices
    )
    outcomes["hgbr_pooled_sec_content"] = _package(
        "hgbr_pooled_sec_content", full_names_pooled, THREE_COHORT_NAMES, full_contract_sha,
        tb_hb, iss_hb, wf_hb, tb_hb_lbl, iss_hb_lbl, wf_hb_lbl, hb_est, x_full_pooled,
    )

    beta_vec = dataset.beta_252d if dataset.beta_252d is not None else np.full(dataset.n_rows, np.nan, dtype=np.float64)
    ivol_vec = dataset.idio_vol_60d if dataset.idio_vol_60d is not None else np.full(dataset.n_rows, np.nan, dtype=np.float64)
    stage1_bn = (
        dataset.stage1_beta_neutral.astype(np.float64)
        if dataset.stage1_beta_neutral is not None
        else compute_factor_neutral_rank_target(
            dataset.equal_rank_24, dataset.decision_dates, dataset.cohorts, dataset.sectors, beta_vec, ivol_vec
        )
    )
    y_bn_rank = compute_factor_neutral_rank_target(
        dataset.forward_returns, dataset.decision_dates, dataset.cohorts, dataset.sectors, beta_vec, ivol_vec
    )

    s1_names: tuple[str, ...] = ("stage1_beta_neutral",)
    s1_sha = compute_feature_contract_sha256(s1_names, cohort_vocabulary=None)
    outcomes["stage1_beta_neutral"] = _package(
        "stage1_beta_neutral", s1_names, None, s1_sha,
        stage1_bn.copy(), stage1_bn.copy(), _mask_wf_scores(stage1_bn),
        tb_fold_labels.copy(), iss_fold_labels.copy(), wf_fold_labels.copy(),
        ZeroFitBaselineEstimator(feature_names=s1_names, random_state=random_state),
        stage1_bn.reshape(-1, 1),
    )

    has_rate = dataset.rate_features is not None and dataset.rate_features.shape[1] > 0
    n_sec_cols = len(dataset.sec_feature_names)
    sec_idx = tuple(range(1, 1 + n_sec_cols))
    rate_idx = tuple(range(1 + n_sec_cols, 1 + n_sec_cols + len(dataset.rate_feature_names))) if has_rate else ()
    s2_names = (
        ("stage1_beta_neutral", *dataset.sec_feature_names, *dataset.rate_feature_names)
        if has_rate
        else ("stage1_beta_neutral", *dataset.sec_feature_names)
    )
    x_s2 = (
        np.column_stack([stage1_bn, dataset.sec_features, dataset.rate_features])
        if (has_rate and dataset.rate_features is not None)
        else np.column_stack([stage1_bn, dataset.sec_features])
    )
    s2_sha = compute_feature_contract_sha256(s2_names, cohort_vocabulary=None)
    eff_aux = auxiliary_rate_panel if has_rate else None

    def _s2_ridge_factory() -> Stage2ResidualEstimator:
        return Stage2ResidualEstimator(
            residual_estimator=_make_ridge_pipeline(alpha=STAGE2_RIDGE_ALPHA),
            stage1_feature_index=0,
            residual_feature_indices=sec_idx,
            rate_feature_indices=rate_idx,
            rate_ridge_alpha=50.0,
            rate_blend=1.5,
            feature_names=s2_names,
        )

    def _bn_target_for_indices(idx: IntArray) -> FloatArray:
        return compute_factor_neutral_rank_target(
            dataset.forward_returns[idx], [dataset.decision_dates[int(i)] for i in idx],
            [dataset.cohorts[int(i)] for i in idx], [dataset.sectors[int(i)] for i in idx],
            beta_vec[idx], ivol_vec[idx],
        )

    tb_s2r, tb_s2r_lbl, s2r_est = _fit_predict_stage2_folds(
        x_s2, y_bn_rank, tb_folds, _s2_ridge_factory, dataset=dataset, split_kind="time_block",
        auxiliary_rate_panel=eff_aux, train_target_builder=_bn_target_for_indices,
    )
    iss_s2r, iss_s2r_lbl, _ = _fit_predict_stage2_folds(
        x_s2, y_bn_rank, issuer_folds, _s2_ridge_factory, dataset=dataset, split_kind="unseen_issuer",
        auxiliary_rate_panel=eff_aux, train_target_builder=_bn_target_for_indices,
    )
    wf_s2r, wf_s2r_lbl, _ = _fit_predict_stage2_folds(
        x_s2, y_bn_rank, wf_folds, _s2_ridge_factory, dataset=dataset, split_kind="walk_forward",
        auxiliary_rate_panel=eff_aux, train_target_builder=_bn_target_for_indices,
    )
    outcomes["stage2_bn_sec_ridge"] = _package(
        "stage2_bn_sec_ridge", s2_names, None, s2_sha,
        tb_s2r, iss_s2r, wf_s2r, tb_s2r_lbl, iss_s2r_lbl, wf_s2r_lbl, s2r_est, x_s2,
    )

    s2_hgbr_min_leaf = min(120, max(5, (hgbr_min_samples_leaf * 3) // 2))

    def _s2_hgbr_factory() -> Stage2ResidualEstimator:
        return Stage2ResidualEstimator(
            residual_estimator=NanSafeHistGradientBoostingRegressor(
                max_depth=2, learning_rate=0.03, max_iter=80,
                min_samples_leaf=s2_hgbr_min_leaf, l2_regularization=20.0, random_state=random_state,
            ),
            stage1_feature_index=0, residual_feature_indices=sec_idx,
            rate_feature_indices=rate_idx, rate_ridge_alpha=50.0, rate_blend=1.5, feature_names=s2_names,
        )

    tb_s2h, tb_s2h_lbl, s2h_est = _fit_predict_stage2_folds(
        x_s2, y_bn_rank, tb_folds, _s2_hgbr_factory, dataset=dataset, split_kind="time_block",
        auxiliary_rate_panel=eff_aux, train_target_builder=_bn_target_for_indices,
    )
    iss_s2h, iss_s2h_lbl, _ = _fit_predict_stage2_folds(
        x_s2, y_bn_rank, issuer_folds, _s2_hgbr_factory, dataset=dataset, split_kind="unseen_issuer",
        auxiliary_rate_panel=eff_aux, train_target_builder=_bn_target_for_indices,
    )
    wf_s2h, wf_s2h_lbl, _ = _fit_predict_stage2_folds(
        x_s2, y_bn_rank, wf_folds, _s2_hgbr_factory, dataset=dataset, split_kind="walk_forward",
        auxiliary_rate_panel=eff_aux, train_target_builder=_bn_target_for_indices,
    )
    outcomes["stage2_bn_sec_hgbr"] = _package(
        "stage2_bn_sec_hgbr", s2_names, None, s2_sha,
        tb_s2h, iss_s2h, wf_s2h, tb_s2h_lbl, iss_s2h_lbl, wf_s2h_lbl, s2h_est, x_s2,
    )

    cm_candidate_names = (*CONTINUOUS_MOMENTUM_REQUIRED_COLUMNS, "activist_13d_flag_60d", "sec_8k_202_reaction_21d")
    cm_feat_names = tuple(name for name in cm_candidate_names if name in full_raw_names)
    cm_col_idx = [full_raw_names.index(name) for name in cm_feat_names]
    cm_mat = x_full_raw[:, cm_col_idx]
    cm_sha = compute_feature_contract_sha256(cm_feat_names, cohort_vocabulary=None)

    def _cm_factory() -> _FitPredictEstimator:
        return ContinuousMomentumTwoSignalEstimator(feature_names=cm_feat_names)

    tb_cm, tb_cm_lbl, cm_est = _fit_predict_folds(cm_mat, y_rank, tb_folds, _cm_factory)
    iss_cm, iss_cm_lbl, _ = _fit_predict_folds(cm_mat, y_rank, issuer_folds, _cm_factory)
    wf_cm, wf_cm_lbl, _ = _fit_predict_folds(cm_mat, y_rank, wf_folds, _cm_factory)
    outcomes["sp500_continuous_momentum_two_signal"] = _package(
        "sp500_continuous_momentum_two_signal", cm_feat_names, None, cm_sha,
        tb_cm, iss_cm, wf_cm, tb_cm_lbl, iss_cm_lbl, wf_cm_lbl, cm_est, cm_mat,
    )

    return outcomes


__all__ = [
    "_evaluate_midcap_5b_slice",
    "_fit_predict_folds",
    "_make_hgbr_estimator",
    "_make_ridge_pipeline",
    "_select_best_model_for_cohort",
    "run_cross_sectional_ablation",
]
