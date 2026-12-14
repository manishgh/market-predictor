"""End-to-end three-cohort development training, CV, portfolio evaluation, and bundle runner."""

from __future__ import annotations

import gc
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from market_predictor.cohorts.training.cohort_portfolios import (
    evaluate_cross_sectional_portfolios,
    evaluate_earnings_portfolios,
)
from market_predictor.cohorts.training.contracts import (
    CBOE_VOL_INDICES_PATH,
    COMMAND_NAME,
    DEFAULT_REPORT_DIR,
    EARNINGS_HORIZON_SESSIONS,
    HISTORICAL_EARNINGS_PATH,
    NOVEMBER_EXTENSION_EARNINGS_PATH,
    PRIMARY_DECISION_START,
    PRIMARY_HORIZON_SESSIONS,
    SECONDARY_HORIZON_SESSIONS,
    _session_date_objects,
    _session_iso_strings,
)
from market_predictor.cohorts.training.cross_sectional_dataset import (
    build_cross_sectional_dataset_from_panel,
)
from market_predictor.cohorts.training.cross_sectional_fitters import (
    _select_best_model_for_cohort,
    run_cross_sectional_ablation,
)
from market_predictor.cohorts.training.earnings_dataset import build_earnings_dataset_from_sources
from market_predictor.cohorts.training.earnings_fitters import run_earnings_ablation
from market_predictor.cohorts.training.macro_shield_loader import load_macro_2of3_stress_dates
from market_predictor.cohorts.training.portfolio_evaluation import evaluate_cohort_acceptance_gates
from market_predictor.cohorts.training.report_writer import (
    build_three_cohort_bundle_payloads,
    write_training_report_and_trial_log,
)
from market_predictor.cohorts.training.short_interest_guard_loader import load_causal_midcap_dtc_veto_keys
from market_predictor.cohorts.training.source_loaders import (
    _build_pit_ticker_lookup,
    _load_documentary_settlements,
    _load_sec_filings_and_8k_maps,
    _load_submissions_meta_map,
    _load_vix_backwardation_dates,
    _make_company_facts_loader,
)
from market_predictor.cohorts.training.wider_panel_loader import (
    WIDER_UNIVERSE_DIRECTORY,
    load_wider_universe_data,
)
from market_predictor.core.runtime_memory import guard
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.evidence.trial_log import git_identity
from market_predictor.features.panel import DEFAULT_DEVELOPMENT_END, check_development_end
from market_predictor.heavy_jobs import heavy_job_lease, heavy_job_runtime_dir
from market_predictor.modeling.bundles import (
    DEFAULT_BUNDLE_DIR,
    verify_three_cohort_bundle,
    write_three_cohort_bundle,
)
from market_predictor.modeling.estimators import (
    DEFAULT_HGBR_MIN_SAMPLES_LEAF,
    MODEL_RANDOM_STATE,
)
from market_predictor.process_memory import release_unused_process_memory


def run_three_cohort_training(
    *,
    root: Path,
    data_root: Path | None = None,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    development_end: date = DEFAULT_DEVELOPMENT_END,
    decision_start: date = PRIMARY_DECISION_START,
    settlement_ledger_path: Path | None = None,
    corporate_actions_json_path: Path | None = None,
    historical_episodes_path: Path = HISTORICAL_EARNINGS_PATH,
    november_extension_path: Path = NOVEMBER_EXTENSION_EARNINGS_PATH,
    include_post_may2024_earnings_extension: bool = True,
    use_heavy_job_lease: bool = True,
) -> dict[str, Any]:
    """Execute the full real-data three-cohort training, CV, portfolio, and bundle pipeline."""
    check_development_end(development_end, unseal_final_test_period=False)
    paths = EvidencePaths(root, data_root)
    project_root = paths.project_root
    def _abs(p: Path) -> Path:
        return p if p.is_absolute() else project_root / p

    runtime_path = _abs(heavy_job_runtime_dir())
    resolved_bundle_dir = _abs(bundle_dir)
    resolved_report_dir = _abs(report_dir)
    resolved_hist_ep = _abs(historical_episodes_path)
    resolved_ext_ep = _abs(november_extension_path)

    lease_ctx = heavy_job_lease(COMMAND_NAME, runtime_dir=runtime_path) if use_heavy_job_lease else nullcontext()
    with lease_ctx:
        guard("three-cohort training start")

        wider_data = load_wider_universe_data(
            paths,
            development_end=development_end,
            subset="all_top1200",
            unseal_final_test_period=False,
        )
        wider_dir = paths.directory(WIDER_UNIVERSE_DIRECTORY)
        submissions_meta = _load_submissions_meta_map(wider_dir / "submissions_meta.jsonl")
        ticker_lookup = _build_pit_ticker_lookup(wider_dir / "roster_spans.parquet", submissions_meta)
        non8k_path = wider_dir / "wider_non8k_catalysts.parquet"
        filings_by_sid, ev_8k_by_sid = _load_sec_filings_and_8k_maps(
            wider_data.all_8k_events,
            non8k_path,
            development_end=development_end,
        )

        input_hashes = dict(wider_data.input_sha256)
        for key_name, fpath in (
            ("wider_submissions_meta_sha256", wider_dir / "submissions_meta.jsonl"),
            ("wider_non8k_catalysts_sha256", non8k_path),
            ("historical_earnings_episodes_sha256", resolved_hist_ep),
            ("november_extension_earnings_sha256", resolved_ext_ep),
        ):
            if fpath.is_file():
                input_hashes[key_name] = file_sha256(fpath)

        _facts_loader = _make_company_facts_loader(wider_data.company_facts_paths)

        ticker_to_sid: dict[str, str] = {}
        for sid in wider_data.panel.security_ids:
            tk = ticker_lookup(sid, development_end)
            ticker_to_sid.setdefault(tk, sid)
        settlements = _load_documentary_settlements(
            settlement_ledger_path=settlement_ledger_path,
            corporate_actions_json_path=corporate_actions_json_path,
            ticker_to_sid=ticker_to_sid,
        )

        guard("after loading wider_us_universe")
        release_unused_process_memory()
        print(
            f"[three_cohort] Stage 1 loaded wider_us_universe: "
            f"{len(wider_data.panel.sessions)} sessions x {len(wider_data.panel.security_ids)} securities",
            flush=True,
        )

        panel_cache: dict[str, Any] = {}
        cs_21_dataset, cs_21_audit = build_cross_sectional_dataset_from_panel(
            wider_data.panel,
            unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask,
            submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid,
            sec_8k_events_by_sid=ev_8k_by_sid,
            company_facts_loader=_facts_loader,
            ticker_lookup=ticker_lookup,
            horizon_sessions=PRIMARY_HORIZON_SESSIONS,
            decision_start=decision_start,
            precomputed_panel_cache=panel_cache,
        )
        print(f"[three_cohort] Stage 2a built 21d dataset: {len(cs_21_dataset.decision_dates)} rows", flush=True)
        cs_21_outcomes = run_cross_sectional_ablation(
            cs_21_dataset,
            n_splits=5,
            embargo_sessions=PRIMARY_HORIZON_SESSIONS,
            min_stocks_per_date=5,
            top_k=15,
            newey_west_lag=3,
            hgbr_min_samples_leaf=DEFAULT_HGBR_MIN_SAMPLES_LEAF,
            random_state=MODEL_RANDOM_STATE,
        )
        guard("after 21-session cross-sectional ablation")
        release_unused_process_memory()
        print("[three_cohort] Stage 2a finished 21d CV ablation", flush=True)

        cs_10_dataset, cs_10_audit = build_cross_sectional_dataset_from_panel(
            wider_data.panel,
            unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask,
            submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid,
            sec_8k_events_by_sid=ev_8k_by_sid,
            company_facts_loader=_facts_loader,
            ticker_lookup=ticker_lookup,
            horizon_sessions=SECONDARY_HORIZON_SESSIONS,
            decision_start=decision_start,
            precomputed_panel_cache=panel_cache,
        )
        panel_cache.clear()
        gc.collect()
        print(f"[three_cohort] Stage 2b built 10d dataset: {len(cs_10_dataset.decision_dates)} rows", flush=True)
        cs_10_outcomes = run_cross_sectional_ablation(
            cs_10_dataset,
            n_splits=5,
            embargo_sessions=SECONDARY_HORIZON_SESSIONS,
            min_stocks_per_date=5,
            top_k=15,
            newey_west_lag=5,
            hgbr_min_samples_leaf=DEFAULT_HGBR_MIN_SAMPLES_LEAF,
            random_state=MODEL_RANDOM_STATE,
        )
        guard("after 10-session cross-sectional ablation")
        release_unused_process_memory()
        print("[three_cohort] Stage 2b finished 10d CV ablation", flush=True)

        model_order = (
            "stage2_bn_sec_ridge",
            "stage2_bn_sec_hgbr",
            "stage1_beta_neutral",
            "hgbr_pooled_sec_content",
            "ridge_sec_content",
            "ridge_base",
            "equal_rank_24",
        )
        best_sp500 = (
            cs_21_outcomes["sp500_continuous_momentum_two_signal"]
            if "sp500_continuous_momentum_two_signal" in cs_21_outcomes
            else _select_best_model_for_cohort(cs_21_outcomes, "sp500", model_order)
        )
        best_midcap = _select_best_model_for_cohort(cs_21_outcomes, "midcap_liquid", model_order)
        best_pooled = cs_21_outcomes["hgbr_pooled_sec_content"]

        resolved_cboe_path = _abs(CBOE_VOL_INDICES_PATH)
        vix_backwardation_dates, vix_regime_audit = _load_vix_backwardation_dates(
            resolved_cboe_path,
            development_end=development_end,
        )
        if vix_regime_audit.get("sha256") is not None:
            input_hashes["cboe_vol_indices_sha256"] = str(vix_regime_audit["sha256"])

        macro_2of3_dates, macro_2of3_audit = load_macro_2of3_stress_dates(
            project_root,
            _session_date_objects(wider_data.panel.sessions),
            vix_parquet=resolved_cboe_path,
        )
        input_hashes.update(macro_2of3_audit.get("input_sha256", {}))
        macro_park_dates = macro_2of3_dates if bool(macro_2of3_audit.get("available")) else None

        cs_decision_dates = [date.fromisoformat(d) for d in dict.fromkeys(cs_21_dataset.decision_dates)]
        dtc_veto_keys, midcap_dtc_guard_audit = load_causal_midcap_dtc_veto_keys(
            project_root,
            decision_dates=cs_decision_dates,
            max_days_to_cover=10.0,
        )
        input_hashes.update(midcap_dtc_guard_audit.get("input_sha256", {}))
        midcap_dtc_vetos = dtc_veto_keys if bool(midcap_dtc_guard_audit.get("available")) else None

        all_sessions = _session_iso_strings(wider_data.panel.sessions)
        start_row = int(np.searchsorted(wider_data.panel.sessions, np.datetime64(decision_start, "D"), side="left"))
        sim_sessions = all_sessions[start_row:]
        sim_spy_close = wider_data.panel.spy_close[start_row:].astype(np.float64)
        sim_close = wider_data.panel.close[start_row:, :].astype(np.float64)

        sp500_mask = np.asarray([c == "sp500" for c in cs_21_dataset.cohorts], dtype=bool)
        mid2b_mask = np.asarray([c == "midcap_liquid" for c in cs_21_dataset.cohorts], dtype=bool)
        mid5b_mask = cs_21_dataset.midcap_5b_eligible

        portfolios = evaluate_cross_sectional_portfolios(
            sim_sessions=sim_sessions,
            sim_spy_close=sim_spy_close,
            security_ids=wider_data.panel.security_ids,
            sim_close=sim_close,
            cs_21_dataset=cs_21_dataset,
            best_sp500=best_sp500,
            best_midcap=best_midcap,
            best_pooled=best_pooled,
            sp500_mask=sp500_mask,
            mid2b_mask=mid2b_mask,
            mid5b_mask=mid5b_mask,
            settlements=settlements,
            vix_backwardation_dates=vix_backwardation_dates,
            macro_2of3_stress_dates=macro_park_dates,
            midcap_dtc_veto_keys=midcap_dtc_vetos,
        )
        guard("after cross-sectional funded portfolios")
        release_unused_process_memory()

        earn_dev_dataset, earn_ext_dataset, earn_audit = build_earnings_dataset_from_sources(
            wider_data.panel,
            unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask,
            submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid,
            releases_202=wider_data.releases_202,
            company_facts_loader=_facts_loader,
            ticker_lookup=ticker_lookup,
            historical_episodes_path=resolved_hist_ep,
            november_extension_path=resolved_ext_ep,
            include_post_may2024_extension=include_post_may2024_earnings_extension,
            decision_start=decision_start,
            horizon_sessions=EARNINGS_HORIZON_SESSIONS,
        )
        earn_outcomes, earn_ext_summary = run_earnings_ablation(
            earn_dev_dataset,
            extension_dataset=earn_ext_dataset,
            n_splits=5,
            embargo_sessions=EARNINGS_HORIZON_SESSIONS,
            min_stocks_per_date=2,
            top_k=5,
            newey_west_lag=5,
        )
        best_earnings = earn_outcomes["pooled_sp500_midcap_earnings"]

        portfolios.update(
            evaluate_earnings_portfolios(
                sim_sessions=sim_sessions,
                sim_spy_close=sim_spy_close,
                security_ids=wider_data.panel.security_ids,
                sim_close=sim_close,
                earn_dev_dataset=earn_dev_dataset,
                best_earnings=best_earnings,
                settlements=settlements,
            )
        )
        guard("after earnings ablation and portfolios")
        release_unused_process_memory()

        mc_gate_opts = ("core_70_spy_30_midcap_buffered_macro_2of3_dtc_veto", "core_70_spy_30_midcap_buffered_macro_2of3_shield")
        midcap_gate_key = next((k for k in mc_gate_opts if k in portfolios), "core_70_spy_30_midcap_buffered_vix_shield")
        acceptance_gates = {
            "sp500": evaluate_cohort_acceptance_gates(
                cohort="sp500",
                time_block_slice=best_sp500.time_block_report.get_slice("sp500"),
                unseen_issuer_slice=best_sp500.unseen_issuer_report.get_slice("sp500"),
                portfolio_audit=portfolios["core_70_spy_30_sp500_buffered_vix_shield"],
            ),
            "midcap_liquid": evaluate_cohort_acceptance_gates(
                cohort="midcap_liquid",
                time_block_slice=best_midcap.time_block_report.get_slice("midcap_liquid"),
                unseen_issuer_slice=best_midcap.unseen_issuer_report.get_slice("midcap_liquid"),
                portfolio_audit=portfolios[midcap_gate_key],
            ),
            "catalyst_earnings": evaluate_cohort_acceptance_gates(
                cohort="catalyst_earnings",
                time_block_slice=best_earnings.time_block_report.overall,
                unseen_issuer_slice=best_earnings.unseen_issuer_report.overall,
                portfolio_audit=portfolios["core_70_spy_30_earnings_sleeve"],
            ),
        }

        cohort_payloads = build_three_cohort_bundle_payloads(
            cs_21_dataset=cs_21_dataset,
            earn_dev_dataset=earn_dev_dataset,
            best_sp500=best_sp500,
            best_midcap=best_midcap,
            best_earnings=best_earnings,
            sp500_mask=sp500_mask,
            mid2b_mask=mid2b_mask,
            portfolios=portfolios,
            acceptance_gates=acceptance_gates,
            decision_start=decision_start,
            development_end=development_end,
            midcap_portfolio_key=midcap_gate_key,
        )

        git_info = git_identity(project_root)
        bundle_manifest = write_three_cohort_bundle(
            bundle_dir=resolved_bundle_dir,
            cohort_payloads=cohort_payloads,
            code_commit=git_info.get("commit"),
        )
        verification = verify_three_cohort_bundle(resolved_bundle_dir)

        report = write_training_report_and_trial_log(
            project_root=project_root,
            resolved_bundle_dir=resolved_bundle_dir,
            resolved_report_dir=resolved_report_dir,
            git_info=git_info,
            decision_start=decision_start,
            development_end=development_end,
            cs_21_audit=cs_21_audit,
            cs_10_audit=cs_10_audit,
            earn_audit=earn_audit,
            vix_regime_audit=vix_regime_audit,
            macro_2of3_regime_audit=macro_2of3_audit,
            midcap_finra_dtc_guard_audit=midcap_dtc_guard_audit,
            cs_21_outcomes=cs_21_outcomes,
            cs_10_outcomes=cs_10_outcomes,
            earn_outcomes=earn_outcomes,
            earn_ext_summary=earn_ext_summary,
            portfolios=portfolios,
            acceptance_gates=acceptance_gates,
            bundle_manifest=bundle_manifest,
            verification=verification,
            input_hashes=input_hashes,
        )
        release_unused_process_memory()
        return report


__all__ = ["run_three_cohort_training"]
