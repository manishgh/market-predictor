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
    PRIMARY_MIDCAP_PORTFOLIO_KEY,
    SECONDARY_HORIZON_SESSIONS,
    STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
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
from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_FRED_DIR,
    load_macro_2of3_stress_dates,
)
from market_predictor.cohorts.training.midcap_risk_overlays import (
    build_causal_adverse_filing_exit_keys,
    extract_dataset_decision_atr14_pct,
)
from market_predictor.cohorts.training.portfolio_evaluation import evaluate_cohort_acceptance_gates
from market_predictor.cohorts.training.rate_panel_builder import build_auxiliary_rate_transmission_panel
from market_predictor.cohorts.training.report_writer import (
    build_three_cohort_bundle_payloads,
    write_training_report_and_trial_log,
)
from market_predictor.cohorts.training.short_interest_guard_loader import load_causal_midcap_dtc_guard_sets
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
from market_predictor.evidence.paths import EvidencePaths, resolve_relocatable_path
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
    resolved_bundle_dir = resolve_relocatable_path(project_root, bundle_dir, data_root=data_root)
    resolved_report_dir = _abs(report_dir)
    resolved_hist_ep = _abs(historical_episodes_path)
    resolved_ext_ep = _abs(november_extension_path)
    fred_cand = resolve_relocatable_path(project_root, FREE_FEEDS_MACRO_FRED_DIR, data_root=data_root)
    fred_dir = fred_cand if fred_cand.is_dir() else None

    lease_ctx = heavy_job_lease(COMMAND_NAME, runtime_dir=runtime_path) if use_heavy_job_lease else nullcontext()
    with lease_ctx:
        guard("three-cohort training start")

        wider_data = load_wider_universe_data(
            paths, development_end=development_end, subset="all_top1200", unseal_final_test_period=False,
        )
        wider_dir = paths.directory(WIDER_UNIVERSE_DIRECTORY)
        submissions_meta = _load_submissions_meta_map(wider_dir / "submissions_meta.jsonl")
        ticker_lookup = _build_pit_ticker_lookup(wider_dir / "roster_spans.parquet", submissions_meta)
        non8k_path = wider_dir / "wider_non8k_catalysts.parquet"
        filings_by_sid, ev_8k_by_sid = _load_sec_filings_and_8k_maps(
            wider_data.all_8k_events, non8k_path, development_end=development_end,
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
        if fred_dir is not None and (fred_obs := fred_dir / "fred_macro_observations.parquet").is_file():
            input_hashes["fred_macro_observations_sha256"] = file_sha256(fred_obs)

        default_settlement = _abs(Path("configs/runs/sec_documentary_settlements.json"))
        resolved_settlement = (
            _abs(settlement_ledger_path)
            if settlement_ledger_path is not None
            else (default_settlement if default_settlement.is_file() else None)
        )
        resolved_corp_actions = _abs(corporate_actions_json_path) if corporate_actions_json_path is not None else None
        if resolved_settlement is not None and resolved_settlement.is_file():
            input_hashes["settlement_ledger_sha256"] = file_sha256(resolved_settlement)

        _facts_loader = _make_company_facts_loader(wider_data.company_facts_paths)
        ticker_to_sid: dict[str, str] = {}
        for sid in wider_data.panel.security_ids:
            ticker_to_sid.setdefault(ticker_lookup(sid, development_end), sid)
        settlements = _load_documentary_settlements(
            settlement_ledger_path=resolved_settlement,
            corporate_actions_json_path=resolved_corp_actions,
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
        def _build_cs(horizon: int) -> tuple[Any, dict[str, Any]]:
            return build_cross_sectional_dataset_from_panel(
                wider_data.panel, unadjusted_close=wider_data.unadjusted_close,
                sp500_member_mask=wider_data.sp500_member_mask, submissions_meta=submissions_meta,
                sec_filings_by_sid=filings_by_sid, sec_8k_events_by_sid=ev_8k_by_sid,
                company_facts_loader=_facts_loader, ticker_lookup=ticker_lookup,
                horizon_sessions=horizon, decision_start=decision_start,
                precomputed_panel_cache=panel_cache, fred_dir=fred_dir,
            )

        def _build_aux_rate(horizon: int) -> Any:
            return build_auxiliary_rate_transmission_panel(
                wider_data.panel, unadjusted_close=wider_data.unadjusted_close,
                sp500_member_mask=wider_data.sp500_member_mask, company_facts_loader=_facts_loader,
                fred_dir=fred_dir, precomputed_panel_cache=panel_cache, horizon_sessions=horizon,
            )

        cs_21_dataset, cs_21_audit = _build_cs(PRIMARY_HORIZON_SESSIONS)
        aux_21_rate = _build_aux_rate(PRIMARY_HORIZON_SESSIONS)
        print(f"[three_cohort] Stage 2a built 21d dataset: {len(cs_21_dataset.decision_dates)} rows", flush=True)
        cs_10_dataset, cs_10_audit = _build_cs(SECONDARY_HORIZON_SESSIONS)
        aux_10_rate = _build_aux_rate(SECONDARY_HORIZON_SESSIONS)
        panel_cache.clear()
        gc.collect()
        release_unused_process_memory()
        guard("after building 21d and 10d cross-sectional datasets")
        print(f"[three_cohort] Stage 2b built 10d dataset: {len(cs_10_dataset.decision_dates)} rows", flush=True)

        cs_21_outcomes = run_cross_sectional_ablation(
            cs_21_dataset, n_splits=5, embargo_sessions=PRIMARY_HORIZON_SESSIONS,
            min_stocks_per_date=5, top_k=15, newey_west_lag=3,
            hgbr_min_samples_leaf=DEFAULT_HGBR_MIN_SAMPLES_LEAF, random_state=MODEL_RANDOM_STATE,
            auxiliary_rate_panel=aux_21_rate,
        )
        del aux_21_rate
        gc.collect()
        release_unused_process_memory()
        guard("after 21-session cross-sectional ablation")
        print("[three_cohort] Stage 2a finished 21d CV ablation", flush=True)

        cs_10_outcomes = run_cross_sectional_ablation(
            cs_10_dataset, n_splits=5, embargo_sessions=SECONDARY_HORIZON_SESSIONS,
            min_stocks_per_date=5, top_k=15, newey_west_lag=5,
            hgbr_min_samples_leaf=DEFAULT_HGBR_MIN_SAMPLES_LEAF, random_state=MODEL_RANDOM_STATE,
            auxiliary_rate_panel=aux_10_rate,
        )
        del aux_10_rate
        gc.collect()
        release_unused_process_memory()
        guard("after 10-session cross-sectional ablation")
        print("[three_cohort] Stage 2b finished 10d CV ablation", flush=True)

        model_order = (
            "stage2_bn_sec_ridge", "stage2_bn_sec_hgbr", "stage1_beta_neutral",
            "hgbr_pooled_sec_content", "ridge_sec_content", "ridge_base", "equal_rank_24",
        )
        best_sp500 = (
            cs_21_outcomes["sp500_continuous_momentum_two_signal"]
            if "sp500_continuous_momentum_two_signal" in cs_21_outcomes
            else _select_best_model_for_cohort(cs_21_outcomes, "sp500", model_order)
        )
        best_midcap = _select_best_model_for_cohort(cs_21_outcomes, "midcap_liquid", model_order)
        best_pooled = cs_21_outcomes["hgbr_pooled_sec_content"]

        resolved_cboe_path = resolve_relocatable_path(project_root, CBOE_VOL_INDICES_PATH, data_root=data_root)
        vix_backwardation_dates, vix_regime_audit = _load_vix_backwardation_dates(
            resolved_cboe_path, development_end=development_end,
        )
        if vix_regime_audit.get("sha256") is not None:
            input_hashes["cboe_vol_indices_sha256"] = str(vix_regime_audit["sha256"])

        macro_2of3_dates, macro_2of3_audit = load_macro_2of3_stress_dates(
            project_root, _session_date_objects(wider_data.panel.sessions),
            vix_parquet=resolved_cboe_path, data_root=data_root,
        )
        input_hashes.update(macro_2of3_audit.get("input_sha256", {}))
        macro_park_dates = macro_2of3_dates if bool(macro_2of3_audit.get("available")) else None

        cs_decision_dates = [date.fromisoformat(d) for d in dict.fromkeys(cs_21_dataset.decision_dates)]
        dtc_allowed_keys, dtc_veto_keys, midcap_dtc_guard_audit = load_causal_midcap_dtc_guard_sets(
            project_root, decision_dates=cs_decision_dates, max_days_to_cover=10.0, data_root=data_root,
        )
        input_hashes.update(midcap_dtc_guard_audit.get("input_sha256", {}))
        dtc_ok = bool(midcap_dtc_guard_audit.get("available"))
        midcap_dtc_allowed = dtc_allowed_keys if dtc_ok else None
        midcap_dtc_vetos = dtc_veto_keys if dtc_ok else None

        all_sessions = _session_iso_strings(wider_data.panel.sessions)
        start_row = int(np.searchsorted(wider_data.panel.sessions, np.datetime64(decision_start, "D"), side="left"))
        sim_sessions = all_sessions[start_row:]
        sim_spy_close = wider_data.panel.spy_close[start_row:].astype(np.float64)
        sim_close = wider_data.panel.close[start_row:, :].astype(np.float64)

        cs_start_iso = cs_21_dataset.entry_dates[0] if cs_21_dataset.entry_dates else decision_start.isoformat()
        cs_row = int(np.searchsorted(wider_data.panel.sessions, np.datetime64(cs_start_iso, "D"), side="left"))
        sim_open = wider_data.panel.open[start_row:, :].astype(np.float64)
        raw_close = wider_data.unadjusted_close[start_row:, :]
        valid_px = (
            np.isfinite(sim_open) & np.isfinite(sim_close) & np.isfinite(raw_close)
            & (sim_open > 0.0) & (sim_close > 0.0) & (raw_close > 0.0)
        )
        # Share the same execution matrix between cohorts. Never substitute a
        # closing price for an unavailable opening settlement basis.
        sim_unadj_exec = np.full_like(sim_open, np.nan)
        np.divide(raw_close, sim_close, out=sim_unadj_exec, where=valid_px)
        np.multiply(sim_unadj_exec, sim_open, out=sim_unadj_exec, where=valid_px)
        del valid_px, raw_close
        cs_slice = slice(cs_row - start_row, None)

        sp500_mask = np.asarray([c == "sp500" for c in cs_21_dataset.cohorts], dtype=bool)
        mid2b_mask = np.asarray([c == "midcap_liquid" for c in cs_21_dataset.cohorts], dtype=bool)
        mid5b_mask = cs_21_dataset.midcap_5b_eligible
        cs_atr14 = extract_dataset_decision_atr14_pct(wider_data.panel, cs_21_dataset)
        adverse_filing_exits = build_causal_adverse_filing_exit_keys(
            wider_data.panel.sessions, sec_filings_by_sid=filings_by_sid, sec_8k_events_by_sid=ev_8k_by_sid,
        )

        portfolios = evaluate_cross_sectional_portfolios(
            sim_sessions=all_sessions[cs_row:], sim_spy_close=wider_data.panel.spy_close[cs_row:].astype(np.float64),
            security_ids=wider_data.panel.security_ids, sim_close=sim_close[cs_slice], cs_21_dataset=cs_21_dataset,
            best_sp500=best_sp500, best_midcap=best_midcap, best_pooled=best_pooled,
            sp500_mask=sp500_mask, mid2b_mask=mid2b_mask, mid5b_mask=mid5b_mask,
            settlements=settlements, vix_backwardation_dates=vix_backwardation_dates,
            macro_2of3_stress_dates=macro_park_dates, midcap_dtc_veto_keys=midcap_dtc_vetos,
            midcap_dtc_allowed_keys=midcap_dtc_allowed, sim_open=sim_open[cs_slice],
            sim_spy_open=wider_data.panel.spy_open[cs_row:].astype(np.float64),
            sim_unadjusted_prices=sim_unadj_exec[cs_slice], decision_atr14_pcts=cs_atr14,
            adverse_filing_exit_keys=adverse_filing_exits,
        )
        gc.collect()
        release_unused_process_memory()
        guard("after cross-sectional funded portfolios")

        earn_dev_dataset, earn_ext_dataset, earn_audit = build_earnings_dataset_from_sources(
            wider_data.panel, unadjusted_close=wider_data.unadjusted_close,
            sp500_member_mask=wider_data.sp500_member_mask, submissions_meta=submissions_meta,
            sec_filings_by_sid=filings_by_sid, releases_202=wider_data.releases_202,
            company_facts_loader=_facts_loader, ticker_lookup=ticker_lookup,
            historical_episodes_path=resolved_hist_ep, november_extension_path=resolved_ext_ep,
            include_post_may2024_extension=include_post_may2024_earnings_extension,
            decision_start=decision_start, horizon_sessions=EARNINGS_HORIZON_SESSIONS,
        )
        earn_outcomes, earn_ext_summary = run_earnings_ablation(
            earn_dev_dataset, extension_dataset=earn_ext_dataset, n_splits=5,
            embargo_sessions=EARNINGS_HORIZON_SESSIONS, min_stocks_per_date=2, top_k=5, newey_west_lag=5,
        )
        best_earnings = earn_outcomes["pooled_sp500_midcap_earnings"]
        portfolios.update(
            evaluate_earnings_portfolios(
                sim_sessions=sim_sessions, sim_spy_close=sim_spy_close,
                security_ids=wider_data.panel.security_ids, sim_close=sim_close,
                earn_dev_dataset=earn_dev_dataset, best_earnings=best_earnings, settlements=settlements,
                sim_open=sim_open, sim_spy_open=wider_data.panel.spy_open[start_row:].astype(np.float64),
                sim_unadjusted_prices=sim_unadj_exec,
            )
        )
        gc.collect()
        release_unused_process_memory()
        del sim_open, sim_close, sim_unadj_exec
        guard("after earnings ablation and portfolios")

        sp_wf = None if best_sp500.walk_forward_report is None else best_sp500.walk_forward_report.get_slice("sp500")
        mc_wf = None if best_midcap.walk_forward_report is None else best_midcap.walk_forward_report.get_slice("midcap_liquid")
        ea_wf = None if best_earnings.walk_forward_report is None else best_earnings.walk_forward_report.overall
        acceptance_gates = {
            "sp500": evaluate_cohort_acceptance_gates(
                cohort="sp500", time_block_slice=best_sp500.time_block_report.get_slice("sp500"),
                unseen_issuer_slice=best_sp500.unseen_issuer_report.get_slice("sp500"), walk_forward_slice=sp_wf,
                portfolio_audit=portfolios.get("core_70_spy_30_sp500_buffered_vix_shield"),
                policy_key="core_70_spy_30_sp500_buffered_vix_shield",
            ),
            "midcap_liquid": evaluate_cohort_acceptance_gates(
                cohort="midcap_liquid", time_block_slice=best_midcap.time_block_report.get_slice("midcap_liquid"),
                unseen_issuer_slice=best_midcap.unseen_issuer_report.get_slice("midcap_liquid"), walk_forward_slice=mc_wf,
                portfolio_audit=portfolios.get(PRIMARY_MIDCAP_PORTFOLIO_KEY),
                stress_portfolio_audit=portfolios.get(STRESS_25BPS_MIDCAP_PORTFOLIO_KEY),
                policy_key=PRIMARY_MIDCAP_PORTFOLIO_KEY, stress_policy_key=STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
            ),
            "catalyst_earnings": evaluate_cohort_acceptance_gates(
                cohort="catalyst_earnings", time_block_slice=best_earnings.time_block_report.overall,
                unseen_issuer_slice=best_earnings.unseen_issuer_report.overall, walk_forward_slice=ea_wf,
                portfolio_audit=portfolios.get("core_70_spy_30_earnings_sleeve"),
                policy_key="core_70_spy_30_earnings_sleeve",
            ),
        }

        cohort_payloads = build_three_cohort_bundle_payloads(
            cs_21_dataset=cs_21_dataset, earn_dev_dataset=earn_dev_dataset,
            best_sp500=best_sp500, best_midcap=best_midcap, best_earnings=best_earnings,
            sp500_mask=sp500_mask, mid2b_mask=mid2b_mask, portfolios=portfolios,
            acceptance_gates=acceptance_gates, decision_start=decision_start, development_end=development_end,
            midcap_portfolio_key=PRIMARY_MIDCAP_PORTFOLIO_KEY,
            midcap_stress_portfolio_key=STRESS_25BPS_MIDCAP_PORTFOLIO_KEY,
        )

        git_info = git_identity(project_root)
        bundle_manifest = write_three_cohort_bundle(
            bundle_dir=resolved_bundle_dir, cohort_payloads=cohort_payloads, code_commit=git_info.get("commit"),
        )
        verification = verify_three_cohort_bundle(resolved_bundle_dir)

        report = write_training_report_and_trial_log(
            project_root=project_root, resolved_bundle_dir=resolved_bundle_dir,
            resolved_report_dir=resolved_report_dir, git_info=git_info,
            decision_start=decision_start, development_end=development_end,
            cs_21_audit=cs_21_audit, cs_10_audit=cs_10_audit, earn_audit=earn_audit,
            vix_regime_audit=vix_regime_audit, macro_2of3_regime_audit=macro_2of3_audit,
            midcap_finra_dtc_guard_audit=midcap_dtc_guard_audit,
            cs_21_outcomes=cs_21_outcomes, cs_10_outcomes=cs_10_outcomes,
            earn_outcomes=earn_outcomes, earn_ext_summary=earn_ext_summary,
            portfolios=portfolios, acceptance_gates=acceptance_gates,
            bundle_manifest=bundle_manifest, verification=verification,
            input_hashes=input_hashes, data_root=data_root,
        )
        release_unused_process_memory()
        return report


__all__ = ["run_three_cohort_training"]
