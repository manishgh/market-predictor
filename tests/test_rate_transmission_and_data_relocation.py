"""Causality, future-poison, fold-purging, and data-relocation tests for rate transmission and V-drive paths."""

from __future__ import annotations

import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from market_predictor.cohorts.training import (
    AuxiliaryRatePanel,
    build_auxiliary_rate_transmission_panel,
    build_cross_sectional_dataset_from_panel,
    run_cross_sectional_ablation,
)
from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.evidence.paths import (
    EvidencePaths,
    resolve_default_data_root,
    resolve_relocatable_path,
)
from market_predictor.features.macro_regime import (
    RATE_TRANSMISSION_FEATURE_NAMES,
    compute_rate_transmission_matrix_for_rows,
    extract_issuer_rate_balance_sheet_timeline,
    load_causal_fred_rate_panel,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.modeling.estimators import Stage2ResidualEstimator


def _xnys_sessions(start: date, count: int) -> tuple[date, ...]:
    cal = get_xnys_calendar()
    raw = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(start + timedelta(days=int(count * 1.7) + 30)))
    return tuple(pd.Timestamp(ts).date() for ts in raw[:count])


def _write_fred_parquet(fred_dir: Path, sessions: tuple[date, ...], *, poison_after: date | None = None) -> None:
    fred_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for idx, avail_day in enumerate(sessions):
        mult = 80.0 if (poison_after is not None and avail_day > poison_after) else 1.0
        rows.extend(
            [
                {"series_id": "DFII10", "available_date": avail_day, "value": (0.8 + 0.005 * idx) * mult},
                {"series_id": "T10YIE", "available_date": avail_day, "value": (2.1 + 0.002 * np.sin(idx / 9.0)) * mult},
                {"series_id": "DGS10", "available_date": avail_day, "value": (2.9 + 0.0055 * idx) * mult},
                {"series_id": "DGS2", "available_date": avail_day, "value": (1.5 + 0.006 * idx) * mult},
                {"series_id": "DFF", "available_date": avail_day, "value": (1.2 + 0.004 * idx) * mult},
            ]
        )
    pd.DataFrame(rows).to_parquet(fred_dir / "fred_macro_observations.parquet", index=False)


def _sample_balance_sheet_facts(filed_days: list[date], *, poison_future: date | None = None) -> dict[str, Any]:
    sh, ocf, capex, cash, debt, assets, opinc, intexp = [], [], [], [], [], [], [], []
    for k, fd in enumerate(filed_days):
        pe = fd - timedelta(days=30)
        ps = pe - timedelta(days=89)
        s = 1.0 + 0.05 * k
        sh.append({"filed": fd.isoformat(), "end": pe.isoformat(), "val": 80_000_000.0, "form": "10-Q"})
        ocf.append({"start": ps.isoformat(), "end": pe.isoformat(), "filed": fd.isoformat(), "val": 6.0e7 * s, "form": "10-Q"})
        capex.append({"start": ps.isoformat(), "end": pe.isoformat(), "filed": fd.isoformat(), "val": 1.5e7 * s, "form": "10-Q"})
        cash.append({"end": pe.isoformat(), "filed": fd.isoformat(), "val": 1.2e8 * s, "form": "10-Q"})
        debt.append({"end": pe.isoformat(), "filed": fd.isoformat(), "val": 6.5e8 * s, "form": "10-Q"})
        assets.append({"end": pe.isoformat(), "filed": fd.isoformat(), "val": 2.0e9 * s, "form": "10-Q"})
        opinc.append({"start": ps.isoformat(), "end": pe.isoformat(), "filed": fd.isoformat(), "val": 5.5e7 * s, "form": "10-Q"})
        intexp.append({"start": ps.isoformat(), "end": pe.isoformat(), "filed": fd.isoformat(), "val": 1.1e7 * s, "form": "10-Q"})
    if poison_future is not None:
        pe = poison_future - timedelta(days=5)
        ps = pe - timedelta(days=89)
        debt.append({"end": pe.isoformat(), "filed": poison_future.isoformat(), "val": 9.9e11, "form": "10-Q"})
        intexp.append({"start": ps.isoformat(), "end": pe.isoformat(), "filed": poison_future.isoformat(), "val": 9.9e10, "form": "10-Q"})
    return {
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": sh}}},
            "us-gaap": {
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": ocf}},
                "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": capex}},
                "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": cash}},
                "LongTermDebt": {"units": {"USD": debt}},
                "Assets": {"units": {"USD": assets}},
                "OperatingIncomeLoss": {"units": {"USD": opinc}},
                "InterestExpense": {"units": {"USD": intexp}},
            },
        }
    }


def test_rate_transmission_features_strict_causality_and_window_start_invariance(tmp_path: Path) -> None:
    sessions = _xnys_sessions(date(2021, 1, 4), 260)
    sessions_np = np.asarray([np.datetime64(d, "D") for d in sessions])
    session_isos = tuple(d.isoformat() for d in sessions)
    cutoff_idx = 220
    cutoff_day = sessions[cutoff_idx]

    clean_fred = tmp_path / "fred_clean"
    poison_fred = tmp_path / "fred_poison"
    _write_fred_parquet(clean_fred, sessions)
    _write_fred_parquet(poison_fred, sessions, poison_after=cutoff_day)

    rng = np.random.default_rng(77)
    n_sec = 4
    spy_ret = rng.normal(0.0003, 0.008, size=len(sessions))
    stk_ret = rng.normal(0.0004, 0.015, size=(len(sessions), n_sec))
    close_clean = (50.0 * np.cumprod(1.0 + stk_ret, axis=0)).astype(np.float32)
    close_poison = close_clean.copy()
    close_poison[cutoff_idx + 1 :, :] *= 35.0
    spy_clean = (400.0 * np.cumprod(1.0 + spy_ret)).astype(np.float32)
    spy_poison = spy_clean.copy()
    spy_poison[cutoff_idx + 1 :] *= 35.0

    q_days = [sessions[15], sessions[75], sessions[135], sessions[195]]
    tl_clean = {i: extract_issuer_rate_balance_sheet_timeline(_sample_balance_sheet_facts(q_days)) for i in range(n_sec)}
    tl_poison = {
        i: extract_issuer_rate_balance_sheet_timeline(
            _sample_balance_sheet_facts(q_days, poison_future=sessions[cutoff_idx + 2]),
            max_filed_iso=cutoff_day.isoformat(),
        )
        for i in range(n_sec)
    }
    sids = tuple(f"cik:{i:010d}" for i in range(n_sec))
    panel_clean = ResearchPanel(
        sessions=sessions_np, security_ids=sids, open=close_clean, high=close_clean * 1.01, low=close_clean * 0.99,
        close=close_clean, volume=np.full_like(close_clean, 1_000_000.0), eligible=np.ones(close_clean.shape, dtype=bool),
        sector=np.zeros(close_clean.shape, dtype=np.int16), sector_names=("Industrial",),
        spy_open=spy_clean, spy_close=spy_clean, qqq_open=spy_clean, qqq_close=spy_clean, development_end=sessions[-1],
    )
    panel_poison = ResearchPanel(
        sessions=sessions_np, security_ids=sids, open=close_poison, high=close_poison * 1.01, low=close_poison * 0.99,
        close=close_poison, volume=np.full_like(close_poison, 1_000_000.0), eligible=np.ones(close_poison.shape, dtype=bool),
        sector=np.zeros(close_poison.shape, dtype=np.int16), sector_names=("Industrial",),
        spy_open=spy_poison, spy_close=spy_poison, qqq_open=spy_poison, qqq_close=spy_poison, development_end=sessions[-1],
    )

    p_clean = load_causal_fred_rate_panel(clean_fred, session_isos)
    p_poison = load_causal_fred_rate_panel(poison_fred, session_isos, max_cutoff_iso=cutoff_day.isoformat())
    assert p_clean is not None and p_poison is not None

    row_arr = np.asarray([cutoff_idx], dtype=np.int64)
    mat_clean = compute_rate_transmission_matrix_for_rows(
        panel_clean, sample_rows=row_arr, session_isos=session_isos, fred_panel=p_clean, timelines_by_col=tl_clean,
    )
    mat_poison = compute_rate_transmission_matrix_for_rows(
        panel_poison, sample_rows=row_arr, session_isos=session_isos, fred_panel=p_poison, timelines_by_col=tl_poison,
    )
    assert mat_clean.shape == (1, n_sec, len(RATE_TRANSMISSION_FEATURE_NAMES))
    assert np.isfinite(mat_clean).all()
    np.testing.assert_allclose(mat_clean, mat_poison, rtol=0.0, atol=1e-12)

    # Trailing live sub-window starting at row 60 must produce identical macro rate changes & interactions!
    sub_start = 60
    sub_isos = session_isos[sub_start : cutoff_idx + 1]
    sub_close = close_clean[sub_start : cutoff_idx + 1]
    sub_spy = spy_clean[sub_start : cutoff_idx + 1]
    panel_trailing = ResearchPanel(
        sessions=sessions_np[sub_start : cutoff_idx + 1], security_ids=sids,
        open=sub_close, high=sub_close * 1.01, low=sub_close * 0.99, close=sub_close,
        volume=np.full_like(sub_close, 1_000_000.0), eligible=np.ones(sub_close.shape, dtype=bool),
        sector=np.zeros(sub_close.shape, dtype=np.int16), sector_names=("Industrial",),
        spy_open=sub_spy, spy_close=sub_spy, qqq_open=sub_spy, qqq_close=sub_spy, development_end=cutoff_day,
    )
    p_trailing = load_causal_fred_rate_panel(clean_fred, sub_isos, max_cutoff_iso=cutoff_day.isoformat())
    mat_trailing = compute_rate_transmission_matrix_for_rows(
        panel_trailing, sample_rows=np.asarray([cutoff_idx - sub_start], dtype=np.int64),
        session_isos=sub_isos, fred_panel=p_trailing, timelines_by_col=tl_clean,
    )
    np.testing.assert_allclose(mat_clean, mat_trailing, rtol=0.0, atol=1e-12)


def test_auxiliary_rate_panel_fold_purging_and_stage2_fit(tmp_path: Path) -> None:
    sessions = _xnys_sessions(date(2020, 1, 2), 340)
    sessions_np = np.asarray([np.datetime64(d, "D") for d in sessions])
    fred_dir = tmp_path / "fred"
    _write_fred_parquet(fred_dir, sessions)

    rng = np.random.default_rng(123)
    n_sec = 8
    ciks = [f"{700000 + i:010d}" for i in range(n_sec)]
    sids = tuple(f"cik:{c}" for c in ciks)
    spy_close = (400.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, len(sessions)))).astype(np.float32)
    close = (60.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.014, (len(sessions), n_sec)), axis=0)).astype(np.float32)
    panel = ResearchPanel(
        sessions=sessions_np, security_ids=sids, open=close, high=close * 1.01, low=close * 0.99,
        close=close, volume=np.full_like(close, 1_500_000.0), eligible=np.ones(close.shape, dtype=bool),
        sector=np.zeros(close.shape, dtype=np.int16), sector_names=("Industrial",),
        spy_open=spy_close, spy_close=spy_close, qqq_open=spy_close, qqq_close=spy_close,
        development_end=sessions[-1],
    )
    sp_mask = np.zeros(close.shape, dtype=bool)
    sp_mask[:, :4] = True
    meta = {ciks[i]: {"cik": ciks[i], "name": f"ISSUER {i} CORP", "sic": "3531", "ticker": f"TK{i:02d}"} for i in range(n_sec)}
    q_days = [sessions[15 + 60 * q] for q in range(5)]
    facts = {c: _sample_balance_sheet_facts(q_days) for c in ciks}
    cache: dict[str, Any] = {}

    ds, _ = build_cross_sectional_dataset_from_panel(
        panel, unadjusted_close=close.astype(np.float64), sp500_member_mask=sp_mask,
        submissions_meta=meta, sec_filings_by_sid={}, sec_8k_events_by_sid={},
        company_facts_loader=lambda c: facts.get(c), ticker_lookup=lambda sid, _d: f"TK{sids.index(sid):02d}",
        horizon_sessions=10, decision_start=sessions[255], precomputed_panel_cache=cache, fred_dir=fred_dir,
    )
    aux = build_auxiliary_rate_transmission_panel(
        panel, unadjusted_close=close.astype(np.float64), sp500_member_mask=sp_mask,
        company_facts_loader=lambda c: facts.get(c), fred_dir=fred_dir,
        precomputed_panel_cache=cache, horizon_sessions=10, min_stocks_per_date=3,
    )
    assert isinstance(aux, AuxiliaryRatePanel) and len(aux.decision_dates) > 0
    outcomes = run_cross_sectional_ablation(
        ds, n_splits=3, embargo_sessions=10, min_stocks_per_date=3, top_k=2,
        hgbr_min_samples_leaf=3, auxiliary_rate_panel=aux,
    )
    s2 = outcomes["stage2_bn_sec_ridge"]
    assert len(s2.feature_names) == 17
    assert isinstance(s2.fitted_estimator, Stage2ResidualEstimator)
    assert s2.fitted_estimator.rate_coef_ is not None


def test_market_predictor_data_dir_relocates_bulk_namespaces_only_for_main_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as ext_tmp_str:
        ext_data = Path(ext_tmp_str) / "v_drive_data"
        (ext_data / "raw").mkdir(parents=True)
        (ext_data / "research").mkdir(parents=True)
        sample_file = ext_data / "raw" / "probe.txt"
        sample_file.write_text("ok", encoding="utf-8")

        monkeypatch.setenv("MARKET_PREDICTOR_DATA_DIR", str(ext_data))
        assert resolve_default_data_root(repo_root) == ext_data
        assert resolve_relocatable_path(repo_root, "data/raw/probe.txt") == sample_file
        assert resolve_relocatable_path(repo_root, "data/research/research_lane/models/three_cohort_v1") == (
            ext_data / "research" / "research_lane" / "models" / "three_cohort_v1"
        )
        # Non-relocatable namespaces stay strictly project-local on C:\
        assert resolve_relocatable_path(repo_root, "data/reports/phase_c_three_cohort_evaluation") == (
            repo_root / "data" / "reports" / "phase_c_three_cohort_evaluation"
        )
        assert resolve_relocatable_path(repo_root, "data/universe/sp500_membership_spans.parquet") == (
            repo_root / "data" / "universe" / "sp500_membership_spans.parquet"
        )
        paths = EvidencePaths(repo_root)
        assert paths.data_root.resolve() == ext_data.resolve()
        assert paths.read("data/raw/probe.txt").resolve() == sample_file.resolve()

        # Other project roots ignore MARKET_PREDICTOR_DATA_DIR so unit tests stay 100% isolated
        isolated_proj = tmp_path / "other_proj"
        (isolated_proj / "data" / "raw").mkdir(parents=True)
        assert resolve_default_data_root(isolated_proj) == isolated_proj / "data"
