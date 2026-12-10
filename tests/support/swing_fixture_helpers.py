"""Canonical synthetic fixture helpers for swing dataset and relationship unit tests."""
from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from market_predictor.canonical.audits import CanonicalAuditCheck, CanonicalAuditReport
from market_predictor.canonical.cutoffs import swing_prediction_cutoffs
from market_predictor.canonical.store import file_sha256, manifest_path_for, write_canonical_artifact
from market_predictor.evidence.hashing import json_sha256
from market_predictor.modeling.strategy_contract import load_strategy_contract
from market_predictor.swing.contracts.research_cohort import SwingResearchCohort
from market_predictor.swing.features.panel import swing_model_feature_columns
from market_predictor.swing.labels.holding_paths import holding_calendar
from tests.test_fixed_horizon_readiness import inputs as fixed_horizon_inputs

REPO = Path(__file__).resolve().parents[2]


def _json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, allow_nan=False), encoding="utf-8")
    return file_sha256(path)


def _config(fixture: dict[str, Any]) -> None:
    fixture["config"].write_text(
        "\n".join(f"{key} = {json.dumps(value)}" for key, value in fixture["request"].items()),
        encoding="utf-8",
    )


def _bind(fixture: dict[str, Any]) -> None:
    root = fixture["root"]
    _json(root / "parent.json", {"combined_daily_inputs": fixture["combined"]})
    _json(root / "panel" / "manifest.json", fixture["manifest"])
    cohort_values = fixture["cohort_values"]
    cohort_values["source_files"] = {
        name: file_sha256(root / name)
        for name in (
            "parent.json",
            "membership.parquet",
            "panel/manifest.json",
            "panel/january.parquet",
            "panel/february.parquet",
        )
    }
    cohort = SwingResearchCohort.model_validate_json(json.dumps(cohort_values))
    envelope = {
        "cohort": cohort.model_dump(mode="json"),
        "cohort_sha256": cohort.sha256(),
        "summary": cohort.summary(),
        "coverage": {"synthetic_fixture": True},
    }
    envelope["audit_sha256"] = json_sha256(envelope)
    _json(root / "cohort.json", envelope)
    fixture["request"]["cohort_sha256"] = cohort.sha256()
    _config(fixture)


def _write_partition(fixture: dict[str, Any], index: int, frame: pd.DataFrame) -> None:
    record = fixture["manifest"]["files"][index]
    path = fixture["root"] / "panel" / record["path"]
    frame.to_parquet(path, index=False)
    dates = pd.to_datetime(frame.session_date_et)
    record.update(
        {
            "sha256": file_sha256(path),
            "rows": len(frame),
            "securities": frame.security_id.nunique(),
            "sessions": dates.nunique(),
            "first_session": str(dates.min().date()),
            "last_session": str(dates.max().date()),
        }
    )
    fixture["frames"][index] = frame
    fixture["manifest"]["rows"] = sum(item["rows"] for item in fixture["manifest"]["files"])


def _write_preflight(fixture: dict[str, Any]) -> dict[str, Any]:
    root = fixture["root"]
    source_files = {
        "preflight.toml": file_sha256(fixture["config"]),
        "cohort.json": file_sha256(root / "cohort.json"),
        **fixture["cohort_values"]["source_files"],
    }
    req = fixture["request"]
    start = date.fromisoformat(req["decision_start"])
    end = date.fromisoformat(req["initial_fit_end"])
    horizon = int(req["horizon_sessions"])
    sessions = holding_calendar(start, end)
    ordinal = {day: index for index, day in enumerate(sessions)}
    excluded = set(fixture["cohort_values"]["inherited_excluded_security_ids"]) | {
        entry["security_id"] for entry in fixture["cohort_values"]["exclusions"]
    }
    retained = set(fixture["cohort_values"]["original_security_ids"]) - excluded
    mature_count = 0
    for frame in fixture["frames"]:
        if frame is None:
            continue
        for sec_id, session_val in zip(frame["security_id"], frame["session_date_et"], strict=True):
            if sec_id not in retained:
                continue
            day = date.fromisoformat(str(session_val))
            idx = ordinal.get(day)
            if idx is not None and idx + horizon < len(sessions):
                mature_count += 1
    report: dict[str, Any] = {
        "scope": "membership_identity_only_not_bar_or_return_admission",
        "outcome_columns_read": False,
        "numeric_features_read": False,
        "heldout_outcomes_read": False,
        "bar_coverage_verified": False,
        "benchmark_paths_verified": False,
        "accounting_eligible": False,
        "promotion_eligible": False,
        "initial_fit": {"decisions": mature_count, "covered_matured": mature_count},
        "request": dict(req),
        "cohort_sha256": req["cohort_sha256"],
        "source_files": source_files,
    }
    report["audit_sha256"] = json_sha256(report)
    _json(fixture["output"], report)
    return report


@pytest.fixture
def inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("MARKET_PREDICTOR_RUNTIME_DIR", str(tmp_path / "runtime"))
    original = [f"s{index:03}" for index in range(20)]
    warmup = ["w000"]
    combined = {
        "modeled_security_count": 20,
        "modeled_security_ids_sha256": json_sha256(original),
        "excluded_security_ids": ["s000"],
        "excluded_security_ids_sha256": json_sha256(["s000"]),
        "excluded_security_count": 1,
        "retained_security_count": 19,
    }
    memberships = pd.DataFrame(
        {
            "security_id": original + warmup,
            "ticker": [f"T{index:03}" for index in range(21)],
            "sector": "technology",
            "industry": "software",
            "market_cap_bucket": "large",
            "liquidity_bucket": "high",
            "primary_benchmark": "XLK",
            "universe_snapshot_id": "synthetic",
            "source": "synthetic-test-evidence",
            "effective_from_utc": pd.Timestamp("2023-01-01T00:00:00Z"),
            "effective_to_utc": pd.Timestamp("2025-01-01T00:00:00Z"),
            "available_at_utc": pd.Timestamp("2022-12-30T00:00:00Z"),
            "numeric_poison": "not-a-price",
        }
    )
    memberships.to_parquet(tmp_path / "membership.parquet", index=False)
    fixture: dict[str, Any] = {
        "root": tmp_path,
        "config": tmp_path / "preflight.toml",
        "output": tmp_path / "reports" / "identity.json",
        "combined": combined,
        "memberships": memberships,
        "frames": [None, None],
        "manifest": {
            "feature_profiles": ["technical_market"],
            "files": [
                {"path": "january.parquet", "partition_month": "2024-01", "feature_profile": "technical_market", "rows": 0},
                {"path": "february.parquet", "partition_month": "2024-02", "feature_profile": "technical_market", "rows": 0},
            ],
        },
        "cohort_values": {
            "schema_version": "market_predictor.swing_research_cohort",
            "scope": "retrospective_development_restriction",
            "price_basis_status": "not_certified_by_cohort",
            "combined_daily_inputs_sha256": json_sha256(combined),
            "original_security_ids": original,
            "inherited_excluded_security_ids": ["s000"],
            "warmup_only_security_ids": warmup,
            "exclusions": [{"security_id": "s019", "tickers": ["T019"], "reason": "unresolved_holding_identity"}],
            "maximum_exclusion_bps": 1000,
            "cap_approval_reference": "synthetic ten percent authorization",
        },
        "request": {
            "schema": "market_predictor.swing_holding_identity_preflight_request",
            "cohort_path": "cohort.json",
            "parent_manifest_path": "panel/manifest.json",
            "membership_path": "membership.parquet",
            "decision_start": "2024-01-02",
            "snapshot_end": "2024-02-02",
            "initial_fit_end": "2024-01-17",
            "horizon_sessions": 10,
        },
    }
    (tmp_path / "panel").mkdir()
    for index, dates in enumerate((("2024-01-02", "2024-01-03", "2024-01-31"), ("2024-02-01", "2024-02-02"))):
        frame = pd.DataFrame(
            [
                {
                    "decision_id": f"{identity}:{day}",
                    "security_id": identity,
                    "ticker": f"T{int(identity[1:]):03}",
                    "sector": "technology",
                    "primary_benchmark": "XLK",
                    "session_date_et": day,
                    "open": float("nan"),
                    "close": float("inf"),
                    "volume": -1,
                    "future_net_return_10d": "forbidden-numeric-outcome",
                    "prediction_score": "forbidden-feature",
                }
                for day in dates
                for identity in original[1:]
            ]
        )
        frame["decision_time_utc"] = swing_prediction_cutoffs(frame.session_date_et)
        _write_partition(fixture, index, frame)
    _bind(fixture)
    return fixture


@pytest.fixture
def publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root = tmp_path
    monkeypatch.setenv("MARKET_PREDICTOR_RUNTIME_DIR", str(root / "data/runtime"))
    policy: dict[str, Any] = {}
    for key, name in (
        ("research_contract", "swing_research.toml"),
        ("strategy_contract", "edge_rebuild_strategy_contract.toml"),
    ):
        destination = root / "configs" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / "configs" / name, destination)
        policy[key] = dict(path=destination.relative_to(root).as_posix(), sha256=file_sha256(destination))
    strategy = load_strategy_contract(root / policy["strategy_contract"]["path"])
    days = (date(2019, 7, 9), date(2019, 7, 10), date(2019, 7, 31))
    calendar = xcals.get_calendar("XNYS")
    frame, _ = fixed_horizon_inputs()
    frame["session_date_et"] = list(days)
    frame["decision_time_utc"] = swing_prediction_cutoffs(frame.session_date_et)
    frame["research_label_mature_at"] = pd.to_datetime(
        [calendar.session_close(calendar.sessions_window(pd.Timestamp(day), 11)[-1]) for day in days], utc=True
    )
    frame.loc[2, "stock_source_admitted"] = False
    frame.loc[2, "fixed_comparisons_complete"] = False
    frame.loc[2, "research_label_mature_at"] = pd.NaT
    frame.loc[2, "stock_component_id"] = None
    frame.loc[2, "stock_missing_reasons"] = '["initial_fit_terminal_immature"]'
    frame.loc[2, ["fixed_horizon_gross_return", "fixed_horizon_net_return"]] = np.nan
    for role in ("spy", "qqq", "sector"):
        frame.loc[2, [f"{role}_horizon_gross_return", f"{role}_fixed_horizon_excess_return"]] = np.nan
        frame.loc[2, f"{role}_component_id"] = None
        frame.loc[2, f"{role}_missing_reasons"] = '["initial_fit_terminal_immature"]'
    directory = root / "data/features/join"
    request = dict(
        schema="market_predictor.research_join_request",
        rows=3,
        historical_first_seen_proven=False,
        managed_outcomes_available=False,
        profiles=["technical_market", "catalyst_full"],
        cohort_sha256="c" * 64,
        source_files={policy[name]["path"]: policy[name]["sha256"] for name in ("research_contract", "strategy_contract")},
    )
    request_pin = _json(directory / "_request.json", request)
    record: dict[str, Any] = dict(rows=3, decision_ids_sha256=json_sha256(sorted(frame.decision_id)), profiles={})
    paths: dict[str, Path] = {}
    for profile in ("technical_market", "catalyst_full"):
        names = swing_model_feature_columns(contract=strategy, catalyst=profile == "catalyst_full")
        clocks = {name: f"available_at_{name}" for name in names}
        derived = pd.DataFrame(
            {
                **{name: [1.0, 2.0, np.nan] for name in names},
                **{clock: frame.decision_time_utc for clock in clocks.values()},
            }
        )
        joined = pd.concat((frame.drop(columns=["feature", "feature_clock"]), derived), axis=1)
        path = directory / "2019-07" / f"{profile}.parquet"
        audit = CanonicalAuditReport(
            checks=(CanonicalAuditCheck(name="fixture", status="pass", failures=0, rows_checked=3, detail="Synthetic test-only evidence."),)
        )
        write_canonical_artifact(
            joined, path, artifact_type="swing_research_join", audit=audit, inputs={"request_sha256": request_pin}, production_ready=False
        )
        paths[profile] = path
        record["profiles"][profile] = dict(
            path=f"2019-07/{profile}.parquet",
            sha256=file_sha256(path),
            manifest_sha256=file_sha256(manifest_path_for(path)),
            model_columns=list(names),
            availability_columns=clocks,
            audit=dict(training_eligible=False, promotion_eligible=False),
        )
    manifest = dict(
        schema="market_predictor.research_join",
        status="complete_research_only",
        rows=3,
        request_sha256=request_pin,
        training_eligible=False,
        promotion_eligible=False,
        exclusions_added=[],
        months={"2019-07": record},
    )
    _json(directory / "_manifest.json", manifest)
    (root / "data/reports").mkdir(parents=True, exist_ok=True)
    return dict(root=root, policy=policy, manifest=manifest, paths=paths)
