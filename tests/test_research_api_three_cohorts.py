"""Unit and real-bundle verification tests for V1 three-cohort research API routes."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from market_predictor.api import create_app
from market_predictor.api_security import ApiSecurityConfig
from market_predictor.research_api.service import ResearchFeatureUnavailableError
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService
from market_predictor.research_lane.train_three_cohorts import (
    DEFAULT_BUNDLE_DIR,
    THREE_COHORT_BUNDLE_SCHEMA,
    THREE_COHORT_NAMES,
    compute_feature_contract_sha256,
)
from market_predictor.serving.prediction_service import PredictionService
from tests.test_api import StubPredictionService


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256_bytes(path)


@pytest.fixture
def synthetic_three_cohort_bundle(tmp_path: Path) -> Path:
    """Create a synthetic SHA-256-verified three-cohort bundle strictly for unit tests."""
    bundle_dir = tmp_path / DEFAULT_BUNDLE_DIR
    bundle_dir.mkdir(parents=True, exist_ok=True)

    feature_names = [
        "px_mom_12_1",
        "dilutive_offering_flag_60d",
        "accounting_distress_flag_60d",
        "sec_8k_202_reaction_21d",
    ]
    cohort_vocab = list(THREE_COHORT_NAMES)
    contract_sha = compute_feature_contract_sha256(feature_names, cohort_vocabulary=tuple(cohort_vocab))

    cohort_specs: dict[str, tuple[int, str, list[dict[str, Any]]]] = {
        "sp500": (
            21,
            "ridge_sec_content",
            [
                {
                    "decision_date": "2022-01-05",
                    "entry_date": "2022-01-05",
                    "exit_date": "2022-02-04",
                    "security_id": "cik:0000000002",
                    "ticker": "BIOX",
                    "cohort": "sp500",
                    "sector": "Health Care",
                    "binary_biotech": True,
                    "score": 0.45,
                    "forward_return": 0.04,
                    "spy_return": 0.01,
                    "fold_time_block": 0,
                    "fold_unseen_issuer": 0,
                    "model_name": "ridge_sec_content",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": 0.3,
                            "dilutive_offering_flag_60d": 1.0,
                            "accounting_distress_flag_60d": 0.0,
                            "sec_8k_202_reaction_21d": None,
                        }
                    ),
                },
                {
                    "decision_date": "2022-01-05",
                    "entry_date": "2022-01-05",
                    "exit_date": "2022-02-04",
                    "security_id": "cik:0000000003",
                    "ticker": "TIEB",
                    "cohort": "sp500",
                    "sector": "Information Technology",
                    "binary_biotech": False,
                    "score": 0.30,
                    "forward_return": 0.02,
                    "spy_return": 0.01,
                    "fold_time_block": 0,
                    "fold_unseen_issuer": 1,
                    "model_name": "ridge_sec_content",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": 0.2,
                            "dilutive_offering_flag_60d": 0.0,
                            "accounting_distress_flag_60d": 1.0,
                            "sec_8k_202_reaction_21d": 0.01,
                        }
                    ),
                },
                {
                    "decision_date": "2022-01-05",
                    "entry_date": "2022-01-05",
                    "exit_date": "2022-02-04",
                    "security_id": "cik:0000000001",
                    "ticker": "TIEA",
                    "cohort": "sp500",
                    "sector": None,
                    "binary_biotech": False,
                    "score": 0.30,
                    "forward_return": 0.03,
                    "spy_return": 0.01,
                    "fold_time_block": 0,
                    "fold_unseen_issuer": 2,
                    "model_name": "ridge_sec_content",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": None,
                            "dilutive_offering_flag_60d": None,
                            "accounting_distress_flag_60d": None,
                            "sec_8k_202_reaction_21d": None,
                        }
                    ),
                },
                {
                    "decision_date": "2022-01-05",
                    "entry_date": "2022-01-05",
                    "exit_date": "2022-02-04",
                    "security_id": "cik:0000000004",
                    "ticker": "NANS",
                    "cohort": "sp500",
                    "sector": "  ",
                    "binary_biotech": False,
                    "score": float("nan"),
                    "forward_return": 0.01,
                    "spy_return": 0.01,
                    "fold_time_block": 0,
                    "fold_unseen_issuer": 3,
                    "model_name": "ridge_sec_content",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": 0.1,
                            "dilutive_offering_flag_60d": 0.0,
                            "accounting_distress_flag_60d": 0.0,
                            "sec_8k_202_reaction_21d": 0.02,
                        }
                    ),
                },
                {
                    "decision_date": "2022-02-04",
                    "entry_date": "2022-02-04",
                    "exit_date": "2022-03-08",
                    "security_id": "cik:0000000001",
                    "ticker": "TIEA",
                    "cohort": "sp500",
                    "sector": "Financials",
                    "binary_biotech": False,
                    "score": 0.12,
                    "forward_return": 0.01,
                    "spy_return": 0.0,
                    "fold_time_block": 1,
                    "fold_unseen_issuer": 2,
                    "model_name": "ridge_sec_content",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": 0.1,
                            "dilutive_offering_flag_60d": 0.0,
                            "accounting_distress_flag_60d": 0.0,
                            "sec_8k_202_reaction_21d": 0.0,
                        }
                    ),
                },
            ],
        ),
        "midcap_liquid": (
            21,
            "ridge_sec_content",
            [
                {
                    "decision_date": "2022-01-05",
                    "entry_date": "2022-01-05",
                    "exit_date": "2022-02-04",
                    "security_id": "cik:0000000101",
                    "ticker": "MID1",
                    "cohort": "midcap_liquid",
                    "sector": "Unknown",
                    "binary_biotech": False,
                    "score": 0.22,
                    "forward_return": 0.05,
                    "spy_return": 0.01,
                    "fold_time_block": 0,
                    "fold_unseen_issuer": 0,
                    "model_name": "ridge_sec_content",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": 0.22,
                            "dilutive_offering_flag_60d": 0.0,
                            "accounting_distress_flag_60d": 0.0,
                            "sec_8k_202_reaction_21d": None,
                        }
                    ),
                },
            ],
        ),
        "catalyst_earnings": (
            10,
            "pooled_sp500_midcap_earnings",
            [
                {
                    "decision_date": "2022-01-12",
                    "entry_date": "2022-01-12",
                    "exit_date": "2022-01-26",
                    "security_id": "cik:0000000201",
                    "ticker": "EARN",
                    "cohort": "catalyst_earnings",
                    "sector": "Consumer Discretionary",
                    "binary_biotech": False,
                    "score": 0.18,
                    "forward_return": 0.02,
                    "spy_return": 0.005,
                    "fold_time_block": 0,
                    "fold_unseen_issuer": 0,
                    "model_name": "pooled_sp500_midcap_earnings",
                    "feature_snapshot_json": json.dumps(
                        {
                            "px_mom_12_1": 0.15,
                            "dilutive_offering_flag_60d": 0.0,
                            "accounting_distress_flag_60d": 0.0,
                            "sec_8k_202_reaction_21d": 0.04,
                        }
                    ),
                },
            ],
        ),
    }

    top_cohorts: dict[str, Any] = {}
    for cohort_name, (horizon, model_name, rows) in cohort_specs.items():
        c_dir = bundle_dir / cohort_name
        c_dir.mkdir(parents=True, exist_ok=True)
        model_path = c_dir / "model.joblib"
        model_path.write_bytes(f"UNIT-only-model-{cohort_name}".encode())
        model_sha = _sha256_bytes(model_path)

        oos_path = c_dir / "oos_predictions.parquet"
        pd.DataFrame(rows).to_parquet(oos_path, index=False)
        oos_sha = _sha256_bytes(oos_path)

        bm_path = c_dir / "bundle_manifest.json"
        bm_sha = _write_json(
            bm_path,
            {
                "schema": THREE_COHORT_BUNDLE_SCHEMA,
                "cohort": cohort_name,
                "model_name": model_name,
                "horizon_sessions": horizon,
                "research_only": True,
                "actionable": False,
                "feature_names": feature_names,
                "cohort_vocabulary": cohort_vocab,
                "feature_contract_sha256": contract_sha,
                "model_sha256": model_sha,
                "oos_predictions_sha256": oos_sha,
                "training_window": {
                    "first_decision_date": "2019-07-09",
                    "last_development_date": "2024-05-28",
                },
                "source_cutoffs": {
                    "decision_start": "2019-07-09",
                    "development_end": "2024-05-28",
                    "unseal_final_test_period": False,
                },
                "acceptance_gates": {"passed": False, "actionable": False},
            },
        )
        top_cohorts[cohort_name] = {
            "bundle_manifest_path": f"{cohort_name}/bundle_manifest.json",
            "bundle_manifest_sha256": bm_sha,
            "model_path": f"{cohort_name}/model.joblib",
            "model_sha256": model_sha,
            "feature_contract_sha256": contract_sha,
            "oos_predictions_path": f"{cohort_name}/oos_predictions.parquet",
            "oos_predictions_sha256": oos_sha,
            "horizon_sessions": horizon,
            "acceptance_passed": False,
            "actionable": False,
        }

    _write_json(
        bundle_dir / "manifest.json",
        {
            "schema": THREE_COHORT_BUNDLE_SCHEMA,
            "created_at_utc": "2026-12-08T14:25:20+00:00",
            "code_commit": "unit-test-commit",
            "research_only": True,
            "actionable": False,
            "cohorts": top_cohorts,
        },
    )
    return tmp_path


def _make_client(
    repo_root: Path,
    *,
    bundle_dir: Path | None = None,
    security_config: ApiSecurityConfig | None = None,
) -> TestClient:
    cohort_service = ThreeCohortResearchService(repo_root, bundle_dir=bundle_dir)
    app = create_app(
        cast(PredictionService, StubPredictionService()),
        three_cohort_service=cohort_service,
        security_config=security_config or ApiSecurityConfig(mode="disabled"),
    )
    return TestClient(app)


def test_cohorts_catalog_lists_all_three_and_enforces_auth_scope(
    synthetic_three_cohort_bundle: Path,
) -> None:
    token = "UNIT-only-three-cohort-token-1234567890"
    secured_client = _make_client(
        synthetic_three_cohort_bundle,
        security_config=ApiSecurityConfig(
            mode="development",
            development_token=token,
            development_scopes=frozenset({"predictions.read"}),
        ),
    )

    assert secured_client.get("/v1/research/cohorts").status_code == 401
    assert secured_client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-05"},
    ).status_code == 401

    wrong_scope_client = _make_client(
        synthetic_three_cohort_bundle,
        security_config=ApiSecurityConfig(
            mode="development",
            development_token=token,
            development_scopes=frozenset({"operations.read"}),
        ),
    )
    headers = {"Authorization": f"Bearer {token}"}
    assert wrong_scope_client.get("/v1/research/cohorts", headers=headers).status_code == 403
    assert wrong_scope_client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-05"},
        headers=headers,
    ).status_code == 403

    response = secured_client.get("/v1/research/cohorts", headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert payload["boundary"] == "research_only"
    assert payload["actionable"] is False
    cohorts = payload["cohorts"]
    assert [item["cohort"] for item in cohorts] == list(THREE_COHORT_NAMES)
    for item in cohorts:
        assert item["research_only"] is True
        assert item["actionable"] is False
        assert item["integrity_verified"] is True
        assert item["available"] is True
        assert item["acceptance_passed"] is False
        assert len(item["bundle_manifest_sha256"]) == 64
        assert len(item["feature_contract_sha256"]) == 64
        assert len(item["model_sha256"]) == 64
        assert len(item["oos_predictions_sha256"]) == 64
        assert item["available_dates_count"] >= 1
        assert isinstance(item["reason"], str) and len(item["reason"]) > 10

    sp500_state = next(item for item in cohorts if item["cohort"] == "sp500")
    assert sp500_state["horizon_sessions"] == 21
    assert sp500_state["available_dates_count"] == 2
    assert sp500_state["first_session_date"] == "2022-01-05"
    assert sp500_state["last_session_date"] == "2022-02-04"

    schema = secured_client.get("/openapi.json").json()
    assert schema["info"]["version"] == "1"
    assert all(path.startswith("/v1/") for path in schema["paths"])
    assert schema["paths"]["/v1/research/cohorts"]["get"]["security"] == [{"ApiBearer": []}]
    assert schema["paths"]["/v1/research/cohorts/predict"]["post"]["security"] == [{"ApiBearer": []}]
    assert secured_client.get("/v2/research/cohorts", headers=headers).status_code == 404


def test_predict_all_three_cohorts_ranking_missingness_and_filters(
    synthetic_three_cohort_bundle: Path,
) -> None:
    client = _make_client(synthetic_three_cohort_bundle)

    # 1. sp500: verify deterministic (-score, security_id) ordering, tie-break, None score, Unknown sector, None flags
    res_sp500 = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-05", "top_k": 10},
    )
    assert res_sp500.status_code == 200, res_sp500.text
    body = res_sp500.json()
    assert body["boundary"] == "research_only"
    assert body["cohort"] == "sp500"
    assert body["session_date"] == "2022-01-05"
    assert body["horizon_sessions"] == 21
    assert body["model_name"] == "ridge_sec_content"
    assert body["research_only"] is True
    assert body["actionable"] is False
    assert body["acceptance_passed"] is False
    assert body["as_of_utc"].endswith("+00:00")
    assert body["source_cutoff_utc"] == body["as_of_utc"]
    for hash_key in (
        "model_manifest_sha256",
        "feature_contract_sha256",
        "model_sha256",
        "oos_predictions_sha256",
    ):
        assert len(body[hash_key]) == 64

    ranked = body["ranked_candidates"]
    assert [c["ticker"] for c in ranked] == ["BIOX", "TIEA", "TIEB", "NANS"]
    assert [c["rank"] for c in ranked] == [1, 2, 3, 4]
    assert all(c["actionable"] is False for c in ranked)

    # BIOX flags, unavailable feature, and separated two-signal fields
    assert ranked[0]["risk_flags"] == {
        "binary_biotech": True,
        "dilutive_offering": True,
        "accounting_distress": False,
    }
    assert ranked[0]["unavailable_features"] == ["sec_8k_202_reaction_21d"]
    assert ranked[0]["technical_signal"]["action"] == "BUY"
    assert ranked[0]["technical_signal"]["momentum_rank_pct"] == pytest.approx(1.0)
    assert ranked[0]["technical_signal"]["above_sma50"] is None
    assert ranked[0]["technical_signal"]["above_sma200"] is None
    assert ranked[0]["catalyst_news_signal"]["state"] == "NEGATIVE_SELL"
    assert ranked[0]["catalyst_news_signal"]["negative_news_or_filing_trigger"] is True
    assert ranked[0]["catalyst_news_signal"]["negative_shock_trigger"] is None
    assert ranked[0]["catalyst_news_signal"]["macro_vix_panic_trigger"] is None
    assert ranked[0]["catalyst_news_signal"]["positive_catalyst_score"] is None
    assert ranked[0]["catalyst_news_signal"]["binary_biotech"] is True
    assert ranked[0]["combined_signal_action"] == "SELL_NEGATIVE_NEWS"

    # TIEA precedes TIEB because cik:0000000001 < cik:0000000003 on identical 0.30 score.
    # Missing sector stays "Unknown" (never "Industrials"), missing flags stay None (never False).
    assert ranked[1]["security_id"] == "cik:0000000001"
    assert ranked[1]["sector"] == "Unknown"
    assert ranked[1]["risk_flags"] == {
        "binary_biotech": False,
        "dilutive_offering": None,
        "accounting_distress": None,
    }
    assert ranked[1]["unavailable_features"] == [
        "px_mom_12_1",
        "dilutive_offering_flag_60d",
        "accounting_distress_flag_60d",
        "sec_8k_202_reaction_21d",
    ]
    assert ranked[1]["technical_signal"]["momentum_rank_pct"] is None
    assert ranked[1]["technical_signal"]["action"] == "BUY"
    assert ranked[1]["catalyst_news_signal"]["state"] == "UNAVAILABLE"
    assert ranked[1]["catalyst_news_signal"]["positive_catalyst_score"] is None
    assert ranked[1]["catalyst_news_signal"]["negative_news_or_filing_trigger"] is None
    assert ranked[1]["catalyst_news_signal"]["negative_shock_trigger"] is None
    assert ranked[1]["catalyst_news_signal"]["macro_vix_panic_trigger"] is None
    assert ranked[1]["combined_signal_action"] == "BUY"

    # TIEB has accounting distress -> NEGATIVE_SELL overrides technical HOLD
    assert ranked[2]["technical_signal"]["action"] == "HOLD"
    assert ranked[2]["catalyst_news_signal"]["state"] == "NEGATIVE_SELL"
    assert ranked[2]["combined_signal_action"] == "SELL_NEGATIVE_NEWS"

    # NANS keeps explicit score=None (never 0.0) and blank sector -> "Unknown"
    assert ranked[3]["score"] is None
    assert ranked[3]["sector"] == "Unknown"
    assert ranked[3]["technical_signal"]["score"] is None
    assert ranked[3]["technical_signal"]["action"] == "SELL"
    assert ranked[3]["catalyst_news_signal"]["state"] == "POSITIVE"
    assert ranked[3]["combined_signal_action"] == "SELL_TECHNICAL"
    assert body["rejected"] == []

    # 2. exclude_binary_biotech=True + top_k slicing
    res_no_bio = client.post(
        "/v1/research/cohorts/predict",
        json={
            "cohort": "sp500",
            "session_date": "2022-01-05",
            "top_k": 2,
            "exclude_binary_biotech": True,
        },
    )
    assert res_no_bio.status_code == 200
    assert [c["ticker"] for c in res_no_bio.json()["ranked_candidates"]] == ["TIEA", "TIEB"]
    assert [c["rank"] for c in res_no_bio.json()["ranked_candidates"]] == [1, 2]

    # 3. Explicit tickers filter + rejected unknown & excluded biotech ticker
    res_tickers = client.post(
        "/v1/research/cohorts/predict",
        json={
            "cohort": "sp500",
            "session_date": "2022-01-05",
            "tickers": ["tieb", "TIEA", "BIOX", "ZZZ"],
            "top_k": 1,  # ignored when explicit tickers are provided
            "exclude_binary_biotech": True,
        },
    )
    assert res_tickers.status_code == 200
    t_body = res_tickers.json()
    assert [c["ticker"] for c in t_body["ranked_candidates"]] == ["TIEA", "TIEB"]
    rejected_by_ticker = {item["ticker"]: item["reason"] for item in t_body["rejected"]}
    assert set(rejected_by_ticker) == {"BIOX", "ZZZ"}
    assert "binary_biotech" in rejected_by_ticker["BIOX"]

    # 4. midcap_liquid
    res_mid = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "midcap_liquid", "session_date": "2022-01-05"},
    )
    assert res_mid.status_code == 200
    mid_body = res_mid.json()
    assert mid_body["cohort"] == "midcap_liquid"
    assert mid_body["horizon_sessions"] == 21
    assert [c["ticker"] for c in mid_body["ranked_candidates"]] == ["MID1"]
    assert mid_body["ranked_candidates"][0]["sector"] == "Unknown"

    # 5. catalyst_earnings
    res_earn = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "catalyst_earnings", "session_date": "2022-01-12"},
    )
    assert res_earn.status_code == 200
    earn_body = res_earn.json()
    assert earn_body["cohort"] == "catalyst_earnings"
    assert earn_body["horizon_sessions"] == 10
    assert earn_body["model_name"] == "pooled_sp500_midcap_earnings"
    assert [c["ticker"] for c in earn_body["ranked_candidates"]] == ["EARN"]
    earn_cand = earn_body["ranked_candidates"][0]
    assert earn_cand["technical_signal"]["action"] == "BUY"
    assert earn_cand["catalyst_news_signal"]["state"] == "POSITIVE"
    assert earn_cand["catalyst_news_signal"]["negative_shock_trigger"] is None
    assert earn_cand["catalyst_news_signal"]["macro_vix_panic_trigger"] is None
    assert earn_cand["combined_signal_action"] == "BUY"
    assert earn_cand["actionable"] is False


@pytest.mark.parametrize("tampered_rel", ["sp500/model.joblib", "sp500/oos_predictions.parquet"])
def test_tamper_detection_fails_closed_with_409_and_reports_unverified_catalog(
    synthetic_three_cohort_bundle: Path,
    tampered_rel: str,
) -> None:
    target = synthetic_three_cohort_bundle / DEFAULT_BUNDLE_DIR / tampered_rel
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0x01
    target.write_bytes(bytes(raw))

    client = _make_client(synthetic_three_cohort_bundle)

    pred = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-05"},
    )
    assert pred.status_code == 409
    assert pred.json()["error"]["code"] == "prediction_conflict"
    assert pred.json()["error"]["retryable"] is False

    catalog = client.get("/v1/research/cohorts")
    assert catalog.status_code == 200
    for item in catalog.json()["cohorts"]:
        assert item["integrity_verified"] is False
        assert item["available"] is False
        assert item["actionable"] is False
        assert "verification" in item["reason"].lower()


def test_actionable_tamper_missing_session_unknown_cohort_and_missing_bundle(
    synthetic_three_cohort_bundle: Path,
    tmp_path: Path,
) -> None:
    client = _make_client(synthetic_three_cohort_bundle)

    # Missing session date -> HTTP 503 + service error states available dates
    missing_day = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-06"},
    )
    assert missing_day.status_code == 503
    assert missing_day.json()["error"]["code"] == "prediction_not_ready"
    assert missing_day.json()["error"]["retryable"] is True

    svc = ThreeCohortResearchService(synthetic_three_cohort_bundle)
    with pytest.raises(ResearchFeatureUnavailableError, match="2022-01-05 through 2022-02-04"):
        svc.predict(cohort="sp500", session_date=date(2022, 1, 6))

    # Unknown cohort -> HTTP 422 via Pydantic Literal; KeyError when called directly
    unknown_cohort = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "crypto_meme", "session_date": "2022-01-05"},
    )
    assert unknown_cohort.status_code == 422
    assert unknown_cohort.json()["error"]["code"] == "request_validation_error"
    with pytest.raises(KeyError):
        svc.predict(cohort="crypto_meme", session_date=date(2022, 1, 5))

    # Extra fields forbidden -> HTTP 422
    extra = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-05", "features": {"x": 1}},
    )
    assert extra.status_code == 422

    # Actionable tampered to True in manifest -> HTTP 409
    manifest_path = synthetic_three_cohort_bundle / DEFAULT_BUNDLE_DIR / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["actionable"] = True
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    tampered_actionable = client.post(
        "/v1/research/cohorts/predict",
        json={"cohort": "sp500", "session_date": "2022-01-05"},
    )
    assert tampered_actionable.status_code == 409

    # Missing bundle directory -> catalog reports unavailable cleanly; predict returns 409
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    empty_client = _make_client(empty_root)
    cat = empty_client.get("/v1/research/cohorts")
    assert cat.status_code == 200
    assert all(
        item["integrity_verified"] is False and item["available"] is False and item["actionable"] is False
        for item in cat.json()["cohorts"]
    )
    assert (
        empty_client.post(
            "/v1/research/cohorts/predict",
            json={"cohort": "sp500", "session_date": "2022-01-05"},
        ).status_code
        == 409
    )


def test_real_persisted_three_cohort_bundle_end_to_end() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    real_bundle_dir = repo_root / DEFAULT_BUNDLE_DIR
    if not (real_bundle_dir / "manifest.json").is_file():
        pytest.skip("Real three_cohort_v1 bundle not present on disk")

    real_manifest = json.loads((real_bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    client = _make_client(repo_root)

    catalog_res = client.get("/v1/research/cohorts")
    assert catalog_res.status_code == 200, catalog_res.text
    catalog_body = catalog_res.json()
    assert catalog_body["boundary"] == "research_only"
    assert catalog_body["actionable"] is False

    states_by_cohort = {item["cohort"]: item for item in catalog_body["cohorts"]}
    assert set(states_by_cohort) == set(THREE_COHORT_NAMES)

    for cohort_name in THREE_COHORT_NAMES:
        state = states_by_cohort[cohort_name]
        manifest_entry = real_manifest["cohorts"][cohort_name]
        assert state["integrity_verified"] is True
        assert state["available"] is True
        assert state["research_only"] is True
        assert state["actionable"] is False
        assert state["bundle_manifest_sha256"] == manifest_entry["bundle_manifest_sha256"]
        assert state["feature_contract_sha256"] == manifest_entry["feature_contract_sha256"]
        assert state["model_sha256"] == manifest_entry["model_sha256"]
        assert state["oos_predictions_sha256"] == manifest_entry["oos_predictions_sha256"]
        assert state["available_dates_count"] > 0

        pred_res = client.post(
            "/v1/research/cohorts/predict",
            json={
                "cohort": cohort_name,
                "session_date": state["first_session_date"],
                "top_k": 5,
            },
        )
        assert pred_res.status_code == 200, pred_res.text
        pred_body = pred_res.json()
        assert pred_body["cohort"] == cohort_name
        assert pred_body["research_only"] is True
        assert pred_body["actionable"] is False
        assert pred_body["model_manifest_sha256"] == manifest_entry["bundle_manifest_sha256"]
        assert pred_body["feature_contract_sha256"] == manifest_entry["feature_contract_sha256"]
        assert pred_body["model_sha256"] == manifest_entry["model_sha256"]
        assert pred_body["oos_predictions_sha256"] == manifest_entry["oos_predictions_sha256"]
        candidates = pred_body["ranked_candidates"]
        assert 1 <= len(candidates) <= 5
        assert [c["rank"] for c in candidates] == list(range(1, len(candidates) + 1))
        scores = [c["score"] for c in candidates if c["score"] is not None]
        assert scores == sorted(scores, reverse=True)
        assert all(c["actionable"] is False for c in candidates)
        for cand in candidates:
            tech = cand["technical_signal"]
            cat = cand["catalyst_news_signal"]
            assert tech["action"] in {"BUY", "HOLD", "SELL", "UNAVAILABLE"}
            assert cat["state"] in {"POSITIVE", "NEUTRAL", "NEGATIVE_VETO", "NEGATIVE_SELL", "UNAVAILABLE"}
            assert cat["negative_shock_trigger"] is None
            assert cat["macro_vix_panic_trigger"] is None
            assert cand["combined_signal_action"] in {
                "BUY",
                "HOLD",
                "SELL_TECHNICAL",
                "SELL_NEGATIVE_NEWS",
                "SELL_MACRO_PANIC",
                "VETO_NEGATIVE_CATALYST",
                "UNAVAILABLE",
            }

    # Verify exclude_binary_biotech on real sp500 first session
    no_bio = client.post(
        "/v1/research/cohorts/predict",
        json={
            "cohort": "sp500",
            "session_date": states_by_cohort["sp500"]["first_session_date"],
            "top_k": 25,
            "exclude_binary_biotech": True,
        },
    )
    assert no_bio.status_code == 200
    assert all(c["risk_flags"]["binary_biotech"] is False for c in no_bio.json()["ranked_candidates"])


def test_service_two_signals_separation_and_none_preservation(
    synthetic_three_cohort_bundle: Path,
) -> None:
    svc = ThreeCohortResearchService(synthetic_three_cohort_bundle)
    result = svc.predict(cohort="sp500", session_date=date(2022, 1, 5), top_k=10)
    assert result["actionable"] is False
    by_ticker = {cand["ticker"]: cand for cand in result["ranked_candidates"]}

    assert by_ticker["BIOX"]["technical_signal"]["action"] == "BUY"
    assert by_ticker["BIOX"]["catalyst_news_signal"]["state"] == "NEGATIVE_SELL"
    assert by_ticker["BIOX"]["combined_signal_action"] == "SELL_NEGATIVE_NEWS"
    assert by_ticker["BIOX"]["actionable"] is False

    assert by_ticker["TIEA"]["technical_signal"]["momentum_rank_pct"] is None
    assert by_ticker["TIEA"]["technical_signal"]["above_sma50"] is None
    assert by_ticker["TIEA"]["technical_signal"]["above_sma200"] is None
    assert by_ticker["TIEA"]["catalyst_news_signal"]["state"] == "UNAVAILABLE"
    assert by_ticker["TIEA"]["catalyst_news_signal"]["negative_shock_trigger"] is None
    assert by_ticker["TIEA"]["catalyst_news_signal"]["macro_vix_panic_trigger"] is None
    assert by_ticker["TIEA"]["combined_signal_action"] == "BUY"
    assert by_ticker["TIEA"]["actionable"] is False

    assert by_ticker["NANS"]["technical_signal"]["score"] is None
    assert by_ticker["NANS"]["technical_signal"]["action"] == "SELL"
    assert by_ticker["NANS"]["catalyst_news_signal"]["state"] == "POSITIVE"
    assert by_ticker["NANS"]["combined_signal_action"] == "SELL_TECHNICAL"
    assert by_ticker["NANS"]["actionable"] is False


def test_latest_shadow_and_monitor_endpoints_contract_and_fail_closed(
    synthetic_three_cohort_bundle: Path,
) -> None:
    from datetime import UTC, datetime

    from market_predictor.research_lane.three_cohort_shadow import (
        ShadowCandidateRow,
        record_three_cohort_shadow_snapshot,
    )

    # 1. latest-shadow returns 503 when no shadow snapshot exists
    client = _make_client(synthetic_three_cohort_bundle)
    missing_resp = client.get("/v1/research/cohorts/latest-shadow?cohort=sp500&top_k=5")
    assert missing_resp.status_code == 503

    # 2. Record a real pre-entry verified shadow snapshot under the workspace's default shadow dir
    shadow_root = synthetic_three_cohort_bundle / "data" / "research" / "research_lane" / "three_cohort_shadow"
    bundle_dir = synthetic_three_cohort_bundle / "data" / "research" / "research_lane" / "models" / "three_cohort_v1"
    snap_date = "2022-01-05"

    def _rows(cohort_name: str) -> tuple[ShadowCandidateRow, ...]:
        return (
            ShadowCandidateRow(
                cohort=cohort_name,
                rank=1,
                security_id=f"{cohort_name}:1",
                ticker="BIOX",
                sector="Health Care",
                score=0.95,
                binary_biotech=True,
                median_dollar_volume_20d=50_000_000.0,
                target_weight=0.5,
            ),
            ShadowCandidateRow(
                cohort=cohort_name,
                rank=2,
                security_id=f"{cohort_name}:2",
                ticker="TIEA",
                sector="Technology",
                score=0.88,
                binary_biotech=False,
                median_dollar_volume_20d=120_000_000.0,
                target_weight=0.5,
            ),
        )

    record_three_cohort_shadow_snapshot(
        bundle_dir=bundle_dir,
        output_dir=shadow_root,
        decision_date=snap_date,
        intended_entry_date="2022-01-06",
        recorded_at_utc=datetime(2022, 1, 5, 22, 15, tzinfo=UTC),
        cohort_candidates={name: _rows(name) for name in THREE_COHORT_NAMES},
    )
    ok_shadow = client.get("/v1/research/cohorts/latest-shadow?cohort=sp500&top_k=3&exclude_binary_biotech=true")
    assert ok_shadow.status_code == 200, ok_shadow.text
    sh_body = ok_shadow.json()
    assert sh_body["boundary"] == "research_only"
    assert sh_body["research_only"] is True
    assert sh_body["actionable"] is False
    assert sh_body["cohort"] == "sp500"
    assert sh_body["decision_date"] == snap_date
    assert len(sh_body["snapshot_manifest_sha256"]) == 64
    assert [c["ticker"] for c in sh_body["ranked_candidates"]] == ["TIEA"]
    assert all(c["actionable"] is False for c in sh_body["ranked_candidates"])

    # 3. Tampering with shadow manifest triggers fail-closed 409
    manifest_file = shadow_root / snap_date / "_manifest.json"
    tampered = manifest_file.read_text(encoding="utf-8").replace('"actionable": false', '"actionable": true')
    manifest_file.write_text(tampered, encoding="utf-8")
    tampered_resp = client.get("/v1/research/cohorts/latest-shadow?cohort=sp500")
    assert tampered_resp.status_code == 409

    # 4. POST /v1/research/cohorts/monitor evaluates held vs watchlist + out-of-universe + fundamentals
    mon_resp = client.post(
        "/v1/research/cohorts/monitor",
        json={
            "cohort": "sp500",
            "session_date": "2022-01-05",
            "positions": [{"ticker": "TIEA", "entry_date": "2021-12-01"}],
            "watchlist": ["BIOX", "ZZZZ"],
            "exclude_binary_biotech": True,
        },
    )
    assert mon_resp.status_code == 200, mon_resp.text
    mon = mon_resp.json()
    assert mon["research_only"] is True
    assert mon["actionable"] is False
    assert len(mon["monitored_positions"]) == 1
    held = mon["monitored_positions"][0]
    assert held["ticker"] == "TIEA"
    assert held["currently_held"] is True
    assert held["actionable"] is False
    assert "fundamental_signal" in held
    assert held["fundamental_signal"]["hygiene_ok"] is None  # missing fundamentals remain null

    wl_by_tk = {row["ticker"]: row for row in mon["monitored_watchlist"]}
    assert wl_by_tk["BIOX"]["combined_signal_action"] == "VETO_NEGATIVE_CATALYST"
    assert wl_by_tk["ZZZZ"]["status"] == "out_of_universe"
    assert wl_by_tk["ZZZZ"]["combined_signal_action"] == "UNAVAILABLE"

    # 5. Rejects empty positions+watchlist (422) and unknown fields (422)
    assert client.post("/v1/research/cohorts/monitor", json={"cohort": "sp500"}).status_code == 422
    assert (
        client.post(
            "/v1/research/cohorts/monitor",
            json={"cohort": "sp500", "watchlist": ["TIEA"], "raw_price": 123.4},
        ).status_code
        == 422
    )
