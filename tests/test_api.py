"""Unit tests for the canonical V1 Three-Cohort HTTP API surface and error envelopes."""
from __future__ import annotations

import unittest
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient

from market_predictor.api import create_app
from market_predictor.api_security import ApiSecurityConfig
from market_predictor.core.prediction_contracts import (
    PredictionCapacityError,
    PredictionConflictError,
    PredictionDependencyError,
    PredictionMemoryPressureError,
    PredictionModelUnavailableError,
    PredictionNotFoundError,
    PredictionReadinessError,
    PredictionServiceError,
    PredictionThrottledError,
    PredictionValidationError,
)
from market_predictor.telemetry import RuntimeTelemetry


class StubThreeCohortService:
    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready
        self.last_monitor: dict[str, Any] | None = None

    def cohort_states(self) -> list[dict[str, Any]]:
        return [{"cohort": "sp500", "research_only": True, "actionable": False}]

    def predict(self, **kwargs: Any) -> dict[str, Any]:
        return {"cohort": kwargs["cohort"], "research_only": True, "actionable": False, "ranked_candidates": []}

    def latest_shadow(self, **kwargs: Any) -> dict[str, Any]:
        return {"cohort": kwargs["cohort"], "research_only": True, "actionable": False, "ranked_candidates": []}

    def monitor(self, **kwargs: Any) -> dict[str, Any]:
        self.last_monitor = dict(kwargs)
        return {
            "cohort": kwargs["cohort"],
            "research_only": True,
            "actionable": False,
            "monitored_positions": [],
            "monitored_watchlist": [],
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ready" if self.ready else "not_ready",
            "checked_at_utc": datetime.now(UTC).isoformat(),
            "components": {
                "three_cohort_bundle": {"status": "ready" if self.ready else "not_ready"},
            },
        }


class FailingThreeCohortService(StubThreeCohortService):
    def __init__(self, error: Exception) -> None:
        super().__init__(ready=False)
        self.error = error

    def monitor(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        raise self.error


class V1ApiTests(unittest.TestCase):
    def test_retired_legacy_endpoints_are_absent(self) -> None:
        client = TestClient(
            create_app(
                StubThreeCohortService(),  # type: ignore[arg-type]
                security_config=ApiSecurityConfig(mode="disabled"),
            )
        )
        schema = client.get("/openapi.json").json()
        for path in (
            "/v1/predictions/swing",
            "/v1/predictions/intraday",
            "/v1/predictions/unified",
            "/v1/replays/investment",
            "/v1/research/models",
            "/v1/research/predict",
            "/v1/research/forecast",
        ):
            self.assertNotIn(path, schema["paths"])
            self.assertEqual(client.post(path, json={"tickers": ["MSFT"]}).status_code, 404)

    def test_monitor_endpoint_normalizes_tickers_and_rejects_unknown_fields(self) -> None:
        service = StubThreeCohortService()
        client = TestClient(
            create_app(
                service,  # type: ignore[arg-type]
                security_config=ApiSecurityConfig(mode="disabled"),
            )
        )
        ok = client.post(
            "/v1/research/cohorts/monitor",
            json={"cohort": "sp500", "watchlist": ["mu", "nke"]},
            headers={"x-correlation-id": "trading-flow:request-42"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.headers["x-correlation-id"], "trading-flow:request-42")
        assert service.last_monitor is not None
        self.assertEqual(service.last_monitor["watchlist"], ["MU", "NKE"])

        bad = client.post(
            "/v1/research/cohorts/monitor",
            json={"cohort": "sp500", "watchlist": ["MU"], "raw_prices": [100.0]},
        )
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(bad.json()["error"]["code"], "request_validation_error")
        self.assertNotIn("extra_forbidden", bad.text)

    def test_typed_service_errors_use_stable_status_and_opaque_envelope(self) -> None:
        cases: list[tuple[type[PredictionServiceError], int, str]] = [
            (PredictionValidationError, 422, "prediction_validation_error"),
            (PredictionNotFoundError, 404, "prediction_not_found"),
            (PredictionConflictError, 409, "prediction_conflict"),
            (PredictionThrottledError, 429, "prediction_throttled"),
            (PredictionCapacityError, 503, "inference_capacity_exhausted"),
            (PredictionMemoryPressureError, 503, "memory_pressure"),
            (PredictionModelUnavailableError, 503, "prediction_model_unavailable"),
            (PredictionReadinessError, 503, "prediction_not_ready"),
            (PredictionDependencyError, 503, "prediction_dependency_unavailable"),
        ]
        for error_type, status_code, code in cases:
            with self.subTest(error=error_type.__name__):
                client = TestClient(
                    create_app(
                        FailingThreeCohortService(error_type()),  # type: ignore[arg-type]
                        security_config=ApiSecurityConfig(mode="disabled"),
                    )
                )
                response = client.post(
                    "/v1/research/cohorts/monitor",
                    json={"cohort": "sp500", "watchlist": ["MSFT"]},
                    headers={"x-correlation-id": "test-correlation"},
                )
                self.assertEqual(response.status_code, status_code)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertEqual(response.json()["error"]["correlation_id"], "test-correlation")
                self.assertNotIn("detail", response.json())

    def test_unexpected_error_is_opaque(self) -> None:
        secret_text = r"C:\private\models\candidate.joblib api_key=should-not-leak"
        client = TestClient(
            create_app(
                FailingThreeCohortService(RuntimeError(secret_text)),  # type: ignore[arg-type]
                security_config=ApiSecurityConfig(mode="disabled"),
            ),
            raise_server_exceptions=False,
        )
        response = client.post(
            "/v1/research/cohorts/monitor",
            json={"cohort": "sp500", "watchlist": ["MSFT"]},
        )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "internal_server_error")
        self.assertNotIn("candidate.joblib", response.text)
        self.assertNotIn("should-not-leak", response.text)

    def test_health_separates_liveness_from_readiness(self) -> None:
        not_ready_client = TestClient(
            create_app(
                StubThreeCohortService(ready=False),  # type: ignore[arg-type]
                security_config=ApiSecurityConfig(mode="disabled"),
            )
        )
        liveness = not_ready_client.get("/v1/health/live")
        readiness = not_ready_client.get("/v1/health/ready")
        self.assertEqual(liveness.status_code, 200)
        self.assertEqual(liveness.json(), {"status": "ok"})
        self.assertEqual(readiness.status_code, 503)
        self.assertEqual(readiness.json()["status"], "not_ready")

    def test_metrics_report_request_counters(self) -> None:
        telemetry = RuntimeTelemetry()
        client = TestClient(
            create_app(
                StubThreeCohortService(),  # type: ignore[arg-type]
                telemetry=telemetry,
                security_config=ApiSecurityConfig(mode="disabled"),
            )
        )
        client.get("/v1/research/cohorts")
        response = client.get("/v1/metrics")
        self.assertEqual(response.status_code, 200)
        metrics = response.json()
        self.assertEqual(metrics["schema"], "market_predictor.runtime_metrics")
        self.assertEqual(metrics["requests"]["GET /v1/research/cohorts"]["count"], 1)
        self.assertLess(float(metrics["memory"]["current_working_set_gib"]), 4.0)


if __name__ == "__main__":
    unittest.main()
