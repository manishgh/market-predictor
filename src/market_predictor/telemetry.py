from __future__ import annotations

import json
import logging
import threading
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from market_predictor.resources import memory_usage

LOGGER = logging.getLogger("market_predictor.telemetry")


class RuntimeTelemetry:
    """Bounded in-process operational counters; emits structured events to stdout."""

    def __init__(self) -> None:
        self.started_at = datetime.now(UTC)
        self._lock = threading.Lock()
        self._requests: dict[str, dict[str, float | int]] = defaultdict(
            lambda: {"count": 0, "errors": 0, "latency_ms_sum": 0.0, "latency_ms_max": 0.0}
        )
        self._predictions: dict[str, dict[str, int]] = defaultdict(
            lambda: {"requests": 0, "rows": 0, "valid": 0, "warn": 0, "invalid": 0, "errors": 0}
        )
        self._replays: dict[str, int] = defaultdict(int)
        self._last_health: dict[str, object] | None = None
        self._last_models: dict[str, str | None] = {}

    def record_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        elapsed_ms: float,
        principal_id: str | None = None,
        correlation_id: str | None = None,
        required_scope: str | None = None,
    ) -> None:
        key = f"{method.upper()} {path}"
        with self._lock:
            record = self._requests[key]
            record["count"] = int(record["count"]) + 1
            record["errors"] = int(record["errors"]) + int(status_code >= 400)
            record["latency_ms_sum"] = float(record["latency_ms_sum"]) + elapsed_ms
            record["latency_ms_max"] = max(float(record["latency_ms_max"]), elapsed_ms)
        self.emit(
            "http_request",
            route=key,
            status_code=status_code,
            elapsed_ms=round(elapsed_ms, 3),
            principal_id=principal_id,
            correlation_id=correlation_id,
            required_scope=required_scope,
        )

    def record_health(self, result: dict[str, object]) -> None:
        with self._lock:
            self._last_health = result
        self.emit("readiness", status=result.get("status"), components=result.get("components"))

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            requests = {
                route: {
                    **record,
                    "latency_ms_average": (
                        float(record["latency_ms_sum"]) / int(record["count"])
                        if int(record["count"])
                        else 0.0
                    ),
                }
                for route, record in self._requests.items()
            }
            predictions = {mode: dict(record) for mode, record in self._predictions.items()}
            replays = dict(self._replays)
            last_health = self._last_health
            last_models = dict(self._last_models)
        return {
            "schema": "market_predictor.runtime_metrics",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "started_at_utc": self.started_at.isoformat(),
            "requests": requests,
            "predictions": predictions,
            "prediction_outcomes": replays,
            "last_models": last_models,
            "last_health": last_health,
            "memory": memory_usage(),
        }

    @staticmethod
    def emit(event: str, **fields: Any) -> None:
        payload = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "event": event,
            **fields,
        }
        LOGGER.info(json.dumps(payload, sort_keys=True, default=str))
