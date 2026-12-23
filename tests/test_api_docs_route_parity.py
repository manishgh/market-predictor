"""Verify that all canonical /v1/ HTTP routes are documented and retired routes stay absent."""

from __future__ import annotations

from pathlib import Path

import pytest

from market_predictor.api import create_app
from market_predictor.config import get_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_API_DOC = REPO_ROOT / "docs" / "research_api.md"

EXPECTED_DOCUMENTED_V1_ROUTES: tuple[str, ...] = (
    "/v1/health/live",
    "/v1/health/ready",
    "/v1/operations/health",
    "/v1/metrics",
    "/v1/research/cohorts",
    "/v1/research/cohorts/predict",
    "/v1/research/cohorts/latest-shadow",
    "/v1/research/cohorts/monitor",
    "/v1/research/predictions",
    "/v1/research/predictions/earnings",
    "/v1/research/predictions/models",
)

RETIRED_V1_ROUTES: tuple[str, ...] = (
    "/v1/predictions/swing",
    "/v1/replays/investment",
    "/v1/research/models",
    "/v1/research/predict",
    "/v1/research/forecast",
)


def test_documented_v1_routes_match_registered_fastapi_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_ENVIRONMENT", "development")
    monkeypatch.setenv("API_AUTH_MODE", "development")
    monkeypatch.setenv("API_DEVELOPMENT_BEARER_TOKEN", "dev-route-parity-token-at-least-32-chars")
    get_settings.cache_clear()
    try:
        app = create_app()
    finally:
        get_settings.cache_clear()

    registered = {getattr(route, "path", "") for route in app.routes}
    docs_text = RESEARCH_API_DOC.read_text(encoding="utf-8")

    for path in EXPECTED_DOCUMENTED_V1_ROUTES:
        assert path in registered, f"Route {path!r} is missing from FastAPI create_app()"
        assert path in docs_text, f"Route {path!r} is missing from docs/research_api.md"

    for retired in RETIRED_V1_ROUTES:
        assert retired not in registered, f"Retired route {retired!r} must not be registered"
