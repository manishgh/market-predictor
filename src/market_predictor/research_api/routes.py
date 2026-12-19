"""Canonical V1 FastAPI routes for the Three-Cohort research and live-shadow API."""
from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Query
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator

from market_predictor.core.prediction_contracts import (
    PredictionApiErrorEnvelope,
    PredictionConflictError,
    PredictionNotFoundError,
    PredictionReadinessError,
    PredictionValidationError,
)
from market_predictor.research_api.errors import (
    ResearchFeatureUnavailableError,
    ResearchModelUnavailableError,
)
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    code: {"model": PredictionApiErrorEnvelope}
    for code in (401, 403, 404, 409, 413, 422, 429, 503)
}


class ThreeCohortPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cohort: Literal["sp500", "midcap_liquid", "catalyst_earnings"] = Field(
        examples=["sp500"],
        description="One of the three server-owned research cohorts listed by GET /v1/research/cohorts.",
    )
    session_date: date = Field(
        examples=["2019-07-09"],
        description="Exact historical exchange session with verified saved out-of-sample cohort predictions.",
    )
    tickers: (
        Annotated[
            list[str],
            Field(
                min_length=1,
                max_length=100,
                examples=[["MSFT", "AAPL"]],
                description="Optional canonical US symbols; if omitted, returns the top_k ranked candidates.",
            ),
        ]
        | None
    ) = None
    top_k: int = Field(
        default=15,
        ge=1,
        le=100,
        description="Maximum ranked candidates to return when tickers is omitted.",
    )
    exclude_binary_biotech: bool = Field(
        default=False,
        description="When true, excludes candidates flagged with binary biotech event risk.",
    )

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, tickers: list[str] | None) -> list[str] | None:
        if tickers is None:
            return None
        normalized = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
        if any(re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", ticker) is None for ticker in normalized):
            raise ValueError("tickers must use canonical US symbol syntax")
        return normalized


class MonitoredPositionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticker: str = Field(min_length=1, max_length=15, examples=["NVDA"])
    entry_date: date | None = Field(default=None, examples=["2024-04-01"])

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, ticker: str) -> str:
        normalized = ticker.strip().upper()
        if re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", normalized) is None:
            raise ValueError("ticker must use canonical US symbol syntax")
        return normalized


class ThreeCohortMonitorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cohort: Literal["sp500", "midcap_liquid", "catalyst_earnings"] = Field(
        default="sp500",
        description="Cohort to evaluate held positions and watchlist candidates against.",
    )
    session_date: date | None = Field(
        default=None,
        description="Optional exact saved session date; defaults to latest verified live shadow or bundle session.",
    )
    positions: list[MonitoredPositionInput] = Field(
        default_factory=list,
        max_length=100,
        description="Open positions evaluated with currently_held=True (hold threshold 65%).",
    )
    watchlist: list[str] = Field(
        default_factory=list,
        max_length=100,
        description="Watchlist symbols evaluated with currently_held=False (buy threshold 85%).",
    )
    exclude_binary_biotech: bool = Field(
        default=True,
        description="When true, vetoes new watchlist entries flagged as binary biotech.",
    )

    @field_validator("watchlist")
    @classmethod
    def validate_watchlist(cls, tickers: list[str]) -> list[str]:
        normalized = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
        if any(re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", ticker) is None for ticker in normalized):
            raise ValueError("watchlist must use canonical US symbol syntax")
        return normalized


def register_three_cohort_routes(
    app: FastAPI,
    cohorts: ThreeCohortResearchService,
    *,
    max_tickers_per_request: int = 100,
) -> None:
    if max_tickers_per_request < 1:
        raise ValueError("three-cohort request ticker limit must be positive")
    auth_docs = [
        Depends(
            HTTPBearer(
                auto_error=False,
                scheme_name="ApiBearer",
                description="Use the bearer token configured for the canonical V1 API (predictions.read scope).",
            )
        )
    ]

    @app.get(
        "/v1/research/cohorts",
        summary="List the three verified research equity cohorts",
        description=(
            "Reports integrity, provenance hashes, and saved session date coverage for the three "
            "equity cohorts (sp500, midcap_liquid, catalyst_earnings). Research-only; actionable is always false."
        ),
        dependencies=auth_docs,
        responses=ERROR_RESPONSES,
    )
    def cohort_catalog() -> dict[str, object]:
        return {
            "boundary": "research_only",
            "actionable": False,
            "cohorts": cohorts.cohort_states(),
        }

    @app.post(
        "/v1/research/cohorts/predict",
        summary="Query verified out-of-sample rankings for one research cohort",
        description=(
            "Reads SHA-256 verified saved out-of-sample rankings for a single research cohort on an exact "
            "historical session date. Research-only estimates; actionable is always false and raw prices, "
            "news, features, or artifact paths are not accepted."
        ),
        dependencies=auth_docs,
        responses=ERROR_RESPONSES,
    )
    def cohort_predict(request: ThreeCohortPredictRequest) -> dict[str, Any]:
        if request.tickers is not None and len(request.tickers) > max_tickers_per_request:
            raise PredictionValidationError
        return _query(
            cohorts.predict,
            cohort=request.cohort,
            session_date=request.session_date,
            tickers=request.tickers,
            top_k=request.top_k,
            exclude_binary_biotech=request.exclude_binary_biotech,
        )

    @app.get(
        "/v1/research/cohorts/latest-shadow",
        summary="Serve the latest SHA-256 verified pre-entry shadow shortlist",
        description=(
            "Returns ranked candidates from the latest verified three-cohort pre-entry shadow snapshot "
            "(enforcing SHA-256 integrity and recorded_at_utc < intended_entry_open_utc). "
            "Always research_only=true and actionable=false."
        ),
        dependencies=auth_docs,
        responses=ERROR_RESPONSES,
    )
    def cohort_latest_shadow(
        cohort: Literal["sp500", "midcap_liquid", "catalyst_earnings"] = Query(default="sp500"),
        top_k: int = Query(default=5, ge=1, le=100),
        exclude_binary_biotech: bool = Query(default=True),
        decision_date: date | None = Query(default=None),
    ) -> dict[str, Any]:
        return _query(
            cohorts.latest_shadow,
            cohort=cohort,
            top_k=top_k,
            exclude_binary_biotech=exclude_binary_biotech,
            decision_date=decision_date,
        )

    @app.post(
        "/v1/research/cohorts/monitor",
        summary="Monitor held positions and watchlist candidates with Two-Signal and fundamental scorecards",
        description=(
            "Evaluates open positions (currently_held=true, hold>=65%) and watchlist candidates "
            "(currently_held=false, buy>=85%) with separate technical_signal, catalyst_news_signal, "
            "and advisory fundamental_signal. Always research_only=true and actionable=false."
        ),
        dependencies=auth_docs,
        responses=ERROR_RESPONSES,
    )
    def cohort_monitor(request: ThreeCohortMonitorRequest) -> dict[str, Any]:
        unique_count = len({p.ticker for p in request.positions} | set(request.watchlist))
        if unique_count == 0 or unique_count > max_tickers_per_request:
            raise PredictionValidationError
        return _query(
            cohorts.monitor,
            cohort=request.cohort,
            positions=[p.model_dump(mode="json") for p in request.positions],
            watchlist=request.watchlist,
            session_date=request.session_date,
            exclude_binary_biotech=request.exclude_binary_biotech,
        )


def _query(method: Any, **parameters: Any) -> dict[str, Any]:
    try:
        result: dict[str, Any] = method(**parameters)
    except KeyError as exc:
        raise PredictionNotFoundError from exc
    except ResearchModelUnavailableError as exc:
        raise PredictionConflictError from exc
    except ResearchFeatureUnavailableError as exc:
        raise PredictionReadinessError from exc
    return {"boundary": "research_only", "warning": "Research cohort estimates; actionable is false.", **result}
