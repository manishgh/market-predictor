"""One V1 route adapter for frozen-model history and fresh research forecasts."""
from __future__ import annotations

import re
from datetime import UTC, date, datetime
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
from market_predictor.research_api.forecast import ReturnForecastService
from market_predictor.research_api.service import (
    ResearchFeatureUnavailableError,
    ResearchModelService,
    ResearchModelUnavailableError,
)
from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService

RETURN_DESCRIPTION = (
    "Returns signed ten-session stock net return minus SPY gross return as a fraction: "
    "-0.012 means -1.2 percentage points relative to SPY. These are research estimates, "
    "not probabilities or trading instructions. No serving, promotion or trading admission is granted. "
    "Model artifacts and observed price/news inputs are owned by the server; raw prices, news, "
    "feature values and artifact paths are not accepted in requests."
)
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    code: {"model": PredictionApiErrorEnvelope}
    for code in (401, 403, 404, 409, 413, 422, 429, 503)
}


class ReturnModelQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1, max_length=64, examples=["technical_ridge"],
        description="One of the six server-owned model ids listed by GET /v1/research/models.")
    tickers: Annotated[list[str], Field(min_length=1, max_length=100, examples=[["MSFT", "AAPL"]],
        description="Canonical US symbols; the configured per-request ticker limit also applies.")]

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, tickers: list[str]) -> list[str]:
        normalized = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
        if any(re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", ticker) is None for ticker in normalized):
            raise ValueError("tickers must use canonical US symbol syntax")
        return normalized


class HistoricalReturnRequest(ReturnModelQuery):
    session_date: date = Field(examples=["2021-07-21"],
        description="Exact historical exchange session with retained temporal out-of-fold predictions.")


class ReturnForecastRequest(ReturnModelQuery):
    as_of: datetime | None = Field(default=None,
        description="Optional timezone-aware cutoff; defaults to current UTC. Current observed inputs must cover this decision.")

    @field_validator("as_of")
    @classmethod
    def validate_as_of(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        return value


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
        description="Optional exact saved session date; defaults to latest verified session in bundle.",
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


def register_return_model_routes(app: FastAPI, models: ResearchModelService,
                                 forecasts: ReturnForecastService, *, max_tickers_per_request: int = 100) -> None:
    if max_tickers_per_request < 1:
        raise ValueError("return-model request ticker limit must be positive")
    # Authentication remains in the shared API middleware; this exposes its bearer contract in Swagger.
    auth_docs = [Depends(HTTPBearer(auto_error=False, scheme_name="ApiBearer",
        description="Use the bearer token configured for the canonical V1 API (predictions.read scope)."))]

    def admit(request: ReturnModelQuery) -> None:
        if len(request.tickers) > max_tickers_per_request:
            raise PredictionValidationError

    @app.get("/v1/research/models", summary="List the six trained return specifications",
        description="Inventory and input availability only; no model is promoted or admitted for trading.",
        dependencies=auth_docs, responses=ERROR_RESPONSES)
    def model_catalog() -> dict[str, object]:
        states = models.model_states()
        for state in states:
            state["fresh_forecast_configured"] = forecasts.publication_configured()
            state["fresh_inputs_published"] = forecasts.inputs_published()
        return {"boundary": "research_only", "actionable": False, "models": states}

    @app.post("/v1/research/predict", summary="Read exact saved historical return predictions",
        description="Reads the requested session's saved temporal out-of-fold predictions without refitting. " + RETURN_DESCRIPTION,
        dependencies=auth_docs, responses=ERROR_RESPONSES)
    def history(request: HistoricalReturnRequest) -> dict[str, Any]:
        admit(request)
        return _query(models.predict, model_id=request.model_id, tickers=request.tickers,
                      session_date=request.session_date)

    @app.post("/v1/research/forecast", summary="Calculate a fresh return estimate",
        description="Uses the frozen final model and a current verified observed feature publication. " + RETURN_DESCRIPTION,
        dependencies=auth_docs, responses=ERROR_RESPONSES)
    def forecast(request: ReturnForecastRequest) -> dict[str, Any]:
        admit(request)
        return _query(forecasts.forecast, model_id=request.model_id, tickers=request.tickers,
                      as_of=request.as_of or datetime.now(UTC))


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
            "research-lane cohorts (sp500, midcap_liquid, catalyst_earnings). Research-only; actionable is always false."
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
    return {"boundary": "research_only", "warning": "Research return estimates; release acceptance is pending.", **result}
