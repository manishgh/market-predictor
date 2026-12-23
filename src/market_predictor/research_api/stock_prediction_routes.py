"""HTTP routes of the four display-only predictions per stock."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, Query
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator

from market_predictor.core.prediction_contracts import PredictionValidationError
from market_predictor.research_api.routes import ERROR_RESPONSES, canonical_tickers
from market_predictor.research_api.stock_predictions_service import StockPredictionsService


class StockPredictionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(min_length=1, max_length=500, examples=[["NVDA", "FIX"]], description="US symbols, written like BRK-B.")

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, tickers: list[str]) -> list[str]:
        return canonical_tickers(tickers)


def register_stock_prediction_routes(app: FastAPI, service: StockPredictionsService, *, max_tickers_per_request: int) -> None:
    auth_docs = [Depends(HTTPBearer(auto_error=False, scheme_name="ApiBearer"))]

    @app.post(
        "/v1/research/predictions", summary="Four predictions for each stock", dependencies=auth_docs, responses=ERROR_RESPONSES,
        description="Mid-cap rank, S&P 500 momentum, next earnings move and general outlook. For display only, never an order.",
    )
    def stock_predictions(request: StockPredictionsRequest) -> dict[str, Any]:
        if len(request.tickers) > max_tickers_per_request:
            raise PredictionValidationError
        return service.predict(tickers=request.tickers)

    @app.get(
        "/v1/research/predictions/earnings", summary="Coming earnings reports", dependencies=auth_docs, responses=ERROR_RESPONSES,
        description="Companies that report soon, with the size of the move to expect and their last four reactions.",
    )
    def upcoming_earnings(days: int = Query(default=7, ge=1, le=60)) -> dict[str, Any]:
        return service.upcoming_earnings(days=days)

    @app.get(
        "/v1/research/predictions/models", summary="What each prediction means and how far to trust it",
        dependencies=auth_docs, responses=ERROR_RESPONSES,
    )
    def prediction_models() -> dict[str, Any]:
        return service.models()


__all__ = ["StockPredictionsRequest", "register_stock_prediction_routes"]
