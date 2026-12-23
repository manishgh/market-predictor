from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict


class _PredictionContract(BaseModel):
    # Unknown fields are refused, so a payload carrying retired fields is never silently accepted.
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

class PredictionServiceError(Exception):
    """Base class for stable, non-leaking service failures."""

    code: ClassVar[str] = "prediction_service_error"
    status_code: ClassVar[int] = 500
    retryable: ClassVar[bool] = False
    public_message: ClassVar[str] = "The prediction request could not be completed."


class PredictionValidationError(PredictionServiceError):
    code = "prediction_validation_error"
    status_code = 422
    public_message = "The prediction request is invalid."


class PredictionNotFoundError(PredictionServiceError):
    code = "prediction_not_found"
    status_code = 404
    public_message = "The requested prediction resource was not found."


class PredictionConflictError(PredictionServiceError):
    code = "prediction_conflict"
    status_code = 409
    public_message = "The prediction resource is in conflict with the requested operation."


class PredictionReadinessError(PredictionServiceError):
    code = "prediction_not_ready"
    status_code = 503
    retryable = True
    public_message = "Prediction inputs or models are not ready."


class PredictionApiError(_PredictionContract):
    code: str
    message: str
    correlation_id: str
    retryable: bool = False


class PredictionApiErrorEnvelope(_PredictionContract):
    error: PredictionApiError
