from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from market_predictor.core.symbols import normalized_ticker

CANONICAL_SCHEMA_VERSION = "market_data"
AvailabilityPolicy = Literal["observed", "market_interval_close", "provider_publication_proxy"]
SourceCollectionStatus = Literal["observed", "observed_empty", "partial", "failed", "disabled", "not_collected"]


class CanonicalContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return value.astimezone(UTC)


class CanonicalEvent(CanonicalContract):
    event_id: str = Field(min_length=16)
    ticker: str
    security_id: str = Field(min_length=1)
    source_family: str = Field(min_length=1)
    source: str = Field(min_length=1)
    published_at_utc: datetime
    provider_updated_at_utc: datetime | None = None
    first_seen_at_utc: datetime
    available_at_utc: datetime
    sentiment_scored_at_utc: datetime | None = None
    feature_available_at_utc: datetime
    title: str = Field(min_length=1)
    url: str = ""
    summary: str = ""
    text: str = ""
    sentiment_numeric: float | None = Field(default=None, ge=-1, le=1)
    relevance: float | None = Field(default=None, ge=0)
    availability_policy: AvailabilityPolicy
    raw_sha256: str = Field(min_length=64, max_length=64)
    schema_version: str = CANONICAL_SCHEMA_VERSION

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str) -> str:
        return normalized_ticker(value)

    @field_validator(
        "published_at_utc",
        "provider_updated_at_utc",
        "first_seen_at_utc",
        "available_at_utc",
        "sentiment_scored_at_utc",
        "feature_available_at_utc",
    )
    @classmethod
    def normalize_timestamp(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _utc(value)

    @field_validator("source_family", "source")
    @classmethod
    def normalize_source(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("security_id")
    @classmethod
    def normalize_security_id(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_availability(self) -> Self:
        content_timestamp = max(
            self.published_at_utc,
            self.provider_updated_at_utc or self.published_at_utc,
        )
        if self.available_at_utc < content_timestamp:
            raise ValueError("event availability precedes provider content timestamp")
        if self.availability_policy == "observed" and self.available_at_utc < self.first_seen_at_utc:
            raise ValueError("observed event availability precedes first_seen_at_utc")
        if self.sentiment_numeric is not None and self.sentiment_scored_at_utc is None:
            raise ValueError("scored sentiment requires sentiment_scored_at_utc")
        if self.sentiment_scored_at_utc is not None and self.sentiment_scored_at_utc < self.available_at_utc:
            raise ValueError("sentiment cannot be scored before event availability")
        expected_feature_time = self.sentiment_scored_at_utc or self.available_at_utc
        if self.feature_available_at_utc != expected_feature_time:
            raise ValueError("feature_available_at_utc must include sentiment scoring latency")
        return self


class SourceCollection(CanonicalContract):
    collection_id: str = Field(min_length=8)
    ticker: str
    source_family: str = Field(min_length=1)
    requested_start_utc: datetime
    requested_end_utc: datetime
    started_at_utc: datetime
    completed_at_utc: datetime
    status: SourceCollectionStatus
    row_count: int = Field(ge=0)
    error_type: str | None = None
    schema_version: str = CANONICAL_SCHEMA_VERSION

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str) -> str:
        return normalized_ticker(value)

    @field_validator("source_family")
    @classmethod
    def normalize_source_family(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("requested_start_utc", "requested_end_utc", "started_at_utc", "completed_at_utc")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return _utc(value)

    @model_validator(mode="after")
    def validate_collection(self) -> Self:
        if self.requested_end_utc < self.requested_start_utc:
            raise ValueError("source collection request window is reversed")
        if self.completed_at_utc < self.started_at_utc:
            raise ValueError("source collection completion precedes start")
        if self.requested_end_utc > self.completed_at_utc:
            raise ValueError("source collection cannot complete before its requested coverage end")
        if self.status in {"observed", "partial"} and self.row_count == 0:
            raise ValueError("observed or partial source collection requires rows")
        if self.status not in {"observed", "partial"} and self.row_count != 0:
            raise ValueError("only observed or partial source collections can have rows")
        if self.status in {"failed", "partial"} and not self.error_type:
            raise ValueError("failed or partial source collection requires error_type")
        if self.status not in {"failed", "partial"} and self.error_type:
            raise ValueError("error_type is only valid for failed or partial source collections")
        return self
