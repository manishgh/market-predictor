from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import pandas as pd
from pydantic import Field

from market_predictor.canonical.contracts import (
    CANONICAL_SCHEMA_VERSION,
    CanonicalContract,
    CanonicalEvent,
    SourceCollection,
)
from market_predictor.core.errors import DataReadinessError


class CanonicalAuditCheck(CanonicalContract):
    name: str
    status: Literal["pass", "fail", "not_run"]
    failures: int = Field(ge=0)
    rows_checked: int = Field(ge=0)
    detail: str


class CanonicalAuditReport(CanonicalContract):
    schema_version: str = "market_data.audit"
    checks: tuple[CanonicalAuditCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.status == "pass" for check in self.checks)

    def raise_for_failure(self) -> None:
        failures = [check.name for check in self.checks if check.status != "pass"]
        if failures:
            raise DataReadinessError(f"canonical data audit failed: {', '.join(failures)}")


def audit_canonical_events(
    frame: pd.DataFrame,
    *,
    require_observed: bool = True,
) -> tuple[CanonicalAuditCheck, ...]:
    required = set(CanonicalEvent.model_fields)
    missing = sorted(required.difference(frame.columns))
    if missing:
        return (_fail("event_schema", len(frame), f"missing columns: {', '.join(missing)}"),)
    data = frame.copy()
    published = _utc_series(data["published_at_utc"])
    updated = _utc_series(data["provider_updated_at_utc"], allow_null=True)
    first_seen = _utc_series(data["first_seen_at_utc"])
    available = _utc_series(data["available_at_utc"])
    scored = _utc_series(data["sentiment_scored_at_utc"], allow_null=True)
    feature_available = _utc_series(data["feature_available_at_utc"])
    timestamp_failures = int(pd.concat([published, first_seen, available, feature_available], axis=1).isna().any(axis=1).sum())
    observed = data["availability_policy"].astype(str).eq("observed")
    ordering = (
        (available < published)
        | (updated.notna() & available.lt(updated))
        | (observed & (available < first_seen))
        | (feature_available < available)
    )
    has_sentiment = pd.to_numeric(data.get("sentiment_numeric"), errors="coerce").notna()
    expected_feature = scored.where(scored.notna(), available)
    ordering |= (has_sentiment & scored.isna()) | feature_available.ne(expected_feature)
    ordering_failures = int(ordering.fillna(True).sum())
    proxy_failures = int((~observed).sum()) if require_observed else 0
    duplicates = int(data["event_id"].astype(str).duplicated().sum())
    identity = data[
        ["event_id", "ticker", "security_id", "source_family"]
    ].fillna("").astype(str)
    identity_failures = int(identity.apply(lambda column: column.str.strip().eq("")).any(axis=1).sum())
    schema_failures = int(data["schema_version"].astype(str).ne(CANONICAL_SCHEMA_VERSION).sum())
    return (
        _check("event_schema", 0, len(data), "canonical columns present"),
        _check("event_timestamps", timestamp_failures, len(data), "required timestamps are timezone-aware UTC"),
        _check("event_availability_order", ordering_failures, len(data), "publication/observation/scoring precede features"),
        _check("event_observed_history", proxy_failures, len(data), "production requires observed first-seen history"),
        _check("event_identity", identity_failures + duplicates, len(data), "event identity is populated and unique"),
        _check("event_schema_version", schema_failures, len(data), "schema version matches"),
    )


def audit_source_collections(
    frame: pd.DataFrame,
    *,
    required_tickers: Iterable[str] = (),
    required_sources: Iterable[str] = (),
    require_success: bool = True,
) -> tuple[CanonicalAuditCheck, ...]:
    required_columns = set(SourceCollection.model_fields)
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        return (_fail("source_collection_schema", len(frame), f"missing columns: {', '.join(missing)}"),)
    invalid = 0
    records: list[SourceCollection] = []
    for row in frame.loc[:, list(SourceCollection.model_fields)].to_dict(
        orient="records"
    ):
        try:
            records.append(SourceCollection.model_validate(row))
        except ValueError:
            invalid += 1
    failures = sum(record.status in {"failed", "partial"} for record in records) if require_success else 0
    observed_pairs = {(record.ticker, record.source_family) for record in records if record.status in {"observed", "observed_empty"}}
    expected = {
        (str(ticker).strip().upper().replace("/", "."), str(source).strip().lower())
        for ticker in required_tickers
        for source in required_sources
    }
    missing_pairs = expected.difference(observed_pairs)
    return (
        _check("source_collection_rows", int(frame.empty), len(frame), "source collection artifact is not empty"),
        _check("source_collection_schema", invalid, len(frame), "collection records satisfy typed status semantics"),
        _check("source_collection_failures", failures, len(frame), "no required source collection failed"),
        _check("source_collection_coverage", len(missing_pairs), len(expected), "required ticker/source pairs were observed"),
    )


def _utc_series(values: pd.Series, *, allow_null: bool = False) -> pd.Series:
    def parse(value: object) -> pd.Timestamp:
        if allow_null and (value is None or pd.isna(value)):
            return pd.NaT
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            return pd.NaT
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            return pd.NaT
        return timestamp.tz_convert("UTC")

    return pd.to_datetime(values.map(parse), utc=True)


def _check(name: str, failures: int, rows: int, detail: str) -> CanonicalAuditCheck:
    return CanonicalAuditCheck(
        name=name,
        status="pass" if failures == 0 else "fail",
        failures=int(failures),
        rows_checked=int(rows),
        detail=detail,
    )


def _fail(name: str, rows: int, detail: str) -> CanonicalAuditCheck:
    return CanonicalAuditCheck(name=name, status="fail", failures=1, rows_checked=int(rows), detail=detail)
