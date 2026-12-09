"""Pydantic archive request contracts and endpoint constants for ICTax distribution collection."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from market_predictor.evidence.contracts import ImmutableEvidenceContract, SourcePin

BASE_URL = "https://www.ictax.admin.ch"
SESSION_URL = BASE_URL + "/extern/api/authentication/session.json"
SEARCH_URL = BASE_URL + "/lsi/api/security"
STRUCTURED_URL = BASE_URL + "/extern/api/security/security.json"
HTML_URL = BASE_URL + "/extern/api/security/securityHtml.json"
SCHEMA = "market_predictor.ictax_archive"
MAXIMUM_RESPONSE_BYTES = 2 * 1024**2
MAXIMUM_REQUEST_BYTES = 4 * 1024**2


class CapturedTaxSource(ImmutableEvidenceContract):
    """Pinned raw response body and capture receipt for one ICTax HTTP response."""

    body: SourcePin
    receipt: SourcePin


class TaxFund(ImmutableEvidenceContract):
    """One requested security and sorted unique calendar years to archive from ICTax."""

    symbol: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9.\-]{0,15}$")]
    isin: Annotated[str, Field(pattern=r"^US[A-Z0-9]{9}[0-9]$")]
    years: Annotated[tuple[Annotated[int, Field(ge=2000, le=2100)], ...], Field(min_length=1, max_length=32)]

    @model_validator(mode="after")
    def ordered_years(self) -> Self:
        if tuple(sorted(set(self.years))) != self.years:
            raise ValueError("ICTax payment years must be sorted and unique")
        return self


class RetainedTaxPair(ImmutableEvidenceContract):
    """Previously captured ICTax structured/HTML pair retained without re-fetching."""

    symbol: str
    year: int
    structured: CapturedTaxSource
    gross_context: CapturedTaxSource


class ICTaxArchiveRequest(ImmutableEvidenceContract):
    """Frozen request policy governing one resumable ICTax archival collection job."""

    schema_name: Literal["market_predictor.ictax_archive_request"] = Field(alias="schema")
    funds: Annotated[tuple[TaxFund, ...], Field(min_length=1, max_length=32)]
    retained: Annotated[tuple[RetainedTaxPair, ...], Field(max_length=1024)] = ()
    retry_attempts: Annotated[int, Field(ge=1, le=5)] = 3
    timeout_seconds: Annotated[int, Field(ge=1, le=120)] = 30
    pause_seconds: Annotated[float, Field(ge=0, le=10)] = 1.0

    @model_validator(mode="after")
    def unique_population(self) -> Self:
        if len({f.symbol for f in self.funds}) != len(self.funds) or len({f.isin for f in self.funds}) != len(self.funds):
            raise ValueError("ICTax funds must have unique symbols and ISINs")
        requested = {(f.symbol, year) for f in self.funds for year in f.years}
        retained = [(item.symbol, item.year) for item in self.retained]
        if len(set(retained)) != len(retained) or not set(retained).issubset(requested):
            raise ValueError("ICTax retained sources must identify distinct requested fund-years")
        return self


def reference_date(year: int) -> int:
    """The observed public client uses UTC December 31 milliseconds."""
    return int(datetime(year, 12, 31, tzinfo=UTC).timestamp()) * 1000


def detail_request(fund: TaxFund, year: int, valor: int) -> dict[str, Any]:
    """Build the canonical ICTax detail POST payload for a fund, year, and valor number."""
    return {
        "isin": fund.isin,
        "valorNumber": valor,
        "referenceDate": reference_date(year),
        "language": "en",
        "isCantonBL": False,
    }


__all__ = [
    "BASE_URL",
    "HTML_URL",
    "MAXIMUM_REQUEST_BYTES",
    "MAXIMUM_RESPONSE_BYTES",
    "SCHEMA",
    "SEARCH_URL",
    "SESSION_URL",
    "STRUCTURED_URL",
    "CapturedTaxSource",
    "ICTaxArchiveRequest",
    "RetainedTaxPair",
    "TaxFund",
    "detail_request",
    "reference_date",
]
