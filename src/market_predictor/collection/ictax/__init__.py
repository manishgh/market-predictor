"""Resumable ICTax distribution source archival collection and verification."""

from __future__ import annotations

from market_predictor.collection.ictax.archiver import (
    collect_ictax_archive,
    verify_ictax_archive,
)
from market_predictor.collection.ictax.models import (
    BASE_URL,
    HTML_URL,
    MAXIMUM_REQUEST_BYTES,
    MAXIMUM_RESPONSE_BYTES,
    SCHEMA,
    SEARCH_URL,
    SESSION_URL,
    STRUCTURED_URL,
    CapturedTaxSource,
    ICTaxArchiveRequest,
    RetainedTaxPair,
    TaxFund,
    detail_request,
    reference_date,
)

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
    "collect_ictax_archive",
    "detail_request",
    "reference_date",
    "verify_ictax_archive",
]
