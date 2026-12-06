"""Read-only Alpaca option contract reference evidence."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import requests

from market_predictor.catalyst_model_lab.prospective_collector import parse_occ_contract_symbol
from market_predictor.catalyst_model_lab.schemas import OptionContractSpec

ALPACA_OPTION_REFERENCE_ENDPOINT = "https://paper-api.alpaca.markets/v2/options/contracts"
_PAGE_TOKEN = re.compile(r"[A-Za-z0-9._~\-+/=]{1,2048}")
_REFERENCE_QUERY_KEYS = frozenset({
    "underlying_symbols", "status", "show_deliverables", "expiration_date_gte",
    "expiration_date_lte", "limit", "page_token",
})


def valid_page_token(token: str) -> bool:
    return _PAGE_TOKEN.fullmatch(token) is not None


class AlpacaOptionReferenceClient:
    """Issue a read-only contract reference GET on one pinned Alpaca route."""

    def __init__(self, key_id: str, secret_key: str) -> None:
        if not key_id.strip() or not secret_key.strip():
            raise ValueError("Existing Alpaca credentials are required for option contract reference")
        self._headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
            "Accept": "application/json",
        }

    def get(self, url: str, *, timeout: float) -> tuple[int, bytes]:
        parts = urlsplit(url)
        if parts._replace(query="").geturl() != ALPACA_OPTION_REFERENCE_ENDPOINT:
            raise ValueError("Request is outside the pinned read-only Alpaca option contract reference")
        query = parse_qs(parts.query, keep_blank_values=True, max_num_fields=len(_REFERENCE_QUERY_KEYS))
        if (
            set(query) - _REFERENCE_QUERY_KEYS
            or any(len(values) != 1 for values in query.values())
            or query.get("show_deliverables") != ["true"]
            or ("page_token" in query and not valid_page_token(query["page_token"][0]))
        ):
            raise ValueError("Invalid Alpaca option contract reference query")
        with requests.get(url, headers=self._headers, timeout=timeout, allow_redirects=False) as response:
            return response.status_code, response.content


def _uuid(raw: Any) -> UUID | None:
    try:
        return UUID(raw) if isinstance(raw, str) else None
    except ValueError:
        return None


def _decimal(raw: Any) -> Decimal | None:
    try:
        value = Decimal(raw) if isinstance(raw, str) else None
        return value if value is not None and value.is_finite() else None
    except InvalidOperation:
        return None


def standard_reference_spec(row: Mapping[str, Any], ticker: str, issuer_id: str) -> OptionContractSpec | None:
    """Verify OCC identity, 100-share multiplier and one ordinary 100-share equity deliverable."""
    symbol = row.get("symbol")
    if not isinstance(symbol, str):
        return None
    spec = parse_occ_contract_symbol(symbol, underlying_issuer_id=issuer_id)
    underlying_id = _uuid(row.get("underlying_asset_id"))
    if (
        spec is None
        or spec.contract_symbol != symbol
        or not spec.is_standard
        or spec.is_adjusted
        or spec.underlying_ticker != ticker.replace(".", "")
        or row.get("root_symbol") != spec.underlying_ticker
        or row.get("underlying_symbol") != ticker
        or row.get("type") != spec.option_type
        or row.get("expiration_date") != spec.expiration_date.isoformat()
        or _decimal(row.get("strike_price")) != Decimal(str(spec.strike))
        or row.get("status") != "active"
        or _uuid(row.get("id")) is None
        or underlying_id is None
        or _decimal(row.get("multiplier")) != 100
        or _decimal(row.get("size")) != 100
    ):
        return None
    deliverables = row.get("deliverables")
    if not isinstance(deliverables, list) or len(deliverables) != 1 or not isinstance(deliverables[0], dict):
        return None
    deliverable = deliverables[0]
    if (
        deliverable.get("type") != "equity"
        or deliverable.get("symbol") != ticker
        or _uuid(deliverable.get("asset_id")) != underlying_id
        or _decimal(deliverable.get("amount")) != 100
        or _decimal(deliverable.get("allocation_percentage")) != 100
        or deliverable.get("delayed_settlement") is not False
        or deliverable.get("settlement_method") not in ("BTOB", "CCC")
    ):
        return None
    return replace(spec, underlying_ticker=ticker, multiplier=100, is_standard=True, is_adjusted=False)
