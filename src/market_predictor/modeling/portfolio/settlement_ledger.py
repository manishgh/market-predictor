"""Documentary corporate-action settlement resolver for unresolved holding exits.

Resolves missing terminal exit opens in continuous rebalance windows ONLY when a
hash-bound documentary record (cash merger, cash-and-stock merger with verified
acquirer pricing, redemption, or worthless removal) establishes exact per-share
consideration within ``(entry_date, exit_date]``. Unverified entries, stock-only
mergers lacking verified acquirer valuation, and non-documentary fallbacks remain
explicitly unresolved (``np.nan``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALLOWED_SETTLEMENT_ACTIONS: frozenset[str] = frozenset(
    {"cash_merger", "cash_and_stock_merger", "redemption", "worthless_removal"}
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True)
class DocumentarySettlement:
    """One verified cash-out, cash-and-stock merger, or worthless-removal settlement event."""

    security_id: str
    ticker: str
    effective_date: str
    action_type: str
    cash_per_share_usd: float
    source_reference: str
    source_sha256: str
    payable_date: str | None = None
    acquirer_security_id: str | None = None
    acquirer_ticker: str | None = None
    stock_per_share_ratio: float = 0.0
    acquirer_unadjusted_price_usd: float | None = None

    def validate(self) -> None:
        if not self.security_id.strip():
            raise ValueError("security_id must be non-empty")
        if not self.ticker.strip():
            raise ValueError("ticker must be non-empty")
        if not _ISO_DATE_RE.match(self.effective_date):
            raise ValueError(f"invalid ISO effective_date: {self.effective_date!r}")
        if self.payable_date is not None and not _ISO_DATE_RE.match(self.payable_date):
            raise ValueError(f"invalid ISO payable_date: {self.payable_date!r}")
        if self.action_type not in ALLOWED_SETTLEMENT_ACTIONS:
            raise ValueError(
                f"unsupported settlement action_type {self.action_type!r}; "
                f"allowed={sorted(ALLOWED_SETTLEMENT_ACTIONS)}"
            )
        if not np.isfinite(self.cash_per_share_usd) or self.cash_per_share_usd < 0.0:
            raise ValueError(f"cash_per_share_usd must be finite and >= 0: {self.cash_per_share_usd!r}")
        if not np.isfinite(self.stock_per_share_ratio) or self.stock_per_share_ratio < 0.0:
            raise ValueError(f"stock_per_share_ratio must be finite and >= 0: {self.stock_per_share_ratio!r}")
        if self.action_type == "worthless_removal":
            if self.cash_per_share_usd != 0.0 or self.stock_per_share_ratio != 0.0:
                raise ValueError("worthless_removal must have zero cash and stock consideration")
        elif self.action_type in {"cash_merger", "redemption"}:
            if self.cash_per_share_usd <= 0.0:
                raise ValueError(f"{self.action_type} requires cash_per_share_usd > 0.0")
            if self.stock_per_share_ratio != 0.0 or self.acquirer_security_id is not None:
                raise ValueError(f"{self.action_type} must not carry stock-leg consideration")
        elif self.action_type == "cash_and_stock_merger":
            if self.stock_per_share_ratio <= 0.0:
                raise ValueError("cash_and_stock_merger requires stock_per_share_ratio > 0.0")
            if not (self.acquirer_security_id and self.acquirer_security_id.strip()):
                raise ValueError("cash_and_stock_merger requires non-empty acquirer_security_id")
            if not (self.acquirer_ticker and self.acquirer_ticker.strip()):
                raise ValueError("cash_and_stock_merger requires non-empty acquirer_ticker")
            if self.acquirer_unadjusted_price_usd is not None and (
                not np.isfinite(self.acquirer_unadjusted_price_usd)
                or self.acquirer_unadjusted_price_usd <= 0.0
            ):
                raise ValueError("acquirer_unadjusted_price_usd must be finite and > 0.0 when provided")
        if not self.source_reference.strip():
            raise ValueError("source_reference must be non-empty")
        if not _SHA256_RE.match(self.source_sha256.lower()):
            raise ValueError(f"invalid 64-hex source_sha256: {self.source_sha256!r}")

    def resolve_per_share_value_usd(
        self,
        *,
        observed_acquirer_unadjusted_price_usd: float | None = None,
        stock_liquidation_cost_rate: float = 0.0,
    ) -> tuple[float, float, float] | None:
        """Return ``(net_per_share_usd, stock_gross_per_share_usd, stock_sell_cost_per_share_usd)``."""
        if self.action_type == "worthless_removal":
            return 0.0, 0.0, 0.0
        if self.action_type in {"cash_merger", "redemption"}:
            return float(self.cash_per_share_usd), 0.0, 0.0
        if self.action_type == "cash_and_stock_merger":
            acq_px = (
                float(observed_acquirer_unadjusted_price_usd)
                if (
                    observed_acquirer_unadjusted_price_usd is not None
                    and np.isfinite(observed_acquirer_unadjusted_price_usd)
                    and observed_acquirer_unadjusted_price_usd > 0.0
                )
                else self.acquirer_unadjusted_price_usd
            )
            if acq_px is None or not np.isfinite(acq_px) or acq_px <= 0.0:
                return None
            stock_gross = float(self.stock_per_share_ratio * acq_px)
            stock_cost = float(stock_gross * max(0.0, stock_liquidation_cost_rate))
            net_val = float(self.cash_per_share_usd + stock_gross - stock_cost)
            return net_val, stock_gross, stock_cost
        return None


def load_verified_settlement_ledger(path: Path) -> tuple[DocumentarySettlement, ...]:
    """Load and strictly validate a JSON documentary settlement ledger."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != "market_predictor.research_lane.settlement_ledger.v1":
        raise ValueError(f"unexpected settlement ledger schema in {path}")
    raw_items = payload.get("settlements")
    if not isinstance(raw_items, list):
        raise ValueError(f"settlements must be a list in {path}")

    seen_keys: set[tuple[str, str]] = set()
    records: list[DocumentarySettlement] = []
    for item in raw_items:
        if not isinstance(item, dict):
            raise ValueError("settlement entry must be a JSON object")
        rec = DocumentarySettlement(
            security_id=str(item["security_id"]),
            ticker=str(item["ticker"]),
            effective_date=str(item["effective_date"]),
            action_type=str(item["action_type"]),
            cash_per_share_usd=float(item["cash_per_share_usd"]),
            source_reference=str(item["source_reference"]),
            source_sha256=str(item["source_sha256"]).lower(),
            payable_date=str(item["payable_date"]) if item.get("payable_date") is not None else None,
            acquirer_security_id=(
                str(item["acquirer_security_id"]) if item.get("acquirer_security_id") is not None else None
            ),
            acquirer_ticker=str(item["acquirer_ticker"]) if item.get("acquirer_ticker") is not None else None,
            stock_per_share_ratio=(
                float(item["stock_per_share_ratio"]) if item.get("stock_per_share_ratio") is not None else 0.0
            ),
            acquirer_unadjusted_price_usd=(
                float(item["acquirer_unadjusted_price_usd"])
                if item.get("acquirer_unadjusted_price_usd") is not None
                else None
            ),
        )
        rec.validate()
        key = (rec.security_id, rec.effective_date)
        if key in seen_keys:
            raise ValueError(f"duplicate documentary settlement for {key}")
        seen_keys.add(key)
        records.append(rec)
    return tuple(records)


__all__ = ["DocumentarySettlement", "load_verified_settlement_ledger"]
