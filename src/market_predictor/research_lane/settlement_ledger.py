"""Compatibility facade re-exporting documentary settlement resolver from ``modeling.portfolio.settlement_ledger``."""

from __future__ import annotations

from market_predictor.modeling.portfolio.settlement_ledger import (
    ALLOWED_SETTLEMENT_ACTIONS,
    DocumentarySettlement,
    SettlementAuditSummary,
    SettlementResolutionRecord,
    apply_documentary_settlements_to_windows,
    build_alpaca_cash_merger_settlements,
    load_verified_settlement_ledger,
)

__all__ = [
    "ALLOWED_SETTLEMENT_ACTIONS",
    "DocumentarySettlement",
    "SettlementAuditSummary",
    "SettlementResolutionRecord",
    "apply_documentary_settlements_to_windows",
    "build_alpaca_cash_merger_settlements",
    "load_verified_settlement_ledger",
]
