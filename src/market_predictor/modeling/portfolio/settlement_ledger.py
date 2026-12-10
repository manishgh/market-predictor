"""Documentary corporate-action settlement resolver for unresolved holding exits.

Resolves missing terminal exit opens in continuous rebalance windows ONLY when a
hash-bound documentary record (cash merger, redemption, or worthless removal)
establishes exact cash consideration per share within ``(entry_date, exit_date]``.
Unverified entries, stock-only mergers lacking verified cash valuation, and
non-documentary fallbacks remain explicitly unresolved (``np.nan``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, TypeVar

import numpy as np

ALLOWED_SETTLEMENT_ACTIONS: frozenset[str] = frozenset(
    {"cash_merger", "redemption", "worthless_removal"}
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class _WindowsLike(Protocol):
    decision_rows: np.ndarray[Any, Any]
    entry_rows: np.ndarray[Any, Any]
    exit_rows: np.ndarray[Any, Any]
    tradable: np.ndarray[Any, Any]
    stock_returns: np.ndarray[Any, Any]
    missing_exit_fallbacks: int


_W = TypeVar("_W", bound=_WindowsLike)


@dataclass(frozen=True, slots=True)
class DocumentarySettlement:
    """One verified cash-out or worthless-removal settlement event."""

    security_id: str
    ticker: str
    effective_date: str
    action_type: str
    cash_per_share_usd: float
    source_reference: str
    source_sha256: str
    payable_date: str | None = None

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
        if self.action_type == "worthless_removal" and self.cash_per_share_usd != 0.0:
            raise ValueError("worthless_removal must have cash_per_share_usd == 0.0")
        if self.action_type in {"cash_merger", "redemption"} and self.cash_per_share_usd <= 0.0:
            raise ValueError(f"{self.action_type} requires cash_per_share_usd > 0.0")
        if not self.source_reference.strip():
            raise ValueError("source_reference must be non-empty")
        if not _SHA256_RE.match(self.source_sha256.lower()):
            raise ValueError(f"invalid 64-hex source_sha256: {self.source_sha256!r}")


@dataclass(frozen=True, slots=True)
class SettlementResolutionRecord:
    """Audit record for one missing exit resolved by documentary settlement."""

    rebalance_index: int
    decision_date: str
    entry_date: str
    exit_date: str
    security_id: str
    ticker: str
    action_type: str
    effective_date: str
    entry_unadjusted_open_usd: float
    cash_per_share_usd: float
    settlement_return: float
    source_reference: str
    source_sha256: str


@dataclass(frozen=True, slots=True)
class SettlementAuditSummary:
    """Summary of documentary settlement resolution over continuous windows."""

    initial_unresolved_cells: int
    resolved_cells: int
    remaining_unresolved_cells: int
    rejected_invalid_records: int
    resolved_details: tuple[SettlementResolutionRecord, ...]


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
        )
        rec.validate()
        key = (rec.security_id, rec.effective_date)
        if key in seen_keys:
            raise ValueError(f"duplicate documentary settlement for {key}")
        seen_keys.add(key)
        records.append(rec)
    return tuple(records)


def apply_documentary_settlements_to_windows(
    windows: _W,
    *,
    sessions: Sequence[str],
    security_ids: Sequence[str],
    entry_unadjusted_opens: np.ndarray[Any, Any],
    settlements: Sequence[DocumentarySettlement],
) -> tuple[_W, SettlementAuditSummary]:
    """Resolve ONLY missing (``NaN``) tradable exit cells backed by verified cash settlements."""
    k_len, n_sec = windows.stock_returns.shape
    if len(security_ids) != n_sec:
        raise ValueError(f"security_ids length {len(security_ids)} != windows columns {n_sec}")
    if entry_unadjusted_opens.shape != (len(sessions), n_sec):
        raise ValueError(
            f"entry_unadjusted_opens shape {entry_unadjusted_opens.shape} != {(len(sessions), n_sec)}"
        )

    by_sid: dict[str, list[DocumentarySettlement]] = {}
    rejected = 0
    for rec in settlements:
        try:
            rec.validate()
        except ValueError:
            rejected += 1
            continue
        by_sid.setdefault(rec.security_id, []).append(rec)

    updated_returns = windows.stock_returns.copy()
    initial_unresolved = int((windows.tradable & ~np.isfinite(updated_returns)).sum())
    resolved_details: list[SettlementResolutionRecord] = []

    for k_idx in range(k_len):
        d_date = str(sessions[int(windows.decision_rows[k_idx])])
        e_row = int(windows.entry_rows[k_idx])
        x_row = int(windows.exit_rows[k_idx])
        e_date = str(sessions[e_row])
        x_date = str(sessions[x_row])

        missing_cols = np.flatnonzero(windows.tradable[k_idx] & ~np.isfinite(updated_returns[k_idx]))
        for col_idx in missing_cols:
            sid = str(security_ids[int(col_idx)])
            candidates = [
                rec
                for rec in by_sid.get(sid, ())
                if e_date < rec.effective_date <= x_date
            ]
            if len(candidates) != 1:
                continue
            rec = candidates[0]
            raw_entry = float(entry_unadjusted_opens[e_row, int(col_idx)])
            if not np.isfinite(raw_entry) or raw_entry <= 0.0:
                continue
            ret = float(rec.cash_per_share_usd / raw_entry - 1.0)
            updated_returns[k_idx, int(col_idx)] = ret
            resolved_details.append(
                SettlementResolutionRecord(
                    rebalance_index=k_idx,
                    decision_date=d_date,
                    entry_date=e_date,
                    exit_date=x_date,
                    security_id=sid,
                    ticker=rec.ticker,
                    action_type=rec.action_type,
                    effective_date=rec.effective_date,
                    entry_unadjusted_open_usd=raw_entry,
                    cash_per_share_usd=rec.cash_per_share_usd,
                    settlement_return=ret,
                    source_reference=rec.source_reference,
                    source_sha256=rec.source_sha256,
                )
            )

    remaining_unresolved = int((windows.tradable & ~np.isfinite(updated_returns)).sum())
    updated_windows = replace(
        windows,  # type: ignore[type-var]
        stock_returns=updated_returns,
        missing_exit_fallbacks=remaining_unresolved,
    )
    summary = SettlementAuditSummary(
        initial_unresolved_cells=initial_unresolved,
        resolved_cells=len(resolved_details),
        remaining_unresolved_cells=remaining_unresolved,
        rejected_invalid_records=rejected,
        resolved_details=tuple(resolved_details),
    )
    return updated_windows, summary


def build_alpaca_cash_merger_settlements(
    corporate_actions_payload: Sequence[dict[str, Any]],
    *,
    ticker_to_security_id: dict[str, str],
    source_reference: str,
    source_sha256: str,
) -> tuple[DocumentarySettlement, ...]:
    """Extract verified ``cash_mergers`` & ``worthless_removals`` from retained Alpaca CA bundles."""
    out: list[DocumentarySettlement] = []
    seen: set[tuple[str, str]] = set()
    for block in corporate_actions_payload:
        anns = block.get("announcements", {}) if isinstance(block, dict) else {}
        if not isinstance(anns, dict):
            continue
        for item in anns.get("cash_mergers", []) or []:
            ticker = str(item.get("acquiree_symbol") or "").strip().upper()
            sid = ticker_to_security_id.get(ticker)
            eff = str(item.get("effective_date") or "").strip()
            rate = item.get("rate")
            if not sid or not eff or rate is None:
                continue
            key = (sid, eff)
            if key in seen:
                continue
            rec = DocumentarySettlement(
                security_id=sid,
                ticker=ticker,
                effective_date=eff,
                action_type="cash_merger",
                cash_per_share_usd=float(rate),
                source_reference=f"{source_reference}#cash_merger:{item.get('id', ticker)}",
                source_sha256=source_sha256.lower(),
                payable_date=str(item["payable_date"]) if item.get("payable_date") else None,
            )
            rec.validate()
            seen.add(key)
            out.append(rec)
        for item in anns.get("worthless_removals", []) or []:
            ticker = str(item.get("symbol") or "").strip().upper()
            sid = ticker_to_security_id.get(ticker)
            eff = str(item.get("effective_date") or "").strip()
            if not sid or not eff:
                continue
            key = (sid, eff)
            if key in seen:
                continue
            rec = DocumentarySettlement(
                security_id=sid,
                ticker=ticker,
                effective_date=eff,
                action_type="worthless_removal",
                cash_per_share_usd=0.0,
                source_reference=f"{source_reference}#worthless_removal:{item.get('id', ticker)}",
                source_sha256=source_sha256.lower(),
                payable_date=None,
            )
            rec.validate()
            seen.add(key)
            out.append(rec)
    return tuple(out)


__all__ = [
    "ALLOWED_SETTLEMENT_ACTIONS",
    "DocumentarySettlement",
    "SettlementAuditSummary",
    "SettlementResolutionRecord",
    "apply_documentary_settlements_to_windows",
    "build_alpaca_cash_merger_settlements",
    "load_verified_settlement_ledger",
]
