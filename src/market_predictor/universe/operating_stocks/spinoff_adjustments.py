"""Hash-bound SEC Form 8-K Item 2.01 spin-off price adjustments for wider US panel series.

When a parent issuer completes a tax-free pro-rata spin-off and remains listed under a
continuing or renamed symbol (e.g., ``NCR`` -> ``VYX`` distributing ``0.5`` ``NATL`` shares
on ``2023-10-17``) without retroactive spin-off adjustment in the upstream bar feed,
this module scales pre-distribution ``open/high/low/close`` by the standard ex-distribution
value factor ``parent_open / (parent_open + ratio * spinco_open)`` and divides ``volume``
by the same factor so historical dollar volume (``close * volume``) remains invariant.

Causality invariant: an adjustment is applied strictly when the loaded panel reaches or
passes ``ex_distribution_date`` (never on earlier ``development_end`` cutoffs).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class VerifiedSpinOffAdjustment:
    """One SEC Form 8-K Item 2.01 verified spin-off price adjustment contract."""

    cik: str
    pre_spinoff_ticker: str
    post_spinoff_ticker: str
    spinco_ticker: str
    ex_distribution_date: date
    spinco_shares_per_parent_share: float
    parent_ex_open_usd: float
    spinco_ex_open_usd: float
    source_reference: str
    source_sha256: str

    @property
    def price_adjustment_factor(self) -> float:
        total_ex_value = self.parent_ex_open_usd + (
            self.spinco_shares_per_parent_share * self.spinco_ex_open_usd
        )
        return float(self.parent_ex_open_usd / total_ex_value)


VERIFIED_SPINOFF_ADJUSTMENTS: Final[tuple[VerifiedSpinOffAdjustment, ...]] = (
    VerifiedSpinOffAdjustment(
        cik="0000070866",
        pre_spinoff_ticker="NCR",
        post_spinoff_ticker="VYX",
        spinco_ticker="NATL",
        ex_distribution_date=date(2023, 10, 17),
        spinco_shares_per_parent_share=0.5,
        parent_ex_open_usd=16.50,
        spinco_ex_open_usd=20.50,
        source_reference=(
            "data/raw/sec_midcap_merger_completion_documents/"
            "NCR_0000070866_0001193125-23-257806_d569776d8k.htm"
        ),
        source_sha256="5047d9b6f987e3a331ff8352a903aa4f3aa82fe08780739d581b27863a9762c0",
    ),
)


def apply_verified_spinoff_bar_adjustments(
    matrices: dict[str, npt.NDArray[np.float32]],
    *,
    sessions: npt.NDArray[np.datetime64],
    selected_ciks: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Apply causal pre-ex-date spin-off scaling in place when ``sessions[-1] >= ex_distribution_date``."""
    if sessions.size == 0 or not selected_ciks:
        return []

    cik_to_col = {cik: idx for idx, cik in enumerate(selected_ciks)}
    last_session_day = np.datetime64(sessions[-1], "D")
    audit: list[dict[str, Any]] = []

    for rec in VERIFIED_SPINOFF_ADJUSTMENTS:
        col_idx = cik_to_col.get(rec.cik)
        ex_np = np.datetime64(rec.ex_distribution_date.isoformat(), "D")
        if col_idx is None or last_session_day < ex_np:
            continue

        ex_row = int(np.searchsorted(sessions, ex_np, side="left"))
        if ex_row <= 0 or ex_row >= sessions.size or sessions[ex_row] != ex_np:
            continue

        prev_close = float(matrices["close"][ex_row - 1, col_idx])
        ex_open = float(matrices["open"][ex_row, col_idx])
        if not (np.isfinite(prev_close) and np.isfinite(ex_open) and ex_open > 0.0):
            continue
        # Idempotency guard: only scale if the upstream series still exhibits the unadjusted ex-date drop.
        if (prev_close / ex_open) <= 1.35:
            continue

        factor = np.float32(rec.price_adjustment_factor)
        inv_factor = np.float32(1.0 / rec.price_adjustment_factor)
        for px_field in ("open", "high", "low", "close"):
            if px_field in matrices:
                matrices[px_field][:ex_row, col_idx] *= factor
        if "volume" in matrices:
            matrices["volume"][:ex_row, col_idx] *= inv_factor

        audit.append(
            {
                "cik": rec.cik,
                "pre_spinoff_ticker": rec.pre_spinoff_ticker,
                "post_spinoff_ticker": rec.post_spinoff_ticker,
                "spinco_ticker": rec.spinco_ticker,
                "ex_distribution_date": rec.ex_distribution_date.isoformat(),
                "price_adjustment_factor": round(float(rec.price_adjustment_factor), 8),
                "adjusted_sessions_count": ex_row,
                "source_reference": rec.source_reference,
                "source_sha256": rec.source_sha256,
            }
        )
    return audit


__all__ = [
    "VERIFIED_SPINOFF_ADJUSTMENTS",
    "VerifiedSpinOffAdjustment",
    "apply_verified_spinoff_bar_adjustments",
]
