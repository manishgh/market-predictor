"""Dense session x security matrices and next-open-to-close research labels from daily bars.

Never reads rows dated after ``development_end``. Panel partitions for later years are not
opened, and every parquet read applies a row filter on session/bar date before rows reach Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from market_predictor.core.calendar import MARKET_TIMEZONE as MARKET_TIMEZONE
from market_predictor.core.errors import SealedPeriodError as SealedPeriodError
from market_predictor.evidence.hashing import file_sha256 as file_sha256

PANEL_DIRECTORY: Final = Path("data/features/edge_rebuild_swing_panel_20180529_20260708_v2")
BAR_DIRECTORY: Final = "combined_daily"
BAR_MANIFEST: Final = "combined_daily/_manifest.json"
PROFILE_DIRECTORY: Final = "final/panel/feature_profile=technical_market"
SEALED_PERIOD_START: Final = date(2024, 5, 29)
ELIGIBILITY_COLUMN: Final = "pre_catalyst_feature_eligible"
PANEL_COLUMNS: Final = (
    "ticker", "security_id", "sector", "session_date_et", "decision_time_utc",
    "membership_available_at_utc", "cross_section_eligible", ELIGIBILITY_COLUMN,
)
PRICE_FIELDS: Final = ("open", "high", "low", "close", "volume")


FloatMatrix = npt.NDArray[np.float32]
SessionArray = npt.NDArray[np.datetime64]
FloatArray = npt.NDArray[np.float64]
ReasonArray = npt.NDArray[np.int8]


def check_development_end(development_end: date, *, unseal_final_test_period: bool = False) -> None:
    if development_end >= SEALED_PERIOD_START and not unseal_final_test_period:
        raise SealedPeriodError(
            f"development end {development_end.isoformat()} reads the sealed period starting "
            f"{SEALED_PERIOD_START.isoformat()}; pass the explicit unseal-final-test-period override only "
            "after one candidate is frozen"
        )


@dataclass(frozen=True)
class ResearchPanel:
    """Adjusted daily prices with rows = XNYS sessions (SPY bars) and columns = security_id."""

    sessions: SessionArray
    security_ids: tuple[str, ...]
    open: FloatMatrix
    high: FloatMatrix
    low: FloatMatrix
    close: FloatMatrix
    volume: FloatMatrix
    eligible: npt.NDArray[np.bool_]
    sector: npt.NDArray[np.int16]
    sector_names: tuple[str, ...]
    spy_open: FloatMatrix
    spy_close: FloatMatrix
    qqq_open: FloatMatrix
    qqq_close: FloatMatrix
    development_end: date
    load_report: dict[str, Any] = field(default_factory=dict)
    input_sha256: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rows, columns = len(self.sessions), len(self.security_ids)
        for name in ("open", "high", "low", "close", "volume", "eligible", "sector"):
            if getattr(self, name).shape != (rows, columns):
                raise ValueError(f"research panel {name} shape differs from sessions x securities")
        for name in ("spy_open", "spy_close", "qqq_open", "qqq_close"):
            if getattr(self, name).shape != (rows,):
                raise ValueError(f"research panel {name} length differs from sessions")
        if len(set(self.security_ids)) != columns:
            raise ValueError("research panel security columns are not unique")
        if rows and (
            np.any(np.diff(self.sessions) <= np.timedelta64(0, "D"))
            or self.sessions[-1] > np.datetime64(self.development_end, "D")
        ):
            raise ValueError("research panel sessions are unordered or pass the development end")
