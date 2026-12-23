"""Shared constants, session-clock helpers and containers for the historical research panel."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.core.calendar import MARKET_TIMEZONE, resolve_xnys_session_clock
from market_predictor.core.errors import DataReadinessError
from market_predictor.features.panel import ResearchPanel

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

CBOE_VOL_INDICES_PATH: Final[Path] = Path("data/research/research_lane/cboe_vol_indices/cboe_daily.parquet")
PRIMARY_DECISION_START: Final[date] = date(2019, 7, 9)
PRIMARY_HORIZON_SESSIONS: Final[int] = 21
DEFAULT_MIN_REALIZED_VOL_20D: Final[float] = 0.006

SEC_CROSS_SECTIONAL_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "dilutive_offering_flag_60d",
    "dilutive_offering_count_60d",
    "accounting_distress_flag_60d",
    "activist_13d_flag_60d",
    "sue_eps_surprise",
    "revenue_acceleration_yoy",
    "gross_margin_delta_yoy",
    "sec_8k_count_21d",
    "sec_8k_recency_21d",
    "sec_8k_202_reaction_21d",
)


def _session_iso_strings(sessions: npt.NDArray[np.datetime64]) -> tuple[str, ...]:
    return tuple(str(np.datetime_as_string(s, unit="D")) for s in sessions)


def _session_date_objects(sessions: npt.NDArray[np.datetime64]) -> tuple[date, ...]:
    return tuple(date.fromisoformat(iso) for iso in _session_iso_strings(sessions))


def _decision_cutoff_for_session(session_day: date) -> datetime:
    """Exact exchange close in UTC (16:00 New York when the day is not an exchange session)."""
    try:
        return resolve_xnys_session_clock(session_day).session_close_utc.astimezone(UTC)
    except (DataReadinessError, ValueError):
        ts = pd.Timestamp(session_day).tz_localize(MARKET_TIMEZONE) + pd.Timedelta(hours=16)
        return cast(datetime, ts.tz_convert("UTC").to_pydatetime())


@dataclass(frozen=True)
class WiderUniverseData:
    """Survivorship-checked wider US common-stock panel, unadjusted closes, SEC releases/events, and CIK facts."""

    panel: ResearchPanel
    unadjusted_close: FloatArray
    releases_202: pd.DataFrame
    all_8k_events: pd.DataFrame
    security_cik_map: dict[str, str]
    company_facts_paths: dict[str, Path]
    sp500_member_mask: BoolArray
    input_sha256: dict[str, str]
    report: dict[str, Any]


@dataclass(frozen=True)
class AuxiliaryRatePanel:
    """Multi-cycle (2017+) weekly causal rate-transmission training rows for fold-purged Stage-2 fitting."""

    decision_dates: npt.NDArray[np.str_]
    entry_dates: npt.NDArray[np.str_]
    exit_dates: npt.NDArray[np.str_]
    security_ids: npt.NDArray[np.str_]
    rate_features: FloatArray
    y_bn_rank: FloatArray
    sample_weights: FloatArray


__all__ = [
    "CBOE_VOL_INDICES_PATH", "DEFAULT_MIN_REALIZED_VOL_20D", "PRIMARY_DECISION_START", "PRIMARY_HORIZON_SESSIONS",
    "SEC_CROSS_SECTIONAL_FEATURE_NAMES", "AuxiliaryRatePanel", "BoolArray", "FloatArray", "IntArray",
    "WiderUniverseData", "_decision_cutoff_for_session", "_session_date_objects", "_session_iso_strings",
]
