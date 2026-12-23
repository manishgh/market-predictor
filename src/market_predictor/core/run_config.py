"""Typed TOML run-configuration loader for Market Predictor research and shadow runs.

Every training, portfolio evaluation, daily shadow snapshot, and API serving run can
be configured declaratively via a TOML file under ``configs/runs/`` instead of passing
long CLI argument lists or hardcoding constants. Validated configs expose a
deterministic SHA-256 digest (``config_sha256``) for manifest provenance.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Set as AbstractSet
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RUN_CONFIG_SCHEMA: Final[Literal["market_predictor.run_config.v1"]] = "market_predictor.run_config.v1"
MIN_FORWARD_EXCLUSION_DATE: Final[date] = date(2026, 7, 9)

MacroStressShieldMode = Literal["none", "vix_1d", "macro_2of3"]
DefensiveAsset = Literal["SPY", "SGOV", "CASH"]

TConfig = TypeVar("TConfig", bound="BaseRunConfig")


class BaseRunConfig(BaseModel):
    """Base schema for strict, hashable TOML run configurations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["market_predictor.run_config.v1"] = RUN_CONFIG_SCHEMA
    run_type: str
    description: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable canonical representation of this config."""
        return self.model_dump(mode="json")

    def config_sha256(self) -> str:
        """Compute deterministic SHA-256 hex digest of the validated configuration."""
        raw = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class StrategyJudgingRunConfig(BaseRunConfig):
    """Configuration for ``python -m market_predictor.evaluation``."""

    run_type: Literal["judge_strategies"] = "judge_strategies"
    # "reconciliation" explains an old result: every strategy starts on the same day and none counts as a new idea.
    # "reserved_period" opens the years after 2024-05-28 once, for a list of strategies that cannot change afterwards.
    purpose: Literal["selection", "reconciliation", "reserved_period"] = "selection"
    # Trading starts here; earlier sessions only teach the model. Needed for "reserved_period".
    first_decision: date | None = None
    # False repeats the first collection, which lacked index companies before they joined and after they left.
    with_index_companies: bool = True
    # Earlier starts would miss companies that delisted before mid-2018, so their failures would be left out.
    decision_start: date = date(2018, 5, 29)
    development_end: date = date(2024, 5, 28)
    report_dir: Path = Path("data/reports/strategy_judging")
    settlement_ledger: Path = Path("configs/runs/sec_documentary_settlements.json")
    trial_log: Path = Path("data/research/research_lane/trials.jsonl")
    account_usd: float = Field(default=50_000.0, gt=0.0)
    names: int = Field(default=15, ge=1, le=100)
    strategies: tuple[str, ...] = Field(default=("price_only", "current_model", "fundamentals"), min_length=1)
    minimum_order_usd: float = Field(default=3_000.0, gt=0.0)
    fee_per_order_usd: float = Field(default=1.0, ge=0.0, le=100.0)
    impact_coefficient: float = Field(default=1.0, ge=0.0, le=10.0)
    stress_rate_per_side: float = Field(default=0.0025, ge=0.0, le=0.05)
    max_days_to_cover: float = Field(default=10.0, gt=0.0)
    use_heavy_job_lease: bool = True

    @model_validator(mode="after")
    def _reserved_period_names_its_first_decision(self) -> StrategyJudgingRunConfig:
        if (self.purpose == "reserved_period") != (self.first_decision is not None):
            raise ValueError("first_decision belongs to purpose = reserved_period, and is required there")
        return self


class MidcapLiquidRunConfig(BaseRunConfig):
    """Rules of the live mid-cap research score."""

    run_type: Literal["midcap_liquid"] = "midcap_liquid"
    cohort: Literal["midcap_liquid"] = "midcap_liquid"
    top_k: int = Field(default=15, ge=1, le=100)
    hold_rank_buffer: int = Field(default=50, ge=0, le=500)
    macro_stress_shield_mode: MacroStressShieldMode = "macro_2of3"
    defensive_asset: DefensiveAsset = "SPY"
    max_finra_days_to_cover: float | None = Field(default=10.0, gt=0.0, allow_inf_nan=False)


class ShadowDailyRunConfig(BaseRunConfig):
    """Where ``python -m market_predictor.commands.live_shadow`` reads the model and writes snapshots."""

    run_type: Literal["shadow_daily"] = "shadow_daily"
    bundle_dir: Path = Path("data/research/research_lane/models/three_cohort_v1")
    output_dir: Path = Path("data/research/research_lane/three_cohort_shadow")
    actionable: Literal[False] = False


ExclusionReasonCode = Literal[
    "delisted_acquired",
    "delisted_sec_25_nse",
    "delisted_lost_ticker",
    "bankruptcy_or_liquidation",
    "halted_untradable",
    "data_integrity",
    "operator_manual",
]


class ExclusionEntry(BaseModel):
    """Single dated forward security exclusion entry with a machine-readable reason code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cik: str
    ticker: str
    excluded_from_date: date
    reason_code: ExclusionReasonCode
    detail: str = ""

    @field_validator("cik")
    @classmethod
    def _validate_cik(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or len(cleaned) > 10 or not (cleaned.isascii() and cleaned.isdigit()):
            raise ValueError(f"cik must contain 1..10 ASCII digits, got {value!r}.")
        return cleaned.zfill(10)

    @field_validator("ticker")
    @classmethod
    def _validate_ticker(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("ticker must be a non-empty string.")
        return cleaned

    @field_validator("excluded_from_date")
    @classmethod
    def _validate_excluded_from_date(cls, value: date) -> date:
        if value < MIN_FORWARD_EXCLUSION_DATE:
            raise ValueError(
                f"excluded_from_date must be >= {MIN_FORWARD_EXCLUSION_DATE.isoformat()} "
                "(strictly after the sealed holdout end 2026-07-08)."
            )
        return value

    @field_validator("detail")
    @classmethod
    def _validate_detail(cls, value: str) -> str:
        return value.strip()


class ExclusionsRunConfig(BaseRunConfig):
    """Dated, cohort-agnostic forward security exclusion list (post-holdout live runs only)."""

    run_type: Literal["exclusions"] = "exclusions"
    exclusions: tuple[ExclusionEntry, ...] = ()

    @model_validator(mode="after")
    def _validate_unique_exclusions(self) -> ExclusionsRunConfig:
        seen: set[tuple[str, str]] = set()
        duplicates: list[str] = []
        for entry in self.exclusions:
            key = (entry.cik, entry.ticker)
            if key in seen:
                duplicates.append(f"{entry.cik}/{entry.ticker}")
            seen.add(key)
        if duplicates:
            raise ValueError(f"Duplicate (cik, ticker) exclusions: {', '.join(duplicates)}")
        return self

    def active_for_date(self, as_of_date: date) -> dict[tuple[str, str], ExclusionEntry]:
        """Return only entries whose ``excluded_from_date <= as_of_date``."""
        return {
            (entry.cik, entry.ticker): entry
            for entry in self.exclusions
            if entry.excluded_from_date <= as_of_date
        }

    def active_by_reason(
        self,
        as_of_date: date,
        reason_codes: AbstractSet[ExclusionReasonCode] | None = None,
    ) -> dict[tuple[str, str], ExclusionEntry]:
        """Return active entries on ``as_of_date``, optionally filtered by ``reason_codes``."""
        active = self.active_for_date(as_of_date)
        if reason_codes is None:
            return active
        return {
            key: entry
            for key, entry in active.items()
            if entry.reason_code in reason_codes
        }


class FreeDataCollectorsRunConfig(BaseRunConfig):
    """Configuration for ``python -m market_predictor.collection.free_feeds``."""

    run_type: Literal["free_data_collectors"] = "free_data_collectors"
    output_root: Path = Path("data/raw/free_feeds")
    fred_series: tuple[str, ...] = ("BAMLH0A0HYM2", "T10Y2Y")
    macro_etf_tickers: tuple[str, ...] = ("HYG", "IEF", "RSP", "SPY", "SGOV")
    macro_history_start: date = date(2016, 1, 4)
    enable_fred_macro: bool = True
    enable_macro_etfs: bool = True
    enable_cboe_vix: bool = True
    enable_finra_short_volume: bool = True
    enable_finra_short_interest: bool = True
    enable_finviz_screener: bool = True
    enable_alpaca_opra_snapshots: bool = True
    enable_sp500_members: bool = True
    enable_sec_live: bool = True
    opra_max_tickers: int = Field(default=50, ge=1, le=500)
    finviz_screener_view: int = Field(default=152, ge=100, le=200)
    use_heavy_job_lease: bool = True

    @field_validator("fred_series", "macro_etf_tickers")
    @classmethod
    def _normalize_symbol_tuple(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(dict.fromkeys(item.strip().upper() for item in values if item.strip()))
        if not cleaned:
            raise ValueError("symbol tuple must contain at least one non-empty symbol.")
        return cleaned


def load_run_config(path: str | Path, model_cls: type[TConfig]) -> TConfig:
    """Load and strictly validate a TOML run configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Run configuration file not found: {config_path}")
    with config_path.open("rb") as handle:
        raw_data = tomllib.load(handle)
    return model_cls.model_validate(raw_data)


__all__ = [
    "BaseRunConfig", "DefensiveAsset", "ExclusionEntry", "ExclusionReasonCode", "ExclusionsRunConfig",
    "FreeDataCollectorsRunConfig", "MIN_FORWARD_EXCLUSION_DATE", "MacroStressShieldMode", "MidcapLiquidRunConfig",
    "RUN_CONFIG_SCHEMA", "ShadowDailyRunConfig", "StrategyJudgingRunConfig", "load_run_config",
]
