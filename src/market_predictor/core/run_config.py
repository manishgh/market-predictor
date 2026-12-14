"""Typed TOML run-configuration loader for Market Predictor research and shadow runs.

Every training, portfolio evaluation, daily shadow snapshot, and API serving run can
be configured declaratively via a TOML file under ``configs/runs/`` instead of passing
long CLI argument lists or hardcoding constants. Validated configs expose a
deterministic SHA-256 digest (``config_sha256``) for manifest provenance.
"""

from __future__ import annotations

import hashlib
import json
import math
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


class ThreeCohortTrainingRunConfig(BaseRunConfig):
    """Configuration for ``python -m market_predictor.cohorts.training``."""

    run_type: Literal["three_cohort_training"] = "three_cohort_training"
    root: Path = Path(".")
    data_root: Path | None = None
    bundle_dir: Path = Path("data/research/research_lane/models/three_cohort_v1")
    report_dir: Path = Path("data/reports/phase_c_three_cohort_evaluation")
    decision_start: date = date(2019, 7, 9)
    development_end: date = date(2024, 5, 28)
    settlement_ledger: Path | None = None
    corporate_actions_json: Path | None = None
    include_post_may2024_earnings_extension: bool = True
    use_heavy_job_lease: bool = True
    max_system_memory_pct: float = Field(default=90.0, gt=0.0, le=95.0)

    @model_validator(mode="after")
    def _validate_dates(self) -> ThreeCohortTrainingRunConfig:
        if self.decision_start < date(2019, 7, 9):
            raise ValueError("decision_start cannot precede 2019-07-09 under the swing contract.")
        if self.development_end <= self.decision_start:
            raise ValueError("development_end must be strictly after decision_start.")
        return self


class Sp500TwoSignalRunConfig(BaseRunConfig):
    """Configuration for the S&P 500 continuous two-signal momentum strategy."""

    run_type: Literal["sp500_two_signal"] = "sp500_two_signal"
    cohort: Literal["sp500"] = "sp500"
    top_k: int = Field(default=15, ge=1, le=100)
    buy_rank_threshold: float = Field(default=0.85, gt=0.0, lt=1.0)
    hold_rank_threshold: float = Field(default=0.65, gt=0.0, lt=1.0)
    shock_drop_threshold: float = Field(default=-0.07, lt=0.0, gt=-0.50)
    shock_volume_ratio: float = Field(default=2.0, ge=1.0)
    enable_negative_news_exit: bool = True
    enable_vix_panic_shield: bool = False
    positive_precursor_news_boost: float = Field(default=0.05, ge=0.0, le=0.25)
    fundamental_growth_weight: float = Field(default=0.0, ge=0.0, le=0.50)
    enforce_fundamental_hygiene: bool = False
    max_share_issuance: float = Field(default=0.08, gt=0.0, le=0.50)
    min_post_earnings_gap: float = Field(default=0.02, ge=0.0, le=0.50)
    cost_bps_per_side: float = Field(default=10.0, ge=0.0, le=200.0)
    idle_cash_benchmark: str = "SPY"
    defensive_asset: DefensiveAsset = "SPY"

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Sp500TwoSignalRunConfig:
        if self.hold_rank_threshold > self.buy_rank_threshold:
            raise ValueError("hold_rank_threshold must be <= buy_rank_threshold.")
        return self


class MidcapLiquidRunConfig(BaseRunConfig):
    """Configuration for the liquid mid-cap factor-neutral + SEC catalyst cohort."""

    run_type: Literal["midcap_liquid"] = "midcap_liquid"
    cohort: Literal["midcap_liquid"] = "midcap_liquid"
    model_name: Literal["stage2_bn_sec_ridge", "stage1_beta_neutral", "stage2_bn_sec_hgbr"] = (
        "stage2_bn_sec_ridge"
    )
    min_market_cap_usd: float = Field(default=2_000_000_000.0, gt=0.0)
    min_adv_20d_usd: float = Field(default=15_000_000.0, gt=0.0)
    min_close_price_usd: float = Field(default=5.0, gt=0.0)
    min_realized_vol_20d: float = Field(default=0.006, ge=0.0)
    exclude_binary_biotech: bool = True
    top_k: int = Field(default=15, ge=1, le=100)
    hold_rank_buffer: int = Field(default=50, ge=0, le=500)
    core_spy_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    sleeve_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    enable_vix_panic_shield: bool = True
    macro_stress_shield_mode: MacroStressShieldMode = "macro_2of3"
    defensive_asset: DefensiveAsset = "SPY"
    enable_mid_tranche_macro_exit: bool = False
    stop_loss_atr_multiple: float | None = Field(default=3.0, gt=0.0, le=20.0)
    enable_mid_hold_dilutive_exit: bool = True
    max_finra_days_to_cover: float | None = 10.0
    cost_bps_per_side: float = Field(default=5.0, ge=0.0, le=200.0)
    stress_cost_bps_per_side: float = Field(default=25.0, ge=0.0, le=200.0)

    @field_validator("max_finra_days_to_cover", mode="before")
    @classmethod
    def _validate_max_finra_days_to_cover(cls, value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"max_finra_days_to_cover must be a positive finite float or None, got {value!r}.")
        parsed = float(value)
        if not math.isfinite(parsed) or parsed <= 0.0:
            raise ValueError(f"max_finra_days_to_cover must be finite and > 0.0, got {value!r}.")
        return parsed

    @property
    def effective_macro_shield_mode(self) -> MacroStressShieldMode:
        """Resolve active shield mode; ``enable_vix_panic_shield=False`` disables shielding."""
        if not self.enable_vix_panic_shield:
            return "none"
        return self.macro_stress_shield_mode

    @model_validator(mode="after")
    def _validate_weights(self) -> MidcapLiquidRunConfig:
        if abs((self.core_spy_weight + self.sleeve_weight) - 1.0) > 1e-6:
            raise ValueError("core_spy_weight + sleeve_weight must equal 1.0.")
        return self


class ShadowDailyRunConfig(BaseRunConfig):
    """Configuration for ``python -m market_predictor.cohorts.shadow``."""

    run_type: Literal["shadow_daily"] = "shadow_daily"
    bundle_dir: Path = Path("data/research/research_lane/models/three_cohort_v1")
    output_dir: Path = Path("data/research/research_lane/three_cohort_shadow")
    decision_date: str | None = None
    top_k: int = Field(default=15, ge=1, le=100)
    notional_per_order_usd: float = Field(default=2_000.0, gt=0.0)
    min_deployment_ratio: float = Field(default=0.90, gt=0.0, le=1.0)
    max_weight_distortion_pp: float = Field(default=2.0, gt=0.0, le=25.0)
    max_opening_bar_share: float = Field(default=0.05, gt=0.0, le=1.0)
    max_adv_share: float = Field(default=0.0025, gt=0.0, le=1.0)
    exclude_binary_biotech: bool = True
    actionable: Literal[False] = False


class ApiServerRunConfig(BaseRunConfig):
    """Configuration for serving the canonical V1 research/prediction HTTP API."""

    run_type: Literal["api_server"] = "api_server"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_environment: Literal["development", "production"] = "development"
    api_auth_mode: Literal["development", "entra"] = "development"
    bundle_dir: Path = Path("data/research/research_lane/models/three_cohort_v1")
    runtime_memory_budget_gib: float = Field(default=4.0, gt=0.0, le=16.0)
    prediction_requests_per_minute: int = Field(default=60, ge=1)
    max_tickers_per_request: int = Field(default=100, ge=1, le=100)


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
    enable_ibkr_short_borrow: bool = True
    enable_ibkr_wsh_events: bool = False
    enable_alpaca_opra_snapshots: bool = True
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


RUN_CONFIG_TYPES: dict[str, type[BaseRunConfig]] = {
    "three_cohort_training": ThreeCohortTrainingRunConfig,
    "sp500_two_signal": Sp500TwoSignalRunConfig,
    "midcap_liquid": MidcapLiquidRunConfig,
    "exclusions": ExclusionsRunConfig,
    "shadow_daily": ShadowDailyRunConfig,
    "api_server": ApiServerRunConfig,
    "free_data_collectors": FreeDataCollectorsRunConfig,
}


def load_run_config(path: str | Path, model_cls: type[TConfig]) -> TConfig:
    """Load and strictly validate a TOML run configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Run configuration file not found: {config_path}")
    with config_path.open("rb") as handle:
        raw_data = tomllib.load(handle)
    return model_cls.model_validate(raw_data)


def load_any_run_config(path: str | Path) -> BaseRunConfig:
    """Load a TOML run configuration file by dispatching on ``run_type``."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Run configuration file not found: {config_path}")
    with config_path.open("rb") as handle:
        raw_data = tomllib.load(handle)
    run_type = raw_data.get("run_type")
    if not isinstance(run_type, str) or run_type not in RUN_CONFIG_TYPES:
        allowed = ", ".join(sorted(RUN_CONFIG_TYPES))
        raise ValueError(f"Unknown or missing run_type={run_type!r}. Allowed: {allowed}")
    return RUN_CONFIG_TYPES[run_type].model_validate(raw_data)


__all__ = [
    "ApiServerRunConfig",
    "BaseRunConfig",
    "DefensiveAsset",
    "ExclusionEntry",
    "ExclusionReasonCode",
    "ExclusionsRunConfig",
    "FreeDataCollectorsRunConfig",
    "MIN_FORWARD_EXCLUSION_DATE",
    "MacroStressShieldMode",
    "MidcapLiquidRunConfig",
    "RUN_CONFIG_SCHEMA",
    "RUN_CONFIG_TYPES",
    "ShadowDailyRunConfig",
    "Sp500TwoSignalRunConfig",
    "ThreeCohortTrainingRunConfig",
    "load_any_run_config",
    "load_run_config",
]
