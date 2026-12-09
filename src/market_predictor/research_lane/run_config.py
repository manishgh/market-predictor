"""Compatibility facade re-exporting typed run configurations from ``core.run_config``."""

from __future__ import annotations

from market_predictor.core.run_config import (
    MIN_FORWARD_EXCLUSION_DATE,
    RUN_CONFIG_SCHEMA,
    RUN_CONFIG_TYPES,
    ApiServerRunConfig,
    BaseRunConfig,
    ExclusionEntry,
    ExclusionReasonCode,
    ExclusionsRunConfig,
    MidcapLiquidRunConfig,
    ShadowDailyRunConfig,
    Sp500TwoSignalRunConfig,
    ThreeCohortTrainingRunConfig,
    load_any_run_config,
    load_run_config,
)

__all__ = [
    "ApiServerRunConfig",
    "BaseRunConfig",
    "ExclusionEntry",
    "ExclusionReasonCode",
    "ExclusionsRunConfig",
    "MIN_FORWARD_EXCLUSION_DATE",
    "MidcapLiquidRunConfig",
    "RUN_CONFIG_SCHEMA",
    "RUN_CONFIG_TYPES",
    "ShadowDailyRunConfig",
    "Sp500TwoSignalRunConfig",
    "ThreeCohortTrainingRunConfig",
    "load_any_run_config",
    "load_run_config",
]
