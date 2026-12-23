"""Strictly causal, fail-closed SEC content features (Form 4, dilution/distress, quarterly surprise)."""

from __future__ import annotations

from market_predictor.catalysts.sec_filings.content_features.filing_signals import (
    ACCOUNTING_DISTRESS_FORMS,
    ACTIVIST_13D_FORMS,
    DILUTIVE_OFFERING_FORMS,
    DISTRESS_FEATURE_NAMES,
    DISTRESS_LOOKBACK_DAYS,
    FUNDAMENTAL_SURPRISE_FEATURE_NAMES,
    NON_RELIANCE_8K_FORMS,
    NON_RELIANCE_ITEM_CODE,
    SEC_CONTENT_FEATURE_NAMES,
    SecFilingRecord,
    compute_dilution_and_distress_features,
)
from market_predictor.catalysts.sec_filings.content_features.panel_builder import (
    COST_OF_REVENUE_TAGS,
    EPS_TAGS,
    GROSS_PROFIT_TAGS,
    PREV_QUARTER_MAX_DAYS,
    PREV_QUARTER_MIN_DAYS,
    REVENUE_TAGS,
    SINGLE_QUARTER_MAX_DAYS,
    SINGLE_QUARTER_MIN_DAYS,
    SUE_MAX_HISTORY_SPAN_DAYS,
    SUE_MAX_QUARTERS,
    SUE_MIN_QUARTERS,
    YOY_MAX_DAYS,
    YOY_MIN_DAYS,
    QuarterlyFact,
    compute_causal_fundamental_surprise,
)

__all__ = [
    "ACCOUNTING_DISTRESS_FORMS", "ACTIVIST_13D_FORMS", "COST_OF_REVENUE_TAGS", "DILUTIVE_OFFERING_FORMS",
    "DISTRESS_FEATURE_NAMES", "DISTRESS_LOOKBACK_DAYS", "EPS_TAGS", "FUNDAMENTAL_SURPRISE_FEATURE_NAMES",
    "GROSS_PROFIT_TAGS", "NON_RELIANCE_8K_FORMS", "NON_RELIANCE_ITEM_CODE", "PREV_QUARTER_MAX_DAYS",
    "PREV_QUARTER_MIN_DAYS", "QuarterlyFact", "REVENUE_TAGS", "SEC_CONTENT_FEATURE_NAMES", "SINGLE_QUARTER_MAX_DAYS",
    "SINGLE_QUARTER_MIN_DAYS", "SUE_MAX_HISTORY_SPAN_DAYS", "SUE_MAX_QUARTERS", "SUE_MIN_QUARTERS", "SecFilingRecord",
    "YOY_MAX_DAYS", "YOY_MIN_DAYS", "compute_causal_fundamental_surprise", "compute_dilution_and_distress_features",
]
