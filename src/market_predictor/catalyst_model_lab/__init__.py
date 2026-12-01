"""Catalyst Model Lab: offline archive coverage audit and deterministic as-of feature builder."""

from market_predictor.catalyst_model_lab.schemas import (
    CorporateAction,
    EarningsEvent,
    EventFeatureRow,
    FeatureConfig,
    HeadlineRevision,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import (
    build_event_feature_row,
    build_feature_rows,
)

__all__ = [
    "CorporateAction",
    "EarningsEvent",
    "EventFeatureRow",
    "FeatureConfig",
    "HeadlineRevision",
    "OptionContractSpec",
    "OptionQuoteSnapshot",
    "UnderlyingBar",
    "UnderlyingSpotObservation",
    "VixObservation",
    "build_event_feature_row",
    "build_feature_rows",
]
