from __future__ import annotations


class MarketPredictorError(Exception):
    """Base exception for expected domain failures."""

class DataReadinessError(MarketPredictorError):
    """Input data is incomplete, stale, or unsuitable for the requested operation."""

class MemoryBudgetError(DataReadinessError):
    """A process-wide memory guard failed; never downgrade to a per-source failure."""


class SealedPeriodError(ValueError):
    """Raised when an operation would read rows inside the sealed final-test period."""
