from __future__ import annotations


class MarketPredictorError(Exception):
    """Base exception for expected domain failures."""

class DataReadinessError(MarketPredictorError):
    """Input data is incomplete, stale, or unsuitable for the requested operation."""

class MemoryBudgetError(DataReadinessError):
    """A process-wide memory guard failed; never downgrade to a per-source failure."""

class SchemaMismatchError(MarketPredictorError):
    """A dataset, feature, model, or API schema is incompatible."""

class LeakageAuditError(MarketPredictorError):
    """Point-in-time or label-availability validation failed."""

class ArtifactIntegrityError(MarketPredictorError):
    """An artifact is missing or does not match its immutable identity."""

class PromotionGateError(MarketPredictorError):
    """A model failed one or more predeclared promotion gates."""


class SealedPeriodError(ValueError):
    """Raised when an operation would read rows inside the sealed final-test period."""
