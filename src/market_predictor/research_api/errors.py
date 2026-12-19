"""Exception types shared across V1 research API services and route adapters."""
from __future__ import annotations


class ResearchModelUnavailableError(RuntimeError):
    """Raised when pinned research model or bundle artifacts fail verification."""


class ResearchFeatureUnavailableError(RuntimeError):
    """Raised when required research session data or shadow snapshots are unavailable."""
