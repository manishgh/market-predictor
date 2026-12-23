"""Cohort-agnostic, point-in-time forward security exclusion registry.

Provides one canonical loader, query registry, and audit-record formatter backed by
``configs/runs/exclusions.toml`` (validated via ``core.run_config.ExclusionsRunConfig``).
Exclusions are strictly causal: an entry only takes effect on dates
``as_of_date >= entry.excluded_from_date``.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

from market_predictor.core.run_config import (
    ExclusionEntry,
    ExclusionReasonCode,
    ExclusionsRunConfig,
    load_run_config,
)

DEFAULT_EXCLUSIONS_REL: Final[Path] = Path("configs/runs/exclusions.toml")


def load_security_exclusions(
    root: Path,
    exclusions_path: Path | None = None,
) -> tuple[ExclusionsRunConfig | None, Path | None]:
    """Load dated forward security exclusions; fail closed when an explicit path is provided."""
    if exclusions_path is not None:
        resolved = exclusions_path if exclusions_path.is_absolute() else root / exclusions_path
        return load_run_config(resolved, ExclusionsRunConfig), resolved
    candidate = root / DEFAULT_EXCLUSIONS_REL
    if candidate.is_file():
        return load_run_config(candidate, ExclusionsRunConfig), candidate
    return None, None


@dataclass(frozen=True)
class SecurityExclusionRegistry:
    """Reusable point-in-time registry for dated forward security exclusions."""

    config: ExclusionsRunConfig | None
    source_path: Path | None = None

    @classmethod
    def from_path(
        cls,
        root: Path,
        exclusions_path: Path | None = None,
    ) -> SecurityExclusionRegistry:
        """Load a registry from an explicit or default ``configs/runs/exclusions.toml``."""
        config, resolved = load_security_exclusions(root, exclusions_path)
        return cls(config=config, source_path=resolved)

    @property
    def config_sha256(self) -> str | None:
        return None if self.config is None else self.config.config_sha256()

    def active_for_date(self, as_of_date: date) -> dict[tuple[str, str], ExclusionEntry]:
        """Return active ``(cik, ticker) -> ExclusionEntry`` records as of ``as_of_date``."""
        if self.config is None:
            return {}
        return self.config.active_for_date(as_of_date)

    def active_by_reason(
        self,
        as_of_date: date,
        reason_codes: AbstractSet[ExclusionReasonCode] | None = None,
    ) -> dict[tuple[str, str], ExclusionEntry]:
        """Return active exclusions on ``as_of_date``, optionally filtered by reason codes."""
        if self.config is None:
            return {}
        return self.config.active_by_reason(as_of_date, reason_codes)

    def active_tickers(self, as_of_date: date) -> set[str]:
        """Return all tickers with at least one active exclusion on ``as_of_date``."""
        return {ticker for _cik, ticker in self.active_for_date(as_of_date)}


__all__ = [
    "DEFAULT_EXCLUSIONS_REL", "ExclusionEntry", "ExclusionReasonCode", "ExclusionsRunConfig",
    "SecurityExclusionRegistry", "load_security_exclusions",
]
