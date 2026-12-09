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
from typing import Any, Final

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


def format_exclusion_audit_record(
    entry: ExclusionEntry,
    *,
    terminal_valid_to: date,
) -> dict[str, Any]:
    """Build a canonical JSON-serializable audit record for an applied forward exclusion."""
    record: dict[str, Any] = {
        "cik": entry.cik,
        "ticker": entry.ticker,
        "excluded_from_date": entry.excluded_from_date.isoformat(),
        "terminal_valid_to": terminal_valid_to.isoformat(),
        "reason_code": entry.reason_code,
    }
    if entry.detail:
        record["detail"] = entry.detail
    return record


def _normalize_cik(cik: str) -> str:
    cleaned = cik.strip()
    if cleaned and cleaned.isascii() and cleaned.isdigit() and len(cleaned) <= 10:
        return cleaned.zfill(10)
    return cleaned


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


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
    def is_empty(self) -> bool:
        return self.config is None or len(self.config.exclusions) == 0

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

    def exclusion_for(
        self,
        *,
        cik: str,
        ticker: str,
        as_of_date: date,
    ) -> ExclusionEntry | None:
        """Return the active exclusion for ``(cik, ticker)`` on ``as_of_date``, if any."""
        active = self.active_for_date(as_of_date)
        return active.get((_normalize_cik(cik), _normalize_ticker(ticker)))

    def is_excluded(self, *, cik: str, ticker: str, as_of_date: date) -> bool:
        """Return True iff ``(cik, ticker)`` is actively excluded on ``as_of_date``."""
        return self.exclusion_for(cik=cik, ticker=ticker, as_of_date=as_of_date) is not None

    def active_ciks(self, as_of_date: date) -> set[str]:
        """Return all CIKs with at least one active exclusion on ``as_of_date``."""
        return {cik for cik, _ticker in self.active_for_date(as_of_date)}

    def active_tickers(self, as_of_date: date) -> set[str]:
        """Return all tickers with at least one active exclusion on ``as_of_date``."""
        return {ticker for _cik, ticker in self.active_for_date(as_of_date)}


__all__ = [
    "DEFAULT_EXCLUSIONS_REL",
    "ExclusionEntry",
    "ExclusionReasonCode",
    "ExclusionsRunConfig",
    "SecurityExclusionRegistry",
    "format_exclusion_audit_record",
    "load_security_exclusions",
]
