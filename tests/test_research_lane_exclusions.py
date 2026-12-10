"""Causal regression tests for dated, cohort-agnostic security exclusions (`configs/runs/exclusions.toml`)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from market_predictor.core.run_config import ExclusionsRunConfig, load_run_config
from market_predictor.universe.exclusions import (
    DEFAULT_EXCLUSIONS_REL,
    SecurityExclusionRegistry,
    format_exclusion_audit_record,
    load_security_exclusions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_EXCLUSIONS_TOML = REPO_ROOT / "configs" / "runs" / "exclusions.toml"


def test_exclusions_config_enforces_point_in_time_effective_dates() -> None:
    """On 2026-11-30 (< 2026-12-09), exclusions.toml must NOT suppress ANSS/ITGR/PCRX/AHT."""
    cfg = load_run_config(REPO_EXCLUSIONS_TOML, ExclusionsRunConfig)
    assert cfg.active_for_date(date(2026, 11, 30)) == {}
    assert cfg.active_for_date(date(2026, 12, 8)) == {}

    active = cfg.active_for_date(date(2026, 12, 9))
    assert sorted((entry.cik, entry.ticker, entry.reason_code) for entry in active.values()) == [
        ("0001013462", "ANSS", "delisted_acquired"),
        ("0001114483", "ITGR", "delisted_sec_25_nse"),
        ("0001232582", "AHT", "delisted_lost_ticker"),
        ("0001232582", "AHTR", "delisted_lost_ticker"),
        ("0001396814", "PCRX", "delisted_sec_25_nse"),
    ]
    for entry in active.values():
        assert entry.excluded_from_date == date(2026, 12, 9)
        assert entry.detail


def test_security_exclusion_registry_point_in_time_queries(tmp_path: Path) -> None:
    """SecurityExclusionRegistry provides cohort-agnostic causal exclusion queries and audit records."""
    assert DEFAULT_EXCLUSIONS_REL == Path("configs/runs/exclusions.toml")
    cfg, resolved = load_security_exclusions(REPO_ROOT)
    assert cfg is not None
    assert resolved == REPO_EXCLUSIONS_TOML

    registry = SecurityExclusionRegistry.from_path(REPO_ROOT)
    assert not registry.is_empty
    assert registry.config_sha256 == cfg.config_sha256()
    assert not registry.is_excluded(cik="1013462", ticker="anss", as_of_date=date(2026, 12, 8))
    assert registry.is_excluded(cik="1013462", ticker="anss", as_of_date=date(2026, 12, 9))
    entry = registry.exclusion_for(cik="0001013462", ticker="ANSS", as_of_date=date(2026, 12, 9))
    assert entry is not None
    record = format_exclusion_audit_record(entry, terminal_valid_to=date(2026, 12, 8))
    assert record["cik"] == "0001013462"
    assert record["reason_code"] == "delisted_acquired"
    assert record["terminal_valid_to"] == "2026-12-08"

    empty_registry = SecurityExclusionRegistry.from_path(tmp_path)
    assert empty_registry.is_empty
    assert empty_registry.config_sha256 is None
    assert empty_registry.active_for_date(date(2026, 12, 9)) == {}
